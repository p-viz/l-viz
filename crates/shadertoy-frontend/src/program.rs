use glsl_frontend::ast::GlslProgram;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, thiserror::Error)]
pub enum ParseError {
    #[error("json parse: {0}")]
    Json(String),
    #[error("no image/common pass found: {0}")]
    NoPass(String),
    #[error("glsl parse: {0}")]
    Glsl(String),
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShaderToyInput {
    pub channel: usize,
    #[serde(rename = "type")]
    pub type_: String,
    pub id: Option<serde_json::Value>,
    pub filepath: Option<String>,
    pub sampler: Option<serde_json::Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShaderToyOutput {
    pub channel: usize,
    pub id: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShaderToyInfo {
    pub id: Option<String>,
    pub name: Option<String>,
    pub username: Option<String>,
    pub description: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RawPass {
    pub name: String,
    #[serde(rename = "type")]
    pub type_: String,
    pub code: String,
    #[serde(default)]
    pub inputs: Vec<ShaderToyInput>,
    #[serde(default)]
    pub outputs: Vec<ShaderToyOutput>,
    #[serde(default)]
    pub description: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RawProgram {
    pub ver: Option<String>,
    #[serde(default)]
    pub renderpass: Vec<RawPass>,
    #[serde(default)]
    pub info: Option<ShaderToyInfo>,
}

/// A single Shadertoy render pass with its parsed GLSL program.
#[derive(Debug, Clone)]
pub struct ShadertoyPass {
    pub name: String,
    pub ty: String,
    pub code: String,
    pub inputs: Vec<ShaderToyInput>,
    pub outputs: Vec<ShaderToyOutput>,
    /// Parsed GLSL AST for this pass (with Common prepended if needed).
    pub program: GlslProgram,
    /// Index of this pass in the original JSON order.
    pub pass_index: usize,
}

/// Full Shadertoy program (all passes + common).
#[derive(Debug, Clone)]
pub struct ShadertoyProgram {
    pub ver: Option<String>,
    pub passes: Vec<ShadertoyPass>,
    /// The raw Common code if present (for introspection).
    pub common_code: Option<String>,
    /// Original info block.
    pub info: Option<ShaderToyInfo>,
}

/// Minimal textual preprocessing for Shadertoy-specific builtins.
fn preprocess_shadertoy_code(code: &str) -> String {
    // iGlobalTime is an old alias for iTime
    let mut s = code.replace("iGlobalTime", "iTime");
    // iChannelTime[i] -> iTime (t-viz preamble fills iChannelTime with iTime).
    // Handle indexed form first so `iChannelTime[0]` does not become `iTime[0]` (scalar indexing).
    {
        use regex::Regex;
        use std::sync::LazyLock;
        static RE_ICHANNELTIME_INDEXED: LazyLock<Regex> = LazyLock::new(|| {
            Regex::new(r"iChannelTime\s*\[\s*\d+\s*\]").expect("RE_ICHANNELTIME_INDEXED valid")
        });
        s = RE_ICHANNELTIME_INDEXED.replace_all(&s, "iTime").to_string();
    }
    // Resolve sampler2D params (t-viz parity: `vec4 f(sampler2D s, vec2 uv)` -> `vec4 f(vec2 uv)` with `s` -> iChannelN)
    s = resolve_sampler2d_parameters(&s);
    // Strip explicit sampler declarations (`uniform samplerCube iChannel1;`,
    // `uniform sampler3D iChannel0;`). Shadertoy pre-declares iChannels
    // implicitly; locally-compilable shaders often carry explicit uniforms
    // that neither our AST nor WGSL can represent (the host binds real
    // texture of the JSON-declared kind instead).
    s = strip_sampler_declarations(&s);
    s
}

/// Remove global `uniform sampler* name;` / `uniform sampler* name;`-style
/// declaration lines for sampler types we model implicitly (samplerCube,
/// sampler3D, sampler2D). Mirrors the trailing-statement filter applied to
/// leftover sampler2D lines at the end of `resolve_sampler2d_parameters`.
fn strip_sampler_declarations(glsl: &str) -> String {
    use regex::Regex;
    use std::sync::LazyLock;
    static RE_UNIFORM_SAMPLER: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?im)^[ \t]*(?:uniform[ \t]+)?(?:lowp[ \t]+|mediump[ \t]+|highp[ \t]+)?sampler(?:2D|3D|Cube)[ \t]+\w+[ \t]*;[ \t]*$")
            .expect("RE_UNIFORM_SAMPLER valid")
    });
    RE_UNIFORM_SAMPLER.replace_all(glsl, "").to_string()
}

/// Resolve `sampler2D` function parameters (Shadertoy helper texture params).
/// Mirrors `t-viz/src/shaders/transpile.rs::resolve_sampler2d_parameters`:
/// - finds function definitions with `sampler2D` in the param list,
/// - deduces the concrete `iChannelN` from call sites,
/// - removes the param from the signature and from all calls,
/// - replaces param uses with the deduced channel name.
fn resolve_sampler2d_parameters(glsl: &str) -> String {
    use regex::Regex;
    use std::sync::LazyLock;
    static RE_FUNC_DEF_SAMPLER2D: LazyLock<Regex> = LazyLock::new(|| {
        Regex::new(r"(?m)^[ \t]*\w+[ \t]+\w+[ \t]*\(([^)]*?sampler2D[^)]*?)\)")
            .expect("RE_FUNC_DEF_SAMPLER2D valid")
    });

    let mut result = glsl.to_string();
    // Helper: find matching closing paren for `(` at `open_idx`
    fn find_matching_paren(chars: &[char], open_idx: usize) -> Option<usize> {
        let mut depth = 1;
        let mut i = open_idx + 1;
        while i < chars.len() {
            match chars[i] {
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth == 0 {
                        return Some(i);
                    }
                }
                _ => {}
            }
            i += 1;
        }
        None
    }

    // Helper: split comma-separated args respecting nested parentheses
    fn split_args_balanced(args_str: &str) -> Vec<String> {
        let mut res = Vec::new();
        let mut cur = String::new();
        let mut depth = 0;
        for c in args_str.chars() {
            match c {
                '(' => {
                    depth += 1;
                    cur.push(c);
                }
                ')' => {
                    depth -= 1;
                    cur.push(c);
                }
                ',' if depth == 0 => {
                    res.push(cur.trim().to_string());
                    cur.clear();
                }
                _ => cur.push(c),
            }
        }
        if !cur.trim().is_empty() {
            res.push(cur.trim().to_string());
        }
        res
    }

    loop {
        let mut found = false;
        let glsl_clone = result.clone();
        let chars: Vec<char> = glsl_clone.chars().collect();

        for cap in RE_FUNC_DEF_SAMPLER2D.captures_iter(&glsl_clone) {
            let full_match = cap.get(0).unwrap();
            let match_str = full_match.as_str();
            let full_args_span = cap.get(1).unwrap();
            let args_str = full_args_span.as_str();

            // Skip forward declarations (ending with `);` after optional whitespace)
            let after_match = &glsl_clone[full_match.end()..];
            if after_match.trim_start().starts_with(';') {
                continue;
            }

            let mut param_index = None;
            let mut param_name = None;
            let parts: Vec<&str> = args_str.split(',').collect();
            for (idx, part) in parts.iter().enumerate() {
                if part.contains("sampler2D") {
                    param_index = Some(idx);
                    let words: Vec<&str> = part.split_whitespace().collect();
                    if let Some(name) = words.last() {
                        let name_clean: String = name
                            .chars()
                            .filter(|c| c.is_alphanumeric() || *c == '_')
                            .collect();
                        param_name = Some(name_clean);
                    }
                    break;
                }
            }

            if let (Some(idx), Some(p_name)) = (param_index, param_name) {
                let before_paren = match_str.split('(').next().unwrap_or("").trim();
                let func_name = before_paren
                    .split_whitespace()
                    .last()
                    .unwrap_or("")
                    .to_string();
                if func_name.is_empty() {
                    continue;
                }

                let mut channel_name = "iChannel0".to_string();
                let mut call_positions: Vec<(usize, usize)> = Vec::new();
                let mut scan = 0;
                while scan < chars.len() {
                    let name_chars: Vec<char> = func_name.chars().collect();
                    if scan + name_chars.len() <= chars.len()
                        && chars[scan..scan + name_chars.len()] == name_chars[..]
                        && (scan == 0 || {
                            let c = chars[scan - 1];
                            !c.is_alphanumeric() && c != '_'
                        })
                        && (scan + name_chars.len() >= chars.len() || {
                            let c = chars[scan + name_chars.len()];
                            !c.is_alphanumeric() && c != '_'
                        })
                    {
                        let mut j = scan + name_chars.len();
                        while j < chars.len() && chars[j].is_whitespace() {
                            j += 1;
                        }
                        if j < chars.len()
                            && chars[j] == '('
                            && let Some(close) = find_matching_paren(&chars, j)
                        {
                            // Skip definition heads (`)` followed by `{`)
                            // and different-overload arities: only
                            // same-signature call sites lose the
                            // sampler parameter.
                            let mut k = close + 1;
                            while k < chars.len() && chars[k].is_whitespace() {
                                k += 1;
                            }
                            let is_def_head = k < chars.len() && chars[k] == '{';
                            let call_args_str: String = chars[j + 1..close].iter().collect();
                            let call_args = split_args_balanced(&call_args_str);
                            if !is_def_head && call_args.len() == parts.len() {
                                if let Some(arg) = call_args.get(idx)
                                    && arg.starts_with("iChannel")
                                {
                                    channel_name = arg.clone();
                                }
                                call_positions.push((scan, close + 1));
                            }
                            scan = close + 1;
                            continue;
                        }
                    }
                    scan += 1;
                }

                let mut new_parts = parts.clone();
                new_parts.remove(idx);
                let new_args_str = new_parts.join(", ");
                let new_sig = match_str.replace(args_str, &new_args_str);
                let mut temp_result = result.replace(match_str, &new_sig);

                for (c_start, c_end) in call_positions.into_iter().rev() {
                    let full_call: String = chars[c_start..c_end].iter().collect();
                    let inner = &full_call[func_name.len() + 1..full_call.len() - 1];
                    let mut new_call_args = split_args_balanced(inner);
                    if idx < new_call_args.len() {
                        new_call_args.remove(idx);
                    }
                    let new_inner = new_call_args.join(", ");
                    let new_call = format!("{}({})", func_name, new_inner);
                    if let Some(pos) = temp_result.find(&full_call) {
                        temp_result.replace_range(pos..pos + full_call.len(), &new_call);
                    }
                }

                let param_re = Regex::new(&format!(r"\b{}\b", regex::escape(&p_name))).unwrap();
                temp_result = param_re
                    .replace_all(&temp_result, &channel_name)
                    .to_string();

                result = temp_result;
                found = true;
                break;
            }
        }

        if !found {
            break;
        }
    }

    {
        let mut out = String::new();
        for line in result.lines() {
            let t = line.trim();
            if t.contains("sampler2D") && t.ends_with(';') && !t.contains('{') && !t.contains('=') {
                out.push('\n');
                continue;
            }
            out.push_str(line);
            out.push('\n');
        }
        result = out;
    }

    result
}

fn parse_glsl(code: &str) -> Result<GlslProgram, ParseError> {
    let code = preprocess_shadertoy_code(code);
    glsl_frontend::parse(&code).map_err(|e| ParseError::Glsl(e.to_string()))
}

/// Parse a raw JSON string into a ShadertoyProgram (all passes parsed).
pub fn parse_shadertoy_json(json_src: &str) -> Result<ShadertoyProgram, ParseError> {
    let raw: RawProgram =
        serde_json::from_str(json_src).map_err(|e| ParseError::Json(e.to_string()))?;
    if raw.renderpass.is_empty() {
        return Err(ParseError::NoPass("empty renderpass array".into()));
    }
    let common_code = raw
        .renderpass
        .iter()
        .find(|p| p.type_ == "common")
        .map(|p| p.code.clone());

    let mut passes = Vec::new();
    for (idx, rp) in raw.renderpass.iter().enumerate() {
        if rp.type_ == "common" {
            continue;
        }
        if rp.type_ == "sound" {
            continue;
        }
        let combined = if let Some(ref common) = common_code {
            format!("{}\n{}", common, rp.code)
        } else {
            rp.code.clone()
        };
        let program = parse_glsl(&combined)?;
        passes.push(ShadertoyPass {
            name: rp.name.clone(),
            ty: rp.type_.clone(),
            code: combined,
            inputs: rp.inputs.clone(),
            outputs: rp.outputs.clone(),
            program,
            pass_index: idx,
        });
    }
    if passes.is_empty() {
        return Err(ParseError::NoPass("no image/buffer passes found".into()));
    }
    Ok(ShadertoyProgram {
        ver: raw.ver,
        passes,
        common_code,
        info: raw.info,
    })
}

/// Parse a raw GLSL string (no JSON wrapper) as a single Image pass.
pub fn parse_json(src: &str) -> Result<ShadertoyProgram, ParseError> {
    if src.trim_start().starts_with('{')
        && let Ok(p) = parse_shadertoy_json(src)
    {
        return Ok(p);
    }
    parse_shader(src)
}

/// Parse a shader source that may be JSON or raw GLSL. For raw GLSL, synth a single Image pass.
pub fn parse_shader(src: &str) -> Result<ShadertoyProgram, ParseError> {
    if src.trim_start().starts_with('{') && src.contains("\"renderpass\"") {
        // Detected as Shadertoy JSON: propagate the real per-pass parse
        // error instead of silently retrying the whole JSON blob as raw
        // GLSL (which reports a misleading offset-0 lex failure).
        return parse_shadertoy_json(src);
    }
    let ichannels = detect_ichannels(src);
    let inputs: Vec<ShaderToyInput> = ichannels
        .into_iter()
        .map(|ch| ShaderToyInput {
            channel: ch,
            type_: if ch == 0 {
                "music".to_string()
            } else {
                "texture".to_string()
            },
            id: None,
            filepath: None,
            sampler: None,
        })
        .collect();
    let program = parse_glsl(src)?;
    Ok(ShadertoyProgram {
        ver: Some("0.1".into()),
        passes: vec![ShadertoyPass {
            name: "Image".into(),
            ty: "image".into(),
            code: src.to_string(),
            inputs,
            outputs: vec![ShaderToyOutput {
                channel: 0,
                id: "4dfGRr".into(),
            }],
            program,
            pass_index: 0,
        }],
        common_code: None,
        info: None,
    })
}

pub fn detect_ichannels(src: &str) -> Vec<usize> {
    let mut out = Vec::new();
    let bytes = src.as_bytes();
    for i in 0..bytes.len().saturating_sub(9) {
        if bytes[i] == b'i'
            && src[i..].starts_with("iChannel")
            && let Some(ch) = src[i + 8..].chars().next().and_then(|c| c.to_digit(10))
        {
            let n = ch as usize;
            if n <= 9 && !out.contains(&n) {
                out.push(n);
            }
        }
    }
    out.sort();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_raw_glsl_main_image() {
        let src = "void mainImage(out vec4 fragColor, in vec2 fragCoord){ fragColor = vec4(1.0); }";
        let prog = parse_shader(src).unwrap();
        assert_eq!(prog.passes.len(), 1);
        assert_eq!(prog.passes[0].ty, "image");
        assert_eq!(prog.passes[0].program.funcs.len(), 1);
    }

    #[test]
    fn parses_json_single_image() {
        let json = r#"{"ver":"0.1","renderpass":[{"name":"Image","type":"image","code":"void mainImage(out vec4 fragColor, in vec2 fragCoord){ fragColor=vec4(1.0); }","inputs":[],"outputs":[{"channel":0,"id":"4dfGRr"}]}]}"#;
        let prog = parse_shadertoy_json(json).unwrap();
        assert_eq!(prog.passes.len(), 1);
        assert_eq!(prog.passes[0].name, "Image");
    }

    #[test]
    fn common_is_prepended() {
        let json = r#"{"ver":"0.1","renderpass":[{"name":"Common","type":"common","code":"float helper(float x){return x*x; }","inputs":[],"outputs":[]},{"name":"Image","type":"image","code":"void mainImage(out vec4 c, in vec2 p){ c=vec4(helper(p.x)); }","inputs":[],"outputs":[{"channel":0,"id":"x"}]}]}"#;
        let prog = parse_shadertoy_json(json).unwrap();
        assert_eq!(prog.passes.len(), 1);
        assert!(prog.passes[0].code.contains("helper"));
        assert_eq!(prog.passes[0].program.funcs.len(), 2);
    }

    #[test]
    fn sampler2d_param_resolved_to_ichannel() {
        let json = r#"{"ver":"0.1","renderpass":[{"name":"Image","type":"image","code":"vec4 helper(sampler2D tex, vec2 uv){ return texture(tex, uv); }\nvoid mainImage(out vec4 fragColor, in vec2 fragCoord){ vec2 uv = fragCoord / iResolution.xy; fragColor = helper(iChannel0, uv); }","inputs":[{"channel":0,"type":"texture","id":"t0"}],"outputs":[{"channel":0,"id":"x"}]}]}"#;
        let prog = parse_shadertoy_json(json).unwrap();
        let helper = prog.passes[0]
            .program
            .funcs
            .iter()
            .find(|f| f.name == "helper")
            .unwrap();
        assert_eq!(helper.params.len(), 1, "sampler2D param should be removed");
        assert_eq!(helper.params[0].2, "uv");
        assert!(
            prog.passes[0]
                .program
                .funcs
                .iter()
                .any(|f| f.name == "mainImage")
        );
    }

    #[test]
    fn sampler2d_forward_decl_stripped() {
        let json = r#"{"ver":"0.1","renderpass":[{"name":"Image","type":"image","code":"vec4 helper(sampler2D tex, vec2 uv);\nvec4 helper(sampler2D tex, vec2 uv){ return texture(tex, uv); }\nvoid mainImage(out vec4 c, in vec2 p){ c = helper(iChannel0, p); }","inputs":[{"channel":0,"type":"texture","id":"t0"}],"outputs":[{"channel":0,"id":"x"}]}]}"#;
        let prog = parse_shadertoy_json(json).unwrap();
        assert_eq!(prog.passes[0].program.funcs.len(), 2);
        assert!(
            prog.passes[0]
                .program
                .funcs
                .iter()
                .any(|f| f.name == "helper")
        );
        assert!(
            prog.passes[0]
                .program
                .funcs
                .iter()
                .any(|f| f.name == "mainImage")
        );
    }

    #[test]
    fn musicstream_input_is_preserved() {
        // SoundCloud shaders declare `type: "musicstream"` with a numeric
        // track id and a SoundCloud URL filepath. The host pipes its own
        // audio into that channel; the frontend must keep the input
        // metadata intact and treat it exactly like `mic`/`music`.
        let json = r#"{"ver":"0.1","renderpass":[{"name":"Image","type":"image","code":"void mainImage(out vec4 fragColor, in vec2 fragCoord){ fragColor = vec4(texture(iChannel0, fragCoord / iResolution.xy).xyz, 1.0); }","inputs":[{"channel":0,"type":"musicstream","id":123456,"filepath":"https://soundcloud.com/example/some-track"}],"outputs":[{"channel":0,"id":"4dfGRr"}]}]}"#;
        let prog = parse_shadertoy_json(json).unwrap();
        let inputs = &prog.passes[0].inputs;
        assert_eq!(inputs.len(), 1);
        assert_eq!(
            inputs[0].type_, "musicstream",
            "input type preserved verbatim"
        );
        assert_eq!(inputs[0].channel, 0);
        assert!(
            inputs[0].id.is_some(),
            "numeric SoundCloud id must not break parsing"
        );
        assert_eq!(
            prog.passes[0].ty, "image",
            "the image pass itself is never skipped"
        );
    }
}

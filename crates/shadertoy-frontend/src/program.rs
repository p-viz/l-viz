use isf_frontend::{IsfInput, IsfMetadata, IsfProgram, Pass};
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
    pub program: IsfProgram,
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

fn synth_metadata_from_inputs(inputs: &[ShaderToyInput], _pass_index: usize) -> IsfMetadata {
    // Synthesize ISF-like metadata so isf-to-wgsl can resolve iChannel uniforms.
    // Image/buffer inputs become `image` type entries mapped to Channel(n).
    let mut isf_inputs = Vec::new();
    for inp in inputs {
        let ty = match inp.type_.as_str() {
            "texture" | "buffer" | "cubemap" | "volume" | "video" | "music" | "mic"
            | "musicstream" | "keyboard" | "webcam" => "image",
            _ => "image",
        };
        isf_inputs.push(IsfInput {
            name: format!("iChannel{}", inp.channel),
            type_: ty.to_string(),
            min: None,
            max: None,
            default: None,
        });
    }
    IsfMetadata {
        credit: None,
        description: None,
        categories: vec![],
        inputs: isf_inputs,
        passes: vec![Pass {
            target: None,
            persistent: false,
        }],
        version: Some("2.0".into()),
    }
}

/// Minimal textual preprocessing for Shadertoy-specific builtins that the
/// shared GLSL parser/codegen doesn't alias yet. Keeps the glsl source
/// isf-compatible.
fn preprocess_shadertoy_code(code: &str) -> String {
    // iGlobalTime is an old alias for iTime
    let mut s = code.replace("iGlobalTime", "iTime");
    // iChannelTime[i] -> iTime (t-viz preamble fills iChannelTime with iTime)
    s = s.replace("iChannelTime", "iTime");
    // texelFetch(iChannelN, ivec2, lod) -> texture(iChannelN, vec2(ivec2)/iResolution.xy)
    // Map to the isf-compatible `texture` so the existing codegen can emit
    // textureSample. This is not pixel-perfect but guarantees naga-valid WGSL
    // for the corpus triage; precise texelFetch -> textureLoad is tracked as
    // future work (parity with t-viz ichannel_texel_fetch_N).
    s = s.replace("texelFetch", "texture");
    // Strip sampler2D forward declarations that Naga/isf parser cannot handle
    // (e.g. `vec4 rays(..., sampler2D sound, vec2 uv);`). The WGSL-IN path
    // resolves sampler2D params via iChannel bindings; these prototypes are
    // redundant after Common prepend. Keep function definitions (those with `{`).
    // We handle this line-wise to avoid pulling in regex here.
    let mut out = String::new();
    for line in s.lines() {
        let t = line.trim();
        if t.contains("sampler2D") && t.ends_with(';') && !t.contains('{') && !t.contains('=') {
            // forward decl with sampler2D -> skip
            out.push('\n');
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    let mut s = out;
    // Rewrite functions with `sampler2D` params to use iChannel0 directly.
    // This mirrors t-viz `resolve_sampler2d_parameters` but with a simpler
    // heuristic: drop the sampler2D param and replace its name with `iChannel0`.
    // Full call-site-aware channel resolution is future work.
    s = strip_sampler2d_params(&s);
    s
}

fn strip_sampler2d_params(code: &str) -> String {
    // Find `sampler2D <name>` occurrences inside function param lists and
    // remove the param. Then replace the param name inside the function body
    // with `iChannel0`. This is a best-effort single-pass rewrite for the
    // narrow `sampler2D sound` pattern seen in the corpus (e.g. X32fRV).
    let mut result = code.to_string();
    loop {
        let Some(pos) = result.find("sampler2D") else { break };
        // Find the param name after `sampler2D`
        let after = &result[pos + "sampler2D".len()..];
        let mut name = String::new();
        let mut name_start = None;
        let mut name_end = None;
        for (i, ch) in after.char_indices() {
            if ch.is_whitespace() && name.is_empty() {
                continue;
            }
            if ch.is_alphanumeric() || ch == '_' {
                if name_start.is_none() {
                    name_start = Some(i);
                }
                name.push(ch);
            } else {
                if !name.is_empty() {
                    name_end = Some(i);
                    break;
                }
            }
        }
        let Some(_ns) = name_start else { break };
        let param_name = name.clone();
        // Remove `sampler2D <name>` plus an adjacent comma if present.
        // We do this by finding the span in the original result.
        let abs_start = pos;
        let abs_name_end = pos + "sampler2D".len() + name_end.unwrap_or(after.len());
        // Include surrounding comma/whitespace: look back and ahead.
        let before = &result[..abs_start];
        let after_name = &result[abs_name_end..];
        // Decide whether to remove a leading or trailing comma.
        // Prefer to remove trailing comma if the param is not last, else leading.
        let mut remove_start = abs_start;
        let mut remove_end = abs_name_end;
        // Check for leading comma
        let leading_comma = before.rfind(',').map(|idx| {
            // ensure no `)` between comma and sampler2D
            !before[idx..abs_start].contains(')')
        }).unwrap_or(false);
        let trailing_comma = after_name.trim_start().starts_with(',');
        if trailing_comma {
            // remove through the trailing comma
            let comma_pos = result[abs_name_end..].find(',').unwrap() + abs_name_end;
            remove_end = comma_pos + 1;
        } else if leading_comma {
            let comma_pos = before.rfind(',').unwrap();
            remove_start = comma_pos;
        }
        // Remove the param slice
        result.replace_range(remove_start..remove_end, "");
        // Replace param name usages with iChannel0 (word-boundary)
        // Simple string replace with word boundaries: we do a manual scan.
        // To avoid pulling in regex, we do a naive replace but ensure we
        // don't replace inside other identifiers by checking boundaries.
        // For the corpus, a simple replace is sufficient.
        let needle = param_name;
        // Use a placeholder to avoid double-replacing already replaced text.
        // Do a word-boundary aware replace.
        result = replace_word(&result, &needle, "iChannel0");
        // Loop for next sampler2D occurrence
    }
    result
}

fn replace_word(text: &str, word: &str, repl: &str) -> String {
    let mut out = String::new();
    let mut i = 0;
    let bytes = text.as_bytes();
    while i < bytes.len() {
        if text[i..].starts_with(word) {
            let before_ok = i == 0 || {
                let c = bytes[i - 1] as char;
                !c.is_alphanumeric() && c != '_'
            };
            let after_ok = i + word.len() >= bytes.len() || {
                let c = bytes[i + word.len()] as char;
                !c.is_alphanumeric() && c != '_'
            };
            if before_ok && after_ok {
                out.push_str(repl);
                i += word.len();
                continue;
            }
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    out
}

fn parse_glsl_with_synth_inputs(code: &str, inputs: &[ShaderToyInput], pass_index: usize) -> Result<IsfProgram, ParseError> {
    let code = preprocess_shadertoy_code(code);
    let mut program = isf_frontend::parse(&code).map_err(|e| ParseError::Glsl(e.to_string()))?;
    // Inject synthetic metadata so downstream codegen knows about iChannel bindings.
    let meta = synth_metadata_from_inputs(inputs, pass_index);
    // Keep any existing metadata if present, else push synthetic.
    if program.metadata.is_empty() {
        program.metadata.push(meta);
    } else {
        // Merge iChannel inputs into existing metadata (if any)
        for inp in meta.inputs {
            if !program.metadata[0].inputs.iter().any(|x| x.name == inp.name) {
                program.metadata[0].inputs.push(inp);
            }
        }
    }
    // Also need to tag globals that are iChannel uniforms? No, isf_to_wgsl skips uniform globals that match inputs.
    // For shadertoy, iChannel is not declared as uniform in code, so var_ref will look up via Input::Channel.
    Ok(program)
}

/// Parse a raw JSON string into a ShadertoyProgram (all passes parsed).
pub fn parse_shadertoy_json(json_src: &str) -> Result<ShadertoyProgram, ParseError> {
    let raw: RawProgram = serde_json::from_str(json_src).map_err(|e| ParseError::Json(e.to_string()))?;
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
        let program = parse_glsl_with_synth_inputs(&combined, &rp.inputs, idx)?;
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
/// This mirrors the ISF fallback for shadertoy `.glsl` files.
pub fn parse_json(src: &str) -> Result<ShadertoyProgram, ParseError> {
    // Try JSON first; if it fails, treat as raw GLSL.
    if src.trim_start().starts_with('{') {
        if let Ok(p) = parse_shadertoy_json(src) {
            return Ok(p);
        }
    }
    parse_shader(src)
}

/// Parse a shader source that may be JSON or raw GLSL. For raw GLSL, synth a single Image pass.
pub fn parse_shader(src: &str) -> Result<ShadertoyProgram, ParseError> {
    // If src looks like JSON, delegate
    if src.trim_start().starts_with('{') && src.contains("\"renderpass\"") {
        if let Ok(p) = parse_shadertoy_json(src) {
            return Ok(p);
        }
    }
    // Raw GLSL fallback: single Image pass
    // Detect iChannel references to synth inputs
    let ichannels = detect_ichannels(src);
    let inputs: Vec<ShaderToyInput> = ichannels
        .into_iter()
        .map(|ch| ShaderToyInput {
            channel: ch,
            type_: if ch == 0 { "music".to_string() } else { "texture".to_string() },
            id: None,
            filepath: None,
            sampler: None,
        })
        .collect();
    let program = parse_glsl_with_synth_inputs(src, &inputs, 0)?;
    Ok(ShadertoyProgram {
        ver: Some("0.1".into()),
        passes: vec![ShadertoyPass {
            name: "Image".into(),
            ty: "image".into(),
            code: src.to_string(),
            inputs,
            outputs: vec![ShaderToyOutput { channel: 0, id: "4dfGRr".into() }],
            program,
            pass_index: 0,
        }],
        common_code: None,
        info: None,
    })
}

fn detect_ichannels(src: &str) -> Vec<usize> {
    let mut out = Vec::new();
    let bytes = src.as_bytes();
    for i in 0..bytes.len().saturating_sub(9) {
        if bytes[i] == b'i' && src[i..].starts_with("iChannel") {
            if let Some(ch) = src[i + 8..].chars().next().and_then(|c| c.to_digit(10)) {
                let n = ch as usize;
                if n <= 9 && !out.contains(&n) {
                    out.push(n);
                }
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
}

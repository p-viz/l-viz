//! AST, metadata parser, and GLSL frontend integration for ISF (Interactive Shader Format 2.x).

pub mod ast;
pub mod metadata;

pub use ast::{
    AssignOp, BinOp, Decl, Expr, Function, Global, IsfInput, IsfMetadata, IsfProgram, Pass, RetTy,
    Stmt, StructDef, StructField, Ty, UnOp,
};
pub use glsl_frontend::{LexError, ParseError, Sym, TokKind, Token, lex, parse, preprocess};
pub use metadata::{extract_metadata, parse_metadata};

/// Parse an ISF shader source string into a program + metadata.
///
/// The `/*{ ... */` header is extracted and deserialized; any helper functions
/// taking `sampler2D` parameters are specialized to their call-site ISF image /
/// pass-buffer names (including chained helpers); the GLSL body is then
/// preprocessed and parsed into an [`IsfProgram`].
pub fn parse_shader(src: &str) -> Result<IsfProgram, ParseError> {
    let mut metadata = Vec::new();
    let mut known_samplers: Vec<String> = Vec::new();
    if let Some(json) = metadata::extract_metadata(src)
        && let Ok(m) = metadata::parse_metadata(&json)
    {
        for inp in &m.inputs {
            if matches!(
                inp.type_.as_str(),
                "image" | "texture" | "audio" | "audioFFT"
            ) {
                known_samplers.push(inp.name.clone());
            }
        }
        for pass in &m.passes {
            if let Some(ref target) = pass.target {
                known_samplers.push(target.clone());
            }
        }
        metadata.push(m);
    }
    let preprocessed = preprocess_isf_samplers(src, &known_samplers);
    let glsl = glsl_frontend::parse(&preprocessed)?;
    Ok(IsfProgram {
        version: glsl.version,
        metadata,
        structs: glsl.structs,
        globals: glsl.globals,
        funcs: glsl.funcs,
    })
}

fn is_ident_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
}

/// Skip a `//` line comment or `/* ... */` block comment starting at `i`,
/// returning the byte index immediately after the comment, or `None` if `i`
/// does not start a comment.
fn skip_comment(bytes: &[u8], i: usize) -> Option<usize> {
    if i + 1 >= bytes.len() || bytes[i] != b'/' {
        return None;
    }
    if bytes[i + 1] == b'/' {
        let mut j = i + 2;
        while j < bytes.len() && bytes[j] != b'\n' {
            j += 1;
        }
        Some(j)
    } else if bytes[i + 1] == b'*' {
        let mut j = i + 2;
        while j + 1 < bytes.len() {
            if bytes[j] == b'*' && bytes[j + 1] == b'/' {
                return Some(j + 2);
            }
            j += 1;
        }
        Some(bytes.len())
    } else {
        None
    }
}

fn find_matching_delim(bytes: &[u8], open_idx: usize, open: u8, close: u8) -> Option<usize> {
    let mut depth = 1usize;
    let mut i = open_idx + 1;
    while i < bytes.len() {
        if let Some(next) = skip_comment(bytes, i) {
            i = next;
            continue;
        }
        if bytes[i] == open {
            depth += 1;
        } else if bytes[i] == close {
            depth -= 1;
            if depth == 0 {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

fn split_args_balanced(args_str: &str) -> Vec<String> {
    let bytes = args_str.as_bytes();
    let mut res = Vec::new();
    let mut start = 0usize;
    let mut depth = 0usize;
    let mut i = 0usize;
    while i < bytes.len() {
        if let Some(next) = skip_comment(bytes, i) {
            i = next;
            continue;
        }
        match bytes[i] {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth = depth.saturating_sub(1),
            b',' if depth == 0 => {
                res.push(args_str[start..i].trim().to_string());
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    let tail = args_str[start..].trim();
    if !tail.is_empty() {
        res.push(tail.to_string());
    }
    res
}

fn contains_word(haystack: &str, word: &str) -> bool {
    let hb = haystack.as_bytes();
    let wb = word.as_bytes();
    if wb.is_empty() || hb.len() < wb.len() {
        return false;
    }
    let mut i = 0;
    while i + wb.len() <= hb.len() {
        if &hb[i..i + wb.len()] == wb
            && (i == 0 || !is_ident_char(hb[i - 1]))
            && (i + wb.len() == hb.len() || !is_ident_char(hb[i + wb.len()]))
        {
            return true;
        }
        i += 1;
    }
    false
}

/// Replace whole-word occurrences of `from` with `to` in `slice`, skipping
/// `//` and `/* ... */` comments.
fn replace_word_outside_comments(slice: &str, from: &str, to: &str) -> String {
    let bytes = slice.as_bytes();
    let fb = from.as_bytes();
    let mut out = String::with_capacity(slice.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if let Some(next) = skip_comment(bytes, i) {
            out.push_str(&slice[i..next]);
            i = next;
            continue;
        }
        if i + fb.len() <= bytes.len()
            && &bytes[i..i + fb.len()] == fb
            && (i == 0 || !is_ident_char(bytes[i - 1]))
            && (i + fb.len() == bytes.len() || !is_ident_char(bytes[i + fb.len()]))
        {
            out.push_str(to);
            i += fb.len();
        } else {
            let ch = slice[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

#[derive(Debug)]
struct SamplerFuncDef {
    func_name: String,
    param_idx: usize,
    param_name: String,
    arity: usize,
    params_open: usize,
    params_close: usize,
    body_open: usize,
    body_close: usize,
}

fn find_sampler2d_func_defs(src: &str) -> Vec<SamplerFuncDef> {
    let bytes = src.as_bytes();
    let mut defs = Vec::new();
    let mut i = 0usize;
    let mut brace_depth = 0usize;

    while i < bytes.len() {
        if let Some(next) = skip_comment(bytes, i) {
            i = next;
            continue;
        }
        if bytes[i] == b'{' {
            brace_depth += 1;
            i += 1;
            continue;
        }
        if bytes[i] == b'}' {
            brace_depth = brace_depth.saturating_sub(1);
            i += 1;
            continue;
        }
        // Only inspect top-level function definitions.
        if brace_depth == 0 && is_ident_start(bytes[i]) {
            // Read return type identifier
            let mut j = i;
            while j < bytes.len() && is_ident_char(bytes[j]) {
                j += 1;
            }
            // Skip whitespace
            let mut k = j;
            while k < bytes.len() && bytes[k].is_ascii_whitespace() {
                k += 1;
            }
            // Read function name identifier
            if k < bytes.len() && is_ident_start(bytes[k]) {
                let name_start = k;
                while k < bytes.len() && is_ident_char(bytes[k]) {
                    k += 1;
                }
                let func_name = &src[name_start..k];
                let mut p = k;
                while p < bytes.len() && bytes[p].is_ascii_whitespace() {
                    p += 1;
                }
                if p < bytes.len()
                    && bytes[p] == b'('
                    && let Some(params_close) = find_matching_delim(bytes, p, b'(', b')')
                {
                    let mut b = params_close + 1;
                    while b < bytes.len() {
                        if let Some(next) = skip_comment(bytes, b) {
                            b = next;
                        } else if bytes[b].is_ascii_whitespace() {
                            b += 1;
                        } else {
                            break;
                        }
                    }
                    if b < bytes.len()
                        && bytes[b] == b'{'
                        && let Some(body_close) = find_matching_delim(bytes, b, b'{', b'}')
                    {
                        let params_str = &src[p + 1..params_close];
                        if contains_word(params_str, "sampler2D") {
                            let parts = split_args_balanced(params_str);
                            for (idx, part) in parts.iter().enumerate() {
                                if contains_word(part, "sampler2D")
                                    && let Some(last) = part.split_whitespace().last()
                                {
                                    let clean: String = last
                                        .chars()
                                        .filter(|c| c.is_ascii_alphanumeric() || *c == '_')
                                        .collect();
                                    if !clean.is_empty() {
                                        defs.push(SamplerFuncDef {
                                            func_name: func_name.to_string(),
                                            param_idx: idx,
                                            param_name: clean,
                                            arity: parts.len(),
                                            params_open: p,
                                            params_close,
                                            body_open: b,
                                            body_close,
                                        });
                                        break;
                                    }
                                }
                            }
                        }
                        i = body_close + 1;
                        continue;
                    }
                }
            }
            i = j;
            continue;
        }
        i += 1;
    }
    defs
}

fn find_calls_of(src: &str, func_name: &str, arity: usize) -> Vec<(usize, usize, Vec<String>)> {
    let bytes = src.as_bytes();
    let nb = func_name.as_bytes();
    let mut calls = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        if let Some(next) = skip_comment(bytes, i) {
            i = next;
            continue;
        }
        if i + nb.len() <= bytes.len()
            && &bytes[i..i + nb.len()] == nb
            && (i == 0 || !is_ident_char(bytes[i - 1]))
            && (i + nb.len() == bytes.len() || !is_ident_char(bytes[i + nb.len()]))
        {
            let mut j = i + nb.len();
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len()
                && bytes[j] == b'('
                && let Some(close) = find_matching_delim(bytes, j, b'(', b')')
            {
                let mut after = close + 1;
                while after < bytes.len() && bytes[after].is_ascii_whitespace() {
                    after += 1;
                }
                let is_def_head = after < bytes.len() && bytes[after] == b'{';
                let args = split_args_balanced(&src[j + 1..close]);
                if !is_def_head && args.len() == arity {
                    calls.push((j, close, args));
                }
                i = close + 1;
                continue;
            }
        }
        i += 1;
    }
    calls
}

/// Resolve `sampler2D` helper function parameters in ISF GLSL and strip bare
/// `uniform sampler* name;` / `sampler2D` forward-declaration statements.
///
/// Handles chained `sampler2D` helpers (e.g., `main -> f(sceneBuffer) -> g(tex)`)
/// by resolving functions whose call sites already pass a concrete sampler name
/// first, scoping each parameter substitution strictly to that function's body.
fn preprocess_isf_samplers(src: &str, known_samplers: &[String]) -> String {
    let mut result = src.to_string();
    let is_concrete = |arg: &str| -> bool {
        let trimmed = arg.trim();
        trimmed.starts_with("iChannel") || known_samplers.iter().any(|s| s == trimmed)
    };

    for _ in 0..64 {
        let defs = find_sampler2d_func_defs(&result);
        if defs.is_empty() {
            break;
        }

        // Prefer a function whose call sites already supply a concrete sampler.
        let mut chosen: Option<(usize, String)> = None;
        for (di, def) in defs.iter().enumerate() {
            let calls = find_calls_of(&result, &def.func_name, def.arity);
            if let Some(arg) = calls
                .iter()
                .filter_map(|(_, _, args)| args.get(def.param_idx))
                .find(|a| is_concrete(a))
            {
                chosen = Some((di, arg.trim().to_string()));
                break;
            }
        }

        // Fallback when no call site passes a concrete sampler (e.g., uncalled helper).
        let (def_idx, resolved_sampler) = match chosen {
            Some(c) => c,
            None => {
                let def = &defs[0];
                let calls = find_calls_of(&result, &def.func_name, def.arity);
                let fallback = calls
                    .iter()
                    .filter_map(|(_, _, args)| args.get(def.param_idx))
                    .map(|a| a.trim().to_string())
                    .find(|a| !a.is_empty() && a.bytes().all(is_ident_char))
                    .or_else(|| known_samplers.first().cloned())
                    .unwrap_or_else(|| "iChannel0".to_string());
                (0, fallback)
            }
        };

        let def = &defs[def_idx];
        let calls = find_calls_of(&result, &def.func_name, def.arity);

        // Collect disjoint byte-range edits `(start, end, replacement)` and
        // apply them in reverse order so offsets stay valid.
        let mut edits: Vec<(usize, usize, String)> = Vec::new();

        // 1. Function signature: drop `param_idx`.
        let mut sig_parts = split_args_balanced(&result[def.params_open + 1..def.params_close]);
        if def.param_idx < sig_parts.len() {
            sig_parts.remove(def.param_idx);
        }
        edits.push((def.params_open + 1, def.params_close, sig_parts.join(", ")));

        // 2. Function body: substitute `param_name` -> `resolved_sampler`.
        let new_body = replace_word_outside_comments(
            &result[def.body_open..=def.body_close],
            &def.param_name,
            &resolved_sampler,
        );
        edits.push((def.body_open, def.body_close + 1, new_body));

        // 3. Call sites outside the body (calls inside the body would be
        // recursive; skip overlapping ranges with the body edit).
        for (open, close, mut args) in calls {
            if open >= def.body_open && close <= def.body_close {
                continue;
            }
            if def.param_idx < args.len() {
                args.remove(def.param_idx);
            }
            edits.push((open + 1, close, args.join(", ")));
        }

        edits.sort_by_key(|a| std::cmp::Reverse(a.0));
        for (start, end, repl) in edits {
            result.replace_range(start..end, &repl);
        }
    }

    // Strip bare `uniform sampler2D/3D/Cube name;` and leftover `sampler2D`
    // forward declarations (single-line statements outside comments).
    let mut out = String::with_capacity(result.len());
    for line in result.lines() {
        let t = line.trim();
        let is_comment = t.starts_with("//") || t.starts_with("/*") || t.starts_with('*');
        if !is_comment
            && t.ends_with(';')
            && !t.contains('{')
            && !t.contains('=')
            && (contains_word(t, "sampler2D")
                || contains_word(t, "sampler3D")
                || contains_word(t, "samplerCube"))
        {
            out.push('\n');
            continue;
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_single_and_chained_sampler2d_params() {
        let src = r#"/*{
  "PASSES": [
    { "TARGET": "sceneBuffer", "FLOAT": true },
    { "TARGET": "finalOutput" }
  ],
  "ISFVSN": "2"
}*/
vec3 blur(sampler2D tex, vec2 uv) {
    return texture(tex, uv).rgb;
}
void composite(out vec4 col, vec2 uv, sampler2D ch) {
    col = vec4(blur(ch, uv), 1.0);
}
void main() {
    if (PASSINDEX == 0) {
        gl_FragColor = vec4(1.0);
    } else {
        composite(gl_FragColor, isf_FragNormCoord, sceneBuffer);
    }
}
"#;
        let prog = parse_shader(src).expect("chained sampler2D should parse");
        assert_eq!(prog.metadata[0].passes.len(), 2);
        assert!(prog.metadata[0].passes[0].float);
        let blur = prog.funcs.iter().find(|f| f.name == "blur").unwrap();
        assert_eq!(blur.params.len(), 1);
        let comp = prog.funcs.iter().find(|f| f.name == "composite").unwrap();
        assert_eq!(comp.params.len(), 2);
    }

    #[test]
    fn parses_pass_float_and_dimensions() {
        let src = r#"/*{
  "PASSES": [
    { "TARGET": "stateBuffer", "PERSISTENT": true, "FLOAT": true, "WIDTH": 4, "HEIGHT": 1 },
    { "TARGET": "finalOutput" }
  ],
  "ISFVSN": "2"
}*/
void main() { gl_FragColor = vec4(1.0); }
"#;
        let prog = parse_shader(src).unwrap();
        let p0 = &prog.metadata[0].passes[0];
        assert_eq!(p0.target.as_deref(), Some("stateBuffer"));
        assert!(p0.persistent);
        assert!(p0.float);
        assert_eq!(p0.width, Some(serde_json::json!(4)));
        assert_eq!(p0.height, Some(serde_json::json!(1)));
    }
}

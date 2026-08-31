//! A small preprocessor for MilkDrop HLSL shader bodies.
//!
//! MilkDrop shaders frequently guard blocks with C-style directives
//! (`#if 1 ... #endif`, `#if defined(WIN32)`, `#ifdef`, `#else`, `#elif`,
//! `#define NAME expr`). Rather than carry the directives into a WGSL-agnostic
//! AST, we resolve them here, textually, before lexing/parsing:
//!
//! - `#if` / `#elif` / `#else` / `#endif` select a single branch.
//! - `#ifdef` / `#ifndef` test whether a macro is defined.
//! - `#define NAME tokens` records a macro; simple numeric object-like macros
//!   are then substituted into the surviving code so the parser sees constants
//!   rather than unknown identifiers.
//! - `#undef NAME` removes a macro.
//!
//! Condition expressions support `defined(...)`, integer literals, macros,
//! `!`, `&&`, `||`, `( )` and `== != < <= > >=`. Undefined identifiers in `#if`
//! evaluate to `0` (as in the C preprocessor), which is exactly how MilkDrop
//! shaders use them (e.g. `#if defined(FEATURE)`).

use std::collections::HashMap;

/// Tokenise and evaluate a `#if` condition expression.
mod cond {
    use std::collections::HashMap;

    pub fn eval(input: &str, macros: &HashMap<String, String>) -> bool {
        let chars: Vec<char> = input.chars().collect();
        let mut p = Parser {
            c: &chars,
            pos: 0,
            macros,
        };
        p.parse_or().map(|v| v != 0).unwrap_or(false)
    }

    struct Parser<'a> {
        c: &'a [char],
        pos: usize,
        macros: &'a HashMap<String, String>,
    }

    impl<'a> Parser<'a> {
        fn skip_ws(&mut self) {
            while self.pos < self.c.len() && self.c[self.pos].is_whitespace() {
                self.pos += 1;
            }
        }

        fn peek(&mut self) -> Option<char> {
            self.skip_ws();
            self.c.get(self.pos).copied()
        }

        fn eat(&mut self, ch: char) -> bool {
            self.skip_ws();
            if self.c.get(self.pos) == Some(&ch) {
                self.pos += 1;
                true
            } else {
                false
            }
        }

        fn parse_or(&mut self) -> Option<i64> {
            let mut v = self.parse_and()?;
            loop {
                if self.eat('|') && self.eat('|') {
                    let r = self.parse_and()?;
                    v = ((v != 0) || (r != 0)) as i64;
                } else {
                    break;
                }
            }
            Some(v)
        }

        fn parse_and(&mut self) -> Option<i64> {
            let mut v = self.parse_cmp()?;
            loop {
                if self.eat('&') && self.eat('&') {
                    let r = self.parse_cmp()?;
                    v = ((v != 0) && (r != 0)) as i64;
                } else {
                    break;
                }
            }
            Some(v)
        }

        fn eat_str(&mut self, s: &str) -> bool {
            self.skip_ws();
            let chars: Vec<char> = s.chars().collect();
            if self.c.len() >= self.pos + chars.len()
                && self.c[self.pos..self.pos + chars.len()] == chars[..]
            {
                self.pos += chars.len();
                true
            } else {
                false
            }
        }

        fn parse_cmp(&mut self) -> Option<i64> {
            let mut v = self.parse_add()?;
            loop {
                let op: Option<&str> = if self.eat_str("==") {
                    Some("==")
                } else if self.eat_str("!=") {
                    Some("!=")
                } else if self.eat_str("<=") {
                    Some("<=")
                } else if self.eat_str(">=") {
                    Some(">=")
                } else if self.eat_str("<") {
                    Some("<")
                } else if self.eat_str(">") {
                    Some(">")
                } else {
                    None
                };
                let Some(op) = op else { break };
                let r = self.parse_add()?;
                v = match op {
                    "==" => (v == r) as i64,
                    "!=" => (v != r) as i64,
                    "<=" => (v <= r) as i64,
                    ">=" => (v >= r) as i64,
                    "<" => (v < r) as i64,
                    ">" => (v > r) as i64,
                    _ => 0,
                };
            }
            Some(v)
        }

        fn parse_add(&mut self) -> Option<i64> {
            let mut v = self.parse_primary()?;
            loop {
                if self.eat('+') {
                    v += self.parse_primary()?;
                } else if self.eat('-') {
                    v -= self.parse_primary()?;
                } else {
                    break;
                }
            }
            Some(v)
        }

        fn parse_primary(&mut self) -> Option<i64> {
            self.skip_ws();
            if self.eat('(') {
                let v = self.parse_or()?;
                self.eat(')');
                return Some(v);
            }
            if self.eat('!') {
                let v = self.parse_primary()?;
                return Some((v == 0) as i64);
            }
            if self.eat('-') {
                let v = self.parse_primary()?;
                return Some(-v);
            }
            // identifier / defined(x) / number / macro
            let ch = self.peek()?;
            if ch.is_ascii_digit() {
                let mut text = String::new();
                while let Some(d) = self.peek() {
                    if d.is_ascii_digit() {
                        text.push(d);
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                return text.parse().ok();
            }
            if ch.is_ascii_alphabetic() || ch == '_' {
                let mut word = String::new();
                while let Some(d) = self.peek() {
                    if d.is_ascii_alphanumeric() || d == '_' {
                        word.push(d);
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                // `defined NAME` form
                if word == "defined" {
                    self.skip_ws();
                    let mut name = String::new();
                    while let Some(d) = self.peek() {
                        if d.is_ascii_alphanumeric() || d == '_' {
                            name.push(d);
                            self.pos += 1;
                        } else {
                            break;
                        }
                    }
                    return Some(self.macros.contains_key(&name) as i64);
                }
                return macro_value(&word, self.macros);
            }
            None
        }
    }

    /// Resolve an identifier: if it is a numeric macro return it, else 0.
    fn macro_value(name: &str, macros: &HashMap<String, String>) -> Option<i64> {
        match macros.get(name) {
            Some(expr) => expr.trim().parse::<i64>().ok().or(Some(0)),
            None => Some(0),
        }
    }
}

/// A line-oriented preprocessor directive.
fn split_directive(line: &str) -> Option<(String, String)> {
    let trimmed = line.trim_start();
    if !trimmed.starts_with('#') {
        return None;
    }
    let rest = &trimmed[1..];
    let mut it = rest.trim_start().splitn(2, char::is_whitespace);
    let kind = it.next().unwrap_or("").to_ascii_lowercase();
    let arg = it.next().unwrap_or("").trim().to_string();
    Some((kind, arg))
}

/// Resolve preprocessor directives in a shader body, returning the surviving
/// source (directives removed, active branches kept, numeric macros substituted).
pub fn preprocess(src: &str) -> String {
    let mut macros: HashMap<String, String> = HashMap::new();
    let mut stack: Vec<(bool, bool)> = Vec::new();
    let mut emit = true;
    let mut out = String::new();

    // Combine lines ending with backslash `\`.
    let mut lines = Vec::new();
    let mut buf = String::new();
    for line in src.lines() {
        let trimmed = line.trim_end();
        if trimmed.ends_with('\\') {
            buf.push_str(trimmed.strip_suffix('\\').unwrap_or(trimmed));
            buf.push(' ');
        } else {
            buf.push_str(line);
            lines.push(std::mem::take(&mut buf));
        }
    }
    if !buf.is_empty() {
        lines.push(buf);
    }

    for raw in lines {
        let Some((kind, arg)) = split_directive(&raw).filter(|(k, _)| !k.is_empty()) else {
            if emit {
                let line = substitute(&raw, &macros);
                out.push_str(&line);
                out.push('\n');
            }
            continue;
        };

        match kind.as_str() {
            "if" => {
                let taken = cond::eval(&arg, &macros);
                stack.push((emit, taken));
                emit = emit && taken;
            }
            "ifdef" | "ifndef" => {
                let name = arg.trim();
                let defined = macros.contains_key(name);
                let taken = if kind == "ifdef" { defined } else { !defined };
                stack.push((emit, taken));
                emit = emit && taken;
            }
            "elif" => {
                if let Some((parent_emit, taken)) = stack.last_mut() {
                    if emit {
                        // Already emitting this region; keep taken true.
                    } else if !*taken {
                        let cond = cond::eval(&arg, &macros);
                        if *parent_emit && cond {
                            emit = true;
                            *taken = true;
                        }
                    }
                }
            }
            "else" => {
                if let Some((parent_emit, taken)) = stack.last_mut() {
                    emit = *parent_emit && !*taken;
                    *taken = true;
                }
            }
            "endif" => {
                if let Some((parent_emit, _)) = stack.pop() {
                    emit = parent_emit;
                }
            }
            "define" => {
                let mut it = arg.splitn(2, char::is_whitespace);
                let name = it.next().unwrap_or("").trim();
                // Strip a trailing line comment so `#define MyGet GetPixel //alias`
                // records the identifier, not "GetPixel //alias".
                let value = it
                    .next()
                    .unwrap_or("")
                    .split("//")
                    .next()
                    .unwrap_or("")
                    .trim();
                if !name.is_empty() {
                    macros.insert(name.to_string(), value.to_string());
                }
            }
            "undef" => {
                macros.remove(arg.trim());
            }
            _ => {
                // Unknown directive: drop it (safest for validation).
            }
        }
    }
    normalize(&out)
}

/// Strip the MilkDrop trailing-comma idiom.
///
/// Many real composite/warp shaders end a statement with a stray comma that
/// bleeds into the next statement, e.g.
///
/// ```text
/// ret = tex2D(sampler_main, uv).x,
/// ret = lerp(GetBlur1(uv).x, ret, 0.5);
/// ```
///
/// which the parser would otherwise read as a comma-operator chain and reject.
/// A comma is dropped only when it opens a fresh statement: at zero paren /
/// bracket depth and *not* inside a matrix/array initializer brace (a `{`
/// opened after `=`, i.e. a literal). Commas inside `sampler_state { ... }`
/// blocks are preserved; the parser consumes those separately.
fn normalize(src: &str) -> String {
    let b = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut i = 0usize;
    let mut paren = 0i32;
    let mut bracket = 0i32;
    // True when the *innermost* open `{` is a literal/initializer brace (`= {`).
    let mut literal: Vec<bool> = Vec::new();

    while i < b.len() {
        let c = b[i] as char;
        // Copy comments through verbatim without scanning their content.
        if c == '/' && i + 1 < b.len() {
            let n = b[i + 1] as char;
            if n == '/' {
                while i < b.len() && b[i] != b'\n' {
                    out.push(b[i] as char);
                    i += 1;
                }
                continue;
            } else if n == '*' {
                out.push(b[i] as char);
                i += 1;
                out.push(b[i] as char);
                i += 1;
                while i + 1 < b.len() && !(b[i] as char == '*' && b[i + 1] as char == '/') {
                    out.push(b[i] as char);
                    i += 1;
                }
                if i + 1 < b.len() {
                    out.push(b[i] as char);
                    i += 1;
                    out.push(b[i] as char);
                    i += 1;
                }
                continue;
            }
        }
        match c {
            '(' => {
                paren += 1;
                out.push(c);
                i += 1;
            }
            ')' => {
                paren -= 1;
                out.push(c);
                i += 1;
            }
            '[' => {
                bracket += 1;
                out.push(c);
                i += 1;
            }
            ']' => {
                bracket -= 1;
                out.push(c);
                i += 1;
            }
            '{' => {
                let prev = prev_non_ws(src, i);
                literal.push(prev == Some('='));
                out.push(c);
                i += 1;
            }
            '}' => {
                literal.pop();
                out.push(c);
                i += 1;
            }
            ',' => {
                let at_stmt = paren == 0 && bracket == 0 && literal.iter().all(|l| !*l);
                if at_stmt && next_starts_new_statement(src, i) {
                    // trailing comma opens a fresh statement: drop it.
                    i += 1;
                } else {
                    out.push(c);
                    i += 1;
                }
            }
            _ => {
                out.push(c);
                i += 1;
            }
        }
    }
    out
}

/// The last non-whitespace character strictly before byte `idx` (comments included).
fn prev_non_ws(src: &str, idx: usize) -> Option<char> {
    let b = src.as_bytes();
    let mut j = idx;
    while j > 0 {
        j -= 1;
        let c = b[j] as char;
        if !c.is_whitespace() {
            return Some(c);
        }
    }
    None
}

/// True when a comma at byte `idx` is a stray statement separator followed by a new statement.
fn next_starts_new_statement(src: &str, idx: usize) -> bool {
    let b = src.as_bytes();
    let mut j = idx + 1;
    // Skip to next line
    while j < b.len() && b[j] != b'\n' {
        if !b[j].is_ascii_whitespace() {
            return false; // not at end of line
        }
        j += 1;
    }
    if j >= b.len() {
        return true; // end of file with trailing comma
    }
    j += 1; // skip \n
    while j < b.len() && b[j].is_ascii_whitespace() {
        j += 1;
    }
    if j >= b.len() {
        return true;
    }
    if b[j] == b'}' {
        return true; // comma right before closing brace
    }
    // Read the next identifier
    let start = j;
    while j < b.len() && (b[j].is_ascii_alphanumeric() || b[j] == b'_') {
        j += 1;
    }
    let word = std::str::from_utf8(&b[start..j]).unwrap_or("");
    if matches!(
        word,
        "shader_body"
            | "float"
            | "float1"
            | "float2"
            | "float3"
            | "float4"
            | "half"
            | "half1"
            | "half2"
            | "half3"
            | "half4"
            | "int"
            | "int1"
            | "int2"
            | "int3"
            | "int4"
            | "uint"
            | "uint1"
            | "uint2"
            | "uint3"
            | "uint4"
            | "bool"
            | "bool1"
            | "bool2"
            | "bool3"
            | "bool4"
            | "float2x2"
            | "float2x3"
            | "float3x2"
            | "float2x4"
            | "float4x2"
            | "float3x3"
            | "float3x4"
            | "float4x3"
            | "float4x4"
            | "half2x2"
            | "half2x3"
            | "half3x2"
            | "half2x4"
            | "half4x2"
            | "half3x3"
            | "half3x4"
            | "half4x3"
            | "half4x4"
            | "sampler"
            | "sampler1D"
            | "sampler2D"
            | "sampler3D"
            | "Texture1D"
            | "Texture2D"
            | "Texture3D"
            | "static"
            | "const"
            | "if"
            | "while"
            | "for"
            | "do"
            | "return"
            | "break"
            | "continue"
    ) {
        return true;
    }
    // NOTE: a comma before a plain `word = ...` line is NOT dropped — that
    // shape is ambiguous between a multi-declarator continuation
    // (`float a = 1,\nb = 2;`) and a comma-chained assignment (`x = 1,\ny =
    // 2;`), both of which the parser now handles natively. Dropping the comma
    // here broke multi-declarator declarations (the `res = 128` continuation
    // of `static const float myzoom = q7,` lost its declarator link).
    false
}

/// Replace object-like macros (`#define WIDTH 512`, `#define MyGet GetPixel`) in
/// a code line. Substitutes macros whose value is a plain numeric literal or a
/// single identifier (function aliases); more complex values are left alone.
fn substitute(line: &str, macros: &HashMap<String, String>) -> String {
    fn is_numeric(v: &str) -> bool {
        !v.is_empty()
            && v.chars()
                .all(|c| c.is_ascii_digit() || c == '.' || c == '-')
    }
    fn is_ident(v: &str) -> bool {
        let mut it = v.chars();
        match it.next() {
            Some(c) if c.is_ascii_alphabetic() || c == '_' => {
                it.all(|c| c.is_ascii_alphanumeric() || c == '_')
            }
            _ => false,
        }
    }
    // Only substitute plain-numeric or single-ident macros.
    let simple: Vec<String> = macros
        .iter()
        .filter(|(_, v)| {
            let v = v.trim();
            is_numeric(v) || is_ident(v)
        })
        .map(|(k, _)| k.to_string())
        .collect();
    if simple.is_empty() {
        return line.to_string();
    }
    let mut result = String::with_capacity(line.len());
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let c = bytes[i] as char;
        if c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            while i < bytes.len() && {
                let ch = bytes[i] as char;
                ch.is_ascii_alphanumeric() || ch == '_'
            } {
                i += 1;
            }
            let word = &line[start..i];
            // Word boundary: previous char not identifier-ish.
            let prev_ident = start > 0 && {
                let pc = bytes[start - 1] as char;
                pc.is_ascii_alphanumeric() || pc == '_'
            };
            if !prev_ident && simple.iter().any(|n| n == word) {
                result.push_str(macros.get(word).map(|v| v.trim()).unwrap_or("0"));
            } else {
                result.push_str(word);
            }
        } else {
            let ch = bytes[i] as char;
            result.push(ch);
            i += 1;
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_active_and_drops_inactive_if() {
        let src = "shader_body {\n#if 1\n ret = 1.0;\n#else\n ret = 0.0;\n#endif\n}\n";
        let out = preprocess(src);
        assert!(out.contains("ret = 1.0;"));
        assert!(!out.contains("ret = 0.0;"));
        assert!(!out.contains("#if"));
    }

    #[test]
    fn handles_defined_and_zero() {
        let src = "shader_body {\n#if defined(FOO)\n a = 1;\n#else\n b = 2;\n#endif\n}\n";
        let out = preprocess(src);
        assert!(!out.contains("a = 1;"));
        assert!(out.contains("b = 2;"));
    }

    #[test]
    fn resolves_numeric_macro() {
        let src = "#define DIM 512\nshader_body {\n x = DIM * 2;\n}\n";
        let out = preprocess(src);
        assert!(out.contains("x = 512 * 2;"));
    }

    #[test]
    fn resolves_identifier_macro_alias() {
        let src = "#define MyGet GetPixel //alias\nshader_body {\n l = lum(MyGet(uv + d.xz));\n}\n";
        let out = preprocess(src);
        assert!(out.contains("lum(GetPixel(uv + d.xz))"), "got: {out}");
        assert!(!out.contains("MyGet"), "alias must be substituted: {out}");
    }
}

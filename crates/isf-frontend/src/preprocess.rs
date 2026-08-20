//! A small preprocessor for the GLSL subset used in ISF shader bodies.
//!
//! ISF shaders routinely guard blocks with C-style directives (`#if 1`,
//! `#if defined(...)`, `#ifdef`, `#else`, `#elif`, `#endif`), define macros
//! (`#define PI 3.141592`), and declare a GLSL version (`#version 450 core`).
//! Rather than carry directives into a WGSL-agnostic AST, we resolve them
//! textually before lexing/parsing:
//!
//! - `#version NNN` is recorded and the line is dropped.
//! - `#if` / `#elif` / `#else` / `#endif` select a single branch.
//! - `#ifdef` / `#ifndef` test whether a macro is defined.
//! - `#define NAME tokens` records object-like macros; conflicting with
//!   `#define NAME(params...) body` records function-like macros. Both are
//!   substituted into the surviving code (object-like macros may have a complex
//!   replacement body, and function-like macros expand their arguments).
//! - `#include` / `#pragma` / `#extension` / `#precision` lines are dropped.
//! - `#undef NAME` removes a macro.

use std::collections::HashMap;

/// A preprocessor macro: object-like (`#define NAME replacement`) or
/// function-like (`#define NAME(p, q) body`).
#[derive(Clone)]
enum Macro {
    Object(String),
    Fn { params: Vec<String>, body: String },
}

/// Tokenise and evaluate a `#if` condition expression.
mod cond {
    use std::collections::HashMap;

    use super::Macro;

    pub fn eval(input: &str, macros: &HashMap<String, Macro>) -> bool {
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
        macros: &'a HashMap<String, Macro>,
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

        fn peek_raw(&self) -> Option<char> {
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
            let ch = self.peek()?;
            if ch.is_ascii_digit() {
                let mut text = String::new();
                while let Some(d) = self.peek_raw() {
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
                while let Some(d) = self.peek_raw() {
                    if d.is_ascii_alphanumeric() || d == '_' {
                        word.push(d);
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                if word == "defined" {
                    self.skip_ws();
                    let paren = self.eat('(');
                    self.skip_ws();
                    let mut name = String::new();
                    while let Some(d) = self.peek_raw() {
                        if d.is_ascii_alphanumeric() || d == '_' {
                            name.push(d);
                            self.pos += 1;
                        } else {
                            break;
                        }
                    }
                    if paren {
                        self.eat(')');
                    }
                    return Some(self.macros.contains_key(&name) as i64);
                }
                return macro_value(&word, self.macros);
            }
            None
        }
    }

    /// Resolve an identifier: if it names a numeric object macro return its
    /// value, else 0 (function-like macros and non-numeric bodies yield 0).
    fn macro_value(name: &str, macros: &HashMap<String, Macro>) -> Option<i64> {
        match macros.get(name) {
            Some(Macro::Object(expr)) => expr.trim().parse::<i64>().ok().or(Some(0)),
            _ => Some(0),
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

/// Resolve GLSL preprocessor directives, returning the surviving source and
/// the declared `#version NNN` (if any).
pub fn preprocess(src: &str) -> (String, Option<i32>) {
    let mut macros: HashMap<String, Macro> = HashMap::new();
    let mut stack: Vec<(bool, bool)> = Vec::new();
    let mut emit = true;
    let mut out = String::new();
    let mut version: Option<i32> = None;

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
                    if *taken {
                        emit = false;
                    } else if *parent_emit {
                        let c = cond::eval(&arg, &macros);
                        emit = c;
                        *taken = c;
                    } else {
                        emit = false;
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
                if let Some(m) = parse_define(&arg) {
                    macros.insert(m.0, m.1);
                }
            }
            "undef" => {
                macros.remove(arg.trim());
            }
            "version" => {
                // `#version 450 core` — record the number, drop the line.
                let num: i32 = arg
                    .split_whitespace()
                    .next()
                    .and_then(|n| n.parse().ok())
                    .unwrap_or(0);
                if num > 0 {
                    version = Some(num);
                }
            }
            // Dropped silently: standard-library includes, pragmas and extension
            // requests make no sense in the AST-representable subset.
            "include" | "pragma" | "extension" | "precision" | "line" | "error" => {}
            _ => {}
        }
    }
    (out, version)
}

/// Parse a `#define` line (the text after the `#define` keyword) into a named
/// macro. Handles both object-like (`NAME body`) and function-like
/// (`NAME(a, b) body`) forms.
fn parse_define(arg: &str) -> Option<(String, Macro)> {
    let chars: Vec<char> = arg.chars().collect();
    let mut i = 0;
    while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
        i += 1;
    }
    if i == 0 {
        return None;
    }
    let name: String = chars[..i].iter().collect();
    let rest = &arg[i..];

    // Function-like? `NAME(` directly after the identifier.
    if rest.starts_with('(') {
        let mut depth = 0usize;
        let mut close = None;
        for (j, c) in rest.chars().enumerate() {
            match c {
                '(' => depth += 1,
                ')' => {
                    depth -= 1;
                    if depth == 0 {
                        close = Some(j);
                        break;
                    }
                }
                _ => {}
            }
        }
        let Some(close) = close else {
            return Some((name, Macro::Object(String::new())));
        };
        let params: Vec<String> = rest[1..close]
            .split(',')
            .map(|p| p.trim().to_string())
            .filter(|p| !p.is_empty())
            .collect();
        let body = strip_comment(&rest[close + 1..]);
        Some((name, Macro::Fn { params, body }))
    } else {
        let body = strip_comment(rest.trim_start());
        Some((name, Macro::Object(body)))
    }
}

/// Strip a trailing `//` line comment (and surrounding whitespace) from a
/// macro replacement body.
fn strip_comment(s: &str) -> String {
    let body = s.split("//").next().unwrap_or("").trim();
    body.to_string()
}

/// Replace macros in `line`. Re-scans until no further substitution happens
/// (bounded) so that object-like bodies and function-like expansions may
/// themselves reference other macros.
fn substitute(line: &str, macros: &HashMap<String, Macro>) -> String {
    let mut cur = line.to_string();
    for _ in 0..64 {
        let (next, changed) = substitute_once(&cur, macros);
        cur = next;
        if !changed {
            break;
        }
    }
    cur
}

/// A single substitution pass over a line. Returns the new text and whether
/// any macro was expanded.
fn substitute_once(line: &str, macros: &HashMap<String, Macro>) -> (String, bool) {
    let chars: Vec<char> = line.chars().collect();
    let mut result = String::with_capacity(line.len());
    let mut changed = false;
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            let word: String = chars[start..i].iter().collect();
            let prev_ident =
                start > 0 && (chars[start - 1].is_ascii_alphanumeric() || chars[start - 1] == '_');
            let is_macro = !prev_ident && macros.contains_key(&word);
            if is_macro {
                match macros.get(&word) {
                    Some(Macro::Object(val)) => {
                        result.push_str(val);
                        changed = true;
                        continue;
                    }
                    Some(Macro::Fn { params, body }) => {
                        if i < chars.len() && chars[i] == '(' {
                            if let Some((args, next_i)) = read_args(&chars, i) {
                                let expanded = expand_fn(body, params, &args);
                                result.push_str(&expanded);
                                i = next_i;
                                changed = true;
                                continue;
                            }
                        }
                        // Not a callable invocation; emit the name literally.
                        result.push_str(&word);
                        continue;
                    }
                    None => {}
                }
            }
            result.push_str(&word);
        } else {
            result.push(chars[i]);
            i += 1;
        }
    }
    (result, changed)
}

/// Read a parenthesised argument list starting at `open` (whose char is `(`).
/// Returns the top-level comma-separated arguments and the index just past the
/// closing `)`, or `None` if unbalanced.
fn read_args(chars: &[char], open: usize) -> Option<(Vec<String>, usize)> {
    let mut depth = 1usize;
    let mut start = open + 1;
    let mut args = Vec::new();
    let mut i = open + 1;
    while i < chars.len() {
        match chars[i] {
            '(' => {
                depth += 1;
                i += 1;
            }
            ')' => {
                depth -= 1;
                if depth == 0 {
                    args.push(
                        chars[start..i]
                            .iter()
                            .collect::<String>()
                            .trim()
                            .to_string(),
                    );
                    return Some((args, i + 1));
                }
                i += 1;
            }
            ',' if depth == 1 => {
                args.push(
                    chars[start..i]
                        .iter()
                        .collect::<String>()
                        .trim()
                        .to_string(),
                );
                start = i + 1;
                i += 1;
            }
            _ => i += 1,
        }
    }
    None
}

/// Expand a function-like macro body by substituting each parameter with its
/// corresponding argument (whole-word replacement).
fn expand_fn(body: &str, params: &[String], args: &[String]) -> String {
    if params.len() != args.len() {
        return body.to_string();
    }
    let mut out = body.to_string();
    for (p, a) in params.iter().zip(args) {
        if p.is_empty() {
            continue;
        }
        out = replace_word(&out, p, a);
    }
    out
}

/// Whole-word replacement of `word` with `repl` inside `text`.
fn replace_word(text: &str, word: &str, repl: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut result = String::with_capacity(text.len() + repl.len());
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            while i < chars.len() && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            let w: String = chars[start..i].iter().collect();
            if w == word {
                result.push_str(repl);
            } else {
                result.push_str(&w);
            }
        } else {
            result.push(chars[i]);
            i += 1;
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preprocessor_defined_with_and_without_parentheses() {
        let src = r#"
#define HAS_FEATURE
#if defined(HAS_FEATURE)
int a = 1;
#endif
#if defined HAS_FEATURE
int b = 2;
#endif
#if defined(MISSING_FEATURE)
int c = 3;
#endif
"#;
        let (out, _) = preprocess(src);
        assert!(out.contains("int a = 1;"));
        assert!(out.contains("int b = 2;"));
        assert!(!out.contains("int c = 3;"));
    }

    #[test]
    fn preprocessor_elif_branch_selection() {
        let src1 = r#"
#if 1
int branch = 1;
#elif 1
int branch = 2;
#else
int branch = 3;
#endif
"#;
        let (out1, _) = preprocess(src1);
        assert!(out1.contains("int branch = 1;"));
        assert!(!out1.contains("int branch = 2;"));
        assert!(!out1.contains("int branch = 3;"));

        let src2 = r#"
#if 0
int branch = 1;
#elif 1
int branch = 2;
#elif 1
int branch = 3;
#else
int branch = 4;
#endif
"#;
        let (out2, _) = preprocess(src2);
        assert!(!out2.contains("int branch = 1;"));
        assert!(out2.contains("int branch = 2;"));
        assert!(!out2.contains("int branch = 3;"));
        assert!(!out2.contains("int branch = 4;"));
    }
}

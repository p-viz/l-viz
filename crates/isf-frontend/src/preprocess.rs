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
//! - `#define NAME tokens` records object-like macros; plain numeric and
//!   single-identifier values are substituted into the surviving code.
//! - `#include` / `#pragma` / `#extension` / `#precision` lines are dropped.
//! - `#undef NAME` removes a macro.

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

/// Resolve GLSL preprocessor directives, returning the surviving source and
/// the declared `#version NNN` (if any).
pub fn preprocess(src: &str) -> (String, Option<i32>) {
    let mut macros: HashMap<String, String> = HashMap::new();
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
                    if !emit && !*taken && *parent_emit {
                        let c = cond::eval(&arg, &macros);
                        if c {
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

/// Replace object-like macros (`#define WIDTH 512`, `#define MyGet GetPixel`) in
/// a code line. Substitutes macros whose value is a plain numeric literal or a
/// single identifier (function aliases); more complex values are left alone.
fn substitute(line: &str, macros: &HashMap<String, String>) -> String {
    fn is_numeric(v: &str) -> bool {
        !v.is_empty()
            && v.chars()
                .all(|c| c.is_ascii_digit() || c == '.' || c == '-' || c == '+')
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

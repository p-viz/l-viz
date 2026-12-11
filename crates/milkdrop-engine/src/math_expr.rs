use evalexpr::Node;
use std::collections::{HashMap, HashSet};
use std::sync::{Mutex, OnceLock};

static G_MEGABUF: OnceLock<Mutex<HashMap<usize, f64>>> = OnceLock::new();

pub fn get_gmegabuf() -> &'static Mutex<HashMap<usize, f64>> {
    G_MEGABUF.get_or_init(|| Mutex::new(HashMap::new()))
}

// ── Legacy Regex Helpers (for CPU buffer expressions) ──

static RE_HEX: std::sync::LazyLock<regex::Regex> =
    std::sync::LazyLock::new(|| regex::Regex::new(r"(?i)\$x([0-9a-f]+)").expect("RE_HEX"));

static RE_CHAR: std::sync::LazyLock<regex::Regex> =
    std::sync::LazyLock::new(|| regex::Regex::new(r"\$'([^'])'").expect("RE_CHAR"));

pub fn find_matching_paren(
    s: &str,
    open_idx: usize,
    open_char: u8,
    close_char: u8,
) -> Option<usize> {
    let mut level = 0;
    for (idx, b) in s.as_bytes().iter().enumerate().skip(open_idx) {
        if *b == open_char {
            level += 1;
        } else if *b == close_char {
            level -= 1;
            if level == 0 {
                return Some(idx);
            }
        }
    }
    None
}

/// True when the first non-whitespace construct in `s` is a top-level
/// assignment (`ident = ...`, `ident += ...`, `megabuf(...) = ...`, `a[i] = ...`).
fn starts_with_assignment(s: &str) -> bool {
    let trimmed = s.trim_start();
    let bytes = trimmed.as_bytes();
    let Some(&first) = bytes.first() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return false;
    }
    let mut i = 1;
    while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
        i += 1;
    }
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t') {
        i += 1;
    }
    if i < bytes.len() && (bytes[i] == b'(' || bytes[i] == b'[') {
        let close = if bytes[i] == b'(' { b')' } else { b']' };
        let Some(end) = find_matching_paren(trimmed, i, bytes[i], close) else {
            return false;
        };
        i = end + 1;
        while i < bytes.len() && matches!(bytes[i], b' ' | b'\t') {
            i += 1;
        }
    }
    if i >= bytes.len() {
        return false;
    }
    if bytes[i] == b'=' {
        return i + 1 >= bytes.len() || bytes[i + 1] != b'=';
    }
    if matches!(bytes[i], b'+' | b'-' | b'*' | b'/' | b'%')
        && i + 1 < bytes.len()
        && bytes[i + 1] == b'='
    {
        return i + 2 >= bytes.len() || bytes[i + 2] != b'=';
    }
    false
}

pub fn find_rhs_end(s: &str, start_idx: usize) -> usize {
    let mut level = 0;
    let bytes = s.as_bytes();
    let mut seen_non_ws = false;
    let mut last_non_ws: Option<u8> = None;
    for (idx, &b) in bytes.iter().enumerate().skip(start_idx) {
        if b == b'(' || b == b'[' {
            level += 1;
            seen_non_ws = true;
            last_non_ws = Some(b);
        } else if b == b')' || b == b']' {
            level -= 1;
            if level < 0 {
                return idx;
            }
            seen_non_ws = true;
            last_non_ws = Some(b);
        } else if level == 0 && (b == b';' || b == b',') {
            return idx;
        } else if level == 0 && b == b'\n' {
            // Allow multi-line megabuf assignments when the RHS begins on the
            // next line (e.g. `megabuf(i) = // comment\n expr;`) or wraps after
            // a binary continuation operator, while still stopping before a
            // separate statement on the next line.
            if !seen_non_ws
                || matches!(
                    last_non_ws,
                    Some(
                        b'+' | b'-' | b'*' | b'/' | b'%' | b'|' | b'&' | b'^' | b'=' | b'?' | b':'
                    )
                )
            {
                let rest = &s[idx + 1..];
                let next_non_ws = rest
                    .as_bytes()
                    .iter()
                    .copied()
                    .find(|c| !c.is_ascii_whitespace());
                if matches!(next_non_ws, None | Some(b';' | b',' | b')' | b']')) {
                    return idx;
                }
                if !seen_non_ws && starts_with_assignment(rest) {
                    return idx;
                }
                continue;
            }
            let rest = &bytes[idx + 1..];
            if let Some(next_b) = rest.iter().copied().find(|c| !c.is_ascii_whitespace())
                && matches!(next_b, b'+' | b'*' | b'/' | b'%' | b'|' | b'&' | b'^')
            {
                continue;
            }
            return idx;
        } else if !b.is_ascii_whitespace() {
            seen_non_ws = true;
            last_non_ws = Some(b);
        }
    }
    s.len()
}

pub fn find_base_start(s: &str, bracket_idx: usize) -> usize {
    let mut idx = bracket_idx;
    let bytes = s.as_bytes();

    while idx > 0 && bytes[idx - 1].is_ascii_whitespace() {
        idx -= 1;
    }

    let mut paren_level = 0;
    let mut bracket_level = 0;

    while idx > 0 {
        let b = bytes[idx - 1];
        if b == b')' {
            paren_level += 1;
        } else if b == b'(' {
            paren_level -= 1;
            if paren_level < 0 {
                break;
            }
        } else if b == b']' {
            bracket_level += 1;
        } else if b == b'[' {
            bracket_level -= 1;
            if bracket_level < 0 {
                break;
            }
        } else if paren_level == 0
            && bracket_level == 0
            && matches!(
                b,
                b';' | b','
                    | b'='
                    | b'+'
                    | b'-'
                    | b'*'
                    | b'/'
                    | b'%'
                    | b'^'
                    | b'|'
                    | b'&'
                    | b'<'
                    | b'>'
                    | b'!'
            )
        {
            break;
        }
        idx -= 1;
    }

    idx
}

pub fn rewrite_buffer_expressions(eq: &str) -> String {
    // Strip `//` line comments before rewriting so inline comments after `=`
    // (e.g. `megabuf(i) = // note\n expr;`) neither swallow the closing `)` of
    // `assign_megabuf(...)` nor look like an empty RHS on the GPU path.
    let mut s = if eq.contains("//") {
        eq.split('\n')
            .map(|line| match line.find("//") {
                Some(pos) => &line[..pos],
                None => line,
            })
            .collect::<Vec<_>>()
            .join("\n")
    } else {
        eq.to_string()
    };

    s = RE_HEX
        .replace_all(&s, |caps: &regex::Captures| {
            let hex_str = &caps[1];
            if let Ok(val) = u64::from_str_radix(hex_str, 16) {
                format!("{}.0", val)
            } else {
                "0.0".to_string()
            }
        })
        .to_string();

    s = RE_CHAR
        .replace_all(&s, |caps: &regex::Captures| {
            let c_str = &caps[1];
            if let Some(c) = c_str.chars().next() {
                format!("{}.0", c as u32)
            } else {
                "0.0".to_string()
            }
        })
        .to_string();

    s = s
        .replace("$PI", "3.141592653589793")
        .replace("$pi", "3.141592653589793")
        .replace("$E", "2.71828183")
        .replace("$e", "2.71828183")
        .replace("$PHI", "1.61803399")
        .replace("$phi", "1.61803399");

    let mut i = 0;
    while i < s.len() {
        let lower = s[i..].to_lowercase();

        if lower.starts_with("gmegabuf") || lower.starts_with("megabuf") {
            let is_global = lower.starts_with("gmegabuf");
            let keyword_len = if is_global { 8 } else { 7 };

            let is_word = if i > 0 {
                let prev = s.as_bytes()[i - 1];
                !(prev.is_ascii_alphanumeric() || prev == b'_')
            } else {
                true
            };

            if is_word {
                let mut open_paren_idx = i + keyword_len;
                while open_paren_idx < s.len() && s.as_bytes()[open_paren_idx].is_ascii_whitespace()
                {
                    open_paren_idx += 1;
                }

                if open_paren_idx < s.len()
                    && s.as_bytes()[open_paren_idx] == b'('
                    && let Some(close_paren_idx) =
                        find_matching_paren(&s, open_paren_idx, b'(', b')')
                {
                    let idx_expr = s[open_paren_idx + 1..close_paren_idx].trim().to_string();

                    let mut next_idx = close_paren_idx + 1;
                    while next_idx < s.len() && s.as_bytes()[next_idx].is_ascii_whitespace() {
                        next_idx += 1;
                    }

                    // Compound assignment (`+=`, `-=`, `*=`, `/=`, `%=`):
                    // expand to read-modify-write so the store hits the
                    // right buffer with the combined value. The naive
                    // rewrite used to emit `read_gmegabuf(i) += v`, which
                    // the parser resolves as a write to the *per-instance*
                    // buffer — silently decoupling global accumulators
                    // (e.g. MilkDrop2077.0009's Euler integrator) on CPU.
                    let compound_op = if next_idx < s.len()
                        && matches!(s.as_bytes()[next_idx], b'+' | b'-' | b'*' | b'/' | b'%')
                        && (next_idx + 1 < s.len() && s.as_bytes()[next_idx + 1] == b'=')
                        && (next_idx + 2 >= s.len() || s.as_bytes()[next_idx + 2] != b'=')
                    {
                        Some(s.as_bytes()[next_idx] as char)
                    } else {
                        None
                    };

                    if let Some(op) = compound_op {
                        let rhs_start = next_idx + 2;
                        let rhs_end = find_rhs_end(&s, rhs_start);
                        let rhs_expr = s[rhs_start..rhs_end].trim().to_string();

                        if rhs_expr.is_empty() {
                            s.replace_range(i..rhs_end, "0");
                            continue;
                        }

                        let (assign, read) = if is_global {
                            ("assign_gmegabuf", "read_gmegabuf")
                        } else {
                            ("assign_megabuf", "read_megabuf")
                        };
                        let replacement =
                            format!("{assign}({idx_expr}, {read}({idx_expr}) {op} ({rhs_expr}))");

                        s.replace_range(i..rhs_end, &replacement);
                        continue;
                    }

                    if next_idx < s.len()
                        && s.as_bytes()[next_idx] == b'='
                        && (next_idx + 1 >= s.len() || s.as_bytes()[next_idx + 1] != b'=')
                    {
                        let rhs_start = next_idx + 1;
                        let rhs_end = find_rhs_end(&s, rhs_start);
                        let rhs_expr = s[rhs_start..rhs_end].trim().to_string();

                        if rhs_expr.is_empty() {
                            // Whole-RHS-commented equation (`lhs = //…`):
                            // nothing to store; drop the construct.
                            s.replace_range(i..rhs_end, "0");
                            continue;
                        }

                        let replacement = if is_global {
                            format!("assign_gmegabuf({}, {})", idx_expr, rhs_expr)
                        } else {
                            format!("assign_megabuf({}, {})", idx_expr, rhs_expr)
                        };

                        s.replace_range(i..rhs_end, &replacement);
                        continue;
                    } else {
                        let replacement = if is_global {
                            format!("read_gmegabuf({})", idx_expr)
                        } else {
                            format!("read_megabuf({})", idx_expr)
                        };
                        s.replace_range(i..close_paren_idx + 1, &replacement);
                        continue;
                    }
                }
            }
        }

        if s.as_bytes()[i] == b'['
            && let Some(close_bracket_idx) = find_matching_paren(&s, i, b'[', b']')
        {
            let idx_expr = s[i + 1..close_bracket_idx].trim().to_string();

            let base_start = find_base_start(&s, i);
            let base_expr = s[base_start..i].trim().to_string();

            if !base_expr.is_empty() {
                let mut next_idx = close_bracket_idx + 1;
                while next_idx < s.len() && s.as_bytes()[next_idx].is_ascii_whitespace() {
                    next_idx += 1;
                }

                let is_assign = next_idx < s.len()
                    && s.as_bytes()[next_idx] == b'='
                    && (next_idx + 1 >= s.len() || s.as_bytes()[next_idx + 1] != b'=');
                let end_idx = if is_assign {
                    find_rhs_end(&s, next_idx + 1)
                } else {
                    close_bracket_idx + 1
                };

                let is_global = base_expr.to_lowercase() == "gmem";

                let replacement = if is_assign {
                    let rhs_expr = s[next_idx + 1..end_idx].trim().to_string();
                    if rhs_expr.is_empty() {
                        // Whole-RHS-commented equation: drop the construct.
                        s.replace_range(base_start..end_idx, "0");
                        i = base_start;
                        continue;
                    }
                    if is_global {
                        format!("assign_gmegabuf({}, {})", idx_expr, rhs_expr)
                    } else if idx_expr.is_empty() {
                        format!("assign_megabuf({}, {})", base_expr, rhs_expr)
                    } else {
                        format!(
                            "assign_megabuf(({}) + ({}), {})",
                            base_expr, idx_expr, rhs_expr
                        )
                    }
                } else {
                    if is_global {
                        format!("read_gmegabuf({})", idx_expr)
                    } else if idx_expr.is_empty() {
                        format!("read_megabuf({})", base_expr)
                    } else {
                        format!("read_megabuf(({}) + ({}))", base_expr, idx_expr)
                    }
                };

                s.replace_range(base_start..end_idx, &replacement);
                i = base_start;
                continue;
            }
        }

        if s.as_bytes()[i] == b'%' {
            let base_start = find_base_start(&s, i);
            let base_expr_raw = &s[base_start..i];
            let trimmed_base_len = base_expr_raw.trim_start().len();
            let actual_base_start = base_start + (base_expr_raw.len() - trimmed_base_len);
            let base_expr = base_expr_raw.trim().to_string();

            let rhs_start = i + 1;
            let rhs_end = find_rhs_end(&s, rhs_start);
            let rhs_expr_raw = &s[rhs_start..rhs_end];
            let trimmed_rhs_len = rhs_expr_raw.trim_end().len();
            let actual_rhs_end = rhs_start + trimmed_rhs_len;
            let rhs_expr = rhs_expr_raw.trim().to_string();

            if !base_expr.is_empty() && !rhs_expr.is_empty() {
                let replacement = format!("mod({}, {})", base_expr, rhs_expr);
                s.replace_range(actual_base_start..actual_rhs_end, &replacement);
                i = actual_base_start;
                continue;
            }
        }

        if let Some(ch) = s[i..].chars().next() {
            i += ch.len_utf8();
        } else {
            break;
        }
    }
    s
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
    pub line: u32,
    pub col: u32,
}

impl Default for Span {
    fn default() -> Self {
        Self {
            start: 0,
            end: 0,
            line: 1,
            col: 1,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOpKind {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Eq,
    Ne,
    Lt,
    Gt,
    Le,
    Ge,
    And,
    Or,
    /// Single-`&` bitwise and (EEL semantics; rendered as `band(...)` for
    /// evalexpr, which has no bitwise operators).
    BitAnd,
    BitOr,
    BitXor,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOpKind {
    Neg,
    Not,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Number(f64, Span),
    Ident(String, Span),
    BinOp(BinOpKind, Box<Expr>, Box<Expr>, Span),
    UnaryOp(UnaryOpKind, Box<Expr>, Span),
    Call {
        name: String,
        args: Vec<Expr>,
        span: Span,
    },
    Assign {
        lhs: String,
        op: Option<BinOpKind>,
        rhs: Box<Expr>,
        span: Span,
    },
    Sequence(Vec<Expr>, Span),
}

impl Expr {
    pub fn span(&self) -> Span {
        match self {
            Expr::Number(_, span) => span.clone(),
            Expr::Ident(_, span) => span.clone(),
            Expr::BinOp(_, _, _, span) => span.clone(),
            Expr::UnaryOp(_, _, span) => span.clone(),
            Expr::Call { span, .. } => span.clone(),
            Expr::Assign { span, .. } => span.clone(),
            Expr::Sequence(_, span) => span.clone(),
        }
    }

    pub fn set_span(&mut self, new_span: Span) {
        match self {
            Expr::Number(_, span) => *span = new_span,
            Expr::Ident(_, span) => *span = new_span,
            Expr::BinOp(_, _, _, span) => *span = new_span,
            Expr::UnaryOp(_, _, span) => *span = new_span,
            Expr::Call { span, .. } => *span = new_span,
            Expr::Assign { span, .. } => *span = new_span,
            Expr::Sequence(_, span) => *span = new_span,
        }
    }

    pub fn to_glsl(&self) -> String {
        match self {
            Expr::Number(val, _) => {
                let s = format!("{}", val);
                if s.contains('.') || s.contains('e') || s.contains('E') {
                    s
                } else {
                    format!("{}.0", s)
                }
            }
            Expr::Ident(name, _) => name.clone(),
            Expr::BinOp(kind, lhs, rhs, _) => {
                let op_str = match kind {
                    BinOpKind::Add => "+",
                    BinOpKind::Sub => "-",
                    BinOpKind::Mul => "*",
                    BinOpKind::Div => "/",
                    BinOpKind::Mod => "%",
                    BinOpKind::Eq => "==",
                    BinOpKind::Ne => "!=",
                    BinOpKind::Lt => "<",
                    BinOpKind::Gt => ">",
                    BinOpKind::Le => "<=",
                    BinOpKind::Ge => ">=",
                    BinOpKind::And => "&&",
                    BinOpKind::Or => "||",
                    BinOpKind::BitAnd => "&",
                    BinOpKind::BitOr => "|",
                    BinOpKind::BitXor => "^",
                };
                format!("(({}) {} ({}))", lhs.to_glsl(), op_str, rhs.to_glsl())
            }
            Expr::UnaryOp(kind, rhs, _) => {
                let op_str = match kind {
                    UnaryOpKind::Neg => "-",
                    UnaryOpKind::Not => "!",
                };
                format!("({}({}))", op_str, rhs.to_glsl())
            }
            Expr::Call { name, args, .. } => {
                let args_str: Vec<String> = args.iter().map(|a| a.to_glsl()).collect();
                format!("{}({})", name, args_str.join(", "))
            }
            Expr::Assign { lhs, op, rhs, .. } => {
                if let Some(op_kind) = op {
                    let op_str = match op_kind {
                        BinOpKind::Add => "+=",
                        BinOpKind::Sub => "-=",
                        BinOpKind::Mul => "*=",
                        BinOpKind::Div => "/=",
                        BinOpKind::Mod => "%=",
                        _ => "=",
                    };
                    format!("{} {} {}", lhs, op_str, rhs.to_glsl())
                } else {
                    format!("{} = {}", lhs, rhs.to_glsl())
                }
            }
            Expr::Sequence(exprs, _) => {
                let exprs_str: Vec<String> = exprs.iter().map(|e| e.to_glsl()).collect();
                exprs_str.join("; ")
            }
        }
    }

    pub fn to_evalexpr_string(&self) -> String {
        match self {
            Expr::Number(val, _) => format!("{}", val),
            Expr::Ident(name, _) => name.clone(),
            Expr::BinOp(kind, lhs, rhs, _) => {
                // Bitwise EEL operators render as the engine's builtin calls:
                // evalexpr has no bitwise operators of its own.
                if matches!(
                    kind,
                    BinOpKind::BitAnd | BinOpKind::BitOr | BinOpKind::BitXor
                ) {
                    let func = match kind {
                        BinOpKind::BitAnd => "band",
                        BinOpKind::BitOr => "bor",
                        _ => "bxor",
                    };
                    return format!(
                        "{}({}, {})",
                        func,
                        lhs.to_evalexpr_string(),
                        rhs.to_evalexpr_string()
                    );
                }
                let op_str = match kind {
                    BinOpKind::Add => "+",
                    BinOpKind::Sub => "-",
                    BinOpKind::Mul => "*",
                    BinOpKind::Div => "/",
                    BinOpKind::Mod => "%",
                    BinOpKind::Eq => "==",
                    BinOpKind::Ne => "!=",
                    BinOpKind::Lt => "<",
                    BinOpKind::Gt => ">",
                    BinOpKind::Le => "<=",
                    BinOpKind::Ge => ">=",
                    BinOpKind::And => "&&",
                    BinOpKind::Or => "||",
                    BinOpKind::BitAnd | BinOpKind::BitOr | BinOpKind::BitXor => unreachable!(),
                };
                format!(
                    "(({}) {} ({}))",
                    lhs.to_evalexpr_string(),
                    op_str,
                    rhs.to_evalexpr_string()
                )
            }
            Expr::UnaryOp(kind, rhs, _) => {
                match kind {
                    // evalexpr has no `!`; logical-not is the engine's bnot().
                    UnaryOpKind::Not => {
                        format!("bnot(({}))", rhs.to_evalexpr_string())
                    }
                    UnaryOpKind::Neg => format!("(-({}))", rhs.to_evalexpr_string()),
                }
            }
            Expr::Call { name, args, .. } => {
                let args_str: Vec<String> = args.iter().map(|a| a.to_evalexpr_string()).collect();
                format!("{}({})", name, args_str.join(", "))
            }
            Expr::Assign { lhs, op, rhs, .. } => {
                if let Some(op_kind) = op {
                    let op_str = match op_kind {
                        BinOpKind::Add => "+",
                        BinOpKind::Sub => "-",
                        BinOpKind::Mul => "*",
                        BinOpKind::Div => "/",
                        BinOpKind::Mod => "%",
                        _ => unreachable!(),
                    };
                    format!(
                        "{} = ((({}) {} ({})))",
                        lhs,
                        lhs,
                        op_str,
                        rhs.to_evalexpr_string()
                    )
                } else {
                    format!("{} = ({})", lhs, rhs.to_evalexpr_string())
                }
            }
            Expr::Sequence(_, _) => {
                panic!("Expr::Sequence cannot be formatted as a single evalexpr expression");
            }
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum TokenKind {
    Number(f64),
    Ident(String),
    Eq,
    PlusEq,
    MinusEq,
    MulEq,
    DivEq,
    ModEq,
    Plus,
    Minus,
    Mul,
    Div,
    Mod,
    EqEq,
    Ne,
    Lt,
    Gt,
    Le,
    Ge,
    AmpAmp,
    BarBar,
    Amp,
    Bar,
    Caret,
    PlusPlus,
    MinusMinus,
    Bang,
    Comma,
    Semicolon,
    LParen,
    RParen,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
}

pub fn tokenize(input: &str) -> Result<Vec<Token>, String> {
    let mut tokens = Vec::new();
    let chars: Vec<char> = input.chars().collect();
    let mut i = 0;
    let mut line = 1;
    let mut col = 1;

    let update_pos = |c: char, l: &mut u32, co: &mut u32| {
        if c == '\n' {
            *l += 1;
            *co = 1;
        } else {
            *co += 1;
        }
    };

    while i < chars.len() {
        let c = chars[i];

        if c.is_whitespace() {
            update_pos(c, &mut line, &mut col);
            i += 1;
            continue;
        }

        let start_pos = i;
        let start_line = line;
        let start_col = col;

        // Number (including decimals and scientific notation)
        if c.is_ascii_digit() || (c == '.' && i + 1 < chars.len() && chars[i + 1].is_ascii_digit())
        {
            let mut s = String::new();
            let mut has_dot = false;
            let mut has_e = false;
            while i < chars.len() {
                let curr = chars[i];
                if curr.is_ascii_digit() {
                    s.push(curr);
                    update_pos(curr, &mut line, &mut col);
                    i += 1;
                } else if curr == '.' && !has_dot && !has_e {
                    s.push(curr);
                    has_dot = true;
                    update_pos(curr, &mut line, &mut col);
                    i += 1;
                } else if (curr == 'e' || curr == 'E') && !has_e {
                    s.push(curr);
                    has_e = true;
                    update_pos(curr, &mut line, &mut col);
                    i += 1;
                    if i < chars.len() && (chars[i] == '+' || chars[i] == '-') {
                        s.push(chars[i]);
                        update_pos(chars[i], &mut line, &mut col);
                        i += 1;
                    }
                } else {
                    break;
                }
            }
            let val = s
                .parse::<f64>()
                .map_err(|e| format!("Failed to parse number '{}': {}", s, e))?;
            tokens.push(Token {
                kind: TokenKind::Number(val),
                span: Span {
                    start: start_pos,
                    end: i,
                    line: start_line,
                    col: start_col,
                },
            });
            continue;
        }

        // Ident
        if c.is_ascii_alphabetic() || c == '_' || c == '$' {
            let mut s = String::new();
            while i < chars.len() {
                let curr = chars[i];
                if curr.is_ascii_alphanumeric() || curr == '_' || curr == '$' {
                    s.push(curr);
                    update_pos(curr, &mut line, &mut col);
                    i += 1;
                } else {
                    break;
                }
            }
            tokens.push(Token {
                kind: TokenKind::Ident(s),
                span: Span {
                    start: start_pos,
                    end: i,
                    line: start_line,
                    col: start_col,
                },
            });
            continue;
        }

        // Two-character operators
        if i + 1 < chars.len() {
            let next = chars[i + 1];
            let kind = match (c, next) {
                ('+', '=') => Some(TokenKind::PlusEq),
                ('-', '=') => Some(TokenKind::MinusEq),
                ('*', '=') => Some(TokenKind::MulEq),
                ('/', '=') => Some(TokenKind::DivEq),
                ('%', '=') => Some(TokenKind::ModEq),
                ('=', '=') => Some(TokenKind::EqEq),
                ('!', '=') => Some(TokenKind::Ne),
                ('<', '=') => Some(TokenKind::Le),
                ('>', '=') => Some(TokenKind::Ge),
                ('&', '&') => Some(TokenKind::AmpAmp),
                ('|', '|') => Some(TokenKind::BarBar),
                ('+', '+') => Some(TokenKind::PlusPlus),
                ('-', '-') => Some(TokenKind::MinusMinus),
                _ => None,
            };
            if let Some(k) = kind {
                update_pos(c, &mut line, &mut col);
                update_pos(next, &mut line, &mut col);
                i += 2;
                tokens.push(Token {
                    kind: k,
                    span: Span {
                        start: start_pos,
                        end: i,
                        line: start_line,
                        col: start_col,
                    },
                });
                continue;
            }
        }

        // Single-character operators
        let kind = match c {
            '+' => TokenKind::Plus,
            '-' => TokenKind::Minus,
            '*' => TokenKind::Mul,
            '/' => TokenKind::Div,
            '%' => TokenKind::Mod,
            '=' => TokenKind::Eq,
            '<' => TokenKind::Lt,
            '>' => TokenKind::Gt,
            '&' => TokenKind::Amp,
            '|' => TokenKind::Bar,
            '^' => TokenKind::Caret,
            '!' => TokenKind::Bang,
            ',' => TokenKind::Comma,
            ';' => TokenKind::Semicolon,
            '(' => TokenKind::LParen,
            ')' => TokenKind::RParen,
            _ => {
                return Err(format!(
                    "Unexpected character '{}' at line {}, col {}",
                    c, line, col
                ));
            }
        };
        update_pos(c, &mut line, &mut col);
        i += 1;
        tokens.push(Token {
            kind,
            span: Span {
                start: start_pos,
                end: i,
                line: start_line,
                col: start_col,
            },
        });
    }

    Ok(tokens)
}

pub struct Parser {
    tokens: Vec<Token>,
    pos: usize,
}

impl Parser {
    pub fn new(tokens: Vec<Token>) -> Self {
        Self { tokens, pos: 0 }
    }

    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn next_token(&mut self) -> Option<&Token> {
        let t = self.tokens.get(self.pos);
        if t.is_some() {
            self.pos += 1;
        }
        t
    }

    fn check(&self, kind: &TokenKind) -> bool {
        self.peek().map(|t| &t.kind == kind).unwrap_or(false)
    }

    fn match_token(&mut self, kind: &TokenKind) -> Result<&Token, String> {
        if self.check(kind) {
            Ok(self.next_token().unwrap())
        } else {
            let (line, col) = self
                .peek()
                .map(|t| (t.span.line, t.span.col))
                .unwrap_or((0, 0));
            Err(format!(
                "Expected token {:?}, found {:?} at line {}, col {}",
                kind,
                self.peek().map(|t| &t.kind),
                line,
                col
            ))
        }
    }

    pub fn parse_expr_line(&mut self) -> Result<Expr, String> {
        let mut exprs = Vec::new();
        let mut start_span = None;
        let mut end_span = None;

        while self.pos < self.tokens.len() {
            while self.check(&TokenKind::Semicolon) {
                self.next_token();
            }
            if self.pos >= self.tokens.len() {
                break;
            }
            let expr = self.parse_expr(0)?;
            if start_span.is_none() {
                start_span = Some(expr.span());
            }
            end_span = Some(expr.span());
            exprs.push(expr);

            if self.check(&TokenKind::Semicolon) {
                self.next_token();
            }
        }

        if exprs.is_empty() {
            Err("Empty expression".to_string())
        } else if exprs.len() == 1 {
            Ok(exprs.into_iter().next().unwrap())
        } else {
            let start = start_span.unwrap();
            let end = end_span.unwrap();
            Ok(Expr::Sequence(
                exprs,
                Span {
                    start: start.start,
                    end: end.end,
                    line: start.line,
                    col: start.col,
                },
            ))
        }
    }

    fn parse_expr(&mut self, min_prec: u8) -> Result<Expr, String> {
        let mut lhs = self.parse_primary()?;

        while let Some(tok) = self.peek() {
            let op_kind = match tok.kind {
                TokenKind::Eq => Some((BinOpKind::Add, 1, true)),
                TokenKind::PlusEq => Some((BinOpKind::Add, 1, true)),
                TokenKind::MinusEq => Some((BinOpKind::Sub, 1, true)),
                TokenKind::MulEq => Some((BinOpKind::Mul, 1, true)),
                TokenKind::DivEq => Some((BinOpKind::Div, 1, true)),
                TokenKind::ModEq => Some((BinOpKind::Mod, 1, true)),
                TokenKind::BarBar => Some((BinOpKind::Or, 2, false)),
                TokenKind::AmpAmp => Some((BinOpKind::And, 3, false)),
                TokenKind::Bar => Some((BinOpKind::BitOr, 4, false)),
                TokenKind::Caret => Some((BinOpKind::BitXor, 5, false)),
                TokenKind::Amp => Some((BinOpKind::BitAnd, 6, false)),
                TokenKind::EqEq => Some((BinOpKind::Eq, 7, false)),
                TokenKind::Ne => Some((BinOpKind::Ne, 7, false)),
                TokenKind::Lt => Some((BinOpKind::Lt, 8, false)),
                TokenKind::Gt => Some((BinOpKind::Gt, 8, false)),
                TokenKind::Le => Some((BinOpKind::Le, 8, false)),
                TokenKind::Ge => Some((BinOpKind::Ge, 8, false)),
                TokenKind::Plus => Some((BinOpKind::Add, 9, false)),
                TokenKind::Minus => Some((BinOpKind::Sub, 9, false)),
                TokenKind::Mul => Some((BinOpKind::Mul, 10, false)),
                TokenKind::Div => Some((BinOpKind::Div, 10, false)),
                TokenKind::Mod => Some((BinOpKind::Mod, 10, false)),
                _ => None,
            };
            // Postfix `++` / `--` desugars to an immediate ±1 assignment.
            if matches!(tok.kind, TokenKind::PlusPlus | TokenKind::MinusMinus)
                && let Expr::Ident(name, name_span) = &lhs
            {
                let kind = if tok.kind == TokenKind::PlusPlus {
                    BinOpKind::Add
                } else {
                    BinOpKind::Sub
                };
                let inc_tok = self.next_token().unwrap().clone();
                lhs = Expr::Assign {
                    lhs: name.clone(),
                    op: Some(kind),
                    rhs: Box::new(Expr::Number(1.0, inc_tok.span.clone())),
                    span: name_span.clone(),
                };
                continue;
            }

            if let Some((kind, prec, is_assign)) = op_kind {
                if prec < min_prec {
                    break;
                }

                let tok = self.next_token().unwrap().clone();
                let next_min_prec = if is_assign { prec } else { prec + 1 };
                let rhs = self.parse_expr(next_min_prec)?;

                let span = Span {
                    start: lhs.span().start,
                    end: rhs.span().end,
                    line: lhs.span().line,
                    col: lhs.span().col,
                };

                if is_assign {
                    if let Expr::Ident(name, _) = lhs {
                        let op = if tok.kind == TokenKind::Eq {
                            None
                        } else {
                            Some(kind)
                        };
                        lhs = Expr::Assign {
                            lhs: name,
                            op,
                            rhs: Box::new(rhs),
                            span,
                        };
                    } else {
                        return Err(format!(
                            "LHS of assignment must be an identifier at line {}, col {}",
                            tok.span.line, tok.span.col
                        ));
                    }
                } else {
                    lhs = Expr::BinOp(kind, Box::new(lhs), Box::new(rhs), span);
                }
            } else {
                break;
            }
        }

        Ok(lhs)
    }

    fn parse_primary(&mut self) -> Result<Expr, String> {
        let tok = self
            .peek()
            .ok_or_else(|| "Unexpected EOF".to_string())?
            .clone();

        match &tok.kind {
            TokenKind::Number(val) => {
                self.next_token();
                Ok(Expr::Number(*val, tok.span))
            }
            TokenKind::Ident(name) => {
                self.next_token();
                if self.check(&TokenKind::LParen) {
                    self.next_token(); // consume '('
                    let mut args = Vec::new();
                    if !self.check(&TokenKind::RParen) {
                        loop {
                            args.push(self.parse_expr(0)?);
                            if self.check(&TokenKind::Comma) {
                                self.next_token();
                            } else {
                                break;
                            }
                        }
                    }
                    let rparen = self.match_token(&TokenKind::RParen)?;
                    let span = Span {
                        start: tok.span.start,
                        end: rparen.span.end,
                        line: tok.span.line,
                        col: tok.span.col,
                    };
                    Ok(Expr::Call {
                        name: name.clone(),
                        args,
                        span,
                    })
                } else {
                    Ok(Expr::Ident(name.clone(), tok.span))
                }
            }
            TokenKind::LParen => {
                self.next_token();
                let expr = self.parse_expr(0)?;
                let rparen = self.match_token(&TokenKind::RParen)?;
                let mut span = expr.span();
                span.start = tok.span.start;
                span.end = rparen.span.end;
                let mut updated_expr = expr;
                updated_expr.set_span(span);
                Ok(updated_expr)
            }
            TokenKind::Plus => {
                self.next_token();
                self.parse_primary()
            }
            TokenKind::PlusPlus | TokenKind::MinusMinus => {
                // Prefix ++/-- desugars to an immediate ±1 assignment.
                let kind = if tok.kind == TokenKind::PlusPlus {
                    BinOpKind::Add
                } else {
                    BinOpKind::Sub
                };
                self.next_token();
                let rhs = self.parse_primary()?;
                match rhs {
                    Expr::Ident(name, name_span) => Ok(Expr::Assign {
                        lhs: name,
                        op: Some(kind),
                        rhs: Box::new(Expr::Number(1.0, tok.span)),
                        span: name_span,
                    }),
                    other => Err(format!(
                        "++/-- target must be an identifier, got {:?} at line {}",
                        other, tok.span.line
                    )),
                }
            }
            TokenKind::Minus | TokenKind::Bang => {
                self.next_token();
                let op = match tok.kind {
                    TokenKind::Minus => UnaryOpKind::Neg,
                    TokenKind::Bang => UnaryOpKind::Not,
                    _ => unreachable!(),
                };
                let rhs = self.parse_primary()?;
                let span = Span {
                    start: tok.span.start,
                    end: rhs.span().end,
                    line: tok.span.line,
                    col: tok.span.col,
                };
                Ok(Expr::UnaryOp(op, Box::new(rhs), span))
            }
            _ => Err(format!(
                "Unexpected token {:?} at line {}, col {}",
                tok.kind, tok.span.line, tok.span.col
            )),
        }
    }
}

pub fn transform(expr: Expr) -> Expr {
    match expr {
        Expr::Number(val, span) => Expr::Number(val, span),
        Expr::Ident(mut name, span) => {
            if name == "in" {
                name = "_in".to_string();
            }
            Expr::Ident(name, span)
        }
        Expr::BinOp(kind, lhs, rhs, span) => {
            let lhs = Box::new(transform(*lhs));
            let rhs = Box::new(transform(*rhs));
            if kind == BinOpKind::And {
                Expr::Call {
                    name: "float".to_string(),
                    args: vec![Expr::BinOp(
                        BinOpKind::And,
                        Box::new(Expr::BinOp(
                            BinOpKind::Ne,
                            lhs,
                            Box::new(Expr::Number(0.0, span.clone())),
                            span.clone(),
                        )),
                        Box::new(Expr::BinOp(
                            BinOpKind::Ne,
                            rhs,
                            Box::new(Expr::Number(0.0, span.clone())),
                            span.clone(),
                        )),
                        span.clone(),
                    )],
                    span: span.clone(),
                }
            } else if kind == BinOpKind::Or {
                Expr::Call {
                    name: "float".to_string(),
                    args: vec![Expr::BinOp(
                        BinOpKind::Or,
                        Box::new(Expr::BinOp(
                            BinOpKind::Ne,
                            lhs,
                            Box::new(Expr::Number(0.0, span.clone())),
                            span.clone(),
                        )),
                        Box::new(Expr::BinOp(
                            BinOpKind::Ne,
                            rhs,
                            Box::new(Expr::Number(0.0, span.clone())),
                            span.clone(),
                        )),
                        span.clone(),
                    )],
                    span: span.clone(),
                }
            } else {
                Expr::BinOp(kind, lhs, rhs, span)
            }
        }
        Expr::UnaryOp(kind, rhs, span) => {
            let rhs = Box::new(transform(*rhs));
            if kind == UnaryOpKind::Not {
                Expr::Call {
                    name: "float".to_string(),
                    args: vec![Expr::BinOp(
                        BinOpKind::Eq,
                        rhs,
                        Box::new(Expr::Number(0.0, span.clone())),
                        span.clone(),
                    )],
                    span: span.clone(),
                }
            } else {
                Expr::UnaryOp(kind, rhs, span)
            }
        }
        Expr::Call {
            mut name,
            mut args,
            span,
        } => {
            let lower_name = name.to_lowercase();
            if is_known_func(&lower_name) {
                name = lower_name;
            }

            if name == "pow" {
                name = "hlsl_pow".to_string();
            }
            if name == "if" {
                name = "hlsl_if".to_string();
            }
            if name == "int" {
                name = "hlsl_int".to_string();
            }

            if name == "log10" && args.len() == 1 {
                let x = transform(args.remove(0));
                return Expr::BinOp(
                    BinOpKind::Div,
                    Box::new(Expr::Call {
                        name: "log".to_string(),
                        args: vec![x],
                        span: span.clone(),
                    }),
                    Box::new(Expr::Call {
                        name: "log".to_string(),
                        args: vec![Expr::Number(10.0, span.clone())],
                        span: span.clone(),
                    }),
                    span,
                );
            }

            let args = args.into_iter().map(transform).collect();
            Expr::Call { name, args, span }
        }
        Expr::Assign {
            mut lhs,
            op,
            rhs,
            span,
        } => {
            if lhs == "in" {
                lhs = "_in".to_string();
            }
            let rhs = Box::new(transform(*rhs));
            Expr::Assign { lhs, op, rhs, span }
        }
        Expr::Sequence(exprs, span) => {
            let exprs = exprs.into_iter().map(transform).collect();
            Expr::Sequence(exprs, span)
        }
    }
}

fn is_known_func(name: &str) -> bool {
    matches!(
        name,
        "above"
            | "below"
            | "equal"
            | "if"
            | "bnot"
            | "bor"
            | "band"
            | "shr"
            | "shl"
            | "b2n"
            | "inv"
            | "sigmoid"
            | "sin"
            | "cos"
            | "tan"
            | "asin"
            | "acos"
            | "atan"
            | "pow"
            | "sqrt"
            | "abs"
            | "sign"
            | "min"
            | "max"
            | "trunc"
            | "fract"
            | "round"
            | "clamp"
            | "mix"
            | "log"
            | "log10"
            | "exp"
            | "rand"
            | "int"
    )
}

pub fn collect_idents(expr: &Expr, idents: &mut HashSet<String>) {
    match expr {
        Expr::Number(_, _) => {}
        Expr::Ident(name, _) => {
            if name == "in" {
                idents.insert("_in".to_string());
            } else {
                idents.insert(name.clone());
            }
        }
        Expr::BinOp(_, lhs, rhs, _) => {
            collect_idents(lhs, idents);
            collect_idents(rhs, idents);
        }
        Expr::UnaryOp(_, rhs, _) => {
            collect_idents(rhs, idents);
        }
        Expr::Call { args, .. } => {
            for arg in args {
                collect_idents(arg, idents);
            }
        }
        Expr::Assign { lhs, rhs, .. } => {
            if lhs == "in" {
                idents.insert("_in".to_string());
            } else {
                idents.insert(lhs.clone());
            }
            collect_idents(rhs, idents);
        }
        Expr::Sequence(exprs, _) => {
            for e in exprs {
                collect_idents(e, idents);
            }
        }
    }
}

pub fn parse_equations(eqs: &[String]) -> Vec<Node> {
    let mut nodes = Vec::new();
    for eq in eqs {
        let clean_eq = if let Some(comment_pos) = eq.find("//") {
            &eq[..comment_pos]
        } else {
            eq
        };
        let eq_rewritten = rewrite_buffer_expressions(clean_eq);

        let tokens = match tokenize(&eq_rewritten) {
            Ok(toks) => toks,
            Err(e) => {
                tracing::warn!("Failed to tokenize equation '{}': {}", clean_eq, e);
                continue;
            }
        };

        if tokens.is_empty() {
            continue;
        }

        let mut parser = Parser::new(tokens);
        let parsed = match parser.parse_expr_line() {
            Ok(expr) => expr,
            Err(e) => {
                tracing::warn!("Failed to parse equation '{}': {}", clean_eq, e);
                continue;
            }
        };

        let exprs = match parsed {
            Expr::Sequence(exprs, _) => exprs,
            other => vec![other],
        };

        for mut expr in exprs {
            expr = lowercase_all_idents(expr);
            let eval_str = expr.to_evalexpr_string();
            match evalexpr::build_operator_tree(&eval_str) {
                Ok(node) => nodes.push(node),
                Err(e) => {
                    tracing::warn!("Failed to build evalexpr tree for '{}': {}", eval_str, e);
                }
            }
        }
    }
    nodes
}

fn lowercase_all_idents(expr: Expr) -> Expr {
    match expr {
        Expr::Number(val, span) => Expr::Number(val, span),
        Expr::Ident(name, span) => Expr::Ident(name.to_lowercase(), span),
        Expr::BinOp(kind, lhs, rhs, span) => Expr::BinOp(
            kind,
            Box::new(lowercase_all_idents(*lhs)),
            Box::new(lowercase_all_idents(*rhs)),
            span,
        ),
        Expr::UnaryOp(kind, rhs, span) => {
            Expr::UnaryOp(kind, Box::new(lowercase_all_idents(*rhs)), span)
        }
        Expr::Call { name, args, span } => {
            let name = name.to_lowercase();
            let args = args.into_iter().map(lowercase_all_idents).collect();
            Expr::Call { name, args, span }
        }
        Expr::Assign { lhs, op, rhs, span } => {
            let lhs = lhs.to_lowercase();
            let rhs = Box::new(lowercase_all_idents(*rhs));
            Expr::Assign { lhs, op, rhs, span }
        }
        Expr::Sequence(exprs, span) => {
            let exprs = exprs.into_iter().map(lowercase_all_idents).collect();
            Expr::Sequence(exprs, span)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compound_megabuf_assign_expands_to_read_modify_write() {
        // `gmem(i) += v` must store through the GLOBAL buffer with the
        // combined value. The naive rewrite emitted `read_gmegabuf(i) += v`,
        // which routes the write to the per-instance buffer — silently
        // decoupling global accumulators (0009's Euler integrator).
        assert_eq!(
            rewrite_buffer_expressions("gmegabuf(3) += x;"),
            "assign_gmegabuf(3, read_gmegabuf(3) + (x));"
        );
        assert_eq!(
            rewrite_buffer_expressions("megabuf(3) -= x;"),
            "assign_megabuf(3, read_megabuf(3) - (x));"
        );
        // Plain assignment and comparisons are untouched.
        assert_eq!(
            rewrite_buffer_expressions("gmegabuf(3) = x;"),
            "assign_gmegabuf(3, x);"
        );
        assert_eq!(
            rewrite_buffer_expressions("if (megabuf(3) == x, y, z);"),
            "if (read_megabuf(3) == x, y, z);"
        );
    }

    #[test]
    fn megabuf_write_rhs_stops_at_newline() {
        // On joined multi-line sources the RHS must not glue onto following
        // lines (which produced malformed `assign_megabuf` calls spanning
        // statements).
        assert_eq!(
            rewrite_buffer_expressions("megabuf(5) = Q1 * 2.0\ngmegabuf(10) = 99.9"),
            "assign_megabuf(5, Q1 * 2.0)\nassign_gmegabuf(10, 99.9)"
        );
    }

    #[test]
    fn megabuf_write_multiline_rhs_with_comment_after_equals() {
        let src = "loop(ylen,\n  megabuf(i) = // scratch slot\n  dec_med * (gmegabuf(i) +\n  gmegabuf(j));\n  i = i + 1;\n);";
        let rewritten = rewrite_buffer_expressions(src);
        assert!(
            rewritten
                .contains("assign_megabuf(i, dec_med * (read_gmegabuf(i) +\n  read_gmegabuf(j)))"),
            "rewritten: {rewritten}"
        );
        let (prog, warnings) = nseel2::parse_block_tolerant(&rewritten);
        assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
        assert_eq!(prog.0.len(), 1);
    }

    #[test]
    fn megabuf_write_commented_out_before_next_assignment_still_drops() {
        let src = "megabuf(5) = // disabled\nx = 1;";
        let rewritten = rewrite_buffer_expressions(src);
        assert_eq!(rewritten, "0\nx = 1;");
    }
}

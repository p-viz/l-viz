//! Tokenizer for the GLSL subset used in fragment shaders.

/// A single lexed token. `pos` is the byte offset in the source.
#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    pub kind: TokKind,
    pub pos: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TokKind {
    /// `[A-Za-z_][A-Za-z0-9_]*`.
    Ident(String),
    /// Integer literal.
    Int(i64),
    /// Floating-point literal.
    Float(f64),
    /// A punctuator / operator symbol.
    Sym(Sym),
    /// End of input.
    End,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Sym {
    LParen,
    RParen,
    LBrace,
    RBrace,
    Semi,
    Comma,
    Period,
    Question,
    Colon,
    Eq,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    Amp,
    Pipe,
    Caret,
    Exclaim,
    Less,
    Greater,
    PlusEq,
    MinusEq,
    StarEq,
    SlashEq,
    PercentEq,
    AmpEq,
    PipeEq,
    CaretEq,
    ShiftLEq,
    ShiftREq,
    AmpAmp,
    PipePipe,
    CaretCaret,
    EqEq,
    NotEq,
    LessEq,
    GreaterEq,
    ShiftL,
    ShiftR,
    PlusPlus,
    MinusMinus,
    Tilde,
    LBracket,
    RBracket,
}

impl Sym {
    /// The literal source text of this punctuator.
    pub fn text(self) -> &'static str {
        match self {
            Sym::LParen => "(",
            Sym::RParen => ")",
            Sym::LBrace => "{",
            Sym::RBrace => "}",
            Sym::Semi => ";",
            Sym::Comma => ",",
            Sym::Period => ".",
            Sym::Question => "?",
            Sym::Colon => ":",
            Sym::Eq => "=",
            Sym::Plus => "+",
            Sym::Minus => "-",
            Sym::Star => "*",
            Sym::Slash => "/",
            Sym::Percent => "%",
            Sym::Amp => "&",
            Sym::Pipe => "|",
            Sym::Caret => "^",
            Sym::Exclaim => "!",
            Sym::Less => "<",
            Sym::Greater => ">",
            Sym::PlusEq => "+=",
            Sym::MinusEq => "-=",
            Sym::StarEq => "*=",
            Sym::SlashEq => "/=",
            Sym::PercentEq => "%=",
            Sym::AmpEq => "&=",
            Sym::PipeEq => "|=",
            Sym::CaretEq => "^=",
            Sym::ShiftLEq => "<<=",
            Sym::ShiftREq => ">>=",
            Sym::AmpAmp => "&&",
            Sym::PipePipe => "||",
            Sym::CaretCaret => "^^",
            Sym::EqEq => "==",
            Sym::NotEq => "!=",
            Sym::LessEq => "<=",
            Sym::GreaterEq => ">=",
            Sym::ShiftL => "<<",
            Sym::ShiftR => ">>",
            Sym::PlusPlus => "++",
            Sym::MinusMinus => "--",
            Sym::Tilde => "~",
            Sym::LBracket => "[",
            Sym::RBracket => "]",
        }
    }
}

/// Errors produced while lexing.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum LexError {
    #[error("unterminated block comment at offset {pos}")]
    UnterminatedComment { pos: usize },
    #[error("unexpected character `{c}` at offset {pos}")]
    Unexpected { pos: usize, c: char },
}

/// Lex `src` into a token stream, ending with `TokKind::End`.
pub fn lex(src: &str) -> Result<Vec<Token>, LexError> {
    let mut toks = Vec::new();
    let mut it = src.char_indices().peekable();

    while let Some(&(pos, c)) = it.peek() {
        match c {
            c if c.is_whitespace() => {
                it.next();
            }
            '/' => {
                // Block comment `/* ... */`.
                if let Some((_, '/')) = it.clone().nth(1) {
                    // Line comment `// ...`.
                    it.next();
                    it.next();
                    while let Some(&(_, c)) = it.peek() {
                        if c == '\n' {
                            break;
                        }
                        it.next();
                    }
                } else if let Some((_, '*')) = it.clone().nth(1) {
                    it.next();
                    it.next();
                    let mut closed = false;
                    while let Some(&(p, c)) = it.peek() {
                        it.next();
                        if c == '*' && it.peek().is_some_and(|&(_, c)| c == '/') {
                            it.next();
                            closed = true;
                            break;
                        }
                        let _ = p;
                    }
                    if !closed {
                        return Err(LexError::UnterminatedComment { pos });
                    }
                } else {
                    it.next();
                    toks.push(Token {
                        kind: TokKind::Sym(Sym::Slash),
                        pos,
                    });
                }
            }
            c if c.is_ascii_digit()
                || (c == '.' && it.clone().nth(1).is_some_and(|(_, d)| d.is_ascii_digit())) =>
            {
                let (kind, consumed) = lex_number(src, pos)?;
                for _ in 0..consumed {
                    it.next();
                }
                toks.push(Token { kind, pos });
            }
            c if c.is_ascii_alphabetic() || c == '_' => {
                let mut text = String::new();
                it.next();
                text.push(c);
                while let Some(&(_, c)) = it.peek() {
                    if c.is_ascii_alphanumeric() || c == '_' {
                        text.push(c);
                        it.next();
                    } else {
                        break;
                    }
                }
                toks.push(Token {
                    kind: TokKind::Ident(text),
                    pos,
                });
            }
            c => {
                it.next();
                let sym = match c {
                    '[' => Sym::LBracket,
                    ']' => Sym::RBracket,
                    '(' => Sym::LParen,
                    ')' => Sym::RParen,
                    '{' => Sym::LBrace,
                    '}' => Sym::RBrace,
                    ';' => Sym::Semi,
                    ',' => Sym::Comma,
                    '.' => Sym::Period,
                    '?' => Sym::Question,
                    ':' => Sym::Colon,
                    '=' => Sym::Eq,
                    '+' => Sym::Plus,
                    '-' => Sym::Minus,
                    '*' => Sym::Star,
                    '%' => Sym::Percent,
                    '&' => Sym::Amp,
                    '|' => Sym::Pipe,
                    '^' => Sym::Caret,
                    '~' => Sym::Tilde,
                    '!' => Sym::Exclaim,
                    '<' => Sym::Less,
                    '>' => Sym::Greater,
                    _ => return Err(LexError::Unexpected { pos, c }),
                };
                toks.push(Token {
                    kind: TokKind::Sym(sym),
                    pos,
                });
            }
        }
    }

    // Combine two-char operators (lexed as two single-char symbols) here,
    // matching on the tail so `=`/`<`/`>`/`&`/`|` are upgraded correctly.
    toks = combine_two_char_ops(toks);

    toks.push(Token {
        kind: TokKind::End,
        pos: src.len(),
    });
    Ok(toks)
}

fn combine_two_char_ops(toks: Vec<Token>) -> Vec<Token> {
    let mut out = Vec::with_capacity(toks.len());
    let mut iter = toks.into_iter().peekable();
    while let Some(tok) = iter.next() {
        let is_adjacent = iter.peek().is_some_and(|next| next.pos == tok.pos + 1);
        let upgraded = if is_adjacent {
            match tok.kind {
                TokKind::Sym(Sym::Eq) => match iter.peek().map(|t| &t.kind) {
                    Some(TokKind::Sym(Sym::Eq)) => {
                        iter.next();
                        Some(Sym::EqEq)
                    }
                    _ => None,
                },
                TokKind::Sym(Sym::Amp) => match iter.peek().map(|t| &t.kind) {
                    Some(TokKind::Sym(Sym::Amp)) => {
                        iter.next();
                        Some(Sym::AmpAmp)
                    }
                    Some(TokKind::Sym(Sym::Eq)) => {
                        iter.next();
                        Some(Sym::AmpEq)
                    }
                    _ => None,
                },
                TokKind::Sym(Sym::Pipe) => match iter.peek().map(|t| &t.kind) {
                    Some(TokKind::Sym(Sym::Pipe)) => {
                        iter.next();
                        Some(Sym::PipePipe)
                    }
                    Some(TokKind::Sym(Sym::Eq)) => {
                        iter.next();
                        Some(Sym::PipeEq)
                    }
                    _ => None,
                },
                TokKind::Sym(Sym::Caret) => match iter.peek().map(|t| &t.kind) {
                    Some(TokKind::Sym(Sym::Caret)) => {
                        iter.next();
                        Some(Sym::CaretCaret)
                    }
                    Some(TokKind::Sym(Sym::Eq)) => {
                        iter.next();
                        Some(Sym::CaretEq)
                    }
                    _ => None,
                },
                TokKind::Sym(Sym::Exclaim) => match iter.peek().map(|t| &t.kind) {
                    Some(TokKind::Sym(Sym::Eq)) => {
                        iter.next();
                        Some(Sym::NotEq)
                    }
                    _ => None,
                },
                TokKind::Sym(Sym::Less) => match iter.peek().map(|t| &t.kind) {
                    Some(TokKind::Sym(Sym::Eq)) => {
                        iter.next();
                        Some(Sym::LessEq)
                    }
                    Some(TokKind::Sym(Sym::Less)) => {
                        let second = iter.next().unwrap();
                        if iter.peek().is_some_and(|t| {
                            t.pos == second.pos + 1 && t.kind == TokKind::Sym(Sym::Eq)
                        }) {
                            iter.next();
                            Some(Sym::ShiftLEq)
                        } else {
                            Some(Sym::ShiftL)
                        }
                    }
                    _ => None,
                },
                TokKind::Sym(Sym::Greater) => match iter.peek().map(|t| &t.kind) {
                    Some(TokKind::Sym(Sym::Eq)) => {
                        iter.next();
                        Some(Sym::GreaterEq)
                    }
                    Some(TokKind::Sym(Sym::Greater)) => {
                        let second = iter.next().unwrap();
                        if iter.peek().is_some_and(|t| {
                            t.pos == second.pos + 1 && t.kind == TokKind::Sym(Sym::Eq)
                        }) {
                            iter.next();
                            Some(Sym::ShiftREq)
                        } else {
                            Some(Sym::ShiftR)
                        }
                    }
                    _ => None,
                },
                TokKind::Sym(Sym::Plus) => match iter.peek().map(|t| &t.kind) {
                    Some(TokKind::Sym(Sym::Eq)) => {
                        iter.next();
                        Some(Sym::PlusEq)
                    }
                    Some(TokKind::Sym(Sym::Plus)) => {
                        iter.next();
                        Some(Sym::PlusPlus)
                    }
                    _ => None,
                },
                TokKind::Sym(Sym::Minus) => match iter.peek().map(|t| &t.kind) {
                    Some(TokKind::Sym(Sym::Eq)) => {
                        iter.next();
                        Some(Sym::MinusEq)
                    }
                    Some(TokKind::Sym(Sym::Minus)) => {
                        iter.next();
                        Some(Sym::MinusMinus)
                    }
                    _ => None,
                },
                TokKind::Sym(Sym::Star) => match iter.peek().map(|t| &t.kind) {
                    Some(TokKind::Sym(Sym::Eq)) => {
                        iter.next();
                        Some(Sym::StarEq)
                    }
                    _ => None,
                },
                TokKind::Sym(Sym::Slash) => match iter.peek().map(|t| &t.kind) {
                    Some(TokKind::Sym(Sym::Eq)) => {
                        iter.next();
                        Some(Sym::SlashEq)
                    }
                    _ => None,
                },
                TokKind::Sym(Sym::Percent) => match iter.peek().map(|t| &t.kind) {
                    Some(TokKind::Sym(Sym::Eq)) => {
                        iter.next();
                        Some(Sym::PercentEq)
                    }
                    _ => None,
                },
                _ => None,
            }
        } else {
            None
        };

        match upgraded {
            Some(sym) => out.push(Token {
                kind: TokKind::Sym(sym),
                pos: tok.pos,
            }),
            None => out.push(tok),
        }
    }
    out
}

/// Lex a numeric literal starting at `pos`. Returns the token kind and the
/// number of characters consumed.
fn lex_number(src: &str, pos: usize) -> Result<(TokKind, usize), LexError> {
    let rest = &src[pos..];
    let bytes = rest.as_bytes();

    // Hexadecimal literal (`0x1F`, `0X8000u`).
    if bytes.len() >= 2
        && bytes[0] == b'0'
        && (bytes[1] == b'x' || bytes[1] == b'X')
        && bytes.get(2).is_some_and(|b| b.is_ascii_hexdigit())
    {
        let mut i = 2;
        while i < bytes.len() && bytes[i].is_ascii_hexdigit() {
            i += 1;
        }
        let hex_digits = &rest[2..i];
        // Consume optional integer suffix (`u`, `U`, `l`, `L`).
        while i < bytes.len() && matches!(bytes[i], b'u' | b'U' | b'l' | b'L') {
            i += 1;
        }
        let v = i64::from_str_radix(hex_digits, 16).map_err(|_| LexError::Unexpected {
            pos,
            c: rest.chars().next().unwrap_or('?'),
        })?;
        return Ok((TokKind::Int(v), i));
    }

    let mut i = 0;

    // Integer part.
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }

    let mut is_float = false;

    // Fractional part (`1.5`, and GLSL trailing-dot floats like `3.`).
    if i < bytes.len() && bytes[i] == b'.' {
        let mut j = i + 1;
        let mut has_digit = false;
        while j < bytes.len() && bytes[j].is_ascii_digit() {
            has_digit = true;
            j += 1;
        }
        // A trailing dot (`3.* f`, `2./RENDERSIZE`) is still a float in GLSL;
        // `NN..` is not.
        if has_digit || j == bytes.len() || !matches!(bytes[j], b'.') {
            i = j;
            is_float = true;
        }
    }

    // Exponent (`1e3`, `2.5e-2`).
    if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
        let mut j = i + 1;
        if j < bytes.len() && (bytes[j] == b'+' || bytes[j] == b'-') {
            j += 1;
        }
        let mut has_digit = false;
        while j < bytes.len() && bytes[j].is_ascii_digit() {
            has_digit = true;
            j += 1;
        }
        if has_digit {
            i = j;
            is_float = true;
        }
    }

    let num_text = &rest[..i];
    let mut consumed = i;

    // Check for float suffix `f` / `F` (e.g. `1.0f`, `2.f`, `3f`).
    if consumed < bytes.len() && (bytes[consumed] == b'f' || bytes[consumed] == b'F') {
        consumed += 1;
        is_float = true;
    } else if !is_float {
        // Integer suffixes: `u`, `U`, `l`, `L`, `ul`, `UL`, etc.
        while consumed < bytes.len() && matches!(bytes[consumed], b'u' | b'U' | b'l' | b'L') {
            consumed += 1;
        }
    }

    if is_float {
        let v: f64 = num_text.parse().map_err(|_| LexError::Unexpected {
            pos,
            c: rest.chars().next().unwrap_or('?'),
        })?;
        Ok((TokKind::Float(v), consumed))
    } else {
        let v: i64 = num_text.parse().map_err(|_| LexError::Unexpected {
            pos,
            c: rest.chars().next().unwrap_or('?'),
        })?;
        Ok((TokKind::Int(v), consumed))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lexes_numeric_suffixes_and_hex() {
        let toks = lex("float a = 1.0f; uint b = 100u; int c = 0x1F; float d = 2.F;").unwrap();
        assert_eq!(toks[3].kind, TokKind::Float(1.0));
        assert_eq!(toks[8].kind, TokKind::Int(100));
        assert_eq!(toks[13].kind, TokKind::Int(31));
        assert_eq!(toks[18].kind, TokKind::Float(2.0));
    }
}

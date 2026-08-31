//! Tokenizer for the MilkDrop subset of HLSL shader bodies.

/// A single lexed token. `pos` is the byte offset in the source.
#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    pub kind: TokKind,
    pub pos: usize,
}

impl Token {
    pub fn is_ident(&self, word: &str) -> bool {
        matches!(&self.kind, TokKind::Ident(s) if s == word)
    }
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
    AmpAmp,
    PipePipe,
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
        let upgraded = match tok.kind {
            TokKind::Sym(Sym::Eq) => match iter.peek() {
                Some(Token {
                    kind: TokKind::Sym(Sym::Eq),
                    ..
                }) => {
                    iter.next();
                    Some(Sym::EqEq)
                }
                Some(Token {
                    kind: TokKind::Sym(Sym::Amp),
                    ..
                }) => None,
                _ => None,
            },
            TokKind::Sym(Sym::Amp) => match iter.peek() {
                Some(Token {
                    kind: TokKind::Sym(Sym::Amp),
                    ..
                }) => {
                    iter.next();
                    Some(Sym::AmpAmp)
                }
                _ => None,
            },
            TokKind::Sym(Sym::Pipe) => match iter.peek() {
                Some(Token {
                    kind: TokKind::Sym(Sym::Pipe),
                    ..
                }) => {
                    iter.next();
                    Some(Sym::PipePipe)
                }
                _ => None,
            },
            TokKind::Sym(Sym::Exclaim) => match iter.peek() {
                Some(Token {
                    kind: TokKind::Sym(Sym::Eq),
                    ..
                }) => {
                    iter.next();
                    Some(Sym::NotEq)
                }
                _ => None,
            },
            TokKind::Sym(Sym::Less) => match iter.peek() {
                Some(Token {
                    kind: TokKind::Sym(Sym::Eq),
                    ..
                }) => {
                    iter.next();
                    Some(Sym::LessEq)
                }
                Some(Token {
                    kind: TokKind::Sym(Sym::Less),
                    ..
                }) => {
                    iter.next();
                    Some(Sym::ShiftL)
                }
                _ => None,
            },
            TokKind::Sym(Sym::Greater) => match iter.peek() {
                Some(Token {
                    kind: TokKind::Sym(Sym::Eq),
                    ..
                }) => {
                    iter.next();
                    Some(Sym::GreaterEq)
                }
                Some(Token {
                    kind: TokKind::Sym(Sym::Greater),
                    ..
                }) => {
                    iter.next();
                    Some(Sym::ShiftR)
                }
                _ => None,
            },
            TokKind::Sym(Sym::Plus) => match iter.peek() {
                Some(Token {
                    kind: TokKind::Sym(Sym::Eq),
                    ..
                }) => {
                    iter.next();
                    Some(Sym::PlusEq)
                }
                Some(Token {
                    kind: TokKind::Sym(Sym::Plus),
                    ..
                }) => {
                    iter.next();
                    Some(Sym::PlusPlus)
                }
                _ => None,
            },
            TokKind::Sym(Sym::Minus) => match iter.peek() {
                Some(Token {
                    kind: TokKind::Sym(Sym::Eq),
                    ..
                }) => {
                    iter.next();
                    Some(Sym::MinusEq)
                }
                Some(Token {
                    kind: TokKind::Sym(Sym::Minus),
                    ..
                }) => {
                    iter.next();
                    Some(Sym::MinusMinus)
                }
                _ => None,
            },
            TokKind::Sym(Sym::Star) => match iter.peek() {
                Some(Token {
                    kind: TokKind::Sym(Sym::Eq),
                    ..
                }) => {
                    iter.next();
                    Some(Sym::StarEq)
                }
                _ => None,
            },
            TokKind::Sym(Sym::Slash) => match iter.peek() {
                Some(Token {
                    kind: TokKind::Sym(Sym::Eq),
                    ..
                }) => {
                    iter.next();
                    Some(Sym::SlashEq)
                }
                _ => None,
            },
            TokKind::Sym(Sym::Percent) => match iter.peek() {
                Some(Token {
                    kind: TokKind::Sym(Sym::Eq),
                    ..
                }) => {
                    iter.next();
                    Some(Sym::PercentEq)
                }
                _ => None,
            },
            _ => None,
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
    let mut i = 0;

    // Integer part.
    while i < bytes.len() && bytes[i].is_ascii_digit() {
        i += 1;
    }

    let mut is_float = false;

    // Fractional part (`.5` handled by the caller, `1.5` here). A TRAILING
    // dot with no digits (`0.`, `7.` — common in community presets) is also a
    // float literal: refusing it would lex `0.+x` as member access on an
    // integer and fail with "expected field".
    if i < bytes.len() && bytes[i] == b'.' {
        let mut j = i + 1;
        let mut has_digit = false;
        while j < bytes.len() && bytes[j].is_ascii_digit() {
            has_digit = true;
            j += 1;
        }
        if has_digit {
            i = j;
            is_float = true;
        } else if i + 1 < bytes.len()
            && (bytes[i + 1].is_ascii_alphabetic() || bytes[i + 1] == b'_')
        {
            // `0.x`-shaped: the dot starts an identifier-ish continuation that
            // is never valid HLSL member syntax on a literal — leave it.
        } else {
            i += 1;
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

    let text = &rest[..i];
    let consumed = i;
    if is_float {
        let v: f64 = text.parse().map_err(|_| LexError::Unexpected {
            pos,
            c: text.chars().next().unwrap_or('?'),
        })?;
        Ok((TokKind::Float(v), consumed))
    } else {
        let v: i64 = text.parse().map_err(|_| LexError::Unexpected {
            pos,
            c: text.chars().next().unwrap_or('?'),
        })?;
        Ok((TokKind::Int(v), consumed))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(src: &str) -> Vec<TokKind> {
        let mut toks: Vec<TokKind> = lex(src).unwrap().into_iter().map(|t| t.kind).collect();
        if matches!(toks.last(), Some(TokKind::End)) {
            toks.pop();
        }
        toks
    }

    #[test]
    fn lexes_math_expression() {
        assert_eq!(
            kinds("ret = tex2D(sampler_fw_noise_lq, uv).xyz;"),
            vec![
                TokKind::Ident("ret".into()),
                TokKind::Sym(Sym::Eq),
                TokKind::Ident("tex2D".into()),
                TokKind::Sym(Sym::LParen),
                TokKind::Ident("sampler_fw_noise_lq".into()),
                TokKind::Sym(Sym::Comma),
                TokKind::Ident("uv".into()),
                TokKind::Sym(Sym::RParen),
                TokKind::Sym(Sym::Period),
                TokKind::Ident("xyz".into()),
                TokKind::Sym(Sym::Semi),
            ]
        );
    }

    #[test]
    fn lexes_numbers() {
        assert_eq!(
            kinds("1 1.5 .5 2e3 2.5e-2"),
            vec![
                TokKind::Int(1),
                TokKind::Float(1.5),
                TokKind::Float(0.5),
                TokKind::Float(2000.0),
                TokKind::Float(0.025),
            ]
        );
    }

    #[test]
    fn lexes_two_char_ops() {
        assert_eq!(
            kinds(
                "a += 1; b == 2; c != 3; d <= 4; e >= 5; f && g; h || i; a -= 2; a *= 3; a /= 4; a %= 5; a << 1; a >> 2;"
            ),
            vec![
                TokKind::Ident("a".into()),
                TokKind::Sym(Sym::PlusEq),
                TokKind::Int(1),
                TokKind::Sym(Sym::Semi),
                TokKind::Ident("b".into()),
                TokKind::Sym(Sym::EqEq),
                TokKind::Int(2),
                TokKind::Sym(Sym::Semi),
                TokKind::Ident("c".into()),
                TokKind::Sym(Sym::NotEq),
                TokKind::Int(3),
                TokKind::Sym(Sym::Semi),
                TokKind::Ident("d".into()),
                TokKind::Sym(Sym::LessEq),
                TokKind::Int(4),
                TokKind::Sym(Sym::Semi),
                TokKind::Ident("e".into()),
                TokKind::Sym(Sym::GreaterEq),
                TokKind::Int(5),
                TokKind::Sym(Sym::Semi),
                TokKind::Ident("f".into()),
                TokKind::Sym(Sym::AmpAmp),
                TokKind::Ident("g".into()),
                TokKind::Sym(Sym::Semi),
                TokKind::Ident("h".into()),
                TokKind::Sym(Sym::PipePipe),
                TokKind::Ident("i".into()),
                TokKind::Sym(Sym::Semi),
                TokKind::Ident("a".into()),
                TokKind::Sym(Sym::MinusEq),
                TokKind::Int(2),
                TokKind::Sym(Sym::Semi),
                TokKind::Ident("a".into()),
                TokKind::Sym(Sym::StarEq),
                TokKind::Int(3),
                TokKind::Sym(Sym::Semi),
                TokKind::Ident("a".into()),
                TokKind::Sym(Sym::SlashEq),
                TokKind::Int(4),
                TokKind::Sym(Sym::Semi),
                TokKind::Ident("a".into()),
                TokKind::Sym(Sym::PercentEq),
                TokKind::Int(5),
                TokKind::Sym(Sym::Semi),
                TokKind::Ident("a".into()),
                TokKind::Sym(Sym::ShiftL),
                TokKind::Int(1),
                TokKind::Sym(Sym::Semi),
                TokKind::Ident("a".into()),
                TokKind::Sym(Sym::ShiftR),
                TokKind::Int(2),
                TokKind::Sym(Sym::Semi),
            ]
        );
    }

    #[test]
    fn skips_comments() {
        assert_eq!(
            kinds("a // line\n/* block */ b /* unterminated-invalid? no */ c"),
            vec![
                TokKind::Ident("a".into()),
                TokKind::Ident("b".into()),
                TokKind::Ident("c".into()),
            ]
        );
    }
}

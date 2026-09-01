//! Mid-level token types and the lexer for NS-EEL2 expressions.

use std::fmt;

/// Error raised while lexing a source string.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LexError {
    /// Byte offset into the source where the problem was detected.
    pub pos: usize,
    /// Human-readable description.
    pub message: String,
}

impl fmt::Display for LexError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} at byte {}", self.message, self.pos)
    }
}

impl std::error::Error for LexError {}

/// A single lexical token.
#[derive(Debug, Clone, PartialEq)]
pub enum Tok {
    /// Floating-point literal (NS-EEL2 numbers are all `f64`-backed).
    Num(f64),
    /// Identifier / variable name / function name.
    Ident(String),
    // Assignment.
    Assign,
    PlusEq,
    MinusEq,
    StarEq,
    SlashEq,
    PercentEq,
    PlusPlus,
    MinusMinus,
    // Arithmetic.
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    // Bitwise.
    Pipe,
    Amp,
    Caret,
    Tilde,
    // Logical NOT (also used in `!=`).
    Bang,
    // Relational.
    Lt,
    LtEq,
    Gt,
    GtEq,
    // Equality.
    EqEq,
    BangEq,
    // Boolean.
    AmpAmp,
    PipePipe,
    // Structural.
    Semi,
    Comma,
    LParen,
    RParen,
    LBracket,
    RBracket,
}

/// Hand-written lexer over a byte slice.
pub struct Lexer<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> Lexer<'a> {
    pub fn new(src: &'a str) -> Self {
        Self {
            src: src.as_bytes(),
            pos: 0,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn peek2(&self) -> Option<u8> {
        self.src.get(self.pos + 1).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let b = self.peek();
        if b.is_some() {
            self.pos += 1;
        }
        b
    }

    /// Skip whitespace and `//` / `/* */` comments.
    fn skip_trivia(&mut self) -> Result<(), LexError> {
        loop {
            match self.peek() {
                Some(b' ') | Some(b'\t') | Some(b'\r') | Some(b'\n') => {
                    self.bump();
                }
                Some(b'/') if self.peek2() == Some(b'/') => {
                    while let Some(b) = self.peek() {
                        if b == b'\n' {
                            break;
                        }
                        self.bump();
                    }
                }
                Some(b'/') if self.peek2() == Some(b'*') => {
                    self.bump();
                    self.bump();
                    loop {
                        match self.peek() {
                            None => {
                                return Err(LexError {
                                    pos: self.pos,
                                    message: "unterminated block comment".into(),
                                });
                            }
                            Some(b'*') if self.peek2() == Some(b'/') => {
                                self.bump();
                                self.bump();
                                break;
                            }
                            _ => {
                                self.bump();
                            }
                        }
                    }
                }
                _ => return Ok(()),
            }
        }
    }

    fn lex_number(&mut self) -> f64 {
        let start = self.pos;
        while self.peek().is_some_and(|b| b.is_ascii_digit()) {
            self.bump();
        }
        if self.peek() == Some(b'.') {
            self.bump();
            while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                self.bump();
            }
        }
        if matches!(self.peek(), Some(b'e') | Some(b'E')) {
            self.bump();
            if matches!(self.peek(), Some(b'+') | Some(b'-')) {
                self.bump();
            }
            while self.peek().is_some_and(|b| b.is_ascii_digit()) {
                self.bump();
            }
        }
        let text = std::str::from_utf8(&self.src[start..self.pos]).expect("lexed ascii number");
        text.parse::<f64>().expect("validated numeric literal")
    }

    fn lex_ident(&mut self) -> String {
        let start = self.pos;
        // `$` is part of the identifier charset so the legacy `$pi`-style
        // constants lex as one token.
        while self
            .peek()
            .is_some_and(|c| c.is_ascii_alphanumeric() || c == b'_' || c == b'$')
        {
            self.bump();
        }
        // Identifiers are LOWERCASED here: EEL is case-insensitive and the
        // MilkDrop equation engine seeds/reads every variable in lowercase.
        String::from_utf8_lossy(&self.src[start..self.pos])
            .into_owned()
            .to_lowercase()
    }
    /// Emit the next token, or `None` at end of input.
    pub fn next_token(&mut self) -> Result<Option<(Tok, usize)>, LexError> {
        self.skip_trivia()?;
        let Some(b) = self.peek() else {
            return Ok(None);
        };

        let pos = self.pos;
        let tok = match b {
            b'0'..=b'9' => Tok::Num(self.lex_number()),
            b'.' if self.peek2().is_some_and(|c| c.is_ascii_digit()) => Tok::Num(self.lex_number()),
            b'.' if self.peek2() == Some(b'-') => {
                self.bump();
                self.bump();
                let start = self.pos;
                while self.peek().is_some_and(|c| c.is_ascii_digit()) {
                    self.bump();
                }
                let count = self.pos - start;
                if count > 0 {
                    let text =
                        std::str::from_utf8(&self.src[start..self.pos]).expect("ascii digits");
                    let val: f64 = text.parse().unwrap_or(0.0);
                    Tok::Num(-val / 10f64.powi(count as i32))
                } else {
                    return Err(LexError {
                        pos,
                        message: "unexpected character `.`".into(),
                    });
                }
            }
            // `$name` is the legacy EEL constant spelling ($pi / $e / $phi).
            b'A'..=b'Z' | b'a'..=b'z' | b'_' | b'$' => Tok::Ident(self.lex_ident()),
            b'=' if self.peek2() == Some(b'=') => {
                self.bump();
                self.bump();
                Tok::EqEq
            }
            b'=' => {
                self.bump();
                Tok::Assign
            }
            b'+' if self.peek2() == Some(b'=') => {
                self.bump();
                self.bump();
                Tok::PlusEq
            }
            b'+' if self.peek2() == Some(b'+') => {
                self.bump();
                self.bump();
                Tok::PlusPlus
            }
            b'+' => {
                self.bump();
                Tok::Plus
            }
            b'-' if self.peek2() == Some(b'=') => {
                self.bump();
                self.bump();
                Tok::MinusEq
            }
            b'-' if self.peek2() == Some(b'-') => {
                self.bump();
                self.bump();
                Tok::MinusMinus
            }
            b'-' => {
                self.bump();
                Tok::Minus
            }
            b'*' if self.peek2() == Some(b'=') => {
                self.bump();
                self.bump();
                Tok::StarEq
            }
            b'*' => {
                self.bump();
                Tok::Star
            }
            b'/' if self.peek2() == Some(b'=') => {
                self.bump();
                self.bump();
                Tok::SlashEq
            }
            b'/' => {
                self.bump();
                Tok::Slash
            }
            b'%' if self.peek2() == Some(b'=') => {
                self.bump();
                self.bump();
                Tok::PercentEq
            }
            b'%' => {
                self.bump();
                Tok::Percent
            }
            b'|' if self.peek2() == Some(b'|') => {
                self.bump();
                self.bump();
                Tok::PipePipe
            }
            b'|' => {
                self.bump();
                Tok::Pipe
            }
            b'&' if self.peek2() == Some(b'&') => {
                self.bump();
                self.bump();
                Tok::AmpAmp
            }
            b'&' => {
                self.bump();
                Tok::Amp
            }
            b'^' => {
                self.bump();
                Tok::Caret
            }
            b'~' => {
                self.bump();
                Tok::Tilde
            }
            b'!' if self.peek2() == Some(b'=') => {
                self.bump();
                self.bump();
                Tok::BangEq
            }
            b'!' => {
                self.bump();
                Tok::Bang
            }
            b'<' if self.peek2() == Some(b'=') => {
                self.bump();
                self.bump();
                Tok::LtEq
            }
            b'<' => {
                self.bump();
                Tok::Lt
            }
            b'>' if self.peek2() == Some(b'=') => {
                self.bump();
                self.bump();
                Tok::GtEq
            }
            b'>' => {
                self.bump();
                Tok::Gt
            }
            b';' => {
                self.bump();
                Tok::Semi
            }
            b',' => {
                self.bump();
                Tok::Comma
            }
            b'(' => {
                self.bump();
                Tok::LParen
            }
            b')' => {
                self.bump();
                Tok::RParen
            }
            b'[' => {
                self.bump();
                Tok::LBracket
            }
            b']' => {
                self.bump();
                Tok::RBracket
            }
            other => {
                return Err(LexError {
                    pos,
                    message: format!("unexpected character `{}`", other as char),
                });
            }
        };
        Ok(Some((tok, pos)))
    }
}

/// Tokenize an entire source string, yielding all tokens in order.
pub fn tokenize(src: &str) -> Result<Vec<(Tok, usize)>, LexError> {
    let mut lexer = Lexer::new(src);
    let mut out = Vec::new();
    while let Some(tok) = lexer.next_token()? {
        out.push(tok);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn kinds(src: &str) -> Vec<Tok> {
        tokenize(src).unwrap().into_iter().map(|(t, _)| t).collect()
    }

    #[test]
    fn lexes_numbers_and_operators() {
        assert_eq!(
            kinds("0.7+0.4*sin(3*time);"),
            vec![
                Tok::Num(0.7),
                Tok::Plus,
                Tok::Num(0.4),
                Tok::Star,
                Tok::Ident("sin".into()),
                Tok::LParen,
                Tok::Num(3.0),
                Tok::Star,
                Tok::Ident("time".into()),
                Tok::RParen,
                Tok::Semi,
            ]
        );
    }

    #[test]
    fn lexes_maximal_munch_operators() {
        // `&&`, `==`, `<=` must win over single chars.
        assert_eq!(
            kinds("a && b == 1 <= 2"),
            vec![
                Tok::Ident("a".into()),
                Tok::AmpAmp,
                Tok::Ident("b".into()),
                Tok::EqEq,
                Tok::Num(1.0),
                Tok::LtEq,
                Tok::Num(2.0),
            ]
        );
    }

    #[test]
    fn skips_comments_and_newlines() {
        assert_eq!(
            kinds("ib_r=0.7+0.4*   // trailing\n sin(3*time);"),
            vec![
                Tok::Ident("ib_r".into()),
                Tok::Assign,
                Tok::Num(0.7),
                Tok::Plus,
                Tok::Num(0.4),
                Tok::Star,
                Tok::Ident("sin".into()),
                Tok::LParen,
                Tok::Num(3.0),
                Tok::Star,
                Tok::Ident("time".into()),
                Tok::RParen,
                Tok::Semi,
            ]
        );
    }

    #[test]
    fn lexes_leading_dot_number() {
        assert_eq!(kinds(".5"), vec![Tok::Num(0.5)]);
    }
}

//! Recursive-descent parser for NS-EEL2.
//!
//! Grammar (C-like precedence, `=` right-associative and lowest):
//!
//! ```text
//! program  := stmt*
//! stmt     := expr ';'
//! expr     := assign
//! assign   := or ('=' assign)?          // LHS must be an identifier
//! or       := and  ('||' and)*
//! and      := bor  ('&&' bor)*
//! bor      := band ('|' band)*
//! band     := eq   ('&' eq)*
//! eq       := rel  (('=='|'!=') rel)*
//! rel      := add  (('<'|'<='|'>'|'>=') add)*
//! add      := mul  (('+'|'-') mul)*
//! mul      := unary (('*'|'/'|'%') unary)*
//! unary    := ('-'|'!') unary | primary
//! primary  := Num | Ident | Ident '(' args ')' | '(' expr ')'
//! args     := expr (',' expr)*
//! ```

use crate::ast::{BinOp, Expr, Program, Stmt, UnOp};
use crate::token::{Tok, tokenize};

/// An error produced while parsing a token stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
    /// Byte offset in the original source.
    pub pos: usize,
    /// Human-readable message.
    pub message: String,
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} at byte {}", self.message, self.pos)
    }
}

impl std::error::Error for ParseError {}

struct Parser {
    toks: Vec<(Tok, usize)>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos).map(|(t, _)| t)
    }

    fn peek_pos(&self) -> usize {
        self.toks.get(self.pos).map(|(_, p)| *p).unwrap_or(0)
    }

    fn bump(&mut self) -> Option<Tok> {
        let tok = self.toks.get(self.pos).map(|(t, _)| t.clone());
        if tok.is_some() {
            self.pos += 1;
        }
        tok
    }

    fn eat(&mut self, expected: &Tok) -> bool {
        if self.peek() == Some(expected) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn error(&self, message: impl Into<String>) -> ParseError {
        ParseError {
            pos: self.peek_pos(),
            message: message.into(),
        }
    }

    // ---- statement / expression entry points ----

    fn program(&mut self) -> Result<Program, ParseError> {
        let mut stmts = Vec::new();
        loop {
            // Skip empty statements (`;;`).
            while self.eat(&Tok::Semi) {}
            if self.peek().is_none() {
                break;
            }
            let stmt = if self.peek() == Some(&Tok::Ident("loop".into())) {
                self.loop_stmt()?
            } else {
                let expr = self.assign()?;
                Stmt::Expr(expr)
            };
            stmts.push(stmt);
            // A trailing `;` is idiomatic but not required: NS-EEL2 also
            // separates statements by newlines. Swallow any number of `;`.
            while self.eat(&Tok::Semi) {}
        }
        Ok(Program(stmts))
    }

    /// `loop (count, stmt; stmt; ...) ;`
    fn loop_stmt(&mut self) -> Result<Stmt, ParseError> {
        self.bump(); // `loop`
        if !self.eat(&Tok::LParen) {
            return Err(self.error("expected `(` after `loop`"));
        }
        let count = self.assign()?;
        if !self.eat(&Tok::Comma) {
            return Err(self.error("expected `,` after loop count"));
        }
        let mut body = Vec::new();
        while self.peek() != Some(&Tok::RParen) {
            let e = self.assign()?;
            body.push(Stmt::Expr(e));
            while self.eat(&Tok::Semi) {}
        }
        self.eat(&Tok::RParen);
        Ok(Stmt::Loop { count, body })
    }

    fn assign(&mut self) -> Result<Expr, ParseError> {
        let lhs = self.or()?;
        let compound_op = if self.eat(&Tok::Assign) {
            None
        } else if self.eat(&Tok::PlusEq) {
            Some(BinOp::Add)
        } else if self.eat(&Tok::MinusEq) {
            Some(BinOp::Sub)
        } else if self.eat(&Tok::StarEq) {
            Some(BinOp::Mul)
        } else if self.eat(&Tok::SlashEq) {
            Some(BinOp::Div)
        } else if self.eat(&Tok::PercentEq) {
            Some(BinOp::Mod)
        } else {
            return Ok(lhs);
        };

        match lhs {
            Expr::Call(name, mut args) => {
                let index = if args.len() == 1 {
                    args.remove(0)
                } else {
                    return Err(self.error("megabuf takes a single index"));
                };
                let mut value = self.assign()?;
                if let Some(op) = compound_op {
                    value = Expr::Binary(
                        op,
                        Box::new(Expr::Call(name.clone(), vec![index.clone()])),
                        Box::new(value),
                    );
                }
                Ok(Expr::MegabufWrite {
                    buffer: name,
                    index: Box::new(index),
                    value: Box::new(value),
                })
            }
            Expr::Var(name) => {
                let mut rhs = self.assign()?;
                if let Some(op) = compound_op {
                    rhs = Expr::Binary(op, Box::new(Expr::Var(name.clone())), Box::new(rhs));
                }
                Ok(Expr::Assign(name, Box::new(rhs)))
            }
            _ => Err(self.error("assignment target must be a variable")),
        }
    }

    fn or(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.and()?;
        while self.eat(&Tok::PipePipe) {
            let rhs = self.and()?;
            lhs = Expr::Binary(BinOp::BoolOr, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn and(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.bor()?;
        while self.eat(&Tok::AmpAmp) {
            let rhs = self.bor()?;
            lhs = Expr::Binary(BinOp::BoolAnd, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn bor(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.bxor()?;
        while self.eat(&Tok::Pipe) {
            let rhs = self.bxor()?;
            lhs = Expr::Binary(BinOp::BitOr, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn bxor(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.band()?;
        while self.eat(&Tok::Caret) {
            let rhs = self.band()?;
            lhs = Expr::Binary(BinOp::BitXor, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn band(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.eq()?;
        while self.eat(&Tok::Amp) {
            let rhs = self.eq()?;
            lhs = Expr::Binary(BinOp::BitAnd, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn eq(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.rel()?;
        loop {
            let op = if self.eat(&Tok::EqEq) {
                BinOp::Eq
            } else if self.eat(&Tok::BangEq) {
                BinOp::Ne
            } else {
                break;
            };
            let rhs = self.rel()?;
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn rel(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.add()?;
        loop {
            let op = if self.eat(&Tok::Lt) {
                BinOp::Lt
            } else if self.eat(&Tok::LtEq) {
                BinOp::LtEq
            } else if self.eat(&Tok::Gt) {
                BinOp::Gt
            } else if self.eat(&Tok::GtEq) {
                BinOp::GtEq
            } else {
                break;
            };
            let rhs = self.add()?;
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn add(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.mul()?;
        loop {
            let op = if self.eat(&Tok::Plus) {
                BinOp::Add
            } else if self.eat(&Tok::Minus) {
                BinOp::Sub
            } else {
                break;
            };
            let rhs = self.mul()?;
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn mul(&mut self) -> Result<Expr, ParseError> {
        let mut lhs = self.unary()?;
        loop {
            let op = if self.eat(&Tok::Star) {
                BinOp::Mul
            } else if self.eat(&Tok::Slash) {
                BinOp::Div
            } else if self.eat(&Tok::Percent) {
                BinOp::Mod
            } else {
                break;
            };
            let rhs = self.unary()?;
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(rhs));
        }
        Ok(lhs)
    }

    fn unary(&mut self) -> Result<Expr, ParseError> {
        if self.eat(&Tok::Plus) {
            // Unary `+` is a numeric identity (`*+.5`, `-+x`, `+.2`).
            return self.unary();
        }
        if self.eat(&Tok::Minus) {
            let inner = self.unary()?;
            return Ok(Expr::Unary(UnOp::Neg, Box::new(inner)));
        }
        if self.eat(&Tok::Bang) {
            let inner = self.unary()?;
            return Ok(Expr::Unary(UnOp::Not, Box::new(inner)));
        }
        if self.eat(&Tok::Tilde) {
            let inner = self.unary()?;
            return Ok(Expr::Unary(UnOp::BitNot, Box::new(inner)));
        }
        if self.eat(&Tok::PlusPlus) {
            let inner = self.primary()?;
            if let Expr::Var(name) = inner {
                return Ok(Expr::Assign(
                    name.clone(),
                    Box::new(Expr::Binary(
                        BinOp::Add,
                        Box::new(Expr::Var(name)),
                        Box::new(Expr::Num(1.0)),
                    )),
                ));
            }
        }
        if self.eat(&Tok::MinusMinus) {
            let inner = self.primary()?;
            if let Expr::Var(name) = inner {
                return Ok(Expr::Assign(
                    name.clone(),
                    Box::new(Expr::Binary(
                        BinOp::Sub,
                        Box::new(Expr::Var(name)),
                        Box::new(Expr::Num(1.0)),
                    )),
                ));
            }
        }
        self.postfix()
    }

    fn postfix(&mut self) -> Result<Expr, ParseError> {
        let mut expr = self.primary()?;
        loop {
            if self.eat(&Tok::PlusPlus) {
                if let Expr::Var(name) = &expr {
                    expr = Expr::Assign(
                        name.clone(),
                        Box::new(Expr::Binary(
                            BinOp::Add,
                            Box::new(Expr::Var(name.clone())),
                            Box::new(Expr::Num(1.0)),
                        )),
                    );
                }
            } else if self.eat(&Tok::MinusMinus) {
                if let Expr::Var(name) = &expr {
                    expr = Expr::Assign(
                        name.clone(),
                        Box::new(Expr::Binary(
                            BinOp::Sub,
                            Box::new(Expr::Var(name.clone())),
                            Box::new(Expr::Num(1.0)),
                        )),
                    );
                }
            } else {
                break;
            }
        }
        Ok(expr)
    }

    fn primary(&mut self) -> Result<Expr, ParseError> {
        match self.bump() {
            Some(Tok::Num(n)) => Ok(Expr::Num(n)),
            Some(Tok::Ident(name)) => {
                if self.eat(&Tok::LParen) {
                    let args = self.args()?;
                    if !self.eat(&Tok::RParen) {
                        return Err(self.error("expected `)` after function arguments"));
                    }
                    Ok(Expr::Call(name, args))
                } else if self.eat(&Tok::LBracket) {
                    let index = self.assign()?;
                    if !self.eat(&Tok::RBracket) {
                        return Err(self.error("expected `]` after index expression"));
                    }
                    Ok(Expr::Call(name, vec![index]))
                } else {
                    Ok(Expr::Var(name))
                }
            }
            Some(Tok::LParen) => {
                let inner = self.assign()?;
                if !self.eat(&Tok::RParen) {
                    return Err(self.error("expected `)` after parenthesized expression"));
                }
                Ok(inner)
            }
            Some(other) => Err(self.error(format!("unexpected token `{other:?}`"))),
            None => Err(self.error("unexpected end of input")),
        }
    }

    fn args(&mut self) -> Result<Vec<Expr>, ParseError> {
        // Do NOT consume the closing `)` here: `primary` eats it so callers can
        // distinguish zero-arg calls (`f()`) from open parens.
        if self.peek() == Some(&Tok::RParen) {
            return Ok(Vec::new());
        }
        let mut args = vec![self.arg()?];
        loop {
            // Arguments are separated by `,`. A run of `,` is tolerated
            // (empty argument degrades to nothing rather than an error).
            let mut advanced = false;
            while self.eat(&Tok::Comma) {
                advanced = true;
            }
            if !advanced || self.peek() == Some(&Tok::RParen) {
                break;
            }
            args.push(self.arg()?);
        }
        Ok(args)
    }

    /// One call argument. Semicolons sequence statements WITHIN the argument:
    /// `if (cond, a; b, c)` parses as `if(cond, Block[a, b], c)` — the EEL
    /// idiom for multi-statement branches (projectM-eval parity). Runs of
    /// `;;` between statements are tolerated exactly like at program level
    /// (community presets emit them after statement-block tails: `...;;
    /// ,0)`).
    fn arg(&mut self) -> Result<Expr, ParseError> {
        let mut items = vec![self.assign()?];
        loop {
            let mut ate_semi = false;
            while self.eat(&Tok::Semi) {
                ate_semi = true;
            }
            if !ate_semi || matches!(self.peek(), Some(Tok::RParen) | Some(Tok::Comma)) {
                break;
            }
            items.push(self.assign()?);
        }
        if items.len() == 1 {
            Ok(items.pop().expect("checked len"))
        } else {
            Ok(Expr::Block(items))
        }
    }
}

/// Parse an NS-EEL2 program from raw source text.
pub fn parse(src: &str) -> Result<Program, ParseError> {
    let toks = tokenize(src).map_err(|e| ParseError {
        pos: e.pos,
        message: e.message,
    })?;
    let mut parser = Parser { toks, pos: 0 };
    parser.program()
}

fn is_leading_continuation_op(bytes: &[u8]) -> bool {
    let mut j = 0;
    while j < bytes.len() {
        match bytes[j] {
            b' ' | b'\t' | b'\r' | b'\n' => j += 1,
            b'/' if bytes.get(j + 1) == Some(&b'/') => {
                j += 2;
                while j < bytes.len() && bytes[j] != b'\n' {
                    j += 1;
                }
            }
            b'/' if bytes.get(j + 1) == Some(&b'*') => {
                j += 2;
                while j + 1 < bytes.len() && !(bytes[j] == b'*' && bytes[j + 1] == b'/') {
                    j += 1;
                }
                j = (j + 2).min(bytes.len());
            }
            _ => break,
        }
    }
    if j >= bytes.len() {
        return false;
    }
    match bytes[j] {
        b'*' | b'%' | b'^' | b',' | b'&' | b'|' | b'=' | b'<' | b'>' => true,
        b'/' => bytes.get(j + 1) != Some(&b'/') && bytes.get(j + 1) != Some(&b'*'),
        _ => false,
    }
}

/// Split `src` into top-level statement fragments at `;` and newlines,
/// tracking nesting depth, continuation operators across newlines, and skipping
/// `//` / `/* */` comments (a separator inside a comment or any open `(`/`[`
/// does not split).
fn split_top_level_statements(src: &str) -> Vec<&str> {
    let bytes = src.as_bytes();
    let mut frags = Vec::new();
    let mut start = 0usize;
    let mut depth: i32 = 0;
    let mut i = 0usize;
    let mut prev_char: Option<u8> = None;
    let mut prev_prev_char: Option<u8> = None;

    while i < bytes.len() {
        match bytes[i] {
            b'(' | b'[' => {
                depth += 1;
                prev_prev_char = prev_char;
                prev_char = Some(bytes[i]);
                i += 1;
            }
            b')' | b']' => {
                depth -= 1;
                prev_prev_char = prev_char;
                prev_char = Some(bytes[i]);
                i += 1;
            }
            b'/' if bytes.get(i + 1) == Some(&b'/') => {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            b'/' if bytes.get(i + 1) == Some(&b'*') => {
                i += 2;
                while i + 1 < bytes.len() && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                    i += 1;
                }
                i = (i + 2).min(bytes.len());
            }
            b';' if depth == 0 => {
                frags.push(&src[start..i]);
                start = i + 1;
                i += 1;
                prev_char = None;
                prev_prev_char = None;
            }
            b'\n' if depth == 0 => {
                let is_trailing = match prev_char {
                    Some(
                        b'*' | b'/' | b'%' | b'^' | b'=' | b'<' | b'>' | b'!' | b',' | b'~' | b'&'
                        | b'|',
                    ) => true,
                    Some(b'+') => prev_prev_char != Some(b'+'),
                    Some(b'-') => prev_prev_char != Some(b'-'),
                    _ => false,
                };
                let is_leading = if !is_trailing && prev_char.is_some() {
                    is_leading_continuation_op(&bytes[i + 1..])
                } else {
                    false
                };

                if is_trailing || is_leading {
                    i += 1;
                } else {
                    frags.push(&src[start..i]);
                    start = i + 1;
                    i += 1;
                    prev_char = None;
                    prev_prev_char = None;
                }
            }
            b' ' | b'\t' | b'\r' | b'\n' => {
                i += 1;
            }
            b => {
                prev_prev_char = prev_char;
                prev_char = Some(b);
                i += 1;
            }
        }
    }
    frags.push(&src[start..]);
    frags
}

/// Parse a whole block with per-statement fault tolerance: the source is
/// split into top-level statements and each is parsed independently — one
/// malformed community-preset equation is dropped (mirroring the CPU engine's
/// per-equation tolerance in `milkdrop_engine`'s `parse_program_block`)
/// instead of poisoning the entire block. Returns the program and the
/// diagnostics of dropped statements.
pub fn parse_block_tolerant(src: &str) -> (Program, Vec<String>) {
    let mut stmts = Vec::new();
    let mut warnings = Vec::new();
    for frag in split_top_level_statements(src) {
        if frag.trim().is_empty() {
            continue;
        }
        match parse(frag) {
            Ok(p) => stmts.extend(p.0),
            Err(e) => warnings.push(format!("dropped equation ({e}): {}", frag.trim())),
        }
    }
    (Program(stmts), warnings)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::Program;

    fn parse_ok(src: &str) -> Program {
        parse(src).unwrap_or_else(|e| panic!("parse failed for {src:?}: {e}"))
    }

    #[test]
    fn parses_single_assignment() {
        let p = parse_ok("ib_r=0.7+0.4*sin(3*time);");
        assert_eq!(p.0.len(), 1);
        assert_eq!(
            p.0[0],
            Stmt::Expr(Expr::Assign(
                "ib_r".into(),
                Box::new(Expr::Binary(
                    BinOp::Add,
                    Box::new(Expr::Num(0.7)),
                    Box::new(Expr::Binary(
                        BinOp::Mul,
                        Box::new(Expr::Num(0.4)),
                        Box::new(Expr::Call(
                            "sin".into(),
                            vec![Expr::Binary(
                                BinOp::Mul,
                                Box::new(Expr::Num(3.0)),
                                Box::new(Expr::Var("time".into())),
                            )],
                        )),
                    )),
                )),
            ))
        );
    }

    #[test]
    fn parses_multiple_statements() {
        let p = parse_ok("a=1; b=2; c=3;");
        assert_eq!(p.0.len(), 3);
    }

    #[test]
    fn parses_newline_separated_statements_without_semicolon() {
        // A statement need not end in `;` when followed by another on a new line.
        let p = parse_ok("x=x+value1/2\ny=y+value2/2;");
        assert_eq!(p.0.len(), 2);
    }

    #[test]
    fn parses_continued_expression() {
        // Newlines are whitespace: an equation can span blocks.
        let p = parse_ok("ib_r=0.7+0.4*\n   sin(3*time);");
        assert_eq!(p.0.len(), 1);
    }

    #[test]
    fn parses_precedence() {
        // `1 + 2 * 3` -> 7
        let p = parse_ok("x=1+2*3;");
        assert_eq!(
            p.0[0],
            Stmt::Expr(Expr::Assign(
                "x".into(),
                Box::new(Expr::Binary(
                    BinOp::Add,
                    Box::new(Expr::Num(1.0)),
                    Box::new(Expr::Binary(
                        BinOp::Mul,
                        Box::new(Expr::Num(2.0)),
                        Box::new(Expr::Num(3.0)),
                    )),
                )),
            ))
        );
    }

    #[test]
    fn rejects_assignment_to_non_variable() {
        assert!(parse("(a+b)=3;").is_err());
    }

    #[test]
    fn parses_compound_assignment_and_indexing() {
        let p = parse_ok("x += 1; dir *= -1; megabuf[i] = ~a ^ b;");
        assert_eq!(p.0.len(), 3);
        assert!(matches!(p.0[0], Stmt::Expr(Expr::Assign(..))));
        assert!(matches!(p.0[1], Stmt::Expr(Expr::Assign(..))));
        assert!(matches!(p.0[2], Stmt::Expr(Expr::MegabufWrite { .. })));
    }

    /// Corpus regression (2026-08-30, beamer family): community presets emit
    /// runs of `;;` between statements inside call arguments
    /// (`if (cond, stmts;;, 0)`). `arg()` must tolerate semi-runs exactly
    /// like `program()` does.
    #[test]
    fn tolerates_semicolon_runs_in_call_arguments() {
        let p = parse("x = if (cond, a = 1; b = 2;;, 0);\n").unwrap();
        assert_eq!(p.0.len(), 1);

        // Inside loop bodies too (args position), with a trailing `;;` tail.
        let p = parse("loop (2,\n  x = x + 1;;\n  y = x * 2;;\n);\n").unwrap();
        assert_eq!(p.0.len(), 1);
        assert!(matches!(p.0[0], Stmt::Loop { .. }));
    }

    /// Per-statement fault tolerance (parity with the CPU engine's
    /// per-equation handling): one malformed equation is dropped, the rest of
    /// the block survives.
    #[test]
    fn tolerant_parse_drops_malformed_statements() {
        let (p, warnings) = parse_block_tolerant("ok1 = 1;\nbroken = ;\nok2 = 2;\n0 = 3;\n");
        assert_eq!(p.0.len(), 2, "surviving statements: {p:?}");
        assert_eq!(warnings.len(), 2);
        assert!(warnings[0].contains("dropped equation"));
    }

    #[test]
    fn tolerant_parse_preserves_loop_bodies_across_newlines() {
        let (p, warnings) =
            parse_block_tolerant("sig = 0;\nloop (2,\n  x = x + 1;;\n  y = x * 2);\nsig += 1;\n");
        assert_eq!(p.0.len(), 3, "{p:?}");
        assert!(warnings.is_empty());
        assert!(matches!(p.0[1], Stmt::Loop { .. }));
    }

    #[test]
    fn tolerant_parse_joins_continuation_lines() {
        // Trailing operator continuation (the $$$ Royal - Mashup (275) pattern: bass_tick)
        let src = "bass_tick = above(bass_att,bass_tick)*2 + (1-above(bass_att,bass_tick))*\n((bass_tick-1.3)*0.96+1.3);";
        let (p, warnings) = parse_block_tolerant(src);
        assert_eq!(p.0.len(), 1, "statements: {p:?}");
        assert!(warnings.is_empty(), "warnings: {warnings:?}");

        // Multiple trailing continuation lines
        let src_multi = "x = 1 +\n    2 +\n    3;\ny = 4;";
        let (p_multi, warnings_multi) = parse_block_tolerant(src_multi);
        assert_eq!(p_multi.0.len(), 2, "statements: {p_multi:?}");
        assert!(warnings_multi.is_empty());

        // Leading binary operator continuation
        let src_lead = "x = a\n  * b;\ny = 2;";
        let (p_lead, warnings_lead) = parse_block_tolerant(src_lead);
        assert_eq!(p_lead.0.len(), 2, "statements: {p_lead:?}");
        assert!(warnings_lead.is_empty());

        // Postfix ++ does not continue across newline
        let src_pp = "x++\ny = 2;";
        let (p_pp, _) = parse_block_tolerant(src_pp);
        assert_eq!(p_pp.0.len(), 2, "statements: {p_pp:?}");
    }
}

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
use crate::token::{tokenize, Tok};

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
    /// idiom for multi-statement branches (projectM-eval parity).
    fn arg(&mut self) -> Result<Expr, ParseError> {
        let mut items = vec![self.assign()?];
        while self.eat(&Tok::Semi) {
            // Tolerate a trailing `;` before `,` or `)` (empty tail item).
            if matches!(self.peek(), Some(Tok::RParen) | Some(Tok::Comma)) {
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
}

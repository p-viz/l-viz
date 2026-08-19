//! Recursive-descent parser for the GLSL subset used by ISF shaders.
//!
//! Parses the full program: top-level global declarations, user functions
//! (including the `main` / `mainImage` entry points), and statement bodies.
//! The `/*{ ... */` metadata header is extracted separately by
//! [`crate::metadata`]; this parser consumes the preprocessed GLSL body.

use crate::ast::{
    AssignOp, BinOp, Decl, Expr, Function, Global, IsfProgram, RetTy, Stmt, Ty, UnOp,
};
use crate::token::{Sym, TokKind, Token};

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ParseError {
    #[error("unexpected token at offset {pos}: expected {expected}")]
    Unexpected { pos: usize, expected: &'static str },
    #[error("unmatched `{open}` at offset {pos}")]
    Unmatched { pos: usize, open: char },
}

type Result<T> = std::result::Result<T, ParseError>;

/// Parse a full ISF GLSL program.
pub fn parse(src: &str) -> Result<IsfProgram> {
    // Resolve `#if / #else / #endif / #define / #version` directives first.
    let (processed, version) = crate::preprocess::preprocess(src);
    let toks = crate::token::lex(&processed).map_err(|_| ParseError::Unexpected {
        pos: 0,
        expected: "lex",
    })?;
    let mut p = Parser { toks, idx: 0 };

    let mut globals = Vec::new();
    let mut funcs = Vec::new();

    while p.peek().kind != TokKind::End {
        // Skip leading declaration qualifiers.
        let is_uniform = p.eat_ident_any(&["uniform", "attribute", "varying"]);
        while p.eat_ident_any(&["const", "in", "out", "inout", "layout", "invariant"]) {}
        if p.at(Sym::Semi) {
            p.idx += 1;
            continue;
        }

        // `void name(params) { ... }` function definitions.
        if p.at_void_function() {
            let f = p.void_function()?;
            funcs.push(f);
            continue;
        }

        let ty = match p.peek_ident().and_then(ty_of) {
            Some(t) => {
                p.idx += 1;
                t
            }
            None => {
                // Unsupported top-level construct: skip a balanced statement so
                // a single oddity doesn't abort the whole program.
                p.skip_to_stmt_end();
                continue;
            }
        };

        let name = match p.peek_ident() {
            Some(n) => {
                let n = n.to_string();
                p.idx += 1;
                n
            }
            None => {
                return Err(ParseError::Unexpected {
                    pos: p.peek().pos,
                    expected: "declaration name",
                })
            }
        };

        if p.at(Sym::LParen) {
            let f = p.function_from(ty, name)?;
            funcs.push(f);
            continue;
        }

        // Optional array suffix `[N]` on a global (rare).
        if p.eat(Sym::LBracket) {
            while !p.at(Sym::RBracket) && p.peek().kind != TokKind::End {
                p.idx += 1;
            }
            let _ = p.eat(Sym::RBracket);
        }

        // Collect `a = e1, b = e2, ...` declarators (multiple per line).
        let mut decls = Vec::new();
        let mut current = name;
        loop {
            let init = if p.eat(Sym::Eq) {
                Some(p.expr_no_comma()?)
            } else {
                None
            };
            decls.push((current, init));
            if !p.eat(Sym::Comma) {
                break;
            }
            current = match p.peek_ident() {
                Some(n) => {
                    let n = n.to_string();
                    p.idx += 1;
                    n
                }
                None => break,
            };
        }
        let _ = p.eat(Sym::Semi);

        for (name, init) in decls {
            globals.push(Global {
                ty,
                name,
                init,
                is_uniform,
            });
        }
    }

    Ok(IsfProgram {
        version,
        metadata: Vec::new(),
        globals,
        funcs,
    })
}

struct Parser {
    toks: Vec<Token>,
    idx: usize,
}

impl Parser {
    fn peek(&self) -> &Token {
        &self.toks[self.idx.min(self.toks.len() - 1)]
    }

    fn at(&self, sym: Sym) -> bool {
        self.peek().kind == TokKind::Sym(sym)
    }

    fn eat(&mut self, sym: Sym) -> bool {
        if self.at(sym) {
            self.idx += 1;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, sym: Sym) -> Result<()> {
        if self.eat(sym) {
            Ok(())
        } else {
            Err(ParseError::Unexpected {
                pos: self.peek().pos,
                expected: "symbol",
            })
        }
    }

    fn peek_ident(&self) -> Option<&str> {
        match &self.peek().kind {
            TokKind::Ident(s) => Some(s.as_str()),
            _ => None,
        }
    }

    /// True when the next tokens form a `void name (` function definition.
    fn at_void_function(&self) -> bool {
        self.peek_ident() == Some("void")
            && matches!(
                self.toks.get(self.idx + 1),
                Some(Token {
                    kind: TokKind::Ident(_),
                    ..
                })
            )
            && matches!(
                self.toks.get(self.idx + 2),
                Some(Token {
                    kind: TokKind::Sym(Sym::LParen),
                    ..
                })
            )
    }

    fn eat_ident_any(&mut self, words: &[&str]) -> bool {
        if let Some(w) = self.peek_ident() {
            if words.contains(&w) {
                self.idx += 1;
                return true;
            }
        }
        false
    }

    fn eat_ident(&mut self, word: &str) -> bool {
        if self.peek_ident() == Some(word) {
            self.idx += 1;
            true
        } else {
            false
        }
    }

    /// Skip tokens through the end of a top-level statement (a `;` or a
    /// balanced `{ ... }`).
    fn skip_to_stmt_end(&mut self) {
        let mut depth = 0i32;
        loop {
            match self.peek().kind {
                TokKind::End => break,
                TokKind::Sym(Sym::LBrace) => {
                    depth += 1;
                    self.idx += 1;
                }
                TokKind::Sym(Sym::RBrace) => {
                    depth -= 1;
                    self.idx += 1;
                    if depth <= 0 {
                        break;
                    }
                }
                TokKind::Sym(Sym::Semi) if depth <= 0 => {
                    self.idx += 1;
                    break;
                }
                _ => self.idx += 1,
            }
        }
    }

    /// Parse a definition `Name(params) { body }` given the already-consumed
    /// return value `ret` and name.
    fn function_from(&mut self, ret: Ty, name: String) -> Result<Function> {
        self.expect(Sym::LParen)?;
        let mut params = Vec::new();
        if !self.at(Sym::RParen) {
            loop {
                let qual = if self.eat_ident("inout") {
                    "inout".to_string()
                } else if self.eat_ident("out") {
                    "out".to_string()
                } else if self.eat_ident("in") {
                    "in".to_string()
                } else if self.eat_ident("const") {
                    "".to_string()
                } else {
                    String::new()
                };
                let pty = match self.peek_ident().and_then(ty_of) {
                    Some(t) => {
                        self.idx += 1;
                        t
                    }
                    None => {
                        return Err(ParseError::Unexpected {
                            pos: self.peek().pos,
                            expected: "parameter type",
                        })
                    }
                };
                let pname = match self.peek_ident() {
                    Some(n) => {
                        let n = n.to_string();
                        self.idx += 1;
                        n
                    }
                    None => {
                        return Err(ParseError::Unexpected {
                            pos: self.peek().pos,
                            expected: "parameter name",
                        })
                    }
                };
                // Skip an optional array suffix `[N]`.
                if self.eat(Sym::LBracket) {
                    while !self.at(Sym::RBracket) && self.peek().kind != TokKind::End {
                        self.idx += 1;
                    }
                    let _ = self.eat(Sym::RBracket);
                }
                params.push((qual, pty, pname));
                if !self.eat(Sym::Comma) {
                    break;
                }
            }
        }
        self.expect(Sym::RParen)?;
        self.expect(Sym::LBrace)?;
        let body = self.parse_block()?;
        let _ = self.eat(Sym::Semi);
        Ok(Function {
            ret: RetTy::Value(ret),
            name,
            params,
            body,
        })
    }

    /// Parse a `void name(params) { body }` definition.
    fn void_function(&mut self) -> Result<Function> {
        self.idx += 1; // `void`
        let name = match self.peek_ident() {
            Some(n) => {
                let n = n.to_string();
                self.idx += 1;
                n
            }
            None => {
                return Err(ParseError::Unexpected {
                    pos: self.peek().pos,
                    expected: "function name",
                })
            }
        };
        self.expect(Sym::LParen)?;
        let mut params = Vec::new();
        if !self.at(Sym::RParen) {
            // `void main(void)` — a lone `void` param marks "no parameters".
            self.eat_ident("void");
            while !self.at(Sym::RParen) && self.peek().kind != TokKind::End {
                let qual = if self.eat_ident("inout") {
                    "inout".to_string()
                } else if self.eat_ident("out") {
                    "out".to_string()
                } else if self.eat_ident("in") {
                    "in".to_string()
                } else {
                    String::new()
                };
                let pty = match self.peek_ident().and_then(ty_of) {
                    Some(t) => {
                        self.idx += 1;
                        t
                    }
                    None => {
                        return Err(ParseError::Unexpected {
                            pos: self.peek().pos,
                            expected: "parameter type",
                        })
                    }
                };
                let pname = match self.peek_ident() {
                    Some(n) => {
                        let n = n.to_string();
                        self.idx += 1;
                        n
                    }
                    None => {
                        return Err(ParseError::Unexpected {
                            pos: self.peek().pos,
                            expected: "parameter name",
                        })
                    }
                };
                params.push((qual, pty, pname));
                if !self.eat(Sym::Comma) {
                    break;
                }
            }
        }
        self.expect(Sym::RParen)?;
        self.expect(Sym::LBrace)?;
        let body = self.parse_block()?;
        let _ = self.eat(Sym::Semi);
        Ok(Function {
            ret: RetTy::Void,
            name,
            params,
            body,
        })
    }

    /// `if (cond) then [else else]`.
    fn parse_if(&mut self) -> Result<Stmt> {
        self.idx += 1; // `if`
        self.expect(Sym::LParen)?;
        let cond = self.expr()?;
        self.expect(Sym::RParen)?;
        let then = self.statement()?.unwrap_or(Stmt::Expr(Expr::Num(0.0)));
        let else_ = if self.eat_ident("else") {
            Some(Box::new(
                self.statement()?.unwrap_or(Stmt::Expr(Expr::Num(0.0))),
            ))
        } else {
            None
        };
        Ok(Stmt::If {
            cond,
            then: Box::new(then),
            else_,
        })
    }

    fn parse_while(&mut self) -> Result<Stmt> {
        self.idx += 1; // `while`
        self.expect(Sym::LParen)?;
        let cond = self.expr()?;
        self.expect(Sym::RParen)?;
        let body = self.statement()?.unwrap_or(Stmt::Expr(Expr::Num(0.0)));
        Ok(Stmt::While {
            cond,
            body: Box::new(body),
        })
    }

    fn parse_for(&mut self) -> Result<Stmt> {
        self.idx += 1; // `for`
        self.expect(Sym::LParen)?;
        let init = if self.at(Sym::Semi) {
            self.idx += 1;
            None
        } else {
            let s = self.statement_no_semi()?;
            if !matches!(s, Stmt::Decls(_)) {
                self.expect(Sym::Semi)?;
            }
            Some(Box::new(s))
        };
        let cond = if self.at(Sym::Semi) {
            None
        } else {
            Some(self.expr()?)
        };
        self.expect(Sym::Semi)?;
        let step = if self.at(Sym::RParen) {
            None
        } else {
            // The continuing clause may be an assignment (`z += 1.`), an
            // increment (`z++`), or a bare expression.
            Some(Box::new(self.step_stmt()?))
        };
        self.expect(Sym::RParen)?;
        let body = self.statement()?.unwrap_or(Stmt::Expr(Expr::Num(0.0)));
        Ok(Stmt::For {
            init,
            cond,
            step,
            body: Box::new(body),
        })
    }

    /// Parse the `for` continuing clause: a full assignment or ++/-- or a bare
    /// expression (no trailing semicolon).
    fn step_stmt(&mut self) -> Result<Stmt> {
        let expr = self.expr()?;
        if let Some(op) = self.peek_assign_op() {
            self.idx += 1;
            let rhs = self.expr()?;
            return Ok(Stmt::Assign { lhs: expr, op, rhs });
        }
        Ok(Stmt::Expr(expr))
    }

    fn parse_do(&mut self) -> Result<Stmt> {
        self.idx += 1; // `do`
        let body = self.statement()?.unwrap_or(Stmt::Expr(Expr::Num(0.0)));
        if !self.eat_ident("while") {
            return Err(ParseError::Unexpected {
                pos: self.peek().pos,
                expected: "`while` after `do` body",
            });
        }
        self.expect(Sym::LParen)?;
        let cond = self.expr()?;
        self.expect(Sym::RParen)?;
        let _ = self.eat(Sym::Semi);
        Ok(Stmt::DoWhile {
            body: Box::new(body),
            cond,
        })
    }

    /// Parse a `{ ... }` statement block, leaving the tokens positioned just
    /// past the closing `}`.
    fn parse_block(&mut self) -> Result<Vec<Stmt>> {
        let mut list = Vec::new();
        while !self.at(Sym::RBrace) && self.peek().kind != TokKind::End {
            if let Some(s) = self.statement()? {
                list.push(s);
            }
        }
        self.expect(Sym::RBrace)?;
        Ok(list)
    }

    fn statement(&mut self) -> Result<Option<Stmt>> {
        let s = self.statement_inner()?;
        if let Some(st) = &s {
            match st {
                Stmt::If { .. }
                | Stmt::While { .. }
                | Stmt::For { .. }
                | Stmt::Block(_)
                | Stmt::DoWhile { .. } => {}
                _ => {
                    let _ = self.eat(Sym::Semi);
                }
            }
        }
        Ok(s)
    }

    fn statement_no_semi(&mut self) -> Result<Stmt> {
        self.statement_inner()?
            .ok_or_else(|| ParseError::Unexpected {
                pos: self.peek().pos,
                expected: "statement",
            })
    }

    fn statement_inner(&mut self) -> Result<Option<Stmt>> {
        if self.eat(Sym::Semi) {
            return Ok(None); // empty statement
        }
        if self.at(Sym::LBrace) {
            self.idx += 1;
            let mut list = Vec::new();
            while !self.at(Sym::RBrace) && self.peek().kind != TokKind::End {
                if let Some(s) = self.statement()? {
                    list.push(s);
                }
            }
            self.expect(Sym::RBrace)?;
            return Ok(Some(Stmt::Block(list)));
        }
        if let Some(name) = self.peek_ident() {
            match name {
                "if" => return Ok(Some(self.parse_if()?)),
                "while" => return Ok(Some(self.parse_while()?)),
                "for" => return Ok(Some(self.parse_for()?)),
                "do" => return Ok(Some(self.parse_do()?)),
                "break" => {
                    self.idx += 1;
                    return Ok(Some(Stmt::Break));
                }
                "continue" => {
                    self.idx += 1;
                    return Ok(Some(Stmt::Continue));
                }
                "discard" => {
                    self.idx += 1;
                    return Ok(Some(Stmt::Discard));
                }
                "return" => {
                    self.idx += 1;
                    if self.at(Sym::Semi) {
                        self.idx += 1;
                        return Ok(Some(Stmt::Return(None)));
                    }
                    let e = self.expr()?;
                    return Ok(Some(Stmt::Return(Some(e))));
                }
                // A nested helper function defined inside a body; consume it.
                "void"
                    if self
                        .toks
                        .get(self.idx + 2)
                        .is_some_and(|t| matches!(t.kind, TokKind::Sym(Sym::LParen))) =>
                {
                    let _ = self.void_function()?;
                    return Ok(None);
                }
                _ => {}
            }
            // Skip declaration qualifiers.
            while matches!(
                self.peek_ident(),
                Some("const" | "static" | "uniform" | "highp" | "mediump" | "lowp")
            ) {
                self.idx += 1;
            }
            if self.peek_ident().and_then(ty_of).is_some() {
                return self.decls_stmt();
            }
        }

        let expr = self.expr()?;
        let is_lvalue = matches!(
            expr,
            Expr::Var(_) | Expr::Member { .. } | Expr::Index { .. }
        );
        if let Some(op) = self.peek_assign_op() {
            if !is_lvalue {
                return Err(ParseError::Unexpected {
                    pos: self.peek().pos,
                    expected: "assignment target (variable or member)",
                });
            }
            self.idx += 1;
            let rhs = self.expr()?;
            return Ok(Some(Stmt::Assign { lhs: expr, op, rhs }));
        }
        Ok(Some(Stmt::Expr(expr)))
    }

    /// At a type keyword (qualifiers already consumed) a statement is either a
    /// declaration list or a constructor-call expression like `vec3(x) * 2;`.
    fn decls_stmt(&mut self) -> Result<Option<Stmt>> {
        let save_idx = self.idx;
        self.idx += 1; // type keyword
        if self.peek_ident().is_none() {
            self.idx = save_idx;
            let expr = self.expr()?;
            return Ok(Some(Stmt::Expr(expr)));
        }
        self.idx = save_idx;
        self.parse_stmt_decls().map(Some)
    }

    fn peek_assign_op(&self) -> Option<AssignOp> {
        let kind = &self.peek().kind;
        let sym = match kind {
            TokKind::Sym(s) => *s,
            _ => return None,
        };
        let op = match sym {
            Sym::Eq => AssignOp::Eq,
            Sym::PlusEq => AssignOp::AddEq,
            Sym::MinusEq => AssignOp::SubEq,
            Sym::StarEq => AssignOp::MulEq,
            Sym::SlashEq => AssignOp::DivEq,
            Sym::PercentEq => AssignOp::ModEq,
            _ => return None,
        };
        Some(op)
    }

    fn parse_stmt_decls(&mut self) -> Result<Stmt> {
        let ty = ty_of(self.peek_ident().unwrap()).unwrap();
        self.idx += 1; // type keyword
        let mut decls = Vec::new();
        loop {
            let name = match self.peek_ident() {
                Some(n) => {
                    let n = n.to_string();
                    self.idx += 1;
                    n
                }
                None => {
                    return Err(ParseError::Unexpected {
                        pos: self.peek().pos,
                        expected: "declaration name",
                    })
                }
            };
            let init = if self.eat(Sym::Eq) {
                Some(self.expr_no_comma()?)
            } else {
                None
            };
            decls.push(Decl { ty, name, init });
            if !self.eat(Sym::Comma) {
                break;
            }
        }
        self.expect(Sym::Semi)?;
        Ok(Stmt::Decls(decls))
    }

    fn expr(&mut self) -> Result<Expr> {
        self.ternary_with_bp(0)
    }

    fn expr_no_comma(&mut self) -> Result<Expr> {
        self.ternary_with_bp(2)
    }

    fn ternary_with_bp(&mut self, min_bp: u8) -> Result<Expr> {
        let cond = self.binary(min_bp)?;
        if self.eat(Sym::Question) {
            let t = self.ternary()?;
            self.expect(Sym::Colon)?;
            let f = self.ternary_with_bp(min_bp)?;
            Ok(Expr::Ternary {
                cond: Box::new(cond),
                t: Box::new(t),
                f: Box::new(f),
            })
        } else {
            Ok(cond)
        }
    }

    fn ternary(&mut self) -> Result<Expr> {
        self.ternary_with_bp(0)
    }

    fn op_bp(sym: Sym) -> Option<(u8, BinOp, u8)> {
        // (left_bp, op, right_bp); higher binds tighter.
        Some(match sym {
            Sym::Comma => (1, BinOp::Comma, 2),
            Sym::PipePipe => (3, BinOp::Or, 4),
            Sym::AmpAmp => (5, BinOp::And, 6),
            Sym::Pipe => (5, BinOp::BitOr, 6),
            Sym::Caret => (7, BinOp::BitXor, 8),
            Sym::Amp => (9, BinOp::BitAnd, 10),
            Sym::EqEq => (11, BinOp::EqEq, 12),
            Sym::NotEq => (11, BinOp::NotEq, 12),
            Sym::Less => (13, BinOp::Lt, 14),
            Sym::LessEq => (13, BinOp::LtEq, 14),
            Sym::Greater => (13, BinOp::Gt, 14),
            Sym::GreaterEq => (13, BinOp::GtEq, 14),
            Sym::ShiftL => (15, BinOp::ShiftL, 16),
            Sym::ShiftR => (15, BinOp::ShiftR, 16),
            Sym::Plus => (17, BinOp::Add, 18),
            Sym::Minus => (17, BinOp::Sub, 18),
            Sym::Star => (19, BinOp::Mul, 20),
            Sym::Slash => (19, BinOp::Div, 20),
            Sym::Percent => (19, BinOp::Mod, 20),
            _ => return None,
        })
    }

    fn binary(&mut self, min_bp: u8) -> Result<Expr> {
        let mut lhs = self.unary()?;
        while let TokKind::Sym(sym) = self.peek().kind {
            let Some((lp, op, rp)) = Self::op_bp(sym) else {
                break;
            };
            if lp < min_bp {
                break;
            }
            self.idx += 1;
            let rhs = self.binary(rp)?;
            lhs = Expr::Binary {
                op,
                l: Box::new(lhs),
                r: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn unary(&mut self) -> Result<Expr> {
        if self.eat(Sym::Plus) {
            self.unary()
        } else if self.eat(Sym::Minus) {
            Ok(Expr::Unary {
                op: UnOp::Neg,
                inner: Box::new(self.unary()?),
            })
        } else if self.eat(Sym::Exclaim) {
            Ok(Expr::Unary {
                op: UnOp::Not,
                inner: Box::new(self.unary()?),
            })
        } else if self.eat(Sym::Tilde) {
            Ok(Expr::Unary {
                op: UnOp::BitNot,
                inner: Box::new(self.unary()?),
            })
        } else if self.eat(Sym::PlusPlus) {
            Ok(Expr::Unary {
                op: UnOp::PreInc,
                inner: Box::new(self.unary()?),
            })
        } else if self.eat(Sym::MinusMinus) {
            Ok(Expr::Unary {
                op: UnOp::PreDec,
                inner: Box::new(self.unary()?),
            })
        } else {
            self.postfix()
        }
    }

    fn postfix(&mut self) -> Result<Expr> {
        let mut e = self.primary()?;
        loop {
            if self.eat(Sym::LParen) {
                let name = match e {
                    Expr::Var(n) => n,
                    _ => {
                        return Err(ParseError::Unexpected {
                            pos: self.toks[self.idx - 1].pos,
                            expected: "function name",
                        })
                    }
                };
                let mut args = Vec::new();
                if !self.at(Sym::RParen) {
                    loop {
                        args.push(self.binary(3)?);
                        if !self.eat(Sym::Comma) {
                            break;
                        }
                    }
                }
                self.expect(Sym::RParen)?;
                e = Expr::Call { name, args };
            } else if self.eat(Sym::Period) {
                let field = match self.peek_ident() {
                    Some(f) => {
                        let f = f.to_string();
                        self.idx += 1;
                        f
                    }
                    None => {
                        return Err(ParseError::Unexpected {
                            pos: self.peek().pos,
                            expected: "field name",
                        })
                    }
                };
                e = Expr::Member {
                    base: Box::new(e),
                    field,
                };
            } else if self.eat(Sym::LBracket) {
                let index = self.expr()?;
                self.expect(Sym::RBracket)?;
                e = Expr::Index {
                    base: Box::new(e),
                    index: Box::new(index),
                };
            } else if self.eat(Sym::PlusPlus) {
                e = Expr::Unary {
                    op: UnOp::PostInc,
                    inner: Box::new(e),
                };
            } else if self.eat(Sym::MinusMinus) {
                e = Expr::Unary {
                    op: UnOp::PostDec,
                    inner: Box::new(e),
                };
            } else {
                break;
            }
        }
        Ok(e)
    }

    fn primary(&mut self) -> Result<Expr> {
        match self.peek().kind.clone() {
            TokKind::Float(n) => {
                self.idx += 1;
                Ok(Expr::Num(n))
            }
            TokKind::Int(n) => {
                self.idx += 1;
                Ok(Expr::Num(n as f64))
            }
            TokKind::Ident(name) => {
                self.idx += 1;
                match name.as_str() {
                    "true" => Ok(Expr::Bool(true)),
                    "false" => Ok(Expr::Bool(false)),
                    _ => Ok(Expr::Var(name)),
                }
            }
            TokKind::Sym(Sym::LParen) => {
                self.idx += 1;
                let e = self.expr()?;
                if !self.eat(Sym::RParen) {
                    return Err(ParseError::Unexpected {
                        pos: self.peek().pos,
                        expected: "`)`",
                    });
                }
                Ok(e)
            }
            _ => Err(ParseError::Unexpected {
                pos: self.peek().pos,
                expected: "expression",
            }),
        }
    }
}

/// Map a GLSL type keyword to a [`Ty`].
fn ty_of(name: &str) -> Option<Ty> {
    match name {
        "float" | "double" | "half" | "int" | "uint" | "bool" | "bool_" => Some(Ty::Scalar),
        "vec2" | "dvec2" | "ivec2" | "uvec2" | "bvec2" => Some(Ty::Vec2),
        "vec3" | "dvec3" | "ivec3" | "uvec3" | "bvec3" => Some(Ty::Vec3),
        "vec4" | "dvec4" | "ivec4" | "uvec4" | "bvec4" => Some(Ty::Vec4),
        "mat2" | "mat2x2" => Some(Ty::Mat(2)),
        "mat3" | "mat3x3" => Some(Ty::Mat(3)),
        "mat4" | "mat4x4" => Some(Ty::Mat(4)),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_ok(src: &str) -> IsfProgram {
        parse(src).unwrap()
    }

    #[test]
    fn parses_globals_and_main() {
        let p = parse_ok(
            "float gain = 1.0;\nvoid main() { gl_FragColor = vec4(gain, 0.0, 0.0, 1.0); }",
        );
        assert_eq!(p.globals.len(), 1);
        assert_eq!(p.globals[0].name, "gain");
        assert_eq!(p.funcs.len(), 1);
        assert_eq!(p.funcs[0].name, "main");
        assert!(matches!(p.funcs[0].ret, RetTy::Void));
    }

    #[test]
    fn parses_void_param_marker() {
        let p = parse_ok("void main(void) { gl_FragColor = vec4(1.0); }");
        assert_eq!(p.funcs.len(), 1);
        assert!(p.funcs[0].params.is_empty());
    }

    #[test]
    fn parses_shadertoy_main_image() {
        let p = parse_ok(
            "void mainImage( out vec4 fragColor, in vec2 fragCoord ) { fragColor = vec4(fragCoord, 0.0, 1.0); }",
        );
        let f = &p.funcs[0];
        assert_eq!(f.name, "mainImage");
        assert_eq!(f.params.len(), 2);
        assert_eq!(f.params[0].0, "out");
        assert_eq!(f.params[1].0, "in");
    }

    #[test]
    fn parses_helper_functions_with_ty_params() {
        let p = parse_ok(
            "float hash(float n) { return fract(sin(n) * 43758.5453); }\nvec2 stepx(vec3 x) { return x.xy; }",
        );
        assert_eq!(p.funcs.len(), 2);
        assert!(matches!(p.funcs[0].ret, RetTy::Value(Ty::Scalar)));
        assert!(matches!(p.funcs[1].ret, RetTy::Value(Ty::Vec2)));
    }

    #[test]
    fn parses_version_and_defines() {
        let p = parse_ok("#version 450 core\n#define PI 3.14159\nvoid main() { float x = PI; }");
        assert_eq!(p.version, Some(450));
        // `PI` is substituted by the preprocessor before parsing.
        let main_body = &p.funcs[0].body;
        assert!(main_body.len() >= 1);
    }

    #[test]
    fn parses_for_with_assignment_step() {
        let p = parse_ok(
            "void main() { for (float z = 0.0; z < 1.0; z += 0.1) { gl_FragColor = vec4(z); } }",
        );
        assert!(matches!(p.funcs[0].body[0], Stmt::For { .. }));
    }

    #[test]
    fn rejects_unbalanced_braces() {
        assert!(parse("void main() { gl_FragColor = vec4(1.0);").is_err());
    }
}

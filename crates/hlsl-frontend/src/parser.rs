//! Recursive-descent parser for the MilkDrop subset of HLSL shader bodies.

use crate::ast::{AssignOp, BinOp, Decl, Expr, Function, Param, ShaderProgram, Stmt, Ty, UnOp};
use crate::token::{Sym, TokKind, Token};

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ParseError {
    #[error("unexpected token at offset {pos}: expected {expected}")]
    Unexpected { pos: usize, expected: &'static str },
    #[error("unmatched `{open}` at offset {pos}")]
    Unmatched { pos: usize, open: char },
}

type Result<T> = std::result::Result<T, ParseError>;

/// Parse a full MilkDrop shader body. Normalises the optional `shader_body`
/// marker and the outer `{ ... }` wrapper into a flat statement list.
///
/// A body may be preceded by a *preamble* of top-level declarations — `sampler
/// sampler_name;` and global uniforms like `float4 texsize_noise_lq;` — which
/// MilkDrop presets place before `shader_body`. These are collected into the
/// statement list (`sampler` lines are recognised so callers can bind them).
pub fn parse(src: &str) -> Result<ShaderProgram> {
    // Resolve `#if / #else / #endif / #define` directives first.
    let src = crate::preprocess::preprocess(src);
    let toks = crate::token::lex(&src).map_err(|_| ParseError::Unexpected {
        pos: 0,
        expected: "lex",
    })?;
    let mut p = Parser {
        toks,
        idx: 0,
        pending: Vec::new(),
    };

    let mut body = Vec::new();
    let mut functions = Vec::new();

    // Preamble: leading global declarations / sampler declarations / functions.
    loop {
        if p.peek().is_ident("shader_body") {
            p.idx += 1;
            break;
        }
        if p.at(Sym::LBrace) {
            break;
        }
        if matches!(
            p.peek_ident(),
            Some("sampler" | "sampler2D" | "sampler3D" | "sampler1D" | "Texture2D" | "Texture3D")
        ) {
            // `sampler NAME;` or `sampler NAME = sampler_state { ... };`
            p.skip_sampler_decl();
            continue;
        }
        let save_idx = p.idx;
        while matches!(p.peek_ident(), Some("const" | "static")) {
            p.idx += 1;
        }
        match p.peek_ident() {
            Some(name) if type_keyword(name).is_some() => {
                if p.is_function_def() {
                    functions.push(p.parse_function()?);
                } else if let Some(s) = p.statement()? {
                    body.push(s);
                }
            }
            _ => {
                p.idx = save_idx;
                break;
            }
        }
    }

    let parsed_body = if p.at(Sym::LBrace) {
        p.idx += 1; // consume `{`
        let list = p.parse_block()?;
        body.extend(list);
        true
    } else {
        while p.peek().kind != TokKind::End {
            if p.is_function_def() {
                functions.push(p.parse_function()?);
            } else if let Some(s) = p.statement()? {
                body.push(s);
            }
        }
        false
    };
    let _ = parsed_body;

    Ok(ShaderProgram { body, functions })
}

struct Parser {
    toks: Vec<Token>,
    idx: usize,
    /// Statements desugared out of a construct that grammatically yields one
    /// statement (chained declaration-assignments, comma-chained assignments):
    /// the prelude statements are parked here and drained by `statement()`
    /// before the next parse.
    pending: Vec<Stmt>,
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

    fn eat_ident(&mut self, word: &str) -> bool {
        if self.peek_ident() == Some(word) {
            self.idx += 1;
            true
        } else {
            false
        }
    }

    /// `if (cond) then [else else]`.
    fn parse_if(&mut self) -> Result<Stmt> {
        self.idx += 1; // `if`
        self.expect(Sym::LParen)?;
        let mut cond = self.expr()?;
        // Assignment-in-condition: `if (l1 = length(uv)) ...` — hoist the
        // assignment before the `if` and test the variable.
        if let Some(op) = self.peek_assign_op()
            && let Expr::Var(v) = cond.clone()
        {
            self.idx += 1;
            let rhs = self.expr()?;
            self.pending.push(Stmt::Assign {
                lhs: Expr::Var(v.clone()),
                op,
                rhs,
            });
            cond = Expr::Var(v);
        }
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
            // `parse_stmt_decls` already consumes the `;` for declaration
            // inits (`for (int i = 0; ...)`); an expression init needs one.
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
            // The step may be an assignment (`n += 1`, `i = i + 1`) — parse
            // the lvalue, then the compound/assign operator explicitly.
            let e = self.expr()?;
            let step = if let Some(op) = self.peek_assign_op() {
                let is_lvalue =
                    matches!(e, Expr::Var(_) | Expr::Member { .. } | Expr::Index { .. });
                if !is_lvalue {
                    return Err(ParseError::Unexpected {
                        pos: self.peek().pos,
                        expected: "assignment target (variable or member)",
                    });
                }
                self.idx += 1;
                let rhs = self.expr()?;
                Stmt::Assign { lhs: e, op, rhs }
            } else {
                Stmt::Expr(e)
            };
            Some(Box::new(step))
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

    /// Parse a `{ ... }` statement block (function body or compound statement),
    /// leaving the tokens positioned just past the closing `}`.
    fn parse_block(&mut self) -> Result<Vec<Stmt>> {
        let mut list = Vec::new();
        while !self.at(Sym::RBrace) && self.peek().kind != TokKind::End {
            if self.is_function_def() {
                // Nested/helper definitions occasionally appear inside bodies;
                // skip parsing them inline (they are not executed statements).
                let _ = self.parse_function()?;
            } else if let Some(s) = self.statement()? {
                list.push(s);
            }
        }
        self.expect(Sym::RBrace)?;
        Ok(list)
    }

    /// True when the next tokens form a function definition `Ty Name (...)`.
    fn is_function_def(&self) -> bool {
        matches!(
            (
                self.toks.get(self.idx),
                self.toks.get(self.idx + 1),
                self.toks.get(self.idx + 2),
            ),
            (
                Some(Token {
                    kind: TokKind::Ident(t0),
                    ..
                }),
                Some(Token {
                    kind: TokKind::Ident(_),
                    ..
                }),
                Some(Token {
                    kind: TokKind::Sym(Sym::LParen),
                    ..
                }),
            ) if type_keyword(t0).is_some()
        )
    }

    /// Parse a user-defined function `RetTy name(param, ...) { body }`.
    fn parse_function(&mut self) -> Result<Function> {
        let ret_ty = type_keyword(self.peek_ident().unwrap()).unwrap();
        self.idx += 1; // return type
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
                });
            }
        };
        self.expect(Sym::LParen)?;
        let mut params = Vec::new();
        if !self.at(Sym::RParen) {
            loop {
                // Skip parameter attributes/qualifiers.
                while matches!(
                    self.peek_ident(),
                    Some("in" | "out" | "inout" | "const" | "static")
                ) {
                    self.idx += 1;
                }
                let pty = match self.peek_ident().and_then(type_keyword) {
                    Some(t) => {
                        self.idx += 1;
                        t
                    }
                    None => {
                        return Err(ParseError::Unexpected {
                            pos: self.peek().pos,
                            expected: "parameter type",
                        });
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
                        });
                    }
                };
                // Skip an optional array suffix `[N]`.
                if self.eat(Sym::LBracket) {
                    while !self.at(Sym::RBracket) && self.peek().kind != TokKind::End {
                        self.idx += 1;
                    }
                    let _ = self.eat(Sym::RBracket);
                }
                params.push(Param {
                    ty: pty,
                    name: pname,
                });
                if !self.eat(Sym::Comma) {
                    break;
                }
            }
        }
        self.expect(Sym::RParen)?;
        // Skip an optional return-type semantics `: semantic` (rare).
        if self.eat(Sym::Colon) {
            while !self.at(Sym::LBrace) && self.peek().kind != TokKind::End {
                self.idx += 1;
            }
        }
        self.expect(Sym::LBrace)?;
        let body = self.parse_block()?;
        let _ = self.eat(Sym::Semi);
        Ok(Function {
            ret_ty,
            name,
            params,
            body,
        })
    }

    /// Declare `float a = 1, b = 2;` (or `if`, `{`, or an expression).
    fn statement(&mut self) -> Result<Option<Stmt>> {
        // Drain desugared prelude statements first.
        if !self.pending.is_empty() {
            return Ok(Some(self.pending.remove(0)));
        }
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
        // A duplicated `shader_body` marker (community presets occasionally
        // repeat it, with doubled braces) is not executable code — skip it.
        if self.peek().is_ident("shader_body") {
            self.idx += 1;
            return Ok(None);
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
        if matches!(
            self.peek_ident(),
            Some("sampler" | "sampler1D" | "sampler2D" | "sampler3D")
        ) {
            // `sampler NAME = sampler_state { ... };` — a resource declaration,
            // not executable code.
            self.skip_sampler_decl();
            return Ok(None);
        }
        if let Some(name) = self.peek_ident() {
            // Skip any run of declaration qualifiers (`const`/`static`, often
            // combined: `static const float3x3 ...`).
            let _ = name;
            while matches!(self.peek_ident(), Some("const" | "static")) {
                self.idx += 1; // skip qualifier
            }
        }
        if let Some(name) = self.peek_ident() {
            if name == "if" {
                return Ok(Some(self.parse_if()?));
            }
            if name == "while" {
                return Ok(Some(self.parse_while()?));
            }
            if name == "for" {
                return Ok(Some(self.parse_for()?));
            }
            if name == "do" {
                return Ok(Some(self.parse_do()?));
            }
            if name == "break" {
                self.idx += 1;
                return Ok(Some(Stmt::Break));
            }
            if name == "continue" {
                self.idx += 1;
                return Ok(Some(Stmt::Continue));
            }
            if name == "return" {
                self.idx += 1;
                if self.at(Sym::Semi) {
                    self.idx += 1;
                    return Ok(Some(Stmt::Return(None)));
                }
                let e = self.expr()?;
                return Ok(Some(Stmt::Return(Some(e))));
            }
            if type_keyword(name).is_some() {
                return self.parse_stmt_decls().map(Some);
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
            // Comma-chained assignments: `x = uv.x, y = uv.y;` — the AST has
            // no assignment expressions, so when the right-hand side parses
            // as a comma tree ending in a bare variable that is itself
            // assigned, split the chain into a statement sequence (prelude
            // statements parked in `pending`, the last assignment returned).
            let mut assigns = Vec::new();
            let mut lhs_cur = expr;
            let mut op_cur = op;
            loop {
                let rhs = self.expr()?;
                assigns.push((lhs_cur, op_cur, rhs));
                let Some(op2) = self.peek_assign_op() else {
                    break;
                };
                let split = match assigns.last().unwrap().2.clone() {
                    Expr::Binary {
                        op: BinOp::Comma,
                        l,
                        r,
                    } => Some((*l, *r)),
                    _ => None,
                };
                let Some((head, Expr::Var(last))) = split else {
                    break;
                };
                assigns.last_mut().unwrap().2 = head;
                lhs_cur = Expr::Var(last);
                op_cur = op2;
                self.idx += 1; // consume the assign operator
            }
            if assigns.len() == 1 {
                let (lhs, op, rhs) = assigns.pop().expect("checked len");
                return Ok(Some(Stmt::Assign { lhs, op, rhs }));
            }
            let (lhs, op, rhs) = assigns.pop().expect("checked len");
            for (l, o, r) in assigns {
                self.pending.push(Stmt::Assign {
                    lhs: l,
                    op: o,
                    rhs: r,
                });
            }
            return Ok(Some(Stmt::Assign { lhs, op, rhs }));
        }
        Ok(Some(Stmt::Expr(expr)))
    }

    /// Skip a full `sampler NAME [= sampler_state { ... }];` resource declaration.
    fn skip_sampler_decl(&mut self) {
        self.idx += 1; // type keyword (`sampler`, `sampler2D`, ...)
        if self.peek_ident().is_some() {
            self.idx += 1; // declared name
        }
        if self.eat(Sym::Eq) {
            // `sampler_state { ADDRESSU = WRAP; ... };` — skip to the closing `;`
            // at brace depth 0.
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
                    }
                    TokKind::Sym(Sym::Semi) if depth <= 0 => {
                        self.idx += 1;
                        break;
                    }
                    _ => self.idx += 1,
                }
            }
        } else {
            let _ = self.eat(Sym::Semi);
        }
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
        let ty = type_keyword(self.peek_ident().unwrap()).unwrap();
        let ty_name = self.peek_ident().unwrap().to_string();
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
                    });
                }
            };
            // Optional array suffix `[N]` — a fixed-size array declarator.
            // The element type is the declaration type; the size must be an
            // integer literal (corpus forms: `float3 inp[5];`,
            // `const float4 samples[4] = { ... };`).
            let mut array_size = None;
            if self.at(Sym::LBracket) {
                self.idx += 1;
                let size = match self.peek().kind.clone() {
                    TokKind::Int(n) => {
                        self.idx += 1;
                        Expr::Num(n as f64)
                    }
                    _ => {
                        return Err(ParseError::Unexpected {
                            pos: self.peek().pos,
                            expected: "array size (integer literal)",
                        });
                    }
                };
                self.expect(Sym::RBracket)?;
                array_size = Some(size);
            }
            let init = if self.eat(Sym::Eq) {
                if self.at(Sym::LBrace) {
                    // HLSL brace initializer: `float2x2 rot = { a, b, c, d };`
                    // — desugars to the type's constructor call so the emitter
                    // uses its established column-major path. For ARRAY
                    // declarators the same list is the array initializer (the
                    // emitter groups flat scalars into elements).
                    Some(self.brace_init_list(&ty_name)?)
                } else {
                    let first = self.expr_no_comma()?;
                    // Chained declaration-assignment: `float2 ruv = uv = expr;`
                    // — HLSL assigns the initializer leftwards. The AST has no
                    // assignment expressions, so desugar: the parsed fragments
                    // are [target, ..., value] — assign the value to the
                    // FIRST target, then thread each target from the previous
                    // one (the value expression evaluates exactly once, so
                    // `rand()` stays correct), and declare the variable from
                    // the last assigned target.
                    let mut chain = vec![first];
                    while self.peek_assign_op().is_some() {
                        if !self.eat(Sym::Eq) {
                            break; // compound-assign chains are not supported
                        }
                        chain.push(self.expr_no_comma()?);
                    }
                    if chain.len() == 1 {
                        chain.pop()
                    } else {
                        let value = chain.pop().expect("non-empty chain");
                        let mut prev = value;
                        for target in chain {
                            let Expr::Var(v) = target else {
                                return Err(ParseError::Unexpected {
                                    pos: self.peek().pos,
                                    expected: "assignment chain target",
                                });
                            };
                            self.pending.push(Stmt::Assign {
                                lhs: Expr::Var(v.clone()),
                                op: AssignOp::Eq,
                                rhs: prev,
                            });
                            prev = Expr::Var(v);
                        }
                        Some(prev)
                    }
                }
            } else {
                None
            };
            decls.push(Decl {
                ty,
                name,
                init,
                array_size: array_size.take(),
            });
            if !self.eat(Sym::Comma) {
                break;
            }
        }
        self.expect(Sym::Semi)?;
        Ok(Stmt::Decls(decls))
    }

    /// `{ expr, expr, ... }` — an HLSL initializer list. Desugars to a
    /// constructor call of the declared type (the emitter's constructor path
    /// flattens comma trees and handles scalar/vector/matrix widths).
    fn brace_init_list(&mut self, ty_name: &str) -> Result<Expr> {
        self.expect(Sym::LBrace)?;
        let mut args = Vec::new();
        loop {
            if self.eat(Sym::RBrace) {
                break;
            }
            args.push(self.expr_no_comma()?);
            if !self.eat(Sym::Comma) {
                self.expect(Sym::RBrace)?;
                break;
            }
        }
        Ok(Expr::Call {
            name: ty_name.to_string(),
            args,
        })
    }

    fn expr(&mut self) -> Result<Expr> {
        self.ternary_with_bp(0)
    }

    fn expr_no_comma(&mut self) -> Result<Expr> {
        self.ternary_with_bp(2)
    }

    fn ternary(&mut self) -> Result<Expr> {
        self.ternary_with_bp(0)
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
                        });
                    }
                };
                let mut args = Vec::new();
                if !self.at(Sym::RParen) {
                    loop {
                        let mut a = self.binary(3)?;
                        // Assignment-in-argument: `lerp(a, tmp = b, c)` —
                        // hoist the assignment before the enclosing statement
                        // and yield the target variable (the pending assign
                        // runs first, so the argument reads the new value).
                        if let Some(op) = self.peek_assign_op()
                            && let Expr::Var(v) = a.clone()
                        {
                            self.idx += 1;
                            let rhs = self.binary(3)?;
                            self.pending.push(Stmt::Assign {
                                lhs: Expr::Var(v.clone()),
                                op,
                                rhs,
                            });
                            a = Expr::Var(v);
                        }
                        args.push(a);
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
                        });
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

/// Map an HLSL data-type keyword to a vector/scalar [`Ty`].
///
/// Matrices (`float2x2`, ...) are not supported and return `None`.
fn type_keyword(name: &str) -> Option<Ty> {
    match name {
        "float" | "half" | "int" | "uint" | "bool" | "float1" | "half1" | "int1" | "uint1"
        | "bool1" | "double" => Some(Ty::Scalar),
        "float2" | "half2" | "int2" | "uint2" | "bool2" => Some(Ty::Vec2),
        "float3" | "half3" | "int3" | "uint3" | "bool3" => Some(Ty::Vec3),
        "float4" | "half4" | "int4" | "uint4" | "bool4" => Some(Ty::Vec4),
        "float2x2" | "half2x2" | "int2x2" => Some(Ty::Mat(2, 2)),
        "float2x3" | "half2x3" | "int2x3" => Some(Ty::Mat(2, 3)),
        "float3x2" | "half3x2" | "int3x2" => Some(Ty::Mat(3, 2)),
        "float2x4" | "half2x4" | "int2x4" => Some(Ty::Mat(2, 4)),
        "float4x2" | "half4x2" | "int4x2" => Some(Ty::Mat(4, 2)),
        "float3x3" | "half3x3" | "int3x3" => Some(Ty::Mat(3, 3)),
        "float3x4" | "half3x4" | "int3x4" => Some(Ty::Mat(3, 4)),
        "float4x3" | "half4x3" | "int4x3" => Some(Ty::Mat(4, 3)),
        "float4x4" | "half4x4" | "int4x4" => Some(Ty::Mat(4, 4)),
        _ => None,
    }
}

#[cfg(test)]
fn parse_ok(src: &str) -> ShaderProgram {
    parse(src).unwrap()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_basic_composite() {
        let p = parse_ok(
            "shader_body
{
    ret = tex2D(sampler_fw_noise_lq, uv).xyz;
}",
        );
        assert_eq!(p.body.len(), 1);
        match &p.body[0] {
            Stmt::Assign {
                lhs,
                op: AssignOp::Eq,
                rhs,
            } => {
                assert_eq!(&crate::ast::expr(lhs), "ret");
                assert_eq!(crate::ast::expr(rhs), "tex2D(sampler_fw_noise_lq, uv).xyz");
            }
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn parses_tex3d_float3_constructor() {
        let p = parse_ok(
            "shader_body {
                ret = tex3D(sampler_fw_noisevol_lq, float3(uv, time / 10.0)).xyz;
            }",
        );
        let Stmt::Assign { rhs, .. } = &p.body[0] else {
            panic!()
        };
        assert_eq!(
            crate::ast::expr(rhs),
            "tex3D(sampler_fw_noisevol_lq, float3(uv, (time / 10))).xyz"
        );
    }

    #[test]
    fn parses_declarations_and_compound_assign() {
        let p = parse_ok(
            "shader_body {
        float rad_lq = rad * length(texsize.xy) * 0.5;
        float2 uv2 = (uv - 0.5);
        ret *= 0.008;
    }",
        );
        assert!(matches!(&p.body[0], Stmt::Decls(_)));
        assert!(matches!(&p.body[1], Stmt::Decls(_)));
        assert!(matches!(
            &p.body[2],
            Stmt::Assign {
                op: AssignOp::MulEq,
                ..
            }
        ));
    }

    #[test]
    fn parses_if_else() {
        let p = parse_ok("shader_body { if (rad > 0.5) { ret = 1.0; } else { ret = 0.0; } }");
        assert!(matches!(&p.body[0], Stmt::If { .. }));
    }

    #[test]
    fn parses_ternary_and_math_consts_as_vars() {
        let p = parse_ok("float x = rad > 0 ? M_PI : M_PI_2;");
        match &p.body[0] {
            Stmt::Decls(d) => {
                assert_eq!(d[0].ty, Ty::Scalar);
                assert!(matches!(d[0].init, Some(Expr::Ternary { .. })));
            }
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn parses_swizzle_reorder() {
        let p = parse_ok("float4 d = float4(5,6,7,8); ret = d.wywy;");
        assert!(matches!(&p.body[1], Stmt::Assign { .. }));
    }

    #[test]
    fn parses_for_with_declared_init() {
        let p = parse_ok(
            "shader_body {
                for (int n = 0; n < 16; n++) { ret += v; }
            }",
        );
        assert!(matches!(&p.body[0], Stmt::For { .. }));
    }

    #[test]
    fn parses_matrix_declaration_with_const_qualifiers() {
        let p = parse_ok(
            "shader_body {
                static const float3x3 RotMat = float3x3(q20,q21,q22,q23,q24,q25,q26,q27,q28);
                ret = float2(RotMat[0].x, RotMat[1].y);
            }",
        );
        assert!(matches!(&p.body[0], Stmt::Decls(_)));
    }
}

#[cfg(test)]
mod probe_tmp {
    use super::*;

    #[test]
    fn probe_multidecl_static() {
        for (label, src) in [
            (
                "plain multidecl",
                "static const float myzoom = q7, res = 128;\nshader_body { ret = 0; }",
            ),
            (
                "two-line",
                "static const float myzoom = q7,\nres = 128;\nshader_body { ret = 0; }",
            ),
            (
                "with float3x3 before",
                "static const float3x3 RotMat = float3x3(q20,q21);\nstatic const float myzoom = q7,\nres = 128;\nshader_body { ret = 0; }",
            ),
            (
                "with plain multidecl before",
                "float limit, dist, len;\nstatic const float myzoom = q7,\nres = 128;\nshader_body { ret = 0; }",
            ),
        ] {
            match parse(src) {
                Ok(p) => println!("{label}: OK {} stmts", p.body.len()),
                Err(e) => println!("{label}: ERR: {e}"),
            }
        }
    }
}

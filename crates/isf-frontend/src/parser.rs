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
    let mut p = Parser {
        toks,
        idx: 0,
        custom_types: std::collections::HashSet::new(),
    };

    let mut structs = Vec::new();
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

        // Struct definitions: `struct Name { Ty f1; Ty f2; };`
        if p.eat_ident("struct") {
            let struct_name = match p.peek_ident() {
                Some(n) => {
                    let n = n.to_string();
                    p.idx += 1;
                    n
                }
                None => {
                    p.skip_to_stmt_end();
                    continue;
                }
            };
            if !p.eat(Sym::LBrace) {
                p.skip_to_stmt_end();
                continue;
            }
            let mut fields = Vec::new();
            while !p.at(Sym::RBrace) && p.peek().kind != TokKind::End {
                let fty = match p.peek_ident().and_then(|id| p.ty_of(id)) {
                    Some(t) => {
                        p.idx += 1;
                        t
                    }
                    None => {
                        p.idx += 1;
                        continue;
                    }
                };
                let fname = match p.peek_ident() {
                    Some(n) => {
                        let n = n.to_string();
                        p.idx += 1;
                        n
                    }
                    None => break,
                };
                let _arr = p.parse_arr_len();
                let _ = p.eat(Sym::Semi);
                fields.push(crate::ast::StructField {
                    name: fname,
                    ty: fty,
                });
            }
            let _ = p.expect(Sym::RBrace);
            let _ = p.eat(Sym::Semi);
            p.custom_types.insert(struct_name.clone());
            structs.push(crate::ast::StructDef {
                name: struct_name,
                fields,
            });
            continue;
        }

        // `void name(params) { ... }` definitions and prototypes.
        let is_void = p.eat_ident("void");
        let ty = if is_void {
            None
        } else {
            match p.peek_ident().and_then(|id| p.ty_of(id)) {
                Some(t) => {
                    p.idx += 1;
                    Some(t)
                }
                None => {
                    // Unsupported top-level construct: skip a balanced statement
                    // so a single oddity doesn't abort the whole program.
                    p.skip_to_stmt_end();
                    continue;
                }
            }
        };

        // Optional array suffix `[]` or `[N]` immediately after the type
        // (e.g. `vec3[] cols` or `float[4] data`). This is distinct from the
        // suffix after the declarator name and applies to all declarators in
        // the list when present.
        let type_arr = if ty.is_some() {
            p.parse_arr_len()
        } else {
            None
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
            let params = p.parse_params()?;
            // A function prototype ends in `;` (forward declaration). The real
            // definition appears later and drives overload resolution/codegen,
            // so the stub is skipped here rather than emitted.
            if p.eat(Sym::Semi) {
                continue;
            }
            p.expect(Sym::LBrace)?;
            let body = p.parse_block()?;
            let _ = p.eat(Sym::Semi);
            funcs.push(Function {
                ret: match ty {
                    Some(t) => RetTy::Value(t),
                    None => RetTy::Void,
                },
                name,
                params,
                body,
            });
            continue;
        }

        // Optional array suffix `[N]` on a global (rare, e.g. `vec2 offs[4]`).
        // Merge with any type-level suffix: `vec3[] cols` -> cols is array.
        let first_arr = p.parse_arr_len().or(type_arr.clone());

        // Collect `a = e1, b = e2, ...` declarators (multiple per line).
        let mut decls = Vec::new();
        let mut current = name;
        let mut current_arr = first_arr;
        loop {
            let init = if p.eat(Sym::Eq) {
                Some(p.expr_no_comma()?)
            } else {
                None
            };
            decls.push((current, current_arr.take(), init));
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
            current_arr = p.parse_arr_len().or(type_arr.clone());
        }
        let _ = p.eat(Sym::Semi);

        let ty = ty.expect("global declarations require a type");
        for (name, arr_len, init) in decls {
            globals.push(Global {
                ty: ty.clone(),
                name,
                arr_len,
                init,
                is_uniform,
            });
        }
    }

    Ok(IsfProgram {
        version,
        metadata: Vec::new(),
        structs,
        globals,
        funcs,
    })
}

struct Parser {
    toks: Vec<Token>,
    idx: usize,
    custom_types: std::collections::HashSet<String>,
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

    /// Parse a `(params)` list, consuming the closing `)`. A lone `void`
    /// parameter (`f(void)`) reads as "no parameters".
    fn parse_params(&mut self) -> Result<Vec<(String, Ty, String)>> {
        self.expect(Sym::LParen)?;
        let mut params = Vec::new();
        let lone_void = self.peek_ident() == Some("void") && self.param_void_only();
        if lone_void {
            // `f(void)` — a lone `void` parameter means no parameters.
            let _ = self.eat_ident("void");
        } else if !self.at(Sym::RParen) {
            loop {
                // GLSL allows `const in`, `in highp vec3`, etc. Consume any
                // number of qualifiers before the type, keeping the last
                // directional qualifier (`in`/`out`/`inout`) for codegen.
                let mut qual = String::new();
                loop {
                    if self.eat_ident("inout") {
                        qual = "inout".to_string();
                    } else if self.eat_ident("out") {
                        qual = "out".to_string();
                    } else if self.eat_ident("in") {
                        qual = "in".to_string();
                    } else if self.eat_ident("const") {
                        // const doesn't affect qualifier string but is consumed
                    } else if self.eat_ident_any(&["highp", "mediump", "lowp"]) {
                    } else {
                        break;
                    }
                }
                let pty = match self.peek_ident().and_then(|id| self.ty_of(id)) {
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
                // Optional array suffix after type (e.g. `vec3[] arr`) before name
                let _type_arr = self.parse_arr_len();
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
                // Skip an optional array suffix `[N]` / `[]` after name.
                let _ = self.parse_arr_len();
                params.push((qual, pty, pname));
                if !self.eat(Sym::Comma) {
                    break;
                }
            }
        }
        self.expect(Sym::RParen)?;
        Ok(params)
    }

    /// Parse an optional array suffix `[N]` after a declarator name, returning
    /// the length expression (`N` is a numeric literal or a `const`-named size).
    /// An empty `[]` denotes an unsized array and is returned as `Some(NAN)` sentinel
    /// (codegen treats it as unsized/inferred).
    fn parse_arr_len(&mut self) -> Option<Expr> {
        if !self.eat(Sym::LBracket) {
            return None;
        }
        if self.eat(Sym::RBracket) {
            return Some(Expr::Num(f64::NAN));
        }
        let e = self.expr_no_comma().ok()?;
        let _ = self.eat(Sym::RBracket);
        Some(e)
    }

    fn param_void_only(&self) -> bool {
        matches!(
            self.toks.get(self.idx + 1),
            Some(Token {
                kind: TokKind::Sym(Sym::RParen),
                ..
            })
        )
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
        let params = self.parse_params()?;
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
                Stmt::If { .. } | Stmt::While { .. } | Stmt::For { .. } | Stmt::DoWhile { .. } => {}
                Stmt::Block(_) => {
                    let _ = self.eat(Sym::Semi);
                }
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
            if self.peek_ident().and_then(|id| self.ty_of(id)).is_some() {
                return self.decls_stmt();
            }
        }

        let expr = self.expr()?;
        // A comma-sequence statement (`U *= A, r /= B, O = C;`) is one
        // expression with several side effects; split it into a block of
        // statements, lifting each top-level assignment.
        fn expr_to_stmt(e: Expr) -> Stmt {
            match e {
                Expr::Assign { lhs, op, rhs } => Stmt::Assign {
                    lhs: *lhs,
                    op,
                    rhs: *rhs,
                },
                other => Stmt::Expr(other),
            }
        }
        fn is_comma(e: &Expr) -> bool {
            matches!(
                e,
                Expr::Binary {
                    op: BinOp::Comma,
                    ..
                }
            )
        }
        if is_comma(&expr) {
            let mut list = Vec::new();
            let mut stack = vec![expr];
            while let Some(e) = stack.pop() {
                match e {
                    Expr::Binary {
                        op: BinOp::Comma,
                        l,
                        r,
                    } => {
                        stack.push(*r);
                        stack.push(*l);
                    }
                    other => list.push(expr_to_stmt(other)),
                }
            }
            list.reverse();
            return Ok(Some(Stmt::Block(list)));
        }
        // A top-level assignment (`a = b = c;`) arrives as an `Expr::Assign`
        // once the expression grammar is assignment-capable; lift it to a
        // statement assignment so the LHS is treated as a plain lvalue target.
        if let Expr::Assign { lhs, op, rhs } = expr {
            let is_lvalue = matches!(
                *lhs,
                Expr::Var(_) | Expr::Member { .. } | Expr::Index { .. }
            );
            if !is_lvalue {
                return Err(ParseError::Unexpected {
                    pos: self.peek().pos,
                    expected: "assignment target (variable or member)",
                });
            }
            return Ok(Some(Stmt::Assign {
                lhs: *lhs,
                op,
                rhs: *rhs,
            }));
        }
        Ok(Some(Stmt::Expr(expr)))
    }

    /// At a type keyword (qualifiers already consumed) a statement is either a
    /// declaration list or a constructor-call expression like `vec3(x) * 2;`.
    fn decls_stmt(&mut self) -> Result<Option<Stmt>> {
        let save_idx = self.idx;
        self.idx += 1; // type keyword
                       // Optional array suffix after type (e.g. `vec3[] cols`)
        if self.at(Sym::LBracket) {
            let _ = self.parse_arr_len();
        }
        if self.at(Sym::LParen) || self.peek_ident().is_none() {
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
        let ty = self.ty_of(self.peek_ident().unwrap()).unwrap();
        self.idx += 1; // type keyword
        let type_arr = self.parse_arr_len();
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
            let arr_len = self.parse_arr_len().or(type_arr.clone());
            let init = if self.eat(Sym::Eq) {
                Some(self.expr_no_comma()?)
            } else {
                None
            };
            decls.push(Decl {
                ty: ty.clone(),
                name,
                arr_len,
                init,
            });
            if !self.eat(Sym::Comma) {
                break;
            }
        }
        self.expect(Sym::Semi)?;
        Ok(Stmt::Decls(decls))
    }

    /// Parse a full expression. The comma operator sequences a list of
    /// assignment/ternary expressions (`U *= A, r /= B, O = C`), so it is
    /// handled at the outermost level rather than nested inside an assignment.
    fn expr(&mut self) -> Result<Expr> {
        let mut e = self.assign_expr()?;
        while self.eat(Sym::Comma) {
            let r = self.assign_expr()?;
            e = Expr::Binary {
                op: BinOp::Comma,
                l: Box::new(e),
                r: Box::new(r),
            };
        }
        Ok(e)
    }

    fn expr_no_comma(&mut self) -> Result<Expr> {
        self.assign_expr()
    }

    fn assign_expr(&mut self) -> Result<Expr> {
        self.assign_with_bp(2)
    }

    /// Parse a ternary/binary expression, then any trailing right-associative
    /// assignmer chains (`a = b = c`, `c = cos(t)` as a call argument).
    fn assign_with_bp(&mut self, min_bp: u8) -> Result<Expr> {
        let mut e = self.ternary_with_bp(min_bp)?;
        while let Some(op) = self.peek_assign_op() {
            self.idx += 1;
            let rhs = self.assign_with_bp(min_bp)?;
            e = Expr::Assign {
                lhs: Box::new(e),
                op,
                rhs: Box::new(rhs),
            };
        }
        Ok(e)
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
            Sym::CaretCaret => (4, BinOp::LogicalXor, 5),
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
            // `array.length()` -> treat as property access `array.length`, consuming the `()`
            if let Expr::Member { field, .. } = &e {
                if field == "length" && self.at(Sym::LParen) {
                    self.idx += 1; // '('
                                   // length() takes no args; consume stray tokens if any then ')'
                    while !self.at(Sym::RParen) && self.peek().kind != TokKind::End {
                        // Skip any whitespace already removed; if unexpected content, consume it
                        if self.at(Sym::RParen) {
                            break;
                        }
                        // For robustness, consume one token (should be empty)
                        self.idx += 1;
                        if self.at(Sym::RParen) {
                            break;
                        }
                    }
                    let _ = self.eat(Sym::RParen);
                    continue;
                }
            }
            // Array-constructor `float[](` / `vec3[](`: strip the empty `[]` so
            // it parses as a normal constructor call `float(` / `vec3(`.
            if let Expr::Var(ref name) = e {
                if self.at(Sym::LBracket) && self.ty_of(name).is_some() {
                    // Empty `[]` directly before `(` -> `type[](` case
                    let is_empty_bracket = self
                        .toks
                        .get(self.idx + 1)
                        .is_some_and(|t| matches!(t.kind, TokKind::Sym(Sym::RBracket)));
                    let next_is_paren = self
                        .toks
                        .get(self.idx + 2)
                        .is_some_and(|t| matches!(t.kind, TokKind::Sym(Sym::LParen)));
                    if is_empty_bracket && next_is_paren {
                        self.idx += 2; // consume '[' ']'
                        continue;
                    }
                    // Also handle sized `type[N](` rarely used, consume `[expr]`
                    if !is_empty_bracket {
                        // Look ahead for matching ']' followed by '('
                        let mut j = self.idx + 1;
                        let mut depth = 1;
                        while j < self.toks.len() {
                            match &self.toks[j].kind {
                                TokKind::Sym(Sym::LBracket) => depth += 1,
                                TokKind::Sym(Sym::RBracket) => {
                                    depth -= 1;
                                    if depth == 0 {
                                        if self.toks.get(j + 1).is_some_and(|t| {
                                            matches!(t.kind, TokKind::Sym(Sym::LParen))
                                        }) {
                                            // consume up to and including ']'
                                            self.idx = j + 1;
                                        }
                                        break;
                                    }
                                }
                                _ => {}
                            }
                            j += 1;
                        }
                        if self.at(Sym::LParen) {
                            // fall through to call handling below
                        } else if j < self.toks.len() && depth == 0 {
                            continue;
                        }
                    }
                }
            }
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
                        args.push(self.assign_with_bp(3)?);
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

    fn ty_of(&self, name: &str) -> Option<Ty> {
        ty_of_custom(name, &self.custom_types)
    }
}

/// Map a GLSL type keyword or custom struct to a [`Ty`].
fn ty_of_custom(name: &str, custom: &std::collections::HashSet<String>) -> Option<Ty> {
    if let Some(t) = ty_of(name) {
        return Some(t);
    }
    if custom.contains(name) {
        return Some(Ty::Struct(name.to_string()));
    }
    None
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

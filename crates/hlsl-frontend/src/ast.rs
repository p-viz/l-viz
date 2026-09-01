//! AST for the MilkDrop subset of HLSL shader bodies.

/// A vector/scalar data type (declarations only).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ty {
    Scalar,
    Vec2,
    Vec3,
    Vec4,
    /// Matrix (rows, cols), e.g. `float2x3` is `Mat(2, 3)`.
    Mat(u32, u32),
}

/// `float x = init[, y = init2];`
#[derive(Debug, Clone, PartialEq)]
pub struct Decl {
    pub ty: Ty,
    pub name: String,
    pub init: Option<Expr>,
    /// Array declarator size (`float3 inp[5]` → `Some(Num(5))`). The element
    /// type is `ty`.
    pub array_size: Option<Expr>,
}

/// A statement.
#[derive(Debug, Clone, PartialEq)]
pub enum Stmt {
    /// Type-anchored declarations, e.g. `float a = 1, b = 2;`.
    Decls(Vec<Decl>),
    /// A bare expression, e.g. `someFunc();`.
    Expr(Expr),
    /// An assignment (plain or compound-operator), e.g. `ret = x;` / `ret *= 2;`.
    Assign { lhs: Expr, op: AssignOp, rhs: Expr },
    /// `if (cond) stmt [else stmt]`.
    If {
        cond: Expr,
        then: Box<Stmt>,
        else_: Option<Box<Stmt>>,
    },
    /// `while (cond) body`.
    While { cond: Expr, body: Box<Stmt> },
    /// `for (init; cond; step) body`.
    For {
        init: Option<Box<Stmt>>,
        cond: Option<Expr>,
        step: Option<Box<Stmt>>,
        body: Box<Stmt>,
    },
    /// `do body while (cond);`.
    DoWhile { body: Box<Stmt>, cond: Expr },
    /// `break;`.
    Break,
    /// `continue;`.
    Continue,
    /// `return [expr];`.
    Return(Option<Expr>),
    /// `{ ... }`.
    Block(Vec<Stmt>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssignOp {
    Eq,
    AddEq,
    SubEq,
    MulEq,
    DivEq,
    ModEq,
}

/// Assignment operators expanded to binary terms by the parser.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Lt,
    LtEq,
    Gt,
    GtEq,
    EqEq,
    NotEq,
    And,
    Or,
    BitAnd,
    BitOr,
    BitXor,
    ShiftL,
    ShiftR,
    Comma,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnOp {
    Neg,
    Not,
    BitNot,
    PostInc,
    PostDec,
    PreInc,
    PreDec,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    Num(f64),
    /// `true` / `false` literals.
    Bool(bool),
    /// Identifier reference.
    Var(String),
    /// Function call or vector constructor, e.g. `tex2D(...)`, `float3(...)`.
    Call {
        name: String,
        args: Vec<Expr>,
    },
    /// Swizzle / field access, e.g. `v.xy`, `(expr).xyz`.
    Member {
        base: Box<Expr>,
        field: String,
    },
    Unary {
        op: UnOp,
        inner: Box<Expr>,
    },
    Binary {
        op: BinOp,
        l: Box<Expr>,
        r: Box<Expr>,
    },
    Ternary {
        cond: Box<Expr>,
        t: Box<Expr>,
        f: Box<Expr>,
    },
    /// Subscripting, e.g. `uv[0]`.
    Index {
        base: Box<Expr>,
        index: Box<Expr>,
    },
}

/// A parsed shader program: a list of top-level statements.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ShaderProgram {
    pub body: Vec<Stmt>,
    /// User-defined helper functions collected from the body (top-level).
    pub functions: Vec<Function>,
}

/// One named parameter of a user-defined function.
#[derive(Debug, Clone, PartialEq)]
pub struct Param {
    pub ty: Ty,
    pub name: String,
}

/// A user-defined helper function, e.g. `float2 complex_div(float2 a, float2 b) { ... }`.
#[derive(Debug, Clone, PartialEq)]
pub struct Function {
    pub ret_ty: Ty,
    pub name: String,
    pub params: Vec<Param>,
    pub body: Vec<Stmt>,
}

/// A printable AST for debugging / snapshots.
pub fn pretty(program: &ShaderProgram) -> String {
    let mut out = String::new();
    for s in &program.body {
        stmt(s, 0, &mut out);
    }
    out
}

fn indent(depth: usize, out: &mut String) {
    for _ in 0..depth {
        out.push_str("  ");
    }
}

fn stmt(s: &Stmt, depth: usize, out: &mut String) {
    indent(depth, out);
    match s {
        Stmt::Expr(e) => {
            out.push_str(&format!("{}\n", expr(e)));
        }
        Stmt::Assign { lhs, op, rhs } => {
            out.push_str(&format!("{} {op:?} {}\n", expr(lhs), expr(rhs)));
        }
        Stmt::Decls(decls) => {
            for d in decls {
                out.push_str(&format!(
                    "{:?} {}{}\n",
                    d.ty,
                    d.name,
                    d.init
                        .as_ref()
                        .map(|i| format!(" = {}", expr(i)))
                        .unwrap_or_default()
                ));
            }
        }
        Stmt::If { cond, then, else_ } => {
            out.push_str(&format!("if ({}) {{\n", expr(cond)));
            stmt(then, depth + 1, out);
            indent(depth, out);
            out.push_str("}\n");
            if let Some(e) = else_ {
                indent(depth, out);
                out.push_str("else {\n");
                stmt(e, depth + 1, out);
                indent(depth, out);
                out.push_str("}\n");
            }
        }
        Stmt::While { cond, body } => {
            out.push_str(&format!("while ({}) {{\n", expr(cond)));
            stmt(body, depth + 1, out);
            indent(depth, out);
            out.push_str("}\n");
        }
        Stmt::For {
            init,
            cond,
            step,
            body,
        } => {
            out.push_str("for (");
            if let Some(i) = init {
                let mut temp = String::new();
                stmt(i, 0, &mut temp);
                out.push_str(temp.trim());
            }
            out.push_str("; ");
            if let Some(c) = cond {
                out.push_str(&expr(c));
            }
            out.push_str("; ");
            if let Some(s) = step {
                let mut temp = String::new();
                stmt(s, 0, &mut temp);
                out.push_str(temp.trim());
            }
            out.push_str(") {\n");
            stmt(body, depth + 1, out);
            indent(depth, out);
            out.push_str("}\n");
        }
        Stmt::DoWhile { body, cond } => {
            out.push_str("do {\n");
            stmt(body, depth + 1, out);
            indent(depth, out);
            out.push_str(&format!("}} while ({});\n", expr(cond)));
        }
        Stmt::Break => {
            out.push_str("break;\n");
        }
        Stmt::Continue => {
            out.push_str("continue;\n");
        }
        Stmt::Return(e) => {
            out.push_str(&format!(
                "return {}{}\n",
                e.as_ref().map(expr).unwrap_or_default(),
                if e.is_some() { "" } else { ";" }
            ));
        }
        Stmt::Block(list) => {
            out.push_str("{\n");
            for s in list {
                stmt(s, depth + 1, out);
            }
            indent(depth, out);
            out.push_str("}\n");
        }
    }
}

/// Render an expression (non-pretty, for debugging and snapshot tests).
pub fn expr(e: &Expr) -> String {
    match e {
        Expr::Num(n) => format!("{n}"),
        Expr::Bool(b) => format!("{b}"),
        Expr::Var(name) => name.clone(),
        Expr::Call { name, args } => {
            let args: Vec<String> = args.iter().map(expr).collect();
            format!("{name}({})", args.join(", "))
        }
        Expr::Member { base, field } => format!("{}.{field}", expr(base)),
        Expr::Unary { op, inner } => match op {
            UnOp::Neg => format!("-{}", expr(inner)),
            UnOp::Not => format!("!{}", expr(inner)),
            UnOp::BitNot => format!("~{}", expr(inner)),
            UnOp::PreInc => format!("++{}", expr(inner)),
            UnOp::PreDec => format!("--{}", expr(inner)),
            UnOp::PostInc => format!("{}++", expr(inner)),
            UnOp::PostDec => format!("{}--", expr(inner)),
        },
        Expr::Binary { op, l, r } => {
            let s = match op {
                BinOp::Add => "+",
                BinOp::Sub => "-",
                BinOp::Mul => "*",
                BinOp::Div => "/",
                BinOp::Mod => "%",
                BinOp::Lt => "<",
                BinOp::LtEq => "<=",
                BinOp::Gt => ">",
                BinOp::GtEq => ">=",
                BinOp::EqEq => "==",
                BinOp::NotEq => "!=",
                BinOp::And => "&&",
                BinOp::Or => "||",
                BinOp::BitAnd => "&",
                BinOp::BitOr => "|",
                BinOp::BitXor => "^",
                BinOp::ShiftL => "<<",
                BinOp::ShiftR => ">>",
                BinOp::Comma => ",",
            };
            format!("({} {s} {})", expr(l), expr(r))
        }
        Expr::Ternary { cond, t, f } => {
            format!("({} ? {} : {})", expr(cond), expr(t), expr(f))
        }
        Expr::Index { base, index } => format!("{}[{}]", expr(base), expr(index)),
    }
}

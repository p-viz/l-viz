//! AST for the MilkDrop subset of HLSL shader bodies.

/// A vector/scalar data type (declarations only).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Ty {
    Scalar,
    Vec2,
    Vec3,
    Vec4,
}

/// `float x = init[, y = init2];`
#[derive(Debug, Clone, PartialEq)]
pub struct Decl {
    pub ty: Ty,
    pub name: String,
    pub init: Option<Expr>,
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
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnOp {
    Neg,
    Not,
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
}

/// A parsed shader program: a list of top-level statements.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ShaderProgram {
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
        Expr::Unary { op, inner } => {
            let s = match op {
                UnOp::Neg => "-",
                UnOp::Not => "!",
            };
            format!("{s}{}", expr(inner))
        }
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
            };
            format!("({} {s} {})", expr(l), expr(r))
        }
        Expr::Ternary { cond, t, f } => {
            format!("({} ? {} : {})", expr(cond), expr(t), expr(f))
        }
    }
}

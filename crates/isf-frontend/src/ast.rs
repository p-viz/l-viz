//! AST for the GLSL subset used by ISF (Interactive Shader Format 2.x) shaders.

use serde::Deserialize;

/// Deserialize the `ISFVSN` field, which ISF shaders write either as a JSON
/// string (`"2"`) or as a number (`2.0`). Accept both.
fn de_version<'de, D>(d: D) -> Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let v = serde_json::Value::deserialize(d)?;
    Ok(match v {
        serde_json::Value::String(s) => Some(s),
        serde_json::Value::Number(n) => Some(n.to_string()),
        _ => None,
    })
}

/// A vector/scalar/matrix or user-defined struct data type (declarations only).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Ty {
    Scalar,
    Vec2,
    Vec3,
    Vec4,
    /// Square matrix, e.g. `mat2` / `mat3` / `mat4`.
    Mat(u32),
    /// User-defined struct name, e.g. `Vertex`, `Triangle`, `vec5`, `VR`.
    Struct(String),
}

/// A struct field declaration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructField {
    pub name: String,
    pub ty: Ty,
}

/// A user-defined struct definition.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructDef {
    pub name: String,
    pub fields: Vec<StructField>,
}

/// A function's return type: either `void` or a value type.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RetTy {
    Void,
    Value(Ty),
}

/// `NAME`/`TYPE`/`MIN`/`MAX`/`DEFAULT` metadata for one ISF input uniform.
#[derive(Debug, Clone, PartialEq, Eq, Default, serde::Deserialize)]
pub struct IsfInput {
    #[serde(alias = "NAME")]
    pub name: String,
    #[serde(rename = "type", alias = "TYPE")]
    pub type_: String,
    #[serde(alias = "MIN")]
    pub min: Option<serde_json::Value>,
    #[serde(alias = "MAX")]
    pub max: Option<serde_json::Value>,
    #[serde(alias = "DEFAULT")]
    pub default: Option<serde_json::Value>,
}

/// The per-pass `TARGET` / `PERSISTENT` metadata.
#[derive(Debug, Clone, PartialEq, Eq, Default, serde::Deserialize)]
pub struct Pass {
    #[serde(alias = "TARGET")]
    pub target: Option<String>,
    #[serde(default, alias = "PERSISTENT")]
    pub persistent: bool,
}

/// The `/*{ ... */` JSON metadata block at the head of an ISF shader.
#[derive(Debug, Clone, PartialEq, Eq, Default, serde::Deserialize)]
pub struct IsfMetadata {
    #[serde(alias = "CREDIT")]
    pub credit: Option<String>,
    #[serde(alias = "DESCRIPTION")]
    pub description: Option<String>,
    #[serde(default, alias = "CATEGORIES")]
    pub categories: Vec<String>,
    #[serde(default, alias = "INPUTS")]
    pub inputs: Vec<IsfInput>,
    #[serde(default, alias = "PASSES")]
    pub passes: Vec<Pass>,
    #[serde(default, alias = "ISFVSN", deserialize_with = "de_version")]
    pub version: Option<String>,
}

/// A top-level declaration. ISF shaders place `vec3 iResolution = vec3(...);`,
/// `float iTime;` and (from the header) uniform inputs at program scope.
#[derive(Debug, Clone, PartialEq)]
pub struct Global {
    pub ty: Ty,
    pub name: String,
    /// For an array global (`vec2 offs[4]`), the element count expression.
    pub arr_len: Option<Expr>,
    pub init: Option<Expr>,
    /// Whether this corresponds to a header input (uniform) rather than a
    /// derived/computed global.
    pub is_uniform: bool,
}

/// A user-defined GLSL function (including `main` / `mainImage`).
#[derive(Debug, Clone, PartialEq)]
pub struct Function {
    pub ret: RetTy,
    pub name: String,
    /// Parameter `(qualifier, type, name)` triples. `qualifier` is `in`, `out`,
    /// `inout`, or `""` (a by-value parameter).
    pub params: Vec<(String, Ty, String)>,
    pub body: Vec<Stmt>,
}

/// A parsed ISF shader: version directive + metadata + program globals/functions.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct IsfProgram {
    /// `#version NNN` directive value (e.g. `440`), if the shader declared one.
    pub version: Option<i32>,
    pub metadata: Vec<IsfMetadata>,
    pub structs: Vec<StructDef>,
    pub globals: Vec<Global>,
    pub funcs: Vec<Function>,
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
        /// The continuing step (typically an assignment such as `z += 1.0`).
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
    /// `discard`/`_ = expr;` style no-op (WGSL needs a consumed target).
    Discard,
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
    LogicalXor,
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
    /// Function call or vector/matrix constructor, e.g. `texture(...)`, `vec3(...)`.
    Call {
        name: String,
        args: Vec<Expr>,
    },
    /// Swizzle / field access, e.g. `c.xy`, `(expr).bgr`.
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
    Index {
        base: Box<Expr>,
        index: Box<Expr>,
    },
    /// An assignment used as a sub-expression / chained assignment
    /// (`a = b = 0;`, `mat2(c = cos(t), ...)`, `if ((d = f()) < x)`). The
    /// value of `lhs op= rhs` is `lhs` afterwards.
    Assign {
        lhs: Box<Expr>,
        op: AssignOp,
        rhs: Box<Expr>,
    },
}

/// `float x = init[, y = init2];`
#[derive(Debug, Clone, PartialEq)]
pub struct Decl {
    pub ty: Ty,
    pub name: String,
    /// For an array declarator (`vec3 m[16]`), the element count expression.
    pub arr_len: Option<Expr>,
    pub init: Option<Expr>,
}

/// A printable AST for debugging / snapshots.
pub fn pretty(program: &IsfProgram) -> String {
    let mut out = String::new();
    if let Some(v) = program.version {
        out.push_str(&format!("#version {v}\n\n"));
    }
    for g in &program.globals {
        out.push_str(&format!("{g:?} {}\n", g.name));
    }
    for f in &program.funcs {
        out.push_str(&format!("fn {}(...)\n", f.name));
    }
    out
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
                BinOp::LogicalXor => "^^",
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
        Expr::Assign { lhs, op, rhs } => format!(
            "{} {} {}",
            expr(lhs),
            match op {
                AssignOp::Eq => "=",
                AssignOp::AddEq => "+=",
                AssignOp::SubEq => "-=",
                AssignOp::MulEq => "*=",
                AssignOp::DivEq => "/=",
                AssignOp::ModEq => "%=",
            },
            expr(rhs)
        ),
    }
}

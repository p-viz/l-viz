//! Abstract syntax tree for NS-EEL2 expressions and programs.

/// A program is an ordered sequence of statements.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Program(pub Vec<Stmt>);

/// A statement.
#[derive(Debug, Clone, PartialEq)]
pub enum Stmt {
    /// A single expression statement.
    Expr(Expr),
    /// `loop (count, stmt; stmt; ...)` — repeated body (count ignored by WGSL
    /// codegen, body emitted once for validation).
    Loop { count: Expr, body: Vec<Stmt> },
}

/// Unary operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnOp {
    Neg,
    Not,
    BitNot,
}

/// Binary operators, ordered by increasing binding power in the parser.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    BoolOr,
    BoolAnd,
    BitOr,
    BitXor,
    BitAnd,
    Eq,
    Ne,
    Lt,
    LtEq,
    Gt,
    GtEq,
    Add,
    Sub,
    Mul,
    Div,
    Mod,
}

/// Expressions.
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    /// Numeric literal.
    Num(f64),
    /// Variable reference.
    Var(String),
    /// A `;`-sequenced group of expressions inside call arguments — the
    /// multi-statement arms of `if (cond, a; b, c)`. Evaluates each item in
    /// order and yields the last value (EEL statement sequencing).
    Block(Vec<Expr>),
    /// Unary application.
    Unary(UnOp, Box<Expr>),
    /// Binary application.
    Binary(BinOp, Box<Expr>, Box<Expr>),
    /// `name = value`.
    Assign(String, Box<Expr>),
    /// Function call.
    Call(String, Vec<Expr>),
    /// `megabuf(i) = v` — global-megabuffer write (stubbed by codegen).
    MegabufWrite {
        buffer: String,
        index: Box<Expr>,
        value: Box<Expr>,
    },
}

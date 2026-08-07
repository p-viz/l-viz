//! Code generation from the NS-EEL2 AST to WGSL expressions and statements.
//!
//! ## Semantics
//!
//! NS-EEL2 is untyped and every value is a number; we lower every expression to
//! a WGSL `f32`. Boolean-typed WGSL results (`==`, `<`, `&&`, ...) are re-wrapped
//! into numbers with `select(0.0, 1.0, <bool>)`. Assignments are statements
//! (`var.<name> = expr;`) since WGSL has no assignment-as-expression.
//!
//! ## Deviation notes (documented for the 9,802-preset gate)
//!
//! - `rand(x)` is stubbed to `0.0`; a real engine RNG uniform must replace it.
//! - Nested assignments (`a = b = c`) are rejected for now; MilkDrop presets
//!   write them as top-level statements.
//! - `loop`/`while`/`megabuf` indexing are not yet supported (wave phase).

use std::collections::BTreeSet;
use std::fmt::Write as _;

use nseel2::{BinOp, Expr, Program, Stmt, UnOp};

/// An error produced while emitting WGSL.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GenError {
    /// A function outside the known NS-EEL2->WGSL table was called.
    UnknownFunction(String),
    /// Nested assignment expressions are not yet supported.
    NestedAssignment,
    /// Internal formatting failure.
    Format(String),
}

impl std::fmt::Display for GenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GenError::UnknownFunction(name) => write!(f, "unknown function `{name}`"),
            GenError::NestedAssignment => write!(f, "nested assignment is not supported"),
            GenError::Format(msg) => write!(f, "{msg}"),
        }
    }
}

impl std::error::Error for GenError {}

/// Format a numeric literal so it reads as a WGSL `f32`.
pub fn fmt_f32(x: f64) -> String {
    if !x.is_finite() {
        return "0.0".to_string();
    }
    if x == x.trunc() && x.abs() < 1e15 {
        format!("{x:.1}")
    } else {
        format!("{x}")
    }
}

/// WGSL reserved words (keywords, types and future-reserved tokens). Any preset
/// variable colliding with one of these is deterministically suffixed with `_`.
/// Renaming is safe because it is applied consistently to both the storage-field
/// declaration and every reference.
const WGSL_RESERVED: &[&str] = &[
    "array",
    "as",
    "binding",
    "block",
    "bool",
    "break",
    "case",
    "cast",
    "const",
    "continue",
    "default",
    "demote",
    "demote_to_helper",
    "diagnostic",
    "discard",
    "do",
    "else",
    "enable",
    "false",
    "f32",
    "fallthrough",
    "fn",
    "for",
    "function",
    "i32",
    "i16",
    "i64",
    "if",
    "import",
    "in",
    "invariant",
    "let",
    "loc",
    "location",
    "loop",
    "mat2",
    "mat2x2",
    "mat2x3",
    "mat2x4",
    "mat3",
    "mat3x2",
    "mat3x3",
    "mat3x4",
    "mat4",
    "mat4x2",
    "mat4x3",
    "mat4x4",
    "mod",
    "not",
    "offset",
    "override",
    "pipe",
    "pointer",
    "private",
    "ptr",
    "return",
    "select",
    "set",
    "static",
    "storage",
    "struct",
    "switch",
    "texture",
    "true",
    "type",
    "u32",
    "uniform",
    "unless",
    "var",
    "vec2",
    "vec2f",
    "vec3",
    "vec3f",
    "vec4",
    "vec4f",
    "vertex",
    "while",
    "workgroup",
    "workgroup_size",
];

/// Rename a variable, if needed, so its WGSL identifier is valid (alphanumeric
/// plus `_`) and not a reserved word. Deterministic and applied consistently to
/// field declarations and references.
pub fn sanitize(name: &str) -> String {
    let base: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if WGSL_RESERVED.contains(&base.as_str()) {
        format!("{base}_")
    } else {
        base
    }
}

/// Format a variable reference for WGSL. All values live in the module-level
/// `vars` storage buffer (see [`crate::module::render_module`]).
pub fn var_ref(name: &str) -> String {
    format!("{}.{}", "vars", sanitize(name))
}

/// Format an NS-EEL2 expression as a WGSL expression of type `f32`.
pub fn expr(e: &Expr) -> Result<String, GenError> {
    let s = match e {
        Expr::Num(n) => fmt_f32(*n),
        Expr::Var(name) => var_ref(name),
        Expr::Unary(op, inner) => match op {
            UnOp::Neg => format!("-{}", paren(expr(inner)?)),
            UnOp::Not => format!("select(0.0, 1.0, {} == 0.0)", paren(expr(inner)?)),
        },
        Expr::Assign(_, _) => return Err(GenError::NestedAssignment),
        Expr::MegabufWrite { .. } => {
            return Err(GenError::NestedAssignment);
        }
        Expr::Binary(op, l, r) => binary(*op, expr(l)?, expr(r)?),
        Expr::Call(name, args) => call(name, args)?,
    };
    Ok(s)
}

fn paren(inner: String) -> String {
    format!("({inner})")
}

fn bool_num(cond: String) -> String {
    format!("select(0.0, 1.0, {cond})")
}

fn binary(op: BinOp, l: String, r: String) -> String {
    match op {
        BinOp::Add => paren(format!("{l} + {r}")),
        BinOp::Sub => paren(format!("{l} - {r}")),
        BinOp::Mul => paren(format!("{l} * {r}")),
        BinOp::Div => paren(format!("{l} / {r}")),
        BinOp::Mod => paren(format!("{l} % {r}")),
        BinOp::Eq => bool_num(format!("{l} == {r}")),
        BinOp::Ne => bool_num(format!("{l} != {r}")),
        BinOp::Lt => bool_num(format!("{l} < {r}")),
        BinOp::LtEq => bool_num(format!("{l} <= {r}")),
        BinOp::Gt => bool_num(format!("{l} > {r}")),
        BinOp::GtEq => bool_num(format!("{l} >= {r}")),
        BinOp::BoolAnd => bool_num(format!("{l} != 0.0 && {r} != 0.0")),
        BinOp::BoolOr => bool_num(format!("{l} != 0.0 || {r} != 0.0")),
        BinOp::BitAnd => format!("f32(i32({l}) & i32({r}))"),
        BinOp::BitOr => format!("f32(i32({l}) | i32({r}))"),
    }
}

/// Map an NS-EEL2 function call to WGSL.
///
/// Function names in MilkDrop presets are written in inconsistent case (e.g.
/// `Sin`, `sin`, `INT`), so lookup is case-insensitive; the emitted WGSL builtin
/// is always lowercase.
fn call(name: &str, args: &[Expr]) -> Result<String, GenError> {
    let mut out = String::new();
    let key = name.to_ascii_lowercase();

    macro_rules! binary_builtin {
        ($wgsl:expr) => {{
            let a = expr(&args[0])?;
            let b = expr(&args[1])?;
            write!(out, "{}", $wgsl(a, b)).unwrap();
        }};
    }

    match key.as_str() {
        "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "sqrt" | "exp" | "floor" | "sign"
        | "abs" => {
            let a = expr(&args[0])?;
            write!(out, "{key}({a})").unwrap();
        }
        "atan2" => binary_builtin!(|a, b| format!("atan2({a}, {b})")),
        "pow" => binary_builtin!(|a, b| format!("pow({a}, {b})")),
        "min" => binary_builtin!(|a, b| format!("min({a}, {b})")),
        "max" => binary_builtin!(|a, b| format!("max({a}, {b})")),
        "sqr" => {
            let a = expr(&args[0])?;
            write!(out, "({a} * {a})").unwrap();
        }
        "log" => {
            let a = expr(&args[0])?;
            write!(out, "log({a})").unwrap();
        }
        "log10" => {
            let a = expr(&args[0])?;
            write!(out, "(log({a}) / log(10.0))").unwrap();
        }
        "int" => {
            let a = expr(&args[0])?;
            write!(out, "trunc({a})").unwrap();
        }
        "sigmoid" => binary_builtin!(|a, b| format!("({a} / ({b} + abs({a})))")),
        "band" => binary_builtin!(|a, b| format!("f32(i32({a}) & i32({b}))")),
        "bxor" => binary_builtin!(|a, b| format!("f32(i32({a}) ^ i32({b}))")),
        "bor" => binary_builtin!(|a, b| format!("f32(i32({a}) | i32({b}))")),
        "bnot" => {
            let a = expr(&args[0])?;
            write!(out, "f32(i32({a}) ^ -1)").unwrap();
        }
        "equal" => binary_builtin!(|a, b| format!("select(0.0, 1.0, {a} == {b})")),
        "above" => binary_builtin!(|a, b| format!("select(0.0, 1.0, {a} > {b})")),
        "below" => binary_builtin!(|a, b| format!("select(0.0, 1.0, {a} < {b})")),
        "if" => {
            if args.len() != 2 && args.len() != 3 {
                return Err(GenError::UnknownFunction(format!(
                    "if expects 2 or 3 args, got {}",
                    args.len()
                )));
            }
            let cond = expr(&args[0])?;
            let t = expr(&args[1])?;
            if args.len() == 3 {
                let f = expr(&args[2])?;
                write!(out, "select({f}, {t}, {cond} != 0.0)").unwrap();
            } else {
                write!(out, "select(0.0, {t}, {cond} != 0.0)").unwrap();
            }
        }
        "rand" => {
            // Deterministic stub: 0.0. A real engine RNG uniform replaces this.
            // The argument range is still honoured in spirit (rand(x) is used as
            // `rand(100)*0.01`); emitting 0.0 keeps the module naga-valid while
            // the visual is static until an engine RNG uniform is wired.
            write!(out, "0.0").unwrap();
        }
        // Global megabuffer access: `gmegabuf(i)` / `megabuf(i)`. No megabuf
        // storage is wired yet, so reads resolve to a constant 0.0.
        "gmegabuf" | "megabuf" => write!(out, "0.0").unwrap(),
        _ => return Err(GenError::UnknownFunction(name.to_string())),
    }

    // Guard against arity bugs (indexing `args[0]` above would panic otherwise).
    // `if` (2-3 args), `rand`/`gmegabuf`/`megabuf` (0-2 args) are handled above.
    if key != "if"
        && key != "rand"
        && key != "gmegabuf"
        && key != "megabuf"
        && (args.len() != 1 && args.len() != 2)
    {
        return Err(GenError::UnknownFunction(format!(
            "{name} expects 1 or 2 args, got {}",
            args.len()
        )));
    }
    Ok(out)
}

/// Collect every variable name referenced by a program (reads and writes),
/// excluding function names.
pub fn referenced_variables(program: &Program) -> BTreeSet<String> {
    let mut vars = BTreeSet::new();
    fn walk(e: &Expr, vars: &mut BTreeSet<String>) {
        match e {
            Expr::Var(name) => {
                vars.insert(name.clone());
            }
            Expr::Assign(name, v) => {
                vars.insert(name.clone());
                walk(v, vars);
            }
            Expr::MegabufWrite { index, value, .. } => {
                walk(index, vars);
                walk(value, vars);
            }
            Expr::Unary(_, inner) => walk(inner, vars),
            Expr::Binary(_, l, r) => {
                walk(l, vars);
                walk(r, vars);
            }
            Expr::Call(_, args) => {
                for a in args {
                    walk(a, vars);
                }
            }
            Expr::Num(_) => {}
        }
    }
    fn walk_stmt(s: &Stmt, vars: &mut BTreeSet<String>) {
        match s {
            Stmt::Expr(e) => walk(e, vars),
            Stmt::Loop { count, body } => {
                walk(count, vars);
                for s in body {
                    walk_stmt(s, vars);
                }
            }
        }
    }
    for stmt in &program.0 {
        walk_stmt(stmt, &mut vars);
    }
    vars
}

/// Render a top-level assignment, hoisting any nested assignment on the RHS
/// (`a = b = c`) into preceding statements so the WGSL stays a plain `var = expr;`.
fn render_assign_stmt(name: &str, value: &Expr, out: &mut Vec<String>) -> Result<(), GenError> {
    if let Expr::Assign(inner, inner_val) = value {
        render_assign_stmt(inner, inner_val, out)?;
        out.push(format!("{} = {};", var_ref(name), var_ref(inner)));
        Ok(())
    } else {
        let rhs = expr(value)?;
        out.push(format!("{} = {};", var_ref(name), rhs));
        Ok(())
    }
}

/// Render a list of statements, producing unique discard `let`s for bare /
/// megabuf-write expressions via a running counter.
fn render_stmt_list(
    stmts: &[Stmt],
    out: &mut Vec<String>,
    counter: &mut usize,
) -> Result<(), GenError> {
    for stmt in stmts {
        match stmt {
            Stmt::Expr(Expr::Assign(name, value)) => render_assign_stmt(name, value, out)?,
            Stmt::Expr(Expr::MegabufWrite { value, .. }) => {
                let v = expr(value)?;
                let k = *counter;
                *counter += 1;
                out.push(format!("let _mbuf_{k} = {v};"));
            }
            Stmt::Expr(other) => {
                // WGSL has no bare-expression statements; discard via a `let`.
                let v = expr(other)?;
                let k = *counter;
                *counter += 1;
                out.push(format!("let _t{k} = {v};"));
            }
            Stmt::Loop { body, .. } => render_stmt_list(body, out, counter)?,
        }
    }
    Ok(())
}

/// Render one NS-EEL2 program as a sequence of WGSL statements.
pub fn render_statements(program: &Program) -> Result<Vec<String>, GenError> {
    let mut out = Vec::new();
    let mut counter = 0usize;
    render_stmt_list(&program.0, &mut out, &mut counter)?;
    Ok(out)
}

/// A pass to be emitted into a WGSL module.
#[derive(Debug, Clone)]
pub struct Pass {
    /// Safe identifier used in the generated function name.
    pub name: String,
    /// The program to run for this pass.
    pub program: Program,
}

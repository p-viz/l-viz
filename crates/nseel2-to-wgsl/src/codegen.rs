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
//! - `rand(x)` draws from a per-module PCG-style hash, not the CPU RNG.
//! - Nested assignments (`a = b = c`) are hoisted at statement level; deeper
//!   nesting inside arbitrary expressions degrades to the RHS value.
//! - Statement-level `if` lowers to a real WGSL `if/else` (branch assignments
//!   store; the untaken branch stays lazy). An `if` in pure expression
//!   position degrades to `select()` over the branch tail values; earlier
//!   statements of `;`-block branches only run at statement level.
//! - `loop`/`while` lower to REAL bounded WGSL loops at statement level,
//!   as assignment sinks, inside discarded sub-expressions, *and* when
//!   nested deep inside arithmetic expressions (hoisted to a preceding
//!   `var _hoist_N` + real loop) — iteration semantics mirror
//!   `nseel2::Interpreter` (cap, truncation, one-pass degradation for
//!   non-finite/negative counts).
//! - Assignments appearing mid-expression (e.g. `x + (y = 3)`) contribute
//!   their value but not their side effect; top-level and branch-tail
//!   assignments store normally.

use std::collections::{BTreeMap, BTreeSet};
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
    "NULL",
    "Self",
    "abs",
    "abstract",
    "acos",
    "acosh",
    "active",
    "alignas",
    "alignof",
    "all",
    "any",
    "array",
    "as",
    "asin",
    "asinh",
    "asm",
    "asm_fragment",
    "async",
    "atan",
    "atan2",
    "atanh",
    "atomic",
    "attribute",
    "auto",
    "await",
    "become",
    "binding",
    "binding_array",
    "block",
    "bool",
    "break",
    "case",
    "cast",
    "catch",
    "ceil",
    "clamp",
    "class",
    "co_await",
    "co_return",
    "co_yield",
    "coherent",
    "column_major",
    "common",
    "compile",
    "compile_fragment",
    "concept",
    "const",
    "const_assert",
    "const_cast",
    "consteval",
    "constexpr",
    "constinit",
    "continue",
    "continuing",
    "cos",
    "cosh",
    "countLeadingZeros",
    "countOneBits",
    "countTrailingZeros",
    "crate",
    "cross",
    "debugger",
    "decltype",
    "default",
    "degrees",
    "delete",
    "demote",
    "demote_to_helper",
    "determinant",
    "diagnostic",
    "discard",
    "distance",
    "do",
    "dot",
    "dynamic_cast",
    "else",
    "enable",
    "enum",
    "exp",
    "exp2",
    "explicit",
    "export",
    "extends",
    "extern",
    "external",
    "extractBits",
    "f16",
    "f32",
    "faceForward",
    "fallthrough",
    "false",
    "filter",
    "final",
    "finally",
    "firstLeadingBit",
    "firstTrailingBit",
    "floor",
    "fma",
    "fn",
    "for",
    "fract",
    "frexp",
    "friend",
    "from",
    "function",
    "fxgroup",
    "get",
    "goto",
    "handle",
    "highp",
    "i16",
    "i32",
    "i64",
    "if",
    "impl",
    "implements",
    "import",
    "in",
    "inline",
    "inout",
    "insertBits",
    "instanceof",
    "interface",
    "invariant",
    "inverseSqrt",
    "isinstance",
    "ldexp",
    "length",
    "let",
    "line",
    "loc",
    "location",
    "log",
    "log2",
    "loop",
    "lowp",
    "macro",
    "macro_rules",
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
    "match",
    "max",
    "mediump",
    "meta",
    "min",
    "mix",
    "mod",
    "modf",
    "module",
    "move",
    "mut",
    "mutable",
    "namespace",
    "new",
    "nil",
    "noexcept",
    "noinline",
    "noperspective",
    "normalize",
    "not",
    "null",
    "nullptr",
    "of",
    "offset",
    "operator",
    "out",
    "override",
    "package",
    "packoffset",
    "partition",
    "pass",
    "patch",
    "pipe",
    "pixelfragment",
    "pointer",
    "pow",
    "precise",
    "precision",
    "premerge",
    "priv",
    "private",
    "protected",
    "ptr",
    "pub",
    "public",
    "radians",
    "readonly",
    "ref",
    "reflect",
    "refract",
    "regardless",
    "register",
    "reinterpret_cast",
    "requires",
    "resource",
    "restrict",
    "return",
    "reverseBits",
    "ring",
    "round",
    "row_major",
    "safe",
    "sample",
    "sampler",
    "sampler_comparison",
    "saturate",
    "scoped",
    "sealed",
    "select",
    "self",
    "set",
    "shared",
    "shared_memory",
    "sign",
    "sin",
    "sinh",
    "sizeof",
    "smooth",
    "smoothstep",
    "snorm",
    "sqrt",
    "static",
    "static_assert",
    "static_cast",
    "std",
    "step",
    "storage",
    "struct",
    "subroutine",
    "super",
    "switch",
    "tan",
    "tanh",
    "target",
    "template",
    "texture",
    "texture_1d",
    "texture_2d",
    "texture_2d_array",
    "texture_3d",
    "texture_cube",
    "texture_cube_array",
    "texture_multisampled_2d",
    "texture_storage_1d",
    "texture_storage_2d",
    "texture_storage_2d_array",
    "texture_storage_3d",
    "this",
    "thread_local",
    "throw",
    "trait",
    "transpose",
    "true",
    "trunc",
    "try",
    "type",
    "typedef",
    "typeid",
    "typename",
    "typeof",
    "u16",
    "u32",
    "u64",
    "uniform",
    "union",
    "unless",
    "unorm",
    "unsafe",
    "unsized",
    "use",
    "using",
    "var",
    "varying",
    "vec2",
    "vec2f",
    "vec2h",
    "vec2i",
    "vec2u",
    "vec3",
    "vec3f",
    "vec3h",
    "vec3i",
    "vec3u",
    "vec4",
    "vec4f",
    "vec4h",
    "vec4i",
    "vec4u",
    "vertex",
    "virtual",
    "volatile",
    "wgsl",
    "where",
    "while",
    "with",
    "workgroup",
    "workgroup_size",
    "writeonly",
    "yield",
];

/// Rename a variable, if needed, so its WGSL identifier is valid (alphanumeric
/// plus `_`) and not a reserved word. Deterministic and applied consistently to
/// field declarations and references.
pub fn sanitize(name: &str) -> String {
    let mut base: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if base.starts_with("__") {
        base = format!("v{base}");
    }
    let lower = base.to_ascii_lowercase();
    if WGSL_RESERVED.contains(&base.as_str()) || WGSL_RESERVED.contains(&lower.as_str()) {
        format!("{base}_")
    } else {
        base
    }
}

/// Format a variable reference for WGSL. All values live in the module-level
/// `vars` storage buffer (see [`crate::module::render_module`]).
pub fn var_ref(name: &str) -> String {
    if name.starts_with("_hoist_") {
        return sanitize(name);
    }
    format!("{}.{}", "vars", sanitize(name))
}

/// Format an NS-EEL2 expression as a WGSL expression of type `f32`.
pub fn expr(e: &Expr) -> Result<String, GenError> {
    let s = match e {
        Expr::Num(n) => fmt_f32(*n),
        Expr::Var(name) => var_ref(name),
        // Expression position cannot hold statements: a `;`-block contributes
        // its final value (earlier side effects only survive at statement
        // level, where `if` lowers to real WGSL branches).
        Expr::Block(items) => match items.last() {
            Some(last) => expr(last)?,
            None => "0.0".to_string(),
        },
        Expr::Unary(op, inner) => match op {
            UnOp::Neg => format!("-{}", paren(expr(inner)?)),
            UnOp::Not => format!("select(0.0, 1.0, {} == 0.0)", paren(expr(inner)?)),
            UnOp::BitNot => format!("f32(i32({}) ^ -1)", paren(expr(inner)?)),
        },
        Expr::Assign(_name, rhs) => {
            let r = expr(rhs)?;
            return Ok(format!("({})", r));
        }
        Expr::MegabufWrite { value, .. } => {
            let v = expr(value)?;
            return Ok(format!("({})", v));
        }
        Expr::Binary(op, l, r) => binary(*op, expr(l)?, expr(r)?),
        Expr::Call(name, args) => call(name, args)?,
    };
    Ok(s)
}

fn paren(inner: String) -> String {
    format!("({inner})")
}

/// EEL `pow` semantics for WGSL (C `powf` parity): negative bases with
/// integral exponents flip sign; negative base with a fractional exponent is
/// NaN. Included in every module prelude that can contain `pow`.
pub const EEL_MATH_PRELUDE: &str = r#"fn _eel_pow(a: f32, b: f32) -> f32 {
    if (a >= 0.0) { return pow(a, b); }
    let r = round(b);
    if (abs(r - b) > 1e-9) { return bitcast<f32>(0x7fc00000u); }
    return select(pow(-a, b), -pow(-a, b), (r % 2.0) != 0.0);
}
// Half-away-from-zero rounding matching Rust f64::round (which the nseel2
// interpreter uses for `mod()`/bitwise operand coercion). WGSL round() is
// half-to-even and splits at exact .5 (e.g. round(0.5): 1.0 vs 0.0),
// desyncing beat-detector accumulators within seconds.
fn _eel_round(v: f32) -> f32 {
    return select(floor(v + 0.5), ceil(v - 0.5), v < 0.0);
}
// MilkDrop2 / projectM (`projectm-eval`) division & modulo by zero return 0.0
// so uninitialized frame-0 denominators never poison persistent state with NaN.
fn _eel_div(a: f32, b: f32) -> f32 {
    if (abs(b) < 1e-30) { return 0.0; }
    return a / b;
}
fn _eel_mod(a: f32, b: f32) -> f32 {
    if (abs(b) < 1e-30) { return 0.0; }
    return a % b;
}
"#;

fn bool_num(cond: String) -> String {
    format!("select(0.0, 1.0, {cond})")
}

/// Peel whitespace and up to two layers of OUTER parentheses after an
/// optional leading sign: `"-( 1.0 )"` → body `"1.0"` (sign preserved via
/// the caller re-checking).
fn peeled_body(s: &str) -> (&str, bool) {
    let mut t = s.trim();
    let mut negated = false;
    if let Some(rest) = t.strip_prefix('-') {
        negated = true;
        t = rest.trim();
    } else {
        t = t.strip_prefix('+').unwrap_or(t).trim();
    }
    for _ in 0..2 {
        let inner = t.strip_prefix('(').and_then(|r| r.strip_suffix(')'));
        match inner {
            Some(i) => t = i.trim(),
            None => break,
        }
    }
    (t, negated)
}

fn is_literal_zero(s: &str) -> bool {
    let (body, _) = peeled_body(s);
    matches!(body, "0" | "0.0" | "0." | ".0")
}

fn is_literal_neg_one(s: &str) -> bool {
    let (body, negated) = peeled_body(s);
    negated && matches!(body, "1" | "1.0" | "1.")
}

fn is_literal_negative(s: &str) -> bool {
    let t = s.trim();
    t.starts_with('-') || peeled_body(s).1
}

fn is_literal_non_positive(s: &str) -> bool {
    is_literal_zero(s) || is_literal_negative(s)
}

fn is_nonzero_literal(s: &str) -> bool {
    let (body, _) = peeled_body(s);
    body.parse::<f64>()
        .is_ok_and(|v| v.is_finite() && v.abs() >= 1e-30)
}

fn is_loop_or_while(name: &str, args: &[Expr]) -> bool {
    (name.eq_ignore_ascii_case("loop") && args.len() >= 2)
        || (name.eq_ignore_ascii_case("while") && !args.is_empty())
}

fn is_exec_name(name: &str) -> bool {
    matches!(
        name.to_ascii_lowercase().as_str(),
        "exec2" | "exec3" | "exec4" | "exec5"
    )
}

fn binary(op: BinOp, l: String, r: String) -> String {
    match op {
        BinOp::Add => paren(format!("{l} + {r}")),
        BinOp::Sub => paren(format!("{l} - {r}")),
        BinOp::Mul => paren(format!("{l} * {r}")),
        BinOp::Div => {
            if is_literal_zero(&r) {
                "0.0".to_string()
            } else if is_nonzero_literal(&r) {
                paren(format!("{l} / {r}"))
            } else {
                format!("_eel_div({l}, {r})")
            }
        }
        BinOp::Mod => {
            if is_literal_zero(&r) {
                "0.0".to_string()
            } else if is_nonzero_literal(&r) {
                paren(format!("{l} % {r}"))
            } else {
                format!("_eel_mod({l}, {r})")
            }
        }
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
        BinOp::BitXor => format!("f32(i32({l}) ^ i32({r}))"),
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
            if args.len() >= 2 {
                let a = expr(&args[0])?;
                let b = expr(&args[1])?;
                write!(out, "{}", $wgsl(a, b)).unwrap();
            } else if args.len() == 1 {
                let a = expr(&args[0])?;
                write!(out, "{}", $wgsl(a.clone(), a.clone())).unwrap();
            } else {
                write!(out, "0.0").unwrap();
            }
        }};
    }

    match key.as_str() {
        "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "exp" | "floor" | "sign" | "abs" => {
            if let Some(a0) = args.first() {
                let a = expr(a0)?;
                write!(out, "{key}({a})").unwrap();
            } else {
                write!(out, "0.0").unwrap();
            }
        }
        "sqrt" => {
            if let Some(a0) = args.first() {
                let a = expr(a0)?;
                write!(out, "sqrt(abs({a}))").unwrap();
            } else {
                write!(out, "0.0").unwrap();
            }
        }
        "atan2" => binary_builtin!(|a, b| format!("atan2({a}, {b})")),
        "pow" => binary_builtin!(|a: String, b: String| {
            if is_literal_neg_one(&a) {
                // Exact and cheap for the classic `pow(-1, n)` idiom.
                format!("select(1.0, -1.0, ({b} % 2.0) != 0.0)")
            } else {
                format!("_eel_pow({a}, {b})")
            }
        }),
        "min" => binary_builtin!(|a, b| format!("min({a}, {b})")),
        "max" => binary_builtin!(|a, b| format!("max({a}, {b})")),
        "sqr" => {
            if let Some(a0) = args.first() {
                let a = expr(a0)?;
                write!(out, "({a} * {a})").unwrap();
            } else {
                write!(out, "0.0").unwrap();
            }
        }
        "log" => {
            if let Some(a0) = args.first() {
                let a = expr(a0)?;
                if is_literal_non_positive(&a) {
                    write!(out, "log(1e-6)").unwrap();
                } else {
                    write!(out, "log({a})").unwrap();
                }
            } else {
                write!(out, "0.0").unwrap();
            }
        }
        "log10" => {
            if let Some(a0) = args.first() {
                let a = expr(a0)?;
                if is_literal_non_positive(&a) {
                    write!(out, "(log(1e-6) / log(10.0))").unwrap();
                } else {
                    write!(out, "(log({a}) / log(10.0))").unwrap();
                }
            } else {
                write!(out, "0.0").unwrap();
            }
        }
        "int" => {
            if let Some(a0) = args.first() {
                let a = expr(a0)?;
                write!(out, "trunc({a})").unwrap();
            } else {
                write!(out, "0.0").unwrap();
            }
        }
        "sigmoid" => binary_builtin!(|a, b| format!("(1.0 / (1.0 + exp(-({a} * {b}))))")),
        "band" => binary_builtin!(|a, b| format!("f32(i32({a}) & i32({b}))")),
        "bxor" => binary_builtin!(|a, b| format!("f32(i32({a}) ^ i32({b}))")),
        "bor" => binary_builtin!(|a, b| format!("f32(i32({a}) | i32({b}))")),
        "shr" => binary_builtin!(|a, b| format!("f32(i32({a}) >> max(i32({b}), 0))")),
        "shl" => binary_builtin!(|a, b| format!("f32(i32({a}) << max(i32({b}), 0))")),
        "b2n" => {
            if let Some(a0) = args.first() {
                let a = expr(a0)?;
                write!(out, "select(0.0, 1.0, {a} > 0.0)").unwrap();
            } else {
                write!(out, "0.0").unwrap();
            }
        }
        "inv" => {
            if let Some(a0) = args.first() {
                let a = expr(a0)?;
                write!(out, "select(0.0, 1.0 / ({a}), abs({a}) >= 1e-12)").unwrap();
            } else {
                write!(out, "0.0").unwrap();
            }
        }
        "mod" => binary_builtin!(|a, b| format!(
            // Guarded divisor: round(b), or 1 when that is 0. NOTE the select
            // order — select(false_value, true_value, cond) — which was once
            // inverted here (always dividing by 1), deadening beat-detector
            // families like MilkDrop2077.0009 on the GPU path.
            "f32(i32(_eel_round({a})) % select(i32(_eel_round({b})), 1, i32(_eel_round({b})) == 0))"
        )),
        "bnot" => {
            if let Some(a0) = args.first() {
                let a = expr(a0)?;
                // LOGICAL not (production parity despite the historical name).
                write!(out, "select(0.0, 1.0, {a} == 0.0)").unwrap();
            } else {
                write!(out, "0.0").unwrap();
            }
        }
        "equal" => binary_builtin!(|a, b| format!("select(0.0, 1.0, abs({a} - {b}) < 1e-9)")),
        "above" => binary_builtin!(|a, b| format!("select(0.0, 1.0, {a} > {b})")),
        "below" => binary_builtin!(|a, b| format!("select(0.0, 1.0, {a} < {b})")),
        "exec2" | "exec3" | "exec4" | "exec5" => {
            if let Some(last) = args.last() {
                let v = expr(last)?;
                write!(out, "{v}").unwrap();
            } else {
                write!(out, "0.0").unwrap();
            }
        }
        "loop" | "while" => {
            if args.len() >= 2 {
                let v = expr(&args[1])?;
                write!(out, "{v}").unwrap();
            } else {
                write!(out, "0.0").unwrap();
            }
        }
        "if" => {
            if args.is_empty() {
                write!(out, "0.0").unwrap();
            } else {
                let cond = expr(&args[0])?;
                let t = if args.len() >= 2 {
                    expr(&args[1])?
                } else {
                    "0.0".to_string()
                };
                let f = if args.len() >= 3 {
                    expr(&args[2])?
                } else {
                    "0.0".to_string()
                };
                // Truthiness is > 0 (production parity).
                write!(out, "select({f}, {t}, {cond} > 0.0)").unwrap();
            }
        }
        "rand" => {
            if let Some(a0) = args.first() {
                let n = expr(a0)?;
                write!(out, "floor(_rand_next() * ({n}))").unwrap();
            } else {
                write!(out, "_rand_next()").unwrap();
            }
        }
        // Megabuffer reads resolve through module-provided helpers; writes in
        // expression position degrade to their value (statement forms store).
        "megabuf" | "read_megabuf" => {
            if let Some(a0) = args.first() {
                let i = expr(a0)?;
                write!(out, "_mb_read({i})").unwrap();
            } else {
                write!(out, "0.0").unwrap();
            }
        }
        "gmegabuf" | "read_gmegabuf" => {
            if let Some(a0) = args.first() {
                let i = expr(a0)?;
                write!(out, "_gm_read({i})").unwrap();
            } else {
                write!(out, "0.0").unwrap();
            }
        }
        "assign_megabuf" | "assign_gmegabuf" => {
            if let Some(v) = args.get(1) {
                let val = expr(v)?;
                write!(out, "{val}").unwrap();
            } else {
                write!(out, "0.0").unwrap();
            }
        }
        // `assign(target, value)` in pure expression position contributes its
        // value; the store only happens at statement level (see renderers).
        "assign" => {
            if let Some(v) = args.get(1) {
                let val = expr(v)?;
                write!(out, "({val})").unwrap();
            } else {
                write!(out, "0.0").unwrap();
            }
        }
        // Unknown calls fallback to 0.0.
        _ => write!(out, "0.0").unwrap(),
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
            Expr::Block(items) => {
                for item in items {
                    walk(item, vars);
                }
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
/// An `if` RHS with `;`-block branches lowers to a real WGSL if/else.
fn render_assign_stmt(
    name: &str,
    value: &Expr,
    out: &mut Vec<String>,
    counter: &mut usize,
) -> Result<(), GenError> {
    let target = var_ref(name);
    if let Expr::Call(cname, args) = value {
        if cname.eq_ignore_ascii_case("if") && args.len() >= 2 && args_contain_block(args) {
            let else_items = args.get(2).map(branch_items);
            return render_if_stmt(
                &args[0],
                branch_items(&args[1]),
                else_items,
                Some(&target),
                out,
                counter,
            );
        }
        if is_loop_or_while(cname, args) {
            // Real bounded WGSL loop storing the final iteration's tail value.
            return render_loop_call_global(cname, args, Some(&target), out, counter);
        }
    }
    if let Expr::Assign(inner, inner_val) = value {
        render_assign_stmt(inner, inner_val, out, counter)?;
        out.push(format!("{} = {};", target, var_ref(inner)));
        Ok(())
    } else {
        let rhs = expr_hoisted_global(value, out, counter)?;
        out.push(format!("{} = {};", target, rhs));
        Ok(())
    }
}

/// Emit `if (<cond> > 0.0) { .. } else { .. }` in the global `vars.*` scope;
/// each branch ends by storing its final value into `sink` when provided,
/// otherwise discarding it via a unique `let`.
fn render_if_stmt(
    cond: &Expr,
    then_items: &[Expr],
    else_items: Option<&[Expr]>,
    sink: Option<&str>,
    out: &mut Vec<String>,
    counter: &mut usize,
) -> Result<(), GenError> {
    let cond_wgsl = expr_hoisted_global(cond, out, counter)?;
    out.push(format!("if {cond_wgsl} > 0.0 {{"));
    render_branch_body(then_items, sink, out, counter)?;
    out.push("} else {".to_string());
    match else_items {
        Some(items) => render_branch_body(items, sink, out, counter)?,
        None => {
            if let Some(t) = sink {
                out.push(format!("    {t} = 0.0;"));
            }
        }
    }
    out.push("}".to_string());
    Ok(())
}

fn render_branch_body(
    items: &[Expr],
    sink: Option<&str>,
    out: &mut Vec<String>,
    counter: &mut usize,
) -> Result<(), GenError> {
    if items.is_empty() {
        if let Some(t) = sink {
            out.push(format!("    {t} = 0.0;"));
        }
        return Ok(());
    }
    for item in &items[..items.len() - 1] {
        render_discard_global(item, out, counter)?;
    }
    let tail = &items[items.len() - 1];
    match tail {
        Expr::Block(subs) => return render_branch_body(subs, sink, out, counter),
        Expr::Call(name, args) if is_exec_name(name) && !args.is_empty() => {
            return render_branch_body(args, sink, out, counter);
        }
        Expr::Call(name, args) if name.eq_ignore_ascii_case("if") && args.len() >= 2 => {
            let else_items = args.get(2).map(branch_items);
            return render_if_stmt(
                &args[0],
                branch_items(&args[1]),
                else_items,
                sink,
                out,
                counter,
            );
        }
        Expr::Call(name, args) if is_loop_or_while(name, args) => {
            return render_loop_call_global(name, args, sink, out, counter);
        }
        Expr::Assign(n, v) => {
            render_assign_stmt(n, v, out, counter)?;
            if let Some(t) = sink {
                out.push(format!("    {t} = {};", var_ref(n)));
            }
            return Ok(());
        }
        _ => {}
    }
    let tail_val = match tail {
        // `assign(var, v)` keeps its variable store in tail position; the
        // buffer-less module family stubs megabuf-target stores. The value
        // is evaluated once into a temp (store + tail share it).
        Expr::Call(name, args) if name.eq_ignore_ascii_case("assign") && args.len() == 2 => {
            match &args[0] {
                Expr::Var(var_name) => {
                    let r = expr_hoisted_global(&args[1], out, counter)?;
                    let k = *counter;
                    *counter += 1;
                    out.push(format!("let _sv{k} = {r};"));
                    out.push(format!("{} = _sv{k};", var_ref(var_name)));
                    format!("_sv{k}")
                }
                _ => expr_hoisted_global(args.get(1).unwrap(), out, counter)?,
            }
        }
        other => expr_hoisted_global(other, out, counter)?,
    };
    match sink {
        Some(t) => out.push(format!("    {t} = {tail_val};")),
        None => {
            let k = *counter;
            *counter += 1;
            out.push(format!("let _t{k} = {tail_val};"));
        }
    }
    Ok(())
}

/// Emit a REAL bounded WGSL loop for `loop(count, body)`, 1-arg `while(body)`,
/// or 2-arg `while(cond, body)` (global `vars.*` family). Semantics mirror
/// [`nseel2::Interpreter`] — see [`render_loop_call_local`].
fn render_loop_call_global(
    kind: &str,
    args: &[Expr],
    sink: Option<&str>,
    out: &mut Vec<String>,
    counter: &mut usize,
) -> Result<(), GenError> {
    let k = *counter;
    *counter += 1;
    let cap = nseel2::MAX_LOOP_ITERATIONS;
    let value_sink = sink.map(|_| format!("_lv{k}"));
    out.push("{".to_string());
    match kind.to_ascii_lowercase().as_str() {
        "loop" => {
            let items = branch_items(&args[1]);
            let n = expr(&args[0])?;
            out.push(format!("    let _ln{k} = {n};"));
            out.push(format!(
                "    let _lm{k} = select(1u, u32(clamp(floor(_ln{k}), 0.0, {cap}.0)), (abs(_ln{k}) <= 3.4028235e38) && (_ln{k} >= 0.0));"
            ));
            out.push(format!("    var _li{k}: u32 = 0u;"));
            if value_sink.is_some() {
                out.push(format!("    var _lv{k}: f32 = 0.0;"));
            }
            out.push("    loop {".to_string());
            out.push(format!("        if (_li{k} >= _lm{k}) {{ break; }}"));
            render_branch_body(items, value_sink.as_deref(), out, counter)?;
            out.push(format!("        _li{k} = _li{k} + 1u;"));
            out.push("    }".to_string());
        }
        _ if args.len() == 1 => {
            // 1-arg `while(body)` (commonly `while(exec2(stmts, cond))`):
            // evaluate `body` each iteration and keep looping while result > 0.
            let wc = format!("_wc{k}");
            out.push(format!("    var _li{k}: u32 = 0u;"));
            out.push(format!("    var {wc}: f32 = 0.0;"));
            if value_sink.is_some() {
                out.push(format!("    var _lv{k}: f32 = 0.0;"));
            }
            out.push("    loop {".to_string());
            render_branch_body(branch_items(&args[0]), Some(&wc), out, counter)?;
            if value_sink.is_some() {
                out.push(format!("        _lv{k} = {wc};"));
            }
            out.push(format!("        if (!({wc} > 0.0)) {{ break; }}"));
            out.push(format!("        _li{k} = _li{k} + 1u;"));
            out.push(format!("        if (_li{k} >= {cap}u) {{ break; }}"));
            out.push("    }".to_string());
        }
        _ => {
            // 2-arg `while(cond, body)`: condition text is embedded in the loop
            // so it re-evaluates every iteration, exactly like the interpreter.
            let items = branch_items(&args[1]);
            let cond = expr(&args[0])?;
            out.push(format!("    var _li{k}: u32 = 0u;"));
            if value_sink.is_some() {
                out.push(format!("    var _lv{k}: f32 = 0.0;"));
            }
            out.push("    loop {".to_string());
            out.push(format!("        if (!({cond} > 0.0)) {{ break; }}"));
            render_branch_body(items, value_sink.as_deref(), out, counter)?;
            out.push(format!("        _li{k} = _li{k} + 1u;"));
            out.push(format!("        if (_li{k} >= {cap}u) {{ break; }}"));
            out.push("    }".to_string());
        }
    }
    if let Some(t) = sink {
        out.push(format!("    {t} = _lv{k};"));
    }
    out.push("}".to_string());
    Ok(())
}

/// Hoist `loop`/`while` calls nested deep inside arithmetic expressions
/// (Binary/Unary/Assign/Megabuf) into real bounded WGSL loops. Each deep
/// call is replaced with a fresh `var _hoist_N` and a preceding
/// `render_loop_call_global` that stores its final tail value into the
/// temp. Loops that are already handled at statement/assignment-sink/
/// branch-body level are not hoisted — only those that would otherwise
/// degrade via `call()` to a single tail evaluation.
fn hoist_deep_loops_global(
    expr: &Expr,
    out: &mut Vec<String>,
    counter: &mut usize,
) -> Result<Expr, GenError> {
    match expr {
        Expr::Call(name, args) if is_loop_or_while(name, args) => {
            // Deep loop — hoist to a real bounded loop.
            let temp = format!("_hoist_{}", *counter);
            *counter += 1;
            out.push(format!("var {temp}: f32 = 0.0;"));
            render_loop_call_global(name, args, Some(&temp), out, counter)?;
            Ok(Expr::Var(temp))
        }
        Expr::Call(name, args) => {
            // Do not recurse into `if`/`exec2..5` branches — those have
            // their own statement-level lowering (real branches) and hoisting
            // inside them would make side effects unconditional.
            let lower = name.to_ascii_lowercase();
            if matches!(lower.as_str(), "if" | "exec2" | "exec3" | "exec4" | "exec5") {
                return Ok(expr.clone());
            }
            let mut new_args = Vec::with_capacity(args.len());
            for a in args {
                new_args.push(hoist_deep_loops_global(a, out, counter)?);
            }
            Ok(Expr::Call(name.clone(), new_args))
        }
        Expr::Binary(op, l, r) => {
            let nl = hoist_deep_loops_global(l, out, counter)?;
            let nr = hoist_deep_loops_global(r, out, counter)?;
            Ok(Expr::Binary(*op, Box::new(nl), Box::new(nr)))
        }
        Expr::Unary(op, inner) => {
            let ninner = hoist_deep_loops_global(inner, out, counter)?;
            Ok(Expr::Unary(*op, Box::new(ninner)))
        }
        Expr::Assign(name, v) => {
            let nv = hoist_deep_loops_global(v, out, counter)?;
            Ok(Expr::Assign(name.clone(), Box::new(nv)))
        }
        Expr::Block(items) => {
            let mut new_items = Vec::with_capacity(items.len());
            for it in items {
                new_items.push(hoist_deep_loops_global(it, out, counter)?);
            }
            Ok(Expr::Block(new_items))
        }
        Expr::MegabufWrite {
            buffer,
            index,
            value,
        } => {
            let nidx = hoist_deep_loops_global(index, out, counter)?;
            let nval = hoist_deep_loops_global(value, out, counter)?;
            Ok(Expr::MegabufWrite {
                buffer: buffer.clone(),
                index: Box::new(nidx),
                value: Box::new(nval),
            })
        }
        _ => Ok(expr.clone()),
    }
}

fn expr_hoisted_global(
    e: &Expr,
    out: &mut Vec<String>,
    counter: &mut usize,
) -> Result<String, GenError> {
    let hoisted = hoist_deep_loops_global(e, out, counter)?;
    expr(&hoisted)
}

fn render_discard_global(
    item: &Expr,
    out: &mut Vec<String>,
    counter: &mut usize,
) -> Result<(), GenError> {
    match item {
        Expr::Assign(name, value) => render_assign_stmt(name, value, out, counter),
        Expr::Block(subs) => {
            for sub in subs {
                render_discard_global(sub, out, counter)?;
            }
            Ok(())
        }
        // Nested control flow keeps its semantics inside loop/branch bodies.
        Expr::Call(name, args) if name.eq_ignore_ascii_case("if") && args.len() >= 2 => {
            let else_items = args.get(2).map(branch_items);
            render_if_stmt(
                &args[0],
                branch_items(&args[1]),
                else_items,
                None,
                out,
                counter,
            )
        }
        Expr::Call(name, args) if is_loop_or_while(name, args) => {
            render_loop_call_global(name, args, None, out, counter)
        }
        Expr::Call(name, args) if is_exec_name(name) && !args.is_empty() => {
            for a in args {
                render_discard_global(a, out, counter)?;
            }
            Ok(())
        }
        // `assign(var, v)` keeps its variable store mid-body; megabuf-target
        // forms stay value-only stubs in this buffer-less module family.
        Expr::Call(name, args) if name.eq_ignore_ascii_case("assign") && args.len() == 2 => {
            match &args[0] {
                Expr::Var(var_name) => {
                    let v = expr_hoisted_global(&args[1], out, counter)?;
                    out.push(format!("{} = {v};", var_ref(var_name)));
                    Ok(())
                }
                _ => Ok(()),
            }
        }
        other => {
            let v = expr_hoisted_global(other, out, counter)?;
            let k = *counter;
            *counter += 1;
            out.push(format!("let _t{k} = {v};"));
            Ok(())
        }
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
            Stmt::Expr(Expr::Assign(name, value)) => render_assign_stmt(name, value, out, counter)?,
            Stmt::Expr(Expr::MegabufWrite { value, .. }) => {
                let v = expr_hoisted_global(value, out, counter)?;
                let k = *counter;
                *counter += 1;
                out.push(format!("let _mbuf_{k} = {v};"));
            }
            // Statement-level `if`: lower to real WGSL branches so branch
            // assignments store and the untaken branch stays lazy.
            Stmt::Expr(Expr::Call(name, args))
                if name.eq_ignore_ascii_case("if") && args.len() >= 2 =>
            {
                let else_items = args.get(2).map(branch_items);
                render_if_stmt(
                    &args[0],
                    branch_items(&args[1]),
                    else_items,
                    None,
                    out,
                    counter,
                )?;
            }
            Stmt::Expr(Expr::Call(name, args)) if is_loop_or_while(name, args) => {
                // REAL bounded WGSL loop (CPU Interpreter iteration parity).
                render_loop_call_global(name, args, None, out, counter)?;
            }
            // Statement-level `assign(target, value)`.
            Stmt::Expr(Expr::Call(name, args))
                if name.eq_ignore_ascii_case("assign") && args.len() == 2 =>
            {
                match &args[0] {
                    Expr::Var(var_name) => {
                        let v = expr_hoisted_global(&args[1], out, counter)?;
                        out.push(format!("{} = {v};", var_ref(var_name)));
                    }
                    Expr::Call(fname, fargs)
                        if fargs.len() == 1
                            && matches!(
                                fname.to_ascii_lowercase().as_str(),
                                "megabuf" | "read_megabuf" | "gmegabuf" | "read_gmegabuf"
                            ) =>
                    {
                        // No megabuf buffers in the generic module: value-only.
                        let v = expr_hoisted_global(&args[1], out, counter)?;
                        let k = *counter;
                        *counter += 1;
                        out.push(format!("let _mbuf_{k} = {v};"));
                    }
                    _ => return Err(GenError::NestedAssignment),
                }
            }
            // exec2..5: evaluate every argument as a statement so stores take effect.
            Stmt::Expr(Expr::Call(name, args)) if is_exec_name(name) && !args.is_empty() => {
                for a in args {
                    render_discard_global(a, out, counter)?;
                }
            }
            Stmt::Expr(other) => {
                // WGSL has no bare-expression statements; discard via a `let`.
                let v = expr_hoisted_global(other, out, counter)?;
                let k = *counter;
                *counter += 1;
                out.push(format!("let _t{k} = {v};"));
            }
            Stmt::Loop { count, body } => {
                // Parser-form `loop (count, stmt; ...)`: lower through the
                // same real-loop path as call-form loops.
                let items: Vec<Expr> = body
                    .iter()
                    .map(|s| match s {
                        Stmt::Expr(e) => e.clone(),
                        Stmt::Loop { .. } => Expr::Num(0.0), // parser never nests here
                    })
                    .collect();
                let args = [count.clone(), Expr::Block(items)];
                render_loop_call_global("loop", &args, None, out, counter)?;
            }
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

/// Collect every variable name a program ASSIGNS to (write targets only,
/// including nested `a = b = c` chains). Hosts use this to detect presets
/// whose equations mutate structure-bearing parameters at runtime.
pub fn assigned_variables(program: &Program) -> BTreeSet<String> {
    let mut vars = BTreeSet::new();
    fn walk(e: &Expr, vars: &mut BTreeSet<String>) {
        match e {
            Expr::Assign(name, v) => {
                vars.insert(name.clone());
                walk(v, vars);
            }
            Expr::Block(items) => {
                for item in items {
                    walk(item, vars);
                }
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
            Expr::Call(name, args) => {
                // `assign(target, value)` is a real store builtin — its
                // identifier first argument is a write target.
                if name == "assign"
                    && let Some(Expr::Var(target)) = args.first()
                {
                    vars.insert(target.clone());
                }
                for a in args {
                    walk(a, vars);
                }
            }
            _ => {}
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

fn qvar_index(name: &str) -> Option<usize> {
    let lower = name.to_ascii_lowercase();
    if let Some(rest) = lower.strip_prefix('q')
        && let Ok(n) = rest.parse::<usize>()
        && (1..=32).contains(&n)
    {
        return Some(n - 1);
    }
    None
}

std::thread_local! {
    /// True while lowering compute kernels whose `_gm` buffer is `read_write`
    /// (`per_frame`, `per_vertex`, `shape_exec`, `wave_exec`), so `reg00..reg99`
    /// compile directly to `_gm[MEGABUF_SLOTS + idx]`. False in read-only
    /// fragment passes (`per_pixel`).
    static LIVE_REGS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn with_live_regs<T>(live: bool, f: impl FnOnce() -> T) -> T {
    struct Reset(bool);
    impl Drop for Reset {
        fn drop(&mut self) {
            LIVE_REGS.with(|c| c.set(self.0));
        }
    }
    let prev = LIVE_REGS.with(|c| c.replace(live));
    let _guard = Reset(prev);
    f()
}

fn canonical_var_name(name: &str) -> String {
    if LIVE_REGS.with(|c| c.get())
        && let Some(idx) = nseel2::reg_index(name)
    {
        return format!("_gm[{}u]", nseel2::MEGABUF_SLOTS + idx);
    }
    let lower = name.to_ascii_lowercase();
    if let Some(idx) = qvar_index(name) {
        return format!("q{}", idx + 1);
    }
    match lower.as_str() {
        "x" | "y" | "rad" | "ang" | "uv" | "time" | "bass" | "mid" | "treb" | "treble"
        | "bass_att" | "mid_att" | "treb_att" | "treble_att" | "total_energy"
        | "total_energy_att" | "spectral_flux" | "fps" | "frame" | "progress" | "aspect" | "dx"
        | "dy" | "cx" | "cy" | "sx" | "sy" | "warp" | "zoom" | "rot" => lower,
        _ => sanitize(name),
    }
}

/// Format an NS-EEL2 expression as a WGSL expression of type `f32` in local scope.
pub fn expr_local(e: &Expr) -> Result<String, GenError> {
    let s = match e {
        Expr::Num(n) => fmt_f32(*n),
        Expr::Var(name) => canonical_var_name(name),
        // Expression position cannot hold statements: a `;`-block contributes
        // its final value (see the module-level deviation notes).
        Expr::Block(items) => match items.last() {
            Some(last) => expr_local(last)?,
            None => "0.0".to_string(),
        },
        Expr::Unary(op, inner) => match op {
            UnOp::Neg => format!("-{}", paren(expr_local(inner)?)),
            UnOp::Not => format!("select(0.0, 1.0, {} == 0.0)", paren(expr_local(inner)?)),
            UnOp::BitNot => format!("f32(i32({}) ^ -1)", paren(expr_local(inner)?)),
        },
        Expr::Assign(_name, rhs) => {
            let r = expr_local(rhs)?;
            return Ok(format!("({})", r));
        }
        Expr::MegabufWrite { value, .. } => {
            let v = expr_local(value)?;
            return Ok(format!("({})", v));
        }
        Expr::Binary(op, l, r) => binary(*op, expr_local(l)?, expr_local(r)?),
        Expr::Call(name, args) => call_local(name, args)?,
    };
    Ok(s)
}

fn call_local(name: &str, args: &[Expr]) -> Result<String, GenError> {
    let mut out = String::new();
    let key = name.to_ascii_lowercase();

    macro_rules! binary_builtin {
        ($wgsl:expr) => {{
            if args.len() >= 2 {
                let a = expr_local(&args[0])?;
                let b = expr_local(&args[1])?;
                write!(out, "{}", $wgsl(a, b)).unwrap();
            } else if args.len() == 1 {
                let a = expr_local(&args[0])?;
                write!(out, "{}", $wgsl(a.clone(), a.clone())).unwrap();
            } else {
                write!(out, "0.0").unwrap();
            }
        }};
    }

    match key.as_str() {
        "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "exp" | "floor" | "sign" | "abs" => {
            if let Some(a0) = args.first() {
                let a = expr_local(a0)?;
                write!(out, "{key}({a})").unwrap();
            } else {
                write!(out, "0.0").unwrap();
            }
        }
        "sqrt" => {
            if let Some(a0) = args.first() {
                let a = expr_local(a0)?;
                write!(out, "sqrt(abs({a}))").unwrap();
            } else {
                write!(out, "0.0").unwrap();
            }
        }
        "atan2" => binary_builtin!(|a, b| format!("atan2({a}, {b})")),
        "pow" => binary_builtin!(|a, b| format!("_eel_pow({a}, {b})")),
        "min" => binary_builtin!(|a, b| format!("min({a}, {b})")),
        "max" => binary_builtin!(|a, b| format!("max({a}, {b})")),
        "sqr" => {
            if let Some(a0) = args.first() {
                let a = expr_local(a0)?;
                write!(out, "({a} * {a})").unwrap();
            } else {
                write!(out, "0.0").unwrap();
            }
        }
        "log" => {
            if let Some(a0) = args.first() {
                let a = expr_local(a0)?;
                write!(out, "log({a})").unwrap();
            } else {
                write!(out, "0.0").unwrap();
            }
        }
        "log10" => {
            if let Some(a0) = args.first() {
                let a = expr_local(a0)?;
                write!(out, "(log({a}) / log(10.0))").unwrap();
            } else {
                write!(out, "0.0").unwrap();
            }
        }
        "int" => {
            if let Some(a0) = args.first() {
                let a = expr_local(a0)?;
                write!(out, "trunc({a})").unwrap();
            } else {
                write!(out, "0.0").unwrap();
            }
        }
        "sigmoid" => binary_builtin!(|a, b| format!("(1.0 / (1.0 + exp(-({a} * {b}))))")),
        "band" => binary_builtin!(|a, b| format!("f32(i32({a}) & i32({b}))")),
        "bxor" => binary_builtin!(|a, b| format!("f32(i32({a}) ^ i32({b}))")),
        "bor" => binary_builtin!(|a, b| format!("f32(i32({a}) | i32({b}))")),
        "shr" => binary_builtin!(|a, b| format!("f32(i32({a}) >> max(i32({b}), 0))")),
        "shl" => binary_builtin!(|a, b| format!("f32(i32({a}) << max(i32({b}), 0))")),
        "b2n" => {
            if let Some(a0) = args.first() {
                let a = expr_local(a0)?;
                write!(out, "select(0.0, 1.0, {a} > 0.0)").unwrap();
            } else {
                write!(out, "0.0").unwrap();
            }
        }
        "inv" => {
            if let Some(a0) = args.first() {
                let a = expr_local(a0)?;
                write!(out, "select(0.0, 1.0 / ({a}), abs({a}) >= 1e-12)").unwrap();
            } else {
                write!(out, "0.0").unwrap();
            }
        }
        "mod" => binary_builtin!(|a, b| format!(
            // Guarded divisor: round(b), or 1 when that is 0. NOTE the select
            // order — select(false_value, true_value, cond) — which was once
            // inverted here (always dividing by 1), deadening beat-detector
            // families like MilkDrop2077.0009 on the GPU path.
            "f32(i32(_eel_round({a})) % select(i32(_eel_round({b})), 1, i32(_eel_round({b})) == 0))"
        )),
        "bnot" => {
            if let Some(a0) = args.first() {
                let a = expr_local(a0)?;
                // LOGICAL not (production parity despite the historical name).
                write!(out, "select(0.0, 1.0, {a} == 0.0)").unwrap();
            } else {
                write!(out, "0.0").unwrap();
            }
        }
        "equal" => binary_builtin!(|a, b| format!("select(0.0, 1.0, abs({a} - {b}) < 1e-9)")),
        "above" => binary_builtin!(|a, b| format!("select(0.0, 1.0, {a} > {b})")),
        "below" => binary_builtin!(|a, b| format!("select(0.0, 1.0, {a} < {b})")),
        "exec2" | "exec3" | "exec4" | "exec5" => {
            if let Some(last) = args.last() {
                let v = expr_local(last)?;
                write!(out, "{v}").unwrap();
            } else {
                write!(out, "0.0").unwrap();
            }
        }
        "loop" | "while" => {
            if args.len() >= 2 {
                let v = expr_local(&args[1])?;
                write!(out, "{v}").unwrap();
            } else {
                write!(out, "0.0").unwrap();
            }
        }
        "if" => {
            if args.is_empty() {
                write!(out, "0.0").unwrap();
            } else {
                let cond = expr_local(&args[0])?;
                let t = if args.len() >= 2 {
                    expr_local(&args[1])?
                } else {
                    "0.0".to_string()
                };
                let f = if args.len() >= 3 {
                    expr_local(&args[2])?
                } else {
                    "0.0".to_string()
                };
                // Truthiness is > 0 (production parity).
                write!(out, "select({f}, {t}, {cond} > 0.0)").unwrap();
            }
        }
        "rand" => {
            if let Some(a0) = args.first() {
                let n = expr_local(a0)?;
                write!(out, "floor(_rand_next() * ({n}))").unwrap();
            } else {
                write!(out, "_rand_next()").unwrap();
            }
        }
        // Megabuffer reads resolve through module-provided helpers; writes in
        // expression position degrade to their value (statement forms store).
        "megabuf" | "read_megabuf" => {
            if let Some(a0) = args.first() {
                let i = expr_local(a0)?;
                write!(out, "_mb_read({i})").unwrap();
            } else {
                write!(out, "0.0").unwrap();
            }
        }
        "gmegabuf" | "read_gmegabuf" => {
            if let Some(a0) = args.first() {
                let i = expr_local(a0)?;
                write!(out, "_gm_read({i})").unwrap();
            } else {
                write!(out, "0.0").unwrap();
            }
        }
        "assign_megabuf" | "assign_gmegabuf" => {
            if let Some(v) = args.get(1) {
                let val = expr_local(v)?;
                write!(out, "{val}").unwrap();
            } else {
                write!(out, "0.0").unwrap();
            }
        }
        // `assign(target, value)` in pure expression position contributes its
        // value; the store only happens at statement level (see renderers).
        "assign" => {
            if let Some(v) = args.get(1) {
                let val = expr_local(v)?;
                write!(out, "({val})").unwrap();
            } else {
                write!(out, "0.0").unwrap();
            }
        }
        _ => write!(out, "0.0").unwrap(),
    }
    Ok(out)
}

fn render_assign_stmt_local(
    name: &str,
    value: &Expr,
    out: &mut Vec<String>,
    counter: &mut usize,
) -> Result<(), GenError> {
    let target = canonical_var_name(name);
    // `x = if (cond, a; b, c)` lowers to a real WGSL if/else so multi-
    // statement branches keep their sequencing and laziness.
    if let Expr::Call(cname, args) = value {
        if cname.eq_ignore_ascii_case("if") && args.len() >= 2 && args_contain_block(args) {
            let else_items = args.get(2).map(branch_items);
            return render_if_stmt_local(
                &args[0],
                branch_items(&args[1]),
                else_items,
                Some(&target),
                out,
                counter,
            );
        }
        // `x = loop(n, a; b)` / `x = while(c, a; b)` / `x = while(body)` lower
        // to real bounded WGSL loops storing the final iteration's tail value.
        if is_loop_or_while(cname, args) {
            return render_loop_call_local(cname, args, Some(&target), out, counter);
        }
    }
    if let Expr::Assign(inner, inner_val) = value {
        render_assign_stmt_local(inner, inner_val, out, counter)?;
        let inner_target = canonical_var_name(inner);
        out.push(format!("{} = {};", target, inner_target));
        Ok(())
    } else {
        let rhs = expr_hoisted_local(value, out, counter)?;
        out.push(format!("{} = {};", target, rhs));
        Ok(())
    }
}

/// True when any argument has side effects or `;`-blocks and needs branch-form
/// lowering (`if { ... } else { ... }`) instead of `select(...)`.
fn args_contain_block(args: &[Expr]) -> bool {
    fn has_effect(e: &Expr) -> bool {
        match e {
            Expr::Block(_) | Expr::Assign(_, _) | Expr::MegabufWrite { .. } => true,
            Expr::Call(name, cargs) => {
                is_exec_name(name)
                    || is_loop_or_while(name, cargs)
                    || name.eq_ignore_ascii_case("assign")
                    || name.eq_ignore_ascii_case("assign_megabuf")
                    || name.eq_ignore_ascii_case("assign_gmegabuf")
                    || cargs.iter().any(has_effect)
            }
            Expr::Unary(_, inner) => has_effect(inner),
            Expr::Binary(_, l, r) => has_effect(l) || has_effect(r),
            Expr::Num(_) | Expr::Var(_) => false,
        }
    }
    args.iter().any(has_effect)
}

/// The statements of one `if` branch: a Block's items, or the single expr.
fn branch_items(e: &Expr) -> &[Expr] {
    match e {
        Expr::Block(items) => items,
        other => std::slice::from_ref(other),
    }
}

/// Emit a WGSL `if (<cond> > 0.0) { .. } else { .. }` for an NS-EEL2 `if`
/// whose branches may be `;`-blocks. `sink` receives the branch value when
/// the `if` feeds an assignment target; otherwise the value is discarded.
#[allow(clippy::too_many_arguments)]
fn render_if_stmt_local(
    cond: &Expr,
    then_items: &[Expr],
    else_items: Option<&[Expr]>,
    sink: Option<&str>,
    out: &mut Vec<String>,
    counter: &mut usize,
) -> Result<(), GenError> {
    let cond_wgsl = expr_hoisted_local(cond, out, counter)?;
    out.push(format!("if {cond_wgsl} > 0.0 {{"));
    render_branch_body_local(then_items, sink, out, counter)?;
    out.push("} else {".to_string());
    match else_items {
        Some(items) => render_branch_body_local(items, sink, out, counter)?,
        None => {
            if let Some(t) = sink {
                out.push(format!("    {t} = 0.0;"));
            }
        }
    }
    out.push("}".to_string());
    Ok(())
}

/// Render one branch: every statement stores/discards normally, and the
/// final expression's value lands in `sink` (or a discard `let`).
fn render_branch_body_local(
    items: &[Expr],
    sink: Option<&str>,
    out: &mut Vec<String>,
    counter: &mut usize,
) -> Result<(), GenError> {
    if items.is_empty() {
        if let Some(t) = sink {
            out.push(format!("    {t} = 0.0;"));
        }
        return Ok(());
    }
    for item in &items[..items.len() - 1] {
        render_expr_discard_local(item, out, counter)?;
    }
    let tail = &items[items.len() - 1];
    match tail {
        Expr::Block(subs) => return render_branch_body_local(subs, sink, out, counter),
        Expr::Call(name, args) if is_exec_name(name) && !args.is_empty() => {
            return render_branch_body_local(args, sink, out, counter);
        }
        Expr::Call(name, args) if name.eq_ignore_ascii_case("if") && args.len() >= 2 => {
            let else_items = args.get(2).map(branch_items);
            return render_if_stmt_local(
                &args[0],
                branch_items(&args[1]),
                else_items,
                sink,
                out,
                counter,
            );
        }
        Expr::Call(name, args) if is_loop_or_while(name, args) => {
            return render_loop_call_local(name, args, sink, out, counter);
        }
        Expr::Assign(n, v) => {
            render_assign_stmt_local(n, v, out, counter)?;
            if let Some(t) = sink {
                out.push(format!("    {t} = {};", canonical_var_name(n)));
            }
            return Ok(());
        }
        Expr::MegabufWrite {
            buffer,
            index,
            value,
        } => {
            let i = expr_hoisted_local(index, out, counter)?;
            let v = expr_hoisted_local(value, out, counter)?;
            let k = *counter;
            *counter += 1;
            out.push(format!("let _sv{k} = {v};"));
            let buf =
                if buffer.eq_ignore_ascii_case("gmegabuf") || buffer.eq_ignore_ascii_case("gmem") {
                    "_gm"
                } else {
                    "_mb"
                };
            out.push(format!("{buf}[_mb_idx({i})] = _sv{k};"));
            if let Some(t) = sink {
                out.push(format!("    {t} = _sv{k};"));
            }
            return Ok(());
        }
        _ => {}
    }
    let tail_val = match tail {
        // Store builtins keep their effect in tail position too (a loop or
        // branch body may BE a single store call). The value expression is
        // evaluated exactly ONCE at runtime — into a temp that both the
        // store and the tail value reference — so side effects like extra
        // `rand()` draws are never duplicated.
        Expr::Call(name, args)
            if (name.eq_ignore_ascii_case("assign_megabuf")
                || name.eq_ignore_ascii_case("assign_gmegabuf"))
                && args.len() == 2 =>
        {
            render_store_call_tail_local(name, args, out, counter)?
        }
        Expr::Call(name, args) if name.eq_ignore_ascii_case("assign") && args.len() == 2 => {
            render_store_call_tail_local(name, args, out, counter)?
        }
        other => expr_hoisted_local(other, out, counter)?,
    };
    match sink {
        Some(t) => out.push(format!("    {t} = {tail_val};")),
        None => {
            let k = *counter;
            *counter += 1;
            out.push(format!("let _t{k} = {tail_val};"));
        }
    }
    Ok(())
}

/// Render a store builtin (`assign` / `assign_megabuf` / `assign_gmegabuf`)
/// in tail position (local family, megabuffer bindings live): the value is
/// evaluated ONCE into a temp, the store targets that temp, and the temp's
/// name is returned as the tail value — so side effects (`rand()` draws)
/// execute exactly once per iteration.
fn render_store_call_tail_local(
    name: &str,
    args: &[Expr],
    out: &mut Vec<String>,
    counter: &mut usize,
) -> Result<String, GenError> {
    let k = *counter;
    *counter += 1;
    let lower = name.to_ascii_lowercase();
    let v = expr_hoisted_local(&args[1], out, counter)?;
    out.push(format!("let _sv{k} = {v};"));
    match lower.as_str() {
        "assign" => match &args[0] {
            Expr::Var(t) => out.push(format!("{} = _sv{k};", canonical_var_name(t))),
            Expr::Call(fname, fargs)
                if fargs.len() == 1
                    && matches!(
                        fname.to_ascii_lowercase().as_str(),
                        "megabuf" | "read_megabuf" | "gmegabuf" | "read_gmegabuf"
                    ) =>
            {
                let i = expr_hoisted_local(&fargs[0], out, counter)?;
                let buf = if matches!(
                    fname.to_ascii_lowercase().as_str(),
                    "gmegabuf" | "read_gmegabuf"
                ) {
                    "_gm"
                } else {
                    "_mb"
                };
                out.push(format!("{buf}[_mb_idx({i})] = _sv{k};"));
            }
            _ => return Err(GenError::NestedAssignment),
        },
        "assign_megabuf" | "assign_gmegabuf" => {
            let i = expr_hoisted_local(&args[0], out, counter)?;
            let buf = if lower == "assign_gmegabuf" {
                "_gm"
            } else {
                "_mb"
            };
            out.push(format!("{buf}[_mb_idx({i})] = _sv{k};"));
        }
        _ => return Err(GenError::NestedAssignment),
    }
    Ok(format!("_sv{k}"))
}

/// Emit a REAL bounded WGSL loop for `loop(count, body)` / `while(cond, body)`
/// (local-scope family). Iteration semantics mirror `nseel2::Interpreter`:
/// a non-finite or negative count degrades to one pass, counts truncate
/// toward zero and clamp to [`nseel2::MAX_LOOP_ITERATIONS`]; `while`
/// re-checks its condition every pass with `> 0` truthiness under the same
/// hard cap. The loop's tail value lands in `sink` after the final
/// iteration (0.0 when zero iterations ran).
fn render_loop_call_local(
    kind: &str,
    args: &[Expr],
    sink: Option<&str>,
    out: &mut Vec<String>,
    counter: &mut usize,
) -> Result<(), GenError> {
    let k = *counter;
    *counter += 1;
    let cap = nseel2::MAX_LOOP_ITERATIONS;
    let value_sink = sink.map(|_| format!("_lv{k}"));
    out.push("{".to_string());
    match kind.to_ascii_lowercase().as_str() {
        "loop" => {
            let items = branch_items(&args[1]);
            let n = expr_local(&args[0])?;
            out.push(format!("    let _ln{k} = {n};"));
            out.push(format!(
                "    let _lm{k} = select(1u, u32(clamp(floor(_ln{k}), 0.0, {cap}.0)), (abs(_ln{k}) <= 3.4028235e38) && (_ln{k} >= 0.0));"
            ));
            out.push(format!("    var _li{k}: u32 = 0u;"));
            if value_sink.is_some() {
                out.push(format!("    var _lv{k}: f32 = 0.0;"));
            }
            out.push("    loop {".to_string());
            out.push(format!("        if (_li{k} >= _lm{k}) {{ break; }}"));
            render_branch_body_local(items, value_sink.as_deref(), out, counter)?;
            out.push(format!("        _li{k} = _li{k} + 1u;"));
            out.push("    }".to_string());
        }
        _ if args.len() == 1 => {
            // 1-arg `while(body)` (commonly `while(exec2(stmts, cond))`).
            let wc = format!("_wc{k}");
            out.push(format!("    var _li{k}: u32 = 0u;"));
            out.push(format!("    var {wc}: f32 = 0.0;"));
            if value_sink.is_some() {
                out.push(format!("    var _lv{k}: f32 = 0.0;"));
            }
            out.push("    loop {".to_string());
            render_branch_body_local(branch_items(&args[0]), Some(&wc), out, counter)?;
            if value_sink.is_some() {
                out.push(format!("        _lv{k} = {wc};"));
            }
            out.push(format!("        if (!({wc} > 0.0)) {{ break; }}"));
            out.push(format!("        _li{k} = _li{k} + 1u;"));
            out.push(format!("        if (_li{k} >= {cap}u) {{ break; }}"));
            out.push("    }".to_string());
        }
        _ => {
            // 2-arg `while(cond, body)`.
            let items = branch_items(&args[1]);
            let cond = expr_local(&args[0])?;
            out.push(format!("    var _li{k}: u32 = 0u;"));
            if value_sink.is_some() {
                out.push(format!("    var _lv{k}: f32 = 0.0;"));
            }
            out.push("    loop {".to_string());
            out.push(format!("        if (!({cond} > 0.0)) {{ break; }}"));
            render_branch_body_local(items, value_sink.as_deref(), out, counter)?;
            out.push(format!("        _li{k} = _li{k} + 1u;"));
            out.push(format!("        if (_li{k} >= {cap}u) {{ break; }}"));
            out.push("    }".to_string());
        }
    }
    if let Some(t) = sink {
        out.push(format!("    {t} = _lv{k};"));
    }
    out.push("}".to_string());
    Ok(())
}

fn hoist_deep_loops_local(
    expr: &Expr,
    out: &mut Vec<String>,
    counter: &mut usize,
) -> Result<Expr, GenError> {
    match expr {
        Expr::Call(name, args) if is_loop_or_while(name, args) => {
            let temp = format!("_hoist_{}", *counter);
            *counter += 1;
            out.push(format!("var {temp}: f32 = 0.0;"));
            render_loop_call_local(name, args, Some(&temp), out, counter)?;
            Ok(Expr::Var(temp))
        }
        Expr::Call(name, args) => {
            let lower = name.to_ascii_lowercase();
            if matches!(lower.as_str(), "if" | "exec2" | "exec3" | "exec4" | "exec5") {
                return Ok(expr.clone());
            }
            let mut new_args = Vec::with_capacity(args.len());
            for a in args {
                new_args.push(hoist_deep_loops_local(a, out, counter)?);
            }
            Ok(Expr::Call(name.clone(), new_args))
        }
        Expr::Binary(op, l, r) => {
            let nl = hoist_deep_loops_local(l, out, counter)?;
            let nr = hoist_deep_loops_local(r, out, counter)?;
            Ok(Expr::Binary(*op, Box::new(nl), Box::new(nr)))
        }
        Expr::Unary(op, inner) => {
            let ninner = hoist_deep_loops_local(inner, out, counter)?;
            Ok(Expr::Unary(*op, Box::new(ninner)))
        }
        Expr::Assign(name, v) => {
            let nv = hoist_deep_loops_local(v, out, counter)?;
            Ok(Expr::Assign(name.clone(), Box::new(nv)))
        }
        Expr::Block(items) => {
            let mut new_items = Vec::with_capacity(items.len());
            for it in items {
                new_items.push(hoist_deep_loops_local(it, out, counter)?);
            }
            Ok(Expr::Block(new_items))
        }
        Expr::MegabufWrite {
            buffer,
            index,
            value,
        } => {
            let nidx = hoist_deep_loops_local(index, out, counter)?;
            let nval = hoist_deep_loops_local(value, out, counter)?;
            Ok(Expr::MegabufWrite {
                buffer: buffer.clone(),
                index: Box::new(nidx),
                value: Box::new(nval),
            })
        }
        _ => Ok(expr.clone()),
    }
}

fn expr_hoisted_local(
    expr: &Expr,
    out: &mut Vec<String>,
    counter: &mut usize,
) -> Result<String, GenError> {
    let hoisted = hoist_deep_loops_local(expr, out, counter)?;
    expr_local(&hoisted)
}

/// Render one expression as a statement whose value is discarded (but whose
/// assignments and megabuf writes take effect).
fn render_expr_discard_local(
    item: &Expr,
    out: &mut Vec<String>,
    counter: &mut usize,
) -> Result<(), GenError> {
    match item {
        Expr::Assign(name, value) => render_assign_stmt_local(name, value, out, counter),
        Expr::Block(items) => {
            for sub in items {
                render_expr_discard_local(sub, out, counter)?;
            }
            Ok(())
        }
        Expr::MegabufWrite {
            buffer,
            index,
            value,
        } => render_megabuf_write_local(buffer, index, value, true, out, counter),
        // Nested control flow keeps its semantics inside loop/branch bodies.
        Expr::Call(name, args) if name.eq_ignore_ascii_case("if") && args.len() >= 2 => {
            let else_items = args.get(2).map(branch_items);
            render_if_stmt_local(
                &args[0],
                branch_items(&args[1]),
                else_items,
                None,
                out,
                counter,
            )
        }
        Expr::Call(name, args) if is_loop_or_while(name, args) => {
            render_loop_call_local(name, args, None, out, counter)
        }
        Expr::Call(name, args) if is_exec_name(name) && !args.is_empty() => {
            for a in args {
                render_expr_discard_local(a, out, counter)?;
            }
            Ok(())
        }
        // Store builtins keep their stores mid-body.
        Expr::Call(name, args)
            if (name.eq_ignore_ascii_case("assign_megabuf")
                || name.eq_ignore_ascii_case("assign_gmegabuf"))
                && args.len() == 2 =>
        {
            render_assign_megabuf_call_local(name, args, true, out, counter)
        }
        Expr::Call(name, args) if name.eq_ignore_ascii_case("assign") && args.len() == 2 => {
            render_assign_call_local(&args[0], &args[1], true, out, counter)
        }
        _ => {
            let v = expr_hoisted_local(item, out, counter)?;
            let k = *counter;
            *counter += 1;
            out.push(format!("let _t{k} = {v};"));
            Ok(())
        }
    }
}

fn render_stmt_list_local(
    stmts: &[Stmt],
    out: &mut Vec<String>,
    counter: &mut usize,
    megabuf_buffers: bool,
) -> Result<(), GenError> {
    for stmt in stmts {
        match stmt {
            Stmt::Expr(Expr::Assign(name, value)) => {
                render_assign_stmt_local(name, value, out, counter)?
            }
            Stmt::Expr(Expr::MegabufWrite {
                buffer,
                index,
                value,
            }) => {
                render_megabuf_write_local(buffer, index, value, megabuf_buffers, out, counter)?;
            }
            Stmt::Expr(Expr::Call(name, args))
                if name.eq_ignore_ascii_case("assign_megabuf")
                    || name.eq_ignore_ascii_case("assign_gmegabuf") =>
            {
                render_assign_megabuf_call_local(name, args, megabuf_buffers, out, counter)?;
            }
            // Statement-level `if`: lower to real WGSL branches so branch
            // assignments store and the untaken branch stays lazy.
            Stmt::Expr(Expr::Call(name, args))
                if name.eq_ignore_ascii_case("if") && args.len() >= 2 =>
            {
                let else_items = args.get(2).map(branch_items);
                render_if_stmt_local(
                    &args[0],
                    branch_items(&args[1]),
                    else_items,
                    None,
                    out,
                    counter,
                )?;
            }
            // Statement-level loop/while: REAL bounded WGSL loops (CPU
            // `Interpreter` iteration parity).
            Stmt::Expr(Expr::Call(name, args)) if is_loop_or_while(name, args) => {
                render_loop_call_local(name, args, None, out, counter)?;
            }
            // Statement-level `assign(target, value)` stores for real.
            Stmt::Expr(Expr::Call(name, args))
                if name.eq_ignore_ascii_case("assign") && args.len() == 2 =>
            {
                render_assign_call_local(&args[0], &args[1], megabuf_buffers, out, counter)?;
            }
            // exec2..5: evaluate every argument as a statement so stores take effect.
            Stmt::Expr(Expr::Call(name, args)) if is_exec_name(name) && !args.is_empty() => {
                for a in args {
                    render_expr_discard_local(a, out, counter)?;
                }
            }
            Stmt::Expr(other) => {
                let v = expr_hoisted_local(other, out, counter)?;
                let k = *counter;
                *counter += 1;
                out.push(format!("let _t{k} = {v};"));
            }
            Stmt::Loop { count, body } => {
                // Parser-form `loop (count, stmt; ...)`: lower through the
                // same real-loop path as call-form loops.
                let items: Vec<Expr> = body
                    .iter()
                    .map(|s| match s {
                        Stmt::Expr(e) => e.clone(),
                        Stmt::Loop { .. } => Expr::Num(0.0), // parser never nests here
                    })
                    .collect();
                let args = [count.clone(), Expr::Block(items)];
                render_loop_call_local("loop", &args, None, out, counter)?;
            }
        }
    }
    Ok(())
}

fn render_megabuf_write_local(
    buffer: &str,
    index: &Expr,
    value: &Expr,
    megabuf_buffers: bool,
    out: &mut Vec<String>,
    counter: &mut usize,
) -> Result<(), GenError> {
    let i = expr_hoisted_local(index, out, counter)?;
    let v = expr_hoisted_local(value, out, counter)?;
    if megabuf_buffers {
        let buf = if buffer.eq_ignore_ascii_case("gmegabuf") || buffer.eq_ignore_ascii_case("gmem")
        {
            "_gm"
        } else {
            "_mb"
        };
        let idx_call = format!("_mb_idx({i})");
        out.push(format!("{buf}[{idx_call}] = {v};"));
    } else {
        let k = *counter;
        *counter += 1;
        out.push(format!("let _mbuf_{k} = {v};"));
    }
    Ok(())
}

fn render_assign_megabuf_call_local(
    name: &str,
    args: &[Expr],
    megabuf_buffers: bool,
    out: &mut Vec<String>,
    counter: &mut usize,
) -> Result<(), GenError> {
    if megabuf_buffers && args.len() == 2 {
        let i = expr_hoisted_local(&args[0], out, counter)?;
        let v = expr_hoisted_local(&args[1], out, counter)?;
        let buf = if name.eq_ignore_ascii_case("assign_gmegabuf") {
            "_gm"
        } else {
            "_mb"
        };
        let idx_call = format!("_mb_idx({i})");
        out.push(format!("{buf}[{idx_call}] = {v};"));
    } else if args.len() == 2 {
        let v = expr_hoisted_local(&args[1], out, counter)?;
        let k = *counter;
        *counter += 1;
        out.push(format!("let _mbuf_{k} = {v};"));
    } else {
        return Err(GenError::UnknownFunction(name.to_string()));
    }
    Ok(())
}

/// Statement-level `assign(target, value)` — store into a variable or
/// megabuf slot (CPU `Interpreter` parity).
fn render_assign_call_local(
    target: &Expr,
    value: &Expr,
    megabuf_buffers: bool,
    out: &mut Vec<String>,
    counter: &mut usize,
) -> Result<(), GenError> {
    let v = expr_hoisted_local(value, out, counter)?;
    match target {
        Expr::Var(name) => {
            out.push(format!("{} = {v};", canonical_var_name(name)));
            Ok(())
        }
        Expr::Call(fname, fargs)
            if fargs.len() == 1
                && matches!(
                    fname.to_ascii_lowercase().as_str(),
                    "megabuf" | "read_megabuf" | "gmegabuf" | "read_gmegabuf"
                ) =>
        {
            if !megabuf_buffers {
                return Ok(()); // buffers inert in this module: drop the store
            }
            let i = expr_hoisted_local(&fargs[0], out, counter)?;
            let buf = if matches!(
                fname.to_ascii_lowercase().as_str(),
                "gmegabuf" | "read_gmegabuf"
            ) {
                "_gm"
            } else {
                "_mb"
            };
            out.push(format!("{buf}[_mb_idx({i})] = {v};"));
            Ok(())
        }
        _ => Err(GenError::NestedAssignment),
    }
}

/// Render an NS-EEL2 program as a self-contained contract per-pixel WGSL fragment module.
pub fn render_per_pixel_contract_wgsl(program: &Program) -> Result<String, GenError> {
    let mut out = String::new();

    out.push_str(
        r#"struct Uniforms {
    bass: f32,
    mid: f32,
    treble: f32,
    total_energy: f32,
    spectral_flux: f32,
    beat: i32,
    time: f32,
    delta_time: f32,
    resolution: vec2<f32>,
    bass_att: f32,
    mid_att: f32,
    treble_att: f32,
    total_energy_att: f32,
    iAudioLevel_x: f32,
    iAudioLevel_y: f32,
    iAudio_total: f32,
    iDate_x: f32,
    iDate_y: f32,
    iDate_z: f32,
    iDate_w: f32,
    // Contract amendment (timeline): preset progress 0..1 + frames since
    // preset start. Occupies the former implicit padding; iChannelResolution
    // still aligns to offset 96.
    progress: f32,
    frame: u32,
    iChannelResolution: array<vec4<f32>, 10>,
    iMouse: vec4<f32>,
    iMouseButton: i32,
    iSampleRate: f32,
    _pad: vec2<f32>,
    rand_frame: vec4<f32>,
};
@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(25) var<storage, read_write> q_vars: array<f32, 44>;

// Megabuffer bindings (contract 27/28, fragment-stage read-only view of
// the same buffers the compute passes share). Hosts bind the per-frame
// compute pass's `_mb`/`_gm` buffers here so per-pixel reads observe
// post-per-frame values instead of the historical zero-stubs.
@group(0) @binding(27) var<storage, read> _mb: array<f32>;
@group(0) @binding(28) var<storage, read> _gm: array<f32>;

// RNG state. Per-pixel megabuf WRITES degrade to value discards
// (thousands of fragment invocations race with no defined order —
// matching MilkDrop reference behavior); READS below are live.
var<private> _rng_state: u32 = 0u;
fn _rand_next() -> f32 {
    _rng_state = _rng_state * 747796405u + 2891336453u;
    let _rng_w = ((_rng_state >> ((_rng_state >> 28u) + 4u)) ^ _rng_state);
    return f32(_rng_w & 0xffffffu) / 16777216.0;
}
"#,
    );
    out.push_str(&format!(
        r#"fn _mb_idx(i: f32) -> u32 {{
    // {slots} slots — must match nseel2::MEGABUF_SLOTS so CPU and GPU megabuf
    // accesses clamp identically.
    return u32(clamp(i32(floor(i + 0.5)), 0, {max_idx}));
}}
fn _mb_read(i: f32) -> f32 {{
    return _mb[_mb_idx(i)];
}}
fn _gm_read(i: f32) -> f32 {{
    return _gm[_mb_idx(i)];
}}
"#,
        slots = nseel2::MEGABUF_SLOTS,
        max_idx = nseel2::MEGABUF_SLOTS - 1,
    ));
    out.push_str(EEL_MATH_PRELUDE);
    out.push('\n');

    out.push_str(
        r#"struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) uv_orig: vec2<f32>,
};

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    let uv = in.uv;
    var x = uv.x;
    var y = uv.y;
    var rad = sqrt((x - 0.5) * (x - 0.5) + (y - 0.5) * (y - 0.5));
    var ang = atan2(y - 0.5, x - 0.5);

    var time = uniforms.time;
    var bass = uniforms.bass;
    var mid = uniforms.mid;
    var treb = uniforms.treble;
    var treble = uniforms.treble;
    var bass_att = uniforms.bass_att;
    var mid_att = uniforms.mid_att;
    var treb_att = uniforms.treble_att;
    var treble_att = uniforms.treble_att;
    var total_energy = uniforms.total_energy;
    var total_energy_att = uniforms.total_energy_att;
    var spectral_flux = uniforms.spectral_flux;
    var fps = 60.0;
    var frame = f32(uniforms.frame);
    var progress = uniforms.progress;
    var aspect = uniforms.resolution.x / uniforms.resolution.y;

    var dx = q_vars[32];
    var dy = q_vars[33];
    var cx = q_vars[34];
    var cy = q_vars[35];
    var sx = q_vars[36];
    var sy = q_vars[37];
    var warp = q_vars[38];
    var zoom = q_vars[39];
    var rot = q_vars[40];

"#,
    );

    for i in 1..=32 {
        let _ = writeln!(out, "    var q{i} = q_vars[{}];", i - 1);
    }

    let all_vars = referenced_variables(program);
    let predefined: BTreeSet<&str> = [
        "x",
        "y",
        "rad",
        "ang",
        "uv",
        "time",
        "bass",
        "mid",
        "treb",
        "treble",
        "bass_att",
        "mid_att",
        "treb_att",
        "treble_att",
        "total_energy",
        "total_energy_att",
        "spectral_flux",
        "fps",
        "frame",
        "progress",
        "aspect",
        "dx",
        "dy",
        "cx",
        "cy",
        "sx",
        "sy",
        "warp",
        "zoom",
        "rot",
    ]
    .into_iter()
    .collect();

    let mut declared_locals = BTreeSet::new();
    for var_name in &all_vars {
        let lower = var_name.to_ascii_lowercase();
        if predefined.contains(lower.as_str()) || qvar_index(var_name).is_some() {
            continue;
        }
        let sanitized = sanitize(var_name);
        if declared_locals.insert(sanitized.clone()) {
            if let Some(r) = nseel2::reg_index(var_name) {
                let _ = writeln!(
                    out,
                    "    var {sanitized}: f32 = _gm[{}u];",
                    nseel2::MEGABUF_SLOTS + r
                );
            } else {
                let _ = writeln!(out, "    var {sanitized}: f32 = 0.0;");
            }
        }
    }

    let mut stmts = Vec::new();
    let mut counter = 0usize;
    // Per-pixel megabuf WRITES degrade to value discards (fragment invocations
    // race); reads are live through bindings 27/28 (see the prelude).
    render_stmt_list_local(&program.0, &mut stmts, &mut counter, false)?;
    out.push('\n');
    for s in stmts {
        let _ = writeln!(out, "    {s}");
    }

    out.push('\n');
    for i in 1..=32 {
        let _ = writeln!(out, "    q_vars[{}] = q{i};", i - 1);
    }
    out.push_str(
        r#"    q_vars[32] = dx;
    q_vars[33] = dy;
    q_vars[34] = cx;
    q_vars[35] = cy;
    q_vars[36] = sx;
    q_vars[37] = sy;
    q_vars[38] = warp;
    q_vars[39] = zoom;
    q_vars[40] = rot;

    return vec4<f32>(0.0, 0.0, 0.0, 0.0);
}
"#,
    );

    Ok(out)
}

/// Render the per-frame MilkDrop equations as a contract-shaped WGSL
/// **compute** module (`@compute @workgroup_size(1) fn cs_main`).
///
/// Binding layout matches the frozen render contract: `Uniforms`
/// `@group(0) @binding(0)` and the Q storage `@group(0) @binding(25)`
/// (`array<f32, 44>`). Each dispatch:
///
/// 1. seeds inputs from uniforms (time/fps/frame/audio bands/aspect/…),
/// 2. seeds `q1..q32` from their baked per_frame_init values (MilkDrop's
///    every-frame Q reset — supply them via the `q1`..`q32` keys of
///    `seed_params`; the l-viz facade runs the init program for you), and
///    `dx..rot` from baked preset values,
/// 3. executes the program,
/// 4. writes `q1..q32` + `dx,dy,cx,cy,sx,sy,warp,zoom,rot` back.
///
/// Megabuffers are live here: bindings 27 (`megabuf`, per-instance) and 28
/// (`gmegabuf`, global) expose `nseel2::MEGABUF_SLOTS` slots of storage each,
/// with the same round/clamp indexing as the engine. `rand()` draws from a PCG-style hash
/// seeded from `rand_frame` — the SAME algorithm and seeding convention as
/// `nseel2::PcgRand` on the CPU, so hosts that seed the engine with the
/// packed `rand_frame` words (`MathEngine::reseed_rand`) get bit-identical
/// sequences on both paths.
///
/// Remaining deviation: non-standard user variables are re-seeded from
/// `seed_params` every dispatch — presets that rely on arbitrary user
/// variables persisting across frames diverge from the CPU engine.
/// `loop()/while()` now iterate for real (bounded, `Interpreter` parity);
/// only deep-expression loop forms still evaluate their body once.
/// Names re-seeded by the environment every dispatch in the per-frame
/// module (timing/audio/aspect/warp params). Never persistent state.
/// Environment-seeded names inside the per-frame module: live host inputs
/// plus the nine warp params. The emitter reads these from uniforms/Q, never
/// from baked seeds — the l-viz facade must therefore NOT overwrite their
/// seed values with per-frame-init results (the CPU engine re-seeds them
/// every dispatch too).
pub const PER_FRAME_PREDEF: &[&str] = &[
    "time",
    "fps",
    "frame",
    "progress",
    "bass",
    "mid",
    "treb",
    "treble",
    "bass_att",
    "mid_att",
    "treb_att",
    "treble_att",
    "total_energy",
    "total_energy_att",
    "spectral_flux",
    "aspectx",
    "aspecty",
    "pixelsx",
    "pixelsy",
    "resolution_w",
    "resolution_h",
    "meshx",
    "meshy",
    "dx",
    "dy",
    "cx",
    "cy",
    "sx",
    "sy",
    "warp",
    "zoom",
    "rot",
];

/// Additional environment names inside the folded per-vertex exec.
/// Same contract as [`PER_FRAME_PREDEF`]: never baked from init results.
pub const PER_VERTEX_PREDEF: &[&str] = &["x", "y", "rad", "ang"];

/// Derive the persistent per-frame state variables: user names that the
/// per-frame or per-vertex program ASSIGNS and that are not standard
/// parameters or q-vars. These ride binding 34 (`frame_state`) so they
/// carry across frames exactly like the CPU engine's context scope.
/// Returns `(sanitized_name, baked_initial_value)` pairs sorted by name for
/// deterministic buffer indexing.
pub fn derive_frame_state_vars(
    per_frame: &Program,
    per_vertex: Option<&Program>,
    seed_params: &BTreeMap<String, f64>,
) -> Vec<(String, f64)> {
    let mut assigned = assigned_variables(per_frame);
    if let Some(pv) = per_vertex {
        assigned.extend(assigned_variables(pv));
    }
    let mut out = Vec::new();
    for name in assigned {
        let lower = name.to_ascii_lowercase();
        let std = PER_FRAME_PREDEF.contains(&lower.as_str())
            || PER_VERTEX_PREDEF.contains(&lower.as_str());
        if std || qvar_index(&name).is_some() || nseel2::reg_index(&name).is_some() {
            continue;
        }
        let sanitized = sanitize(&lower);
        if !out.iter().any(|(n, _)| *n == sanitized) {
            let baked = seed_params.get(&lower).copied().unwrap_or(0.0);
            out.push((sanitized, baked));
        }
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

pub fn render_per_frame_contract_wgsl(
    per_frame: &Program,
    seed_params: &BTreeMap<String, f64>,
) -> Result<String, GenError> {
    render_per_frame_and_vertex_contract_wgsl(per_frame, seed_params, None, &[])
}

/// Same module with MilkDrop's `per_vertex_*` equations folded into the same
/// dispatch (CPU order: per-frame runs first, then per-vertex). The
/// per-vertex pass is evaluated ONCE at a representative center vertex —
/// matching the CPU engine's D-02 semantics — and its writes to the nine
/// warp-relevant params (`zoom rot warp dx dy sx sy cx cy`) overwrite the Q
/// storage slots the warp fragment pass consumes.
///
/// `frame_state` lists (from [`derive_frame_state_vars`]) the user variables
/// that persist across frames: they load from / store to binding 34
/// (`frame_state`) instead of re-seeding from baked values every dispatch,
/// mirroring the CPU engine's persistent context scope.
pub fn render_per_frame_and_vertex_contract_wgsl(
    per_frame: &Program,
    seed_params: &BTreeMap<String, f64>,
    per_vertex: Option<&Program>,
    frame_state: &[String],
) -> Result<String, GenError> {
    let mut out = String::new();

    out.push_str(
        r#"struct Uniforms {
    bass: f32,
    mid: f32,
    treble: f32,
    total_energy: f32,
    spectral_flux: f32,
    beat: i32,
    time: f32,
    delta_time: f32,
    resolution: vec2<f32>,
    bass_att: f32,
    mid_att: f32,
    treble_att: f32,
    total_energy_att: f32,
    iAudioLevel_x: f32,
    iAudioLevel_y: f32,
    iAudio_total: f32,
    iDate_x: f32,
    iDate_y: f32,
    iDate_z: f32,
    iDate_w: f32,
    // Contract amendment (timeline): preset progress 0..1 + frames since
    // preset start. Occupies the former implicit padding; iChannelResolution
    // still aligns to offset 96.
    progress: f32,
    frame: u32,
    iChannelResolution: array<vec4<f32>, 10>,
    iMouse: vec4<f32>,
    iMouseButton: i32,
    iSampleRate: f32,
    _pad: vec2<f32>,
    rand_frame: vec4<f32>,
};
@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(25) var<storage, read_write> q_vars: array<f32, 44>;
// Megabuffer storage (contract extension): per-instance @27, global @28.
"#,
    );
    out.push_str(&format!(
        "@group(0) @binding(27) var<storage, read_write> _mb: array<f32, {slots}>;\n@group(0) @binding(28) var<storage, read_write> _gm: array<f32, {gm_slots}>;\n",
        slots = nseel2::MEGABUF_SLOTS,
        gm_slots = nseel2::GMEGABUF_TOTAL_SLOTS,
    ));
    out.push_str(
        r#"

var<private> _rng_state: u32 = 0u;
fn _rand_next() -> f32 {
    _rng_state = _rng_state * 747796405u + 2891336453u;
    let _rng_w = ((_rng_state >> ((_rng_state >> 28u) + 4u)) ^ _rng_state);
    return f32(_rng_w & 0xffffffu) / 16777216.0;
}
fn _mb_read(i: f32) -> f32 {
    return _mb[_mb_idx(i)];
}
fn _gm_read(i: f32) -> f32 {
    return _gm[_mb_idx(i)];
}
"#,
    );
    out.push_str(&format!(
        r#"fn _mb_idx(i: f32) -> u32 {{
    // {slots} slots — must match nseel2::MEGABUF_SLOTS so CPU and GPU megabuf
    // accesses clamp identically.
    return u32(clamp(i32(floor(i + 0.5)), 0, {max_idx}));
}}
"#,
        slots = nseel2::MEGABUF_SLOTS,
        max_idx = nseel2::MEGABUF_SLOTS - 1,
    ));
    if !frame_state.is_empty() {
        out.push_str(
            "// Persistent per-frame user state (contract extension): loaded\n// before the program and stored back after it, mirroring the CPU\n// engine's context scope across frames.\n@group(0) @binding(34) var<storage, read_write> frame_state: array<f32>;\n",
        );
    }
    if per_vertex.is_some() {
        // Warp displacement field (contract extension): this module FILLS
        // it; the geometry kernel reads the same region through binding 31
        // (geom_consts[64..1600)). The host binds the SAME GPU buffer here
        // at byte offset 256 (= float 64) so indices start at zero.
        out.push_str("@group(0) @binding(35) var<storage, read_write> warp_field: array<f32>;\n");
    }
    out.push_str(EEL_MATH_PRELUDE);

    // Per-vertex exec (center-vertex semantics), defined before cs_main and
    // invoked after the per-frame results are stored below.
    if let Some(pv_prog) = per_vertex {
        out.push_str(&render_per_vertex_exec_fn(pv_prog, frame_state)?);
    }

    out.push_str(
        r#"
@compute @workgroup_size(1)
fn cs_main() {
    // Per-dispatch RNG state derived from the frame's random uniforms, then
    // one PCG step so an all-zero seed still advances.
    _rng_state = bitcast<u32>(uniforms.rand_frame.x) ^ bitcast<u32>(uniforms.rand_frame.y);
    _rng_state = _rng_state * 747796405u + 2891336453u;
    let _fps_i = select(60.0, 1.0 / max(uniforms.delta_time, 1e-4), uniforms.delta_time > 1e-6);
    var time = uniforms.time;
    var fps = _fps_i;
    // Contract amendment (timeline): host-written values, no approximation.
    var frame = f32(uniforms.frame);
    var progress = uniforms.progress;
    var bass = uniforms.bass;
    var mid = uniforms.mid;
    var treb = uniforms.treble;
    var treble = uniforms.treble;
    var bass_att = uniforms.bass_att;
    var mid_att = uniforms.mid_att;
    var treb_att = uniforms.treble_att;
    var treble_att = uniforms.treble_att;
    var total_energy = uniforms.total_energy;
    var total_energy_att = uniforms.total_energy_att;
    var spectral_flux = uniforms.spectral_flux;
    let _res_w = max(uniforms.resolution.x, 1.0);
    let _res_h = max(uniforms.resolution.y, 1.0);
    var aspectx = min(_res_h / _res_w, 1.0);
    var aspecty = min(_res_w / _res_h, 1.0);
    let _pixel_scale = 1080.0 / _res_h;
    var pixelsx = _res_w * _pixel_scale;
    var pixelsy = _res_h * _pixel_scale;
    var resolution_w = _res_w;
    var resolution_h = _res_h;
    var meshx = 32.0;
    var meshy = 24.0;

"#,
    );

    // The nine warp-relevant standard params are RESET each dispatch to
    // their baked preset/default values (CPU-engine parity: only q-vars
    // carry state across frames; slots 32-40 of the Q buffer are outputs
    // consumed by the warp fragment pass, never next-frame inputs).
    let nine: [(&str, usize); 9] = [
        ("dx", 32),
        ("dy", 33),
        ("cx", 34),
        ("cy", 35),
        ("sx", 36),
        ("sy", 37),
        ("warp", 38),
        ("zoom", 39),
        ("rot", 40),
    ];
    for &(name, _) in &nine {
        let baked = seed_params.get(name).copied().unwrap_or(0.0);
        let _ = writeln!(out, "    var {name} = {};", fmt_f32(baked));
    }

    // MilkDrop2 resets q1..q32 to their per_frame_init values at the START
    // of every frame (`LoadPerFrameEvallibVars`), matching the CPU engine's
    // re-seed. The reset values arrive as `q1`..`q32` entries in
    // `seed_params` (the l-viz facade runs the init program and inserts
    // them); absent keys default to 0.
    for i in 1..=32 {
        let reset = seed_params.get(&format!("q{i}")).copied().unwrap_or(0.0);
        let _ = writeln!(out, "    var q{i} = {};", fmt_f32(reset));
    }

    // Standard-parameter seeding: every referenced name outside the
    // predefined set starts each dispatch at its baked default/preset value
    // (the CPU engine resets exactly these names per frame too) — EXCEPT
    // persistent state variables, which load from binding 34.
    let all_vars = referenced_variables(per_frame);
    let predefined: BTreeSet<&str> = PER_FRAME_PREDEF.iter().copied().collect();

    let mut declared_locals = BTreeSet::new();
    for var_name in &all_vars {
        let lower = var_name.to_ascii_lowercase();
        if predefined.contains(lower.as_str())
            || qvar_index(var_name).is_some()
            || nseel2::reg_index(var_name).is_some()
        {
            continue;
        }
        let sanitized = sanitize(var_name);
        if declared_locals.insert(sanitized.clone()) {
            if let Some(slot) = frame_state.iter().position(|s| *s == sanitized) {
                let _ = writeln!(out, "    var {sanitized} = frame_state[{slot}u];");
            } else {
                let baked = seed_params.get(&lower).copied().unwrap_or(0.0);
                let _ = writeln!(out, "    var {sanitized} = {};", fmt_f32(baked));
            }
        }
    }

    let mut stmts = Vec::new();
    let mut counter = 0usize;
    // Per-frame module: megabuffer & reg00..reg99 bindings are live.
    with_live_regs(true, || {
        render_stmt_list_local(&per_frame.0, &mut stmts, &mut counter, true)
    })?;
    out.push('\n');
    for s in stmts {
        let _ = writeln!(out, "    {s}");
    }

    // Persist per-frame user state back to binding 34.
    for (slot, name) in frame_state.iter().enumerate() {
        if declared_locals.contains(name) {
            let _ = writeln!(out, "    frame_state[{slot}u] = {name};");
        }
    }

    out.push('\n');
    for i in 1..=32 {
        let _ = writeln!(out, "    q_vars[{}] = q{i};", i - 1);
    }
    out.push_str(
        r#"    q_vars[32] = dx;
    q_vars[33] = dy;
    q_vars[34] = cx;
    q_vars[35] = cy;
    q_vars[36] = sx;
    q_vars[37] = sy;
    q_vars[38] = warp;
    q_vars[39] = zoom;
    q_vars[40] = rot;
"#,
    );
    if per_vertex.is_some() {
        out.push_str(
            r#"    _per_vertex_run(0.5, 0.5);
    q_vars[32] = _pv_nine[0];
    q_vars[33] = _pv_nine[1];
    q_vars[34] = _pv_nine[2];
    q_vars[35] = _pv_nine[3];
    q_vars[36] = _pv_nine[4];
    q_vars[37] = _pv_nine[5];
    q_vars[38] = _pv_nine[6];
    q_vars[39] = _pv_nine[7];
    q_vars[40] = _pv_nine[8];
    // Real warp displacement field for motion-vector propagation.
    _per_vertex_field_fill();
}
"#,
        );
    } else {
        out.push_str("}\n");
    }

    Ok(out)
}

/// Emit `_per_vertex_exec()` — MilkDrop's per-vertex pass evaluated once at
/// the representative center vertex (CPU `generate_warp_mesh` D-02 parity):
/// x/y = 0.5, rad/ang from the post-per-frame center offset scaled by
/// aspect, q vars + nine warp params seeded from the freshly-stored Q
/// storage, readonly inputs from uniforms. Writes to the nine warp params
/// are stored back unconditionally; untouched names hold their seeded
/// values, so the store is identical to the CPU's assigned-only
/// propagation.
fn render_per_vertex_exec_fn(
    pv_prog: &Program,
    frame_state: &[String],
) -> Result<String, GenError> {
    // Grid dimensions of the displacement field — MUST match
    // `motion_vectors::WARP_FIELD_NX/NY` in milkdrop-engine; the emitted
    // field-fill loop below bakes them as 32x24 literals.
    let mut f = String::new();
    f.push_str(
        r#"var<private> _pv_nine: array<f32, 9>;

fn _per_vertex_run(_pv_x: f32, _pv_y: f32) {
    var x = _pv_x;
    var y = _pv_y;
    let w_pv = max(uniforms.resolution.x, 1.0);
    let h_pv = max(uniforms.resolution.y, 1.0);
    var aspectx = min(h_pv / w_pv, 1.0);
    var aspecty = min(w_pv / h_pv, 1.0);
    let dcx_pv = x - q_vars[34];
    let dcy_pv = y - q_vars[35];
    var rad = sqrt((dcx_pv * aspectx) * (dcx_pv * aspectx) + (dcy_pv * aspecty) * (dcy_pv * aspecty));
    var ang = atan2(dcy_pv * aspecty, dcx_pv * aspectx);
    let fps_i = select(60.0, 1.0 / max(uniforms.delta_time, 1e-4), uniforms.delta_time > 1e-6);
    var time = uniforms.time;
    var fps = fps_i;
    // Contract amendment (timeline): host-written values, no approximation.
    var frame = f32(uniforms.frame);
    var progress = uniforms.progress;
    var bass = uniforms.bass;
    var mid = uniforms.mid;
    var treb = uniforms.treble;
    var treble = uniforms.treble;
    var bass_att = uniforms.bass_att;
    var mid_att = uniforms.mid_att;
    var treb_att = uniforms.treble_att;
    var treble_att = uniforms.treble_att;
    var total_energy = uniforms.total_energy;
    var total_energy_att = uniforms.total_energy_att;
    var spectral_flux = uniforms.spectral_flux;
"#,
    );
    for i in 1..=32 {
        let _ = writeln!(f, "    var q{i} = q_vars[{}];", i - 1);
    }
    for (name, slot) in [
        ("dx", 32),
        ("dy", 33),
        ("cx", 34),
        ("cy", 35),
        ("sx", 36),
        ("sy", 37),
        ("warp", 38),
        ("zoom", 39),
        ("rot", 40),
    ] {
        let _ = writeln!(f, "    var {name} = q_vars[{slot}];");
    }

    // User variables referenced by the per-vertex program: declare them as
    // locals — persistent state vars load from their ABSOLUTE binding-34
    // slot (shared with the per-frame region when both programs use the
    // name), everything else seeds 0.0 so presets can use scratch names
    // without naga "unknown identifier" failures.
    let mut pv_predefined: BTreeSet<&str> = PER_FRAME_PREDEF.iter().copied().collect();
    pv_predefined.extend(PER_VERTEX_PREDEF.iter().copied());
    let mut pv_declared = BTreeSet::new();
    for var_name in referenced_variables(pv_prog) {
        if qvar_index(&var_name).is_some()
            || nseel2::reg_index(&var_name).is_some()
            || pv_predefined.contains(var_name.as_str())
        {
            continue;
        }
        let sanitized = sanitize(&var_name);
        if pv_declared.insert(sanitized.clone()) {
            if let Some(slot) = frame_state.iter().position(|s| *s == sanitized) {
                let _ = writeln!(f, "    var {sanitized} = frame_state[{slot}u];");
            } else {
                let _ = writeln!(f, "    var {sanitized} = 0.0;");
            }
        }
    }

    let mut stmts = Vec::new();
    let mut counter = 0usize;
    // Megabuffer & reg00..reg99 bindings are live in this module.
    with_live_regs(true, || {
        render_stmt_list_local(&pv_prog.0, &mut stmts, &mut counter, true)
    })?;
    for st in &stmts {
        let _ = writeln!(f, "    {st}");
    }

    // Persist per-vertex user state back to binding 34.
    for (slot, name) in frame_state.iter().enumerate() {
        if pv_declared.contains(name) {
            let _ = writeln!(f, "    frame_state[{slot}u] = {name};");
        }
    }

    f.push_str(
        r#"    _pv_nine[0] = dx;
    _pv_nine[1] = dy;
    _pv_nine[2] = cx;
    _pv_nine[3] = cy;
    _pv_nine[4] = sx;
    _pv_nine[5] = sy;
    _pv_nine[6] = warp;
    _pv_nine[7] = zoom;
    _pv_nine[8] = rot;
}

/// Fill the per-vertex warp DISPLACEMENT field (binding 35, riding the
/// geometry consts buffer at float offset 64): the program runs at every
/// node of the 32x24 grid and each node stores its first-order flow from
/// the EVOLVED nine — MilkDrop2's `GenerateWarpMesh` analogue, which the
/// motion-vector kernel bilinearly interpolates.
fn _per_vertex_field_fill() {
    for (var j: u32 = 0u; j < 24u; j++) {
        let fy = f32(j) / 23.0;
        for (var i: u32 = 0u; i < 32u; i++) {
            let fxn = f32(i) / 31.0;
            _per_vertex_run(fxn, fy);
            let tw_x = fxn - _pv_nine[2];
            let tw_y = fy - _pv_nine[3];
            let tc = cos(_pv_nine[8]);
            let ts = sin(_pv_nine[8]);
            let trot_x = tw_x * tc - tw_y * ts;
            let trot_y = tw_x * ts + tw_y * tc;
            let z = select(_pv_nine[7], 0.001, abs(_pv_nine[7]) < 0.001);
            var tzoom_x = trot_x / z;
            var tzoom_y = trot_y / z;
            if (_pv_nine[4] != 0.0) { tzoom_x /= _pv_nine[4]; }
            if (_pv_nine[5] != 0.0) { tzoom_y /= _pv_nine[5]; }
            let uv_new_x = tzoom_x + _pv_nine[2] - _pv_nine[0];
            let uv_new_y = tzoom_y + _pv_nine[3] - _pv_nine[1];
            let fl_x = fxn - uv_new_x;
            let fl_y = fy - uv_new_y;
            warp_field[(j * 32u + i) * 2u] = fl_x;
            warp_field[(j * 32u + i) * 2u + 1u] = fl_y;
        }
    }
}
"#,
    );
    Ok(f)
}

/// A pass to be emitted into a WGSL module.
#[derive(Debug, Clone)]
pub struct Pass {
    /// Safe identifier used in the generated function name.
    pub name: String,
    /// The program to run for this pass.
    pub program: Program,
}
// ─── P3: geometry compute (custom shapes) ───────────────────────────────

/// One custom shape destined for the geometry compute pass.
pub struct ShapeGpuSpec<'a> {
    /// Slot index (0..4) — selects the exec function from the plan buffer.
    pub slot: u32,
    pub program: &'a Program,
    /// Seed variables as (lowercased name, baked value). Includes all
    /// `shapecode_N_*` derived fields plus anything equations may read that
    /// is NOT persisted state. Must not intersect `state_vars`.
    pub seeds: &'a [(String, f64)],
    /// Variables persisted across frames, in a stable order. Layout in the
    /// state buffer is `(shape block base) + k` — one block per slot,
    /// shared across that slot's instances (they execute in plan order and
    /// chain state, MilkDrop2/projectM parity).
    pub state_vars: &'a [String],
    /// Baked `textured` flag: selects UV emission and (host-side) the
    /// textured fill pipeline.
    pub textured: bool,
}

/// One custom wave destined for the geometry compute pass.
pub struct WaveGpuSpec<'a> {
    /// Slot index (0..4) offset by 4 in plan entries (slots 4..8).
    pub slot: u32,
    pub per_frame: &'a Program,
    pub per_point: &'a Program,
    /// Baked `wavecode_N_*` seed values. Must include at least: r, g, b, a,
    /// x, y, samples, sep, scaling, smoothing — the emitted sampling,
    /// smoothing and normalization math reads them as plain variables.
    /// Must not intersect `state_vars`. Note that — as with shapes —
    /// per-frame writes to these names affect only the current dispatch;
    /// they are not persisted across frames.
    pub seeds: &'a [(String, f64)],
    /// Variables persisted across frames in the state buffer @32 (referenced
    /// idents minus seeds and readonly inputs), stored per slot (waves are
    /// single-instance).
    pub state_vars: &'a [String],
    /// Whether bspectrum is set (sample spectrum bins instead of waveform PCM).
    pub bspectrum: bool,
    /// Whether dots are used (`busedots`, or wave mode 0 on the CPU path —
    /// fold that into this flag when composing specs).
    pub busedots: bool,
}

/// Emitted-module metadata for hosts.
#[derive(Debug, Clone)]
pub struct GeometryModuleInfo {
    pub wgsl: String,
    /// Total f32 slots the state binding (@32) must provide — one persistent
    /// block per shape slot (shared across that slot's instances) followed
    /// by the per-wave region when waves are emitted.
    pub state_slots: u32,
    /// Buffer-indexed state variable layout, in emission order: shape blocks
    /// first, then wave blocks. Hosts seed GPU state buffers from engine
    /// init snapshots through this (`shape_init_value` / `wave_init_value`
    /// with main-context-then-zero fallback, mirroring the engine's
    /// chained-read rule). Indices with no entry (e.g. a wave's `.max(1)`
    /// padding when it has no state vars) stay zero.
    pub state_layout: Vec<GeomStateEntry>,
    /// Instances-per-shape stride reservation used for the state layout.
    pub max_instances_per_shape: u32,
    /// Whether any composed program assigns to a structure-bearing parameter
    /// (shape `sides`/`border_a`/`thickoutline`, wave `samples`). The codegen
    /// cannot know this — the facade overwrites it after composing specs;
    /// hosts use it to decide whether CPU geometry evaluation can be skipped
    /// (fallback-only flip).
    pub structure_static: bool,
    /// Whether every ENABLED custom shape/wave slot has a composed program.
    /// Program-less enabled slots can only be drawn by the CPU engine.
    /// Overwritten by the facade like `structure_static`.
    pub custom_generators_covered: bool,
}
const GEOM_MAX_INSTANCES: u32 = 1024;

/// One state-buffer slot's provenance: which engine init snapshot seeds it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeomStateOrigin {
    /// Custom-shape user variable (`shape_init_value`).
    Shape(u32),
    /// Custom-wave user variable (`wave_init_value`).
    Wave(u32),
}

/// A single state-buffer entry: absolute f32 index plus the variable it
/// holds and where its init value comes from.
#[derive(Debug, Clone)]
pub struct GeomStateEntry {
    pub index: u32,
    pub origin: GeomStateOrigin,
    pub var: String,
}

/// Render the P3 geometry compute module: per-shape execution functions
/// driven by a CPU-authored draw plan.
///
/// Binding layout (contract extension on top of the per-frame module):
/// - 29 `geom_vertices`: `array<f32>` — interleaved `[x,y,r,g,b,a,u,v]` vertex
///   stream (8 floats/vertex), identical ordering/striding to the CPU
///   generator. UVs are emitted for textured shape fills; every other
///   generator writes `[0,0]`.
/// - 30 `geom_plan`: `array<u32>` — `[entry_count, (slot, instance,
///   base_vertex, reserved)*entry_count]`. The host derives entries from the
///   CPU engine's authoritative draw-call list, so GPU output lands at
///   exactly the offsets the render graph already draws. Shape slots are
///   0..4; custom-wave slots are 4..8 (slot index + 4).
/// - 31 `geom_consts`: `array<f32>` — dynamic parameters the host uploads
///   post-per-frame. Layout:
///   `[0]=aspectx [1]=aspecty [2]=fwavescale [3]=resolution_w
///   [4]=resolution_h [5]=inv_aspectx [6]=inv_aspecty [8..16)=t1..t8`; builtin wave block at
///   `[16..40)`: nwavemode, wave_r/g/b/x/y, wave_a(fwavealpha),
///   mystery(fwavenwaveparam), bmaximizewavecolor, brighten(resolved),
///   badditive, bdots, bthick, bmodalpha, smoothing(clamped),
///   modastart, modaend, volume(resolved), vol_raw(features formula),
///   treb, bass, mid, treble, fshader; motion-vector block at `[40..49)`:
///   mv_x/y/l/r/g/b/a/dx/dy; `[49]` = warp-field validity flag; the warp
///   DISPLACEMENT FIELD lives at `[64..1600)`: 32x24 nodes x (dx,dy),
///   filled by the per-frame module's `_per_vertex_field_fill` (which
///   aliases this buffer as binding 35 at byte offset 256) and bilinearly
///   sampled by the motion-vector kernel — MilkDrop2 mesh propagation.
/// - 32 `shape_state`: `array<f32>` — persistent variable storage laid out
///   by this emitter (`state_slots`): one shared block per shape slot,
///   then one block per wave.
/// - 33 (waves or builtin wave): `wave_data: array<f32, 12288>` —
///   `[0..2048)` is host-uploaded audio (`[bins_l][bins_r][wave_l][wave_r]`);
///   `[2048..10752)` is scratch storage for per-wave / builtin-wave working
///   arrays (keeping function-local stack at 0 bytes so NVIDIA Vulkan drivers
///   don't reserve multi-GB per-thread `lmem` across all hardware threads).
///   Declared only when needed so shape-only modules keep the previous layout
///   requirements; wave state reuses binding 32 to stay within the default
///   max-storage-buffers-per-stage limit.
///
/// Plan slots: 0..4 shapes (slot = index), 4..8 custom waves (index + 4),
/// 8 builtin wave, 9 motion vectors. The builtin-wave and motion-vector
/// generators are hand-written WGSL ports of the CPU engine's fixed math
/// (no EEL); their draw structure derives from consts, so hosts can author
/// plan entries without running CPU equations.
///
/// Deviations vs the CPU path: wavecode/shapecode seed values are baked at
/// codegen time (per-frame writes to those names are not re-read next frame).
/// `loop()/while()` iterate for real, bounded exactly like the interpreter.
pub fn render_geometry_contract_wgsl(
    shapes: &[ShapeGpuSpec<'_>],
    waves: &[WaveGpuSpec<'_>],
    builtin_wave: bool,
    motion_vectors: bool,
) -> Result<GeometryModuleInfo, GenError> {
    if shapes.len() > 4 {
        return Err(GenError::UnknownFunction(
            "geometry: more than 4 shapes unsupported".into(),
        ));
    }
    if waves.len() > 4 {
        return Err(GenError::UnknownFunction(
            "geometry: more than 4 waves unsupported".into(),
        ));
    }
    let mut out = String::new();

    // ── prelude: uniforms + q + megabuf + new bindings ──
    out.push_str("struct Uniforms {\n");
    for f in [
        "bass: f32",
        "mid: f32",
        "treble: f32",
        "total_energy: f32",
        "spectral_flux: f32",
        "beat: i32",
        "time: f32",
        "delta_time: f32",
        "resolution: vec2<f32>",
        "bass_att: f32",
        "mid_att: f32",
        "treble_att: f32",
        "total_energy_att: f32",
        "iAudioLevel_x: f32",
        "iAudioLevel_y: f32",
        "iAudio_total: f32",
        "iDate_x: f32",
        "iDate_y: f32",
        "iDate_z: f32",
        "iDate_w: f32",
        "progress: f32",
        "frame: u32",
    ] {
        let _ = writeln!(out, "    {f},");
    }
    out.push_str("    iChannelResolution: array<vec4<f32>, 10>,\n");
    out.push_str("    iMouse: vec4<f32>,\n    iMouseButton: i32,\n    iSampleRate: f32,\n    _pad: vec2<f32>,\n    rand_frame: vec4<f32>,\n};\n");
    out.push_str(
        r#"@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(25) var<storage, read_write> q_vars: array<f32, 44>;
"#,
    );
    out.push_str(&format!(
        "@group(0) @binding(27) var<storage, read_write> _mb: array<f32, {slots}>;\n@group(0) @binding(28) var<storage, read_write> _gm: array<f32, {gm_slots}>;\n",
        slots = nseel2::MEGABUF_SLOTS,
        gm_slots = nseel2::GMEGABUF_TOTAL_SLOTS,
    ));
    out.push_str(
        r#"@group(0) @binding(29) var<storage, read_write> geom_vertices: array<f32>;
@group(0) @binding(30) var<storage, read_write> geom_plan: array<u32>;
@group(0) @binding(31) var<storage, read_write> geom_consts: array<f32>;
@group(0) @binding(32) var<storage, read_write> shape_state: array<f32>;
"#,
    );
    // Wave audio is declared only when something consumes it: every binding
    // used by a module must be provided by the pipeline layout, and
    // shape-only hosts (and the existing shape golden gate) build layouts
    // without 33. Wave state shares binding 32 with shape state (wave blocks
    // appended after all shape blocks) to stay within default storage-buffer
    // limits.
    if !waves.is_empty() || builtin_wave {
        out.push_str(
            r#"@group(0) @binding(33) var<storage, read_write> wave_data: array<f32, 12288>;
"#,
        );
    }
    out.push_str(
        r#"
var<private> _rng_state: u32 = 0u;
fn _rand_next() -> f32 {
    _rng_state = _rng_state * 747796405u + 2891336453u;
    let _rng_w = ((_rng_state >> ((_rng_state >> 28u) + 4u)) ^ _rng_state);
    return f32(_rng_w & 0xffffffu) / 16777216.0;
}
fn _mb_read(i: f32) -> f32 {
    return _mb[_mb_idx(i)];
}
fn _gm_read(i: f32) -> f32 {
    return _gm[_mb_idx(i)];
}
"#,
    );
    out.push_str(&format!(
        r#"fn _mb_idx(i: f32) -> u32 {{
    // {slots} slots — must match nseel2::MEGABUF_SLOTS so CPU and GPU megabuf
    // accesses clamp identically.
    return u32(clamp(i32(floor(i + 0.5)), 0, {max_idx}));
}}
"#,
        slots = nseel2::MEGABUF_SLOTS,
        max_idx = nseel2::MEGABUF_SLOTS - 1,
    ));
    out.push_str(EEL_MATH_PRELUDE);
    // NaN-vertex guard: the CPU engine scrubs non-finite assignment/div
    // results to 0.0 while kernels emit raw arithmetic, so EEL q-divisions
    // can land NaN positions in the vertex stream (mixed NaN/finite
    // triangles rasterize as streaks). EEL-driven position sources are
    // wrapped below; finite values pass through bit-identical (select keeps
    // the golden-diff ≤1e-3 intact).
    out.push_str(
        r#"fn _finite_or(v: f32, fb: f32) -> f32 {
    return select(fb, v, v == v && abs(v) <= 3.4028235e38);
}
"#,
    );

    // Shared read-only inputs every exec function can see (the readonly set).
    const READONLY: &[(&str, &str)] = &[
        ("time", "uniforms.time"),
        (
            "fps",
            "select(60.0, 1.0 / max(uniforms.delta_time, 1e-4), uniforms.delta_time > 1e-6)",
        ),
        ("frame", "f32(uniforms.frame)"),
        ("progress", "uniforms.progress"),
        ("bass", "uniforms.bass"),
        ("mid", "uniforms.mid"),
        ("treble", "uniforms.treble"),
        ("treb", "uniforms.treble"),
        ("bass_att", "uniforms.bass_att"),
        ("mid_att", "uniforms.mid_att"),
        ("treble_att", "uniforms.treble_att"),
        ("treb_att", "uniforms.treble_att"),
    ];

    let mut state_slots = 0u32;
    let mut state_layout: Vec<GeomStateEntry> = Vec::new();
    let mut exec_fns = String::new();
    // Dispatch table body pieces
    let mut cases = String::new();

    for spec in shapes {
        let s = spec.slot;
        // State layout for this shape: ONE block shared across all instances
        // of the slot (MilkDrop2/projectM parity — instances execute in plan
        // order inside the single cs_main invocation, so each sees the
        // previous instance's writes, exactly like the CPU engine's shared
        // slot scope). Waves already use this layout; shapes were
        // over-partitioned per instance, which pinned accumulators like
        // 0002's mx/my instead of roaming/smearing them.
        let stride = spec.state_vars.len() as u32;
        let st_base = state_slots;
        // No `.max(1)`: a stateless shape reserves nothing (its base is
        // never referenced — no load/store lines are emitted).
        state_slots += stride;
        for (k, sv) in spec.state_vars.iter().enumerate() {
            state_layout.push(GeomStateEntry {
                index: st_base + k as u32,
                origin: GeomStateOrigin::Shape(s),
                var: sv.clone(),
            });
        }

        let mut f = String::new();
        let _ = writeln!(
            f,
            "fn shape_exec_{s}(base_vtx: u32, inst: u32) {{
    // Convert vertex offset -> float offset (8 floats per vertex).
    let base = base_vtx * 8u;"
        );

        // Seeds as locals
        for (name, val) in spec.seeds {
            let _ = writeln!(f, "    var {} = {};", sanitize(name), fmt_f32(*val));
        }
        // State vars declared + loaded from the slot-shared block (see
        // layout note above; `inst` only feeds the `instance` EEL var).
        for (k, sv) in spec.state_vars.iter().enumerate() {
            let _ = writeln!(f, "    var {} : f32;", sanitize(sv));
            let _ = writeln!(
                f,
                "    {n} = shape_state[{st_base}u + {k}u];",
                n = sanitize(sv),
                st_base = st_base,
                k = k,
            );
        }
        // q1..q32 seeded from storage (readonly chain semantics)
        for i in 1..=32 {
            let _ = writeln!(f, "    var q{i} = q_vars[{}];", i - 1);
        }
        // Readonly inputs
        for (name, expr) in READONLY {
            let _ = writeln!(f, "    var {name} = {expr};");
        }
        // t-vars from consts buffer
        for i in 1..=8 {
            let _ = writeln!(f, "    var t{i} = geom_consts[{}];", 7 + i);
        }
        // Shape instance index (EEL `instance` is the per-shape instance)
        let _ = writeln!(f, "    var {} = f32(inst);", sanitize("instance"));
        let _ = writeln!(f, "    var {}: f32 = 0.0;", sanitize("sample"));
        let _ = writeln!(f, "    var {}: f32 = 0.0;", sanitize("value1"));
        let _ = writeln!(f, "    var {}: f32 = 0.0;", sanitize("value2"));

        // Program statements
        let mut stmts = Vec::new();
        let mut counter = 0usize;
        with_live_regs(true, || {
            render_stmt_list_local(&spec.program.0, &mut stmts, &mut counter, true)
        })?;
        for st in &stmts {
            let _ = writeln!(f, "    {st}");
        }
        // NaN-vertex guard (see prelude `_finite_or`): every shape position
        // derives from x/y/rad/ang, so sanitizing the four sources covers
        // the fan, border and thick-outline tails. Fallbacks mirror the CPU
        // scrub-to-zero (x/y/rad collapse; ang is only a trig phase).
        let _ = writeln!(
            f,
            "    {} = _finite_or({}, 0.0);",
            sanitize("x"),
            sanitize("x")
        );
        let _ = writeln!(
            f,
            "    {} = _finite_or({}, 0.0);",
            sanitize("y"),
            sanitize("y")
        );
        let _ = writeln!(
            f,
            "    {} = _finite_or({}, 0.0);",
            sanitize("rad"),
            sanitize("rad")
        );
        let _ = writeln!(
            f,
            "    {} = _finite_or({}, 0.0);",
            sanitize("ang"),
            sanitize("ang")
        );

        // Persist state vars to the slot-shared block.
        for (k, sv) in spec.state_vars.iter().enumerate() {
            let _ = writeln!(
                f,
                "    shape_state[{st_base}u + {k}u] = {n};",
                st_base = st_base,
                k = k,
                n = sanitize(sv),
            );
        }

        // Geometry tail — mirrors evaluate_shapes' emission exactly.
        // MilkDrop corner conventions: corners rotated by ang + PI/4, radius
        // used directly, textured UVs derived from each corner's own angle
        // (CPU `corner_theta`/`corner_uv` parity).
        f.push_str(
            r#"    let _lv_ax = geom_consts[0];
    let _lv_ay = geom_consts[1];
    let _lv_cxg = x * 2.0 - 1.0;
    let _lv_cyg = y * -2.0 + 1.0;
    let _lv_fsides_i = clamp(i32(round(sides)), 3, 100);
    let _lv_fsides_u = u32(_lv_fsides_i);
    let _lv_phase = ang + 0.7853981633974483;
"#,
        );
        if spec.textured {
            f.push_str(
                r#"    let _lv_tex_base = tex_ang + 0.7853981633974483;
    // Triangle fan: each triangle emits [center, P(j), P(j+1)] - matching
    // the CPU emitter exactly (center is repeated per triangle).
    for (var _lv_j: u32 = 0u; _lv_j < _lv_fsides_u; _lv_j++) {
        let _lv_theta_j = _lv_phase + f32(_lv_j) * 6.283185307179586 / f32(_lv_fsides_u);
        let _lv_theta_n = _lv_phase + f32((_lv_j + 1u) % _lv_fsides_u) * 6.283185307179586 / f32(_lv_fsides_u);
        let _lv_uvj = _lv_tex_base + f32(_lv_j) * 6.283185307179586 / f32(_lv_fsides_u);
        let _lv_uvn = _lv_tex_base + f32((_lv_j + 1u) % _lv_fsides_u) * 6.283185307179586 / f32(_lv_fsides_u);
        let _lv_dxj = rad * cos(_lv_theta_j) * _lv_ax;
        let _lv_dyj = rad * sin(_lv_theta_j) * _lv_ay;
        let _lv_dxn = rad * cos(_lv_theta_n) * _lv_ax;
        let _lv_dyn = rad * sin(_lv_theta_n) * _lv_ay;
        let _lv_tbase = base + _lv_j * 24u;
        geom_vertices[_lv_tbase] = _lv_cxg;
        geom_vertices[_lv_tbase + 1u] = _lv_cyg;
        geom_vertices[_lv_tbase + 2u] = r;
        geom_vertices[_lv_tbase + 3u] = g;
        geom_vertices[_lv_tbase + 4u] = b;
        geom_vertices[_lv_tbase + 5u] = a;
        geom_vertices[_lv_tbase + 6u] = 0.5; geom_vertices[_lv_tbase + 7u] = 0.5;
        geom_vertices[_lv_tbase + 8u] = _lv_cxg + _lv_dxj;
        geom_vertices[_lv_tbase + 9u] = _lv_cyg + _lv_dyj;
        geom_vertices[_lv_tbase + 10u] = r2;
        geom_vertices[_lv_tbase + 11u] = g2;
        geom_vertices[_lv_tbase + 12u] = b2;
        geom_vertices[_lv_tbase + 13u] = a2;
        geom_vertices[_lv_tbase + 14u] = 0.5 + 0.5 * cos(_lv_uvj) / tex_zoom * _lv_ax;
        geom_vertices[_lv_tbase + 15u] = 0.5 + 0.5 * sin(_lv_uvj) / tex_zoom;
        geom_vertices[_lv_tbase + 16u] = _lv_cxg + _lv_dxn;
        geom_vertices[_lv_tbase + 17u] = _lv_cyg + _lv_dyn;
        geom_vertices[_lv_tbase + 18u] = r2;
        geom_vertices[_lv_tbase + 19u] = g2;
        geom_vertices[_lv_tbase + 20u] = b2;
        geom_vertices[_lv_tbase + 21u] = a2;
        geom_vertices[_lv_tbase + 22u] = 0.5 + 0.5 * cos(_lv_uvn) / tex_zoom * _lv_ax;
        geom_vertices[_lv_tbase + 23u] = 0.5 + 0.5 * sin(_lv_uvn) / tex_zoom;
    }
"#,
            );
        } else {
            f.push_str(
                r#"    // Triangle fan: each triangle emits [center, P(j), P(j+1)] - matching
    // the CPU emitter exactly (center is repeated per triangle).
    for (var _lv_j: u32 = 0u; _lv_j < _lv_fsides_u; _lv_j++) {
        let _lv_theta_j = _lv_phase + f32(_lv_j) * 6.283185307179586 / f32(_lv_fsides_u);
        let _lv_theta_n = _lv_phase + f32((_lv_j + 1u) % _lv_fsides_u) * 6.283185307179586 / f32(_lv_fsides_u);
        let _lv_tbase = base + _lv_j * 24u;
        geom_vertices[_lv_tbase] = _lv_cxg;
        geom_vertices[_lv_tbase + 1u] = _lv_cyg;
        geom_vertices[_lv_tbase + 2u] = r;
        geom_vertices[_lv_tbase + 3u] = g;
        geom_vertices[_lv_tbase + 4u] = b;
        geom_vertices[_lv_tbase + 5u] = a;
        geom_vertices[_lv_tbase + 6u] = 0.0; geom_vertices[_lv_tbase + 7u] = 0.0;
        geom_vertices[_lv_tbase + 8u] = _lv_cxg + rad * cos(_lv_theta_j) * _lv_ax;
        geom_vertices[_lv_tbase + 9u] = _lv_cyg + rad * sin(_lv_theta_j) * _lv_ay;
        geom_vertices[_lv_tbase + 10u] = r2;
        geom_vertices[_lv_tbase + 11u] = g2;
        geom_vertices[_lv_tbase + 12u] = b2;
        geom_vertices[_lv_tbase + 13u] = a2;
        geom_vertices[_lv_tbase + 14u] = 0.0; geom_vertices[_lv_tbase + 15u] = 0.0;
        geom_vertices[_lv_tbase + 16u] = _lv_cxg + rad * cos(_lv_theta_n) * _lv_ax;
        geom_vertices[_lv_tbase + 17u] = _lv_cyg + rad * sin(_lv_theta_n) * _lv_ay;
        geom_vertices[_lv_tbase + 18u] = r2;
        geom_vertices[_lv_tbase + 19u] = g2;
        geom_vertices[_lv_tbase + 20u] = b2;
        geom_vertices[_lv_tbase + 21u] = a2;
        geom_vertices[_lv_tbase + 22u] = 0.0; geom_vertices[_lv_tbase + 23u] = 0.0;
    }
"#,
            );
        }
        f.push_str(
            r#"    if (border_a > 0.0) {
        // Border strip starts after the fill triangles.
        var _lv_vi = base + _lv_fsides_u * 24u;
        let _lv_thickness = max(f32(rad * 0.05), 0.002);
        for (var _lv_j: u32 = 0u; _lv_j <= _lv_fsides_u; _lv_j++) {
            let _lv_idx = _lv_j % _lv_fsides_u;
            let _lv_theta = _lv_phase + f32(_lv_idx) * 6.283185307179586 / f32(_lv_fsides_u);
            let _lv_ix = _lv_cxg + rad * cos(_lv_theta) * _lv_ax;
            let _lv_iy = _lv_cyg + rad * sin(_lv_theta) * _lv_ay;
            let _lv_ox = f32(cos(_lv_theta)) * _lv_thickness * f32(_lv_ax);
            let _lv_oy = f32(sin(_lv_theta)) * _lv_thickness * f32(_lv_ay);
            geom_vertices[_lv_vi] = _lv_ix; _lv_vi += 1u;
            geom_vertices[_lv_vi] = _lv_iy; _lv_vi += 1u;
            geom_vertices[_lv_vi] = border_r; _lv_vi += 1u;
            geom_vertices[_lv_vi] = border_g; _lv_vi += 1u;
            geom_vertices[_lv_vi] = border_b; _lv_vi += 1u;
            geom_vertices[_lv_vi] = border_a; _lv_vi += 1u;
            geom_vertices[_lv_vi] = 0.0; _lv_vi += 1u;
            geom_vertices[_lv_vi] = 0.0; _lv_vi += 1u;
            geom_vertices[_lv_vi] = _lv_ix + _lv_ox; _lv_vi += 1u;
            geom_vertices[_lv_vi] = _lv_iy + _lv_oy; _lv_vi += 1u;
            geom_vertices[_lv_vi] = border_r; _lv_vi += 1u;
            geom_vertices[_lv_vi] = border_g; _lv_vi += 1u;
            geom_vertices[_lv_vi] = border_b; _lv_vi += 1u;
            geom_vertices[_lv_vi] = border_a; _lv_vi += 1u;
            geom_vertices[_lv_vi] = 0.0; _lv_vi += 1u;
            geom_vertices[_lv_vi] = 0.0; _lv_vi += 1u;
        }
        if (thickoutline == 1.0) {
            let _lv_thick = _lv_thickness * 2.0;
            for (var _lv_j: u32 = 0u; _lv_j <= _lv_fsides_u; _lv_j++) {
                let _lv_idx = _lv_j % _lv_fsides_u;
                let _lv_theta = _lv_phase + f32(_lv_idx) * 6.283185307179586 / f32(_lv_fsides_u);
                let _lv_ix = _lv_cxg + rad * cos(_lv_theta) * _lv_ax;
                let _lv_iy = _lv_cyg + rad * sin(_lv_theta) * _lv_ay;
                let _lv_ox = f32(cos(_lv_theta)) * _lv_thick * f32(_lv_ax);
                let _lv_oy = f32(sin(_lv_theta)) * _lv_thick * f32(_lv_ay);
                geom_vertices[_lv_vi] = _lv_ix + _lv_ox; _lv_vi += 1u;
                geom_vertices[_lv_vi] = _lv_iy + _lv_oy; _lv_vi += 1u;
                geom_vertices[_lv_vi] = border_r; _lv_vi += 1u;
                geom_vertices[_lv_vi] = border_g; _lv_vi += 1u;
                geom_vertices[_lv_vi] = border_b; _lv_vi += 1u;
                geom_vertices[_lv_vi] = border_a; _lv_vi += 1u;
                geom_vertices[_lv_vi] = 0.0; _lv_vi += 1u;
                geom_vertices[_lv_vi] = 0.0; _lv_vi += 1u;
                geom_vertices[_lv_vi] = _lv_ix + _lv_ox * 1.5; _lv_vi += 1u;
                geom_vertices[_lv_vi] = _lv_iy + _lv_oy * 1.5; _lv_vi += 1u;
                geom_vertices[_lv_vi] = border_r; _lv_vi += 1u;
                geom_vertices[_lv_vi] = border_g; _lv_vi += 1u;
                geom_vertices[_lv_vi] = border_b; _lv_vi += 1u;
                geom_vertices[_lv_vi] = border_a; _lv_vi += 1u;
                geom_vertices[_lv_vi] = 0.0; _lv_vi += 1u;
                geom_vertices[_lv_vi] = 0.0; _lv_vi += 1u;
            }
        }
    }
}"#,
        );
        exec_fns.push_str(&f);

        let _ = writeln!(
            cases,
            "        case {s}u: {{\n            shape_exec_{s}(geom_plan[b + 2u], geom_plan[b + 1u]);\n        }}",
        );
    }

    // ── wave exec fns ──
    // Wave state blocks live in binding 32 after all shape blocks.
    let mut wst_cursor = state_slots;
    for spec in waves {
        let ws = spec.slot;
        let stride = spec.state_vars.len() as u32;
        let wst_base = wst_cursor;
        wst_cursor += stride.max(1);
        for (k, sv) in spec.state_vars.iter().enumerate() {
            state_layout.push(GeomStateEntry {
                index: wst_base + k as u32,
                origin: GeomStateOrigin::Wave(ws),
                var: sv.clone(),
            });
        }

        let mut wf = String::new();
        let _ = writeln!(wf, "fn wave_exec_{ws}(base: u32) {{");
        // Baked sampling-mode flags, declared ahead of the programs so they
        // are visible identifiers (matching the CPU scope). A preset whose
        // wave program assigns a *number* to one of these bools fails naga
        // validation and degrades to the CPU path — acceptable and rare.
        let _ = writeln!(
            wf,
            "    var bspectrum = {};",
            if spec.bspectrum { "true" } else { "false" }
        );
        let _ = writeln!(
            wf,
            "    var busedots = {};",
            if spec.busedots { "true" } else { "false" }
        );

        // Load state vars
        for (k, sv) in spec.state_vars.iter().enumerate() {
            let _ = writeln!(wf, "    var {} : f32;", sanitize(sv));
            let _ = writeln!(
                wf,
                "    {n} = shape_state[{wst_base}u + {k}u];",
                n = sanitize(sv),
                wst_base = wst_base,
                k = k,
            );
        }
        // Seed wavecode params from baked values
        for (name, val) in spec.seeds {
            let _ = writeln!(wf, "    var {} = {};", sanitize(name), fmt_f32(*val));
        }
        // q1..q32 seeded from storage
        for i in 1..=32 {
            let _ = writeln!(wf, "    var q{i} = q_vars[{}];", i - 1);
        }
        // t-vars from consts
        for i in 1..=8 {
            let _ = writeln!(wf, "    var t{i} = geom_consts[{}];", 7 + i);
        }
        // Runtime global the normalization multiplies in (CPU reads it from
        // the context after the main per-frame equations ran; the host
        // uploads exactly that post-per-frame value here).
        let _ = writeln!(wf, "    var fwavescale = geom_consts[2];");
        // Readonly globals for per-frame (time/bass/frame/progress/fps etc.)
        // — shape exec defines these, wave exec was missing them (g-viz
        // geometry WGSL failures for `time`/`bass`/`frame`/`bass_att` etc.).
        for (name, expr) in READONLY {
            let _ = writeln!(wf, "    var {name} = {expr};");
        }
        let _ = writeln!(wf, "    var {}: f32 = 0.0;", sanitize("instance"));
        // sample/value1/value2 are per-point only; 0 for per-frame
        let _ = writeln!(wf, "    var {}: f32 = 0.0;", sanitize("sample"));
        let _ = writeln!(wf, "    var {}: f32 = 0.0;", sanitize("value1"));
        let _ = writeln!(wf, "    var {}: f32 = 0.0;", sanitize("value2"));

        // Per-frame program statements
        let mut stmts = Vec::new();
        let mut counter = 0usize;
        with_live_regs(true, || {
            render_stmt_list_local(&spec.per_frame.0, &mut stmts, &mut counter, true)
        })?;
        for st in &stmts {
            let _ = writeln!(wf, "    {st}");
        }

        // Store back per-frame state
        for (k, sv) in spec.state_vars.iter().enumerate() {
            let _ = writeln!(
                wf,
                "    shape_state[{wst_base}u + {k}u] = {n};",
                wst_base = wst_base,
                k = k,
                n = sanitize(sv),
            );
        }

        // Audio sampling + smoothing + per-point vertex emission.
        // wave_data layout: [0..512)=bins_l, [512..1024)=bins_r,
        // [1024..1536)=wave_l, [1536..2048)=wave_r. Spectrum waves sample
        // the bins regions, PCM waves the waveform regions (CPU parity).
        wf.push_str(
            r#"    var _lv_sample_count = clamp(i32(round(samples)), 1i, 512i);
    if (!busedots && _lv_sample_count < 2i) { return; }
    let _lv_sc = u32(_lv_sample_count);
    let _lv_sep_u = min(u32(max(round(sep), 0.0)), 511u);
    let _lv_half_span = (512u - _lv_sc) / 2u;
    let _lv_offset1 = max(_lv_half_span, _lv_sep_u / 2u) - (_lv_sep_u / 2u);
    let _lv_offset2 = _lv_half_span + _lv_sep_u / 2u;
    let _lv_t_val = select(1.0, f32(512u - _lv_sep_u) / f32(_lv_sc), bspectrum);
    let _lv_base_l = select(1024u, 0u, bspectrum);
    let _lv_base_r = select(1536u, 512u, bspectrum);
    // Scratch layout inside wave_data[2048..6144) (sequential @workgroup_size(1),
    // zero function-local arrays to avoid multi-GB NVIDIA per-thread lmem):
    //   [2048..2560) raw_l (512 f32)
    //   [2560..3072) raw_r (512 f32)
    //   [3072..4096) pts_w (512 vec2<f32>)
    //   [4096..6144) cols_w (512 vec4<f32>)
    for (var _lv_i: u32 = 0u; _lv_i < _lv_sc; _lv_i++) {
        let _lv_idx1 = min(select(_lv_i + _lv_offset1, u32(f32(_lv_i) * _lv_t_val) + _lv_offset1, bspectrum), 511u);
        let _lv_idx2 = min(select(_lv_i + _lv_offset2, u32(f32(_lv_i) * _lv_t_val) + _lv_offset2, bspectrum), 511u);
        wave_data[2048u + _lv_i] = wave_data[_lv_base_l + _lv_idx1];
        wave_data[2560u + _lv_i] = wave_data[_lv_base_r + _lv_idx2];
    }
    // Forward+backward smoothing, in place. CPU parity: mix1 =
    // sqrt(smoothing * 0.98), forward is cur*mix2 + prev*mix1, backward is
    // cur*mix2 + next*mix1; sample 0 keeps its raw value.
    let _lv_mix1v = pow(smoothing * 0.98, 0.5);
    let _lv_mix2v = 1.0 - _lv_mix1v;
"#,
        );
        let _ = writeln!(
            wf,
            "    for (var _lv_i: u32 = 1u; _lv_i < _lv_sc; _lv_i++) {{"
        );
        let _ = writeln!(
            wf,
            "        wave_data[2048u + _lv_i] = wave_data[2048u + _lv_i] * _lv_mix2v + wave_data[2048u + _lv_i - 1u] * _lv_mix1v;"
        );
        let _ = writeln!(
            wf,
            "        wave_data[2560u + _lv_i] = wave_data[2560u + _lv_i] * _lv_mix2v + wave_data[2560u + _lv_i - 1u] * _lv_mix1v;"
        );
        let _ = writeln!(wf, "    }}");
        // Backward pass
        let _ = writeln!(wf, "    if (_lv_sc >= 2u) {{");
        let _ = writeln!(
            wf,
            "        for (var _lv_ii: i32 = i32(_lv_sc) - 2; _lv_ii >= 0; _lv_ii--) {{"
        );
        let _ = writeln!(wf, "            let _lv_u = u32(_lv_ii);");
        let _ = writeln!(
            wf,
            "            wave_data[2048u + _lv_u] = wave_data[2048u + _lv_u] * _lv_mix2v + wave_data[2048u + _lv_u + 1u] * _lv_mix1v;"
        );
        let _ = writeln!(
            wf,
            "            wave_data[2560u + _lv_u] = wave_data[2560u + _lv_u] * _lv_mix2v + wave_data[2560u + _lv_u + 1u] * _lv_mix1v;"
        );
        let _ = writeln!(wf, "        }}");
        let _ = writeln!(wf, "    }}");

        // Normalization: mult = scaling times the source factor — spectrum
        // bins get 0.15, PCM gets 0.004*128 = 0.512 (projectM range
        // compensation; CPU parity). MilkDrop2 DrawCustomWaves does NOT
        // multiply custom waves by global `fwavescale`.
        let _ = writeln!(
            wf,
            "    let _lv_mult_v = scaling * select(0.512, 0.15, bspectrum);"
        );
        let _ = writeln!(
            wf,
            "    for (var _lv_i: u32 = 0u; _lv_i < _lv_sc; _lv_i++) {{"
        );
        let _ = writeln!(wf, "        wave_data[2048u + _lv_i] *= _lv_mult_v;");
        let _ = writeln!(wf, "        wave_data[2560u + _lv_i] *= _lv_mult_v;");
        let _ = writeln!(wf, "    }}");

        // Plan entries carry a VERTEX offset (same convention as shapes);
        // convert to the f32 stream stride here. Per-point results land in
        // wave_data scratch first so line waves can be tessellated exactly like
        // the CPU emitter's SmoothWave (2n-1 points, midpoints carry left color).
        // Snapshot post-per-frame color/alpha so each point resets r/g/b/a
        // before running per-point code (MilkDrop2/CPU parity: `a = a * sample`
        // at sample=0 must not leave a=0 for all subsequent points).
        let _ = writeln!(wf, "    let _wf_r = r;");
        let _ = writeln!(wf, "    let _wf_g = g;");
        let _ = writeln!(wf, "    let _wf_b = b;");
        let _ = writeln!(wf, "    let _wf_a = a;");
        let _ = writeln!(
            wf,
            "    for (var _lv_i: u32 = 0u; _lv_i < _lv_sc; _lv_i++) {{"
        );
        // Per-point readonly inputs, declared with the same sanitizer the
        // statement renderer uses (`sample` is a WGSL reserved word).
        let s_value1 = sanitize("value1");
        let s_value2 = sanitize("value2");
        let s_sample = sanitize("sample");
        let s_x = sanitize("x");
        let s_y = sanitize("y");
        let _ = writeln!(wf, "        var {s_value1} = wave_data[2048u + _lv_i];");
        let _ = writeln!(wf, "        var {s_value2} = wave_data[2560u + _lv_i];");
        let _ = writeln!(
            wf,
            "        var {s_sample} = f32(_lv_i) / f32(max(_lv_sc, 2u) - 1u);"
        );
        let _ = writeln!(wf, "        {s_x} = 0.5 + {s_value1};");
        let _ = writeln!(wf, "        {s_y} = 0.5 + {s_value2};");
        let _ = writeln!(wf, "        r = _wf_r;");
        let _ = writeln!(wf, "        g = _wf_g;");
        let _ = writeln!(wf, "        b = _wf_b;");
        let _ = writeln!(wf, "        a = _wf_a;");
        let _ = writeln!(wf, "        var {} = f32(_lv_i);", sanitize("instance"));

        // Per-point program statements
        let mut pp_stmts = Vec::new();
        let mut pp_counter = 0usize;
        with_live_regs(true, || {
            render_stmt_list_local(&spec.per_point.0, &mut pp_stmts, &mut pp_counter, true)
        })?;
        for st in &pp_stmts {
            let _ = writeln!(wf, "        {st}");
        }

        // Store results into wave_data scratch (positions stay in [0..1] space;
        // the Catmull-Rom mix is affine-invariant under the *2-1 transform).
        // NaN-vertex guard: sanitize x/y at the store — fallback 0.0 mirrors CPU.
        let _ = writeln!(
            wf,
            "        wave_data[3072u + _lv_i * 2u] = _finite_or({s_x}, 0.0);"
        );
        let _ = writeln!(
            wf,
            "        wave_data[3072u + _lv_i * 2u + 1u] = _finite_or({s_y}, 0.0);"
        );
        let _ = writeln!(wf, "        wave_data[4096u + _lv_i * 4u] = r;");
        let _ = writeln!(wf, "        wave_data[4096u + _lv_i * 4u + 1u] = g;");
        let _ = writeln!(wf, "        wave_data[4096u + _lv_i * 4u + 2u] = b;");
        let _ = writeln!(wf, "        wave_data[4096u + _lv_i * 4u + 3u] = a;");
        let _ = writeln!(wf, "    }}");

        // Store back wave state AFTER the per-point loop so per-point
        // accumulators (e.g. random-walk mx/my/ma) persist across frames,
        // matching CPU `custom_wave_states[w_idx] = point_vars`.
        for (k, sv) in spec.state_vars.iter().enumerate() {
            let _ = writeln!(
                wf,
                "    shape_state[{wst_base}u + {k}u] = {n};",
                wst_base = wst_base,
                k = k,
                n = sanitize(sv),
            );
        }

        // Emission: tessellated for lines, straight for dots.
        let _ = writeln!(wf, "    let _lv_inv_ax = geom_consts[5];");
        let _ = writeln!(wf, "    let _lv_inv_ay = geom_consts[6];");
        let _ = writeln!(wf, "    var _lv_vi_w = base * 8u;");
        let _ = writeln!(wf, "    if (!busedots && _lv_sc >= 2u) {{");
        let _ = writeln!(wf, "        let _lv_c1w = -0.15;");
        let _ = writeln!(wf, "        let _lv_c2w = 1.15;");
        let _ = writeln!(wf, "        let _lv_c3w = 1.15;");
        let _ = writeln!(wf, "        let _lv_c4w = -0.15;");
        let _ = writeln!(
            wf,
            "        let _lv_invw = 1.0 / ((_lv_c1w + _lv_c2w + _lv_c3w + _lv_c4w));"
        );
        let _ = writeln!(wf, "        var _lv_beloww = 0u;");
        let _ = writeln!(wf, "        var _lv_abovew2 = 1u;");
        let _ = writeln!(
            wf,
            "        for (var _lv_i: u32 = 0u; _lv_i + 1u < _lv_sc; _lv_i++) {{"
        );
        let _ = writeln!(wf, "            let _lv_abovew = _lv_abovew2;");
        let _ = writeln!(
            wf,
            "            _lv_abovew2 = min(_lv_sc - 1u, _lv_i + 2u);"
        );
        let _ = writeln!(
            wf,
            "            geom_vertices[_lv_vi_w] = (wave_data[3072u + _lv_i * 2u] * 2.0 - 1.0) * _lv_inv_ax; _lv_vi_w += 1u;"
        );
        let _ = writeln!(
            wf,
            "            geom_vertices[_lv_vi_w] = (wave_data[3072u + _lv_i * 2u + 1u] * -2.0 + 1.0) * _lv_inv_ay; _lv_vi_w += 1u;"
        );
        let _ = writeln!(
            wf,
            "            geom_vertices[_lv_vi_w] = wave_data[4096u + _lv_i * 4u]; _lv_vi_w += 1u;"
        );
        let _ = writeln!(
            wf,
            "            geom_vertices[_lv_vi_w] = wave_data[4096u + _lv_i * 4u + 1u]; _lv_vi_w += 1u;"
        );
        let _ = writeln!(
            wf,
            "            geom_vertices[_lv_vi_w] = wave_data[4096u + _lv_i * 4u + 2u]; _lv_vi_w += 1u;"
        );
        let _ = writeln!(
            wf,
            "            geom_vertices[_lv_vi_w] = wave_data[4096u + _lv_i * 4u + 3u]; _lv_vi_w += 1u;"
        );
        let _ = writeln!(
            wf,
            "            geom_vertices[_lv_vi_w] = 0.0; _lv_vi_w += 1u;"
        );
        let _ = writeln!(
            wf,
            "            geom_vertices[_lv_vi_w] = 0.0; _lv_vi_w += 1u;"
        );
        let _ = writeln!(
            wf,
            "            let _lv_mxw = (_lv_c1w * wave_data[3072u + _lv_beloww * 2u] + _lv_c2w * wave_data[3072u + _lv_i * 2u] + _lv_c3w * wave_data[3072u + _lv_abovew * 2u] + _lv_c4w * wave_data[3072u + _lv_abovew2 * 2u]) * _lv_invw;"
        );
        let _ = writeln!(
            wf,
            "            let _lv_myw = (_lv_c1w * wave_data[3072u + _lv_beloww * 2u + 1u] + _lv_c2w * wave_data[3072u + _lv_i * 2u + 1u] + _lv_c3w * wave_data[3072u + _lv_abovew * 2u + 1u] + _lv_c4w * wave_data[3072u + _lv_abovew2 * 2u + 1u]) * _lv_invw;"
        );
        let _ = writeln!(
            wf,
            "            geom_vertices[_lv_vi_w] = (_lv_mxw * 2.0 - 1.0) * _lv_inv_ax; _lv_vi_w += 1u;"
        );
        let _ = writeln!(
            wf,
            "            geom_vertices[_lv_vi_w] = (_lv_myw * -2.0 + 1.0) * _lv_inv_ay; _lv_vi_w += 1u;"
        );
        let _ = writeln!(
            wf,
            "            geom_vertices[_lv_vi_w] = wave_data[4096u + _lv_i * 4u]; _lv_vi_w += 1u;"
        );
        let _ = writeln!(
            wf,
            "            geom_vertices[_lv_vi_w] = wave_data[4096u + _lv_i * 4u + 1u]; _lv_vi_w += 1u;"
        );
        let _ = writeln!(
            wf,
            "            geom_vertices[_lv_vi_w] = wave_data[4096u + _lv_i * 4u + 2u]; _lv_vi_w += 1u;"
        );
        let _ = writeln!(
            wf,
            "            geom_vertices[_lv_vi_w] = wave_data[4096u + _lv_i * 4u + 3u]; _lv_vi_w += 1u;"
        );
        let _ = writeln!(
            wf,
            "            geom_vertices[_lv_vi_w] = 0.0; _lv_vi_w += 1u;"
        );
        let _ = writeln!(
            wf,
            "            geom_vertices[_lv_vi_w] = 0.0; _lv_vi_w += 1u;"
        );
        let _ = writeln!(wf, "            _lv_beloww = _lv_i;");
        let _ = writeln!(wf, "        }}");
        let _ = writeln!(wf, "        let _lv_last = _lv_sc - 1u;");
        let _ = writeln!(
            wf,
            "        geom_vertices[_lv_vi_w] = (wave_data[3072u + _lv_last * 2u] * 2.0 - 1.0) * _lv_inv_ax; _lv_vi_w += 1u;"
        );
        let _ = writeln!(
            wf,
            "        geom_vertices[_lv_vi_w] = (wave_data[3072u + _lv_last * 2u + 1u] * -2.0 + 1.0) * _lv_inv_ay; _lv_vi_w += 1u;"
        );
        let _ = writeln!(
            wf,
            "        geom_vertices[_lv_vi_w] = wave_data[4096u + _lv_last * 4u]; _lv_vi_w += 1u;"
        );
        let _ = writeln!(
            wf,
            "        geom_vertices[_lv_vi_w] = wave_data[4096u + _lv_last * 4u + 1u]; _lv_vi_w += 1u;"
        );
        let _ = writeln!(
            wf,
            "        geom_vertices[_lv_vi_w] = wave_data[4096u + _lv_last * 4u + 2u]; _lv_vi_w += 1u;"
        );
        let _ = writeln!(
            wf,
            "        geom_vertices[_lv_vi_w] = wave_data[4096u + _lv_last * 4u + 3u]; _lv_vi_w += 1u;"
        );
        let _ = writeln!(wf, "        geom_vertices[_lv_vi_w] = 0.0; _lv_vi_w += 1u;");
        let _ = writeln!(wf, "        geom_vertices[_lv_vi_w] = 0.0; _lv_vi_w += 1u;");
        let _ = writeln!(wf, "    }} else {{");
        let _ = writeln!(
            wf,
            "        for (var _lv_i: u32 = 0u; _lv_i < _lv_sc; _lv_i++) {{"
        );
        let _ = writeln!(
            wf,
            "            geom_vertices[_lv_vi_w] = (wave_data[3072u + _lv_i * 2u] * 2.0 - 1.0) * _lv_inv_ax; _lv_vi_w += 1u;"
        );
        let _ = writeln!(
            wf,
            "            geom_vertices[_lv_vi_w] = (wave_data[3072u + _lv_i * 2u + 1u] * -2.0 + 1.0) * _lv_inv_ay; _lv_vi_w += 1u;"
        );
        let _ = writeln!(
            wf,
            "            geom_vertices[_lv_vi_w] = wave_data[4096u + _lv_i * 4u]; _lv_vi_w += 1u;"
        );
        let _ = writeln!(
            wf,
            "            geom_vertices[_lv_vi_w] = wave_data[4096u + _lv_i * 4u + 1u]; _lv_vi_w += 1u;"
        );
        let _ = writeln!(
            wf,
            "            geom_vertices[_lv_vi_w] = wave_data[4096u + _lv_i * 4u + 2u]; _lv_vi_w += 1u;"
        );
        let _ = writeln!(
            wf,
            "            geom_vertices[_lv_vi_w] = wave_data[4096u + _lv_i * 4u + 3u]; _lv_vi_w += 1u;"
        );
        let _ = writeln!(
            wf,
            "            geom_vertices[_lv_vi_w] = 0.0; _lv_vi_w += 1u;"
        );
        let _ = writeln!(
            wf,
            "            geom_vertices[_lv_vi_w] = 0.0; _lv_vi_w += 1u;"
        );
        let _ = writeln!(wf, "        }}");
        let _ = writeln!(wf, "    }}");

        // Store final state (post-per-point)
        for (k, sv) in spec.state_vars.iter().enumerate() {
            let _ = writeln!(
                wf,
                "    shape_state[{wst_base}u + {k}u] = {n};",
                wst_base = wst_base,
                k = k,
                n = sanitize(sv),
            );
        }

        let _ = writeln!(wf, "}}");
        exec_fns.push_str(&wf);

        let plan_slot = 4u32 + ws;
        let _ = writeln!(
            cases,
            "        case {plan_slot}u: {{\n            wave_exec_{ws}(geom_plan[b + 2u]);\n        }}",
        );
    }

    if builtin_wave {
        let _ = writeln!(
            cases,
            "        case 8u: {{\n            builtin_wave_exec(geom_plan[b + 2u]);\n        }}"
        );
    }
    if motion_vectors {
        let _ = writeln!(
            cases,
            "        case 9u: {{\n            motion_vectors_exec(geom_plan[b + 2u]);\n        }}"
        );
    }

    // ── builtin wave + motion vectors (fixed math, no EEL) ──
    if builtin_wave {
        exec_fns.push_str(BUILTIN_WAVE_WGSL);
    }
    if motion_vectors {
        exec_fns.push_str(MOTION_VECTORS_WGSL);
    }

    out.push_str(&exec_fns);

    // cs_main dispatch loop over plan entries
    let _ = writeln!(out, "@compute @workgroup_size(1)\nfn cs_main() {{");
    let _ = writeln!(
        out,
        "    // RNG seed + one PCG step so an all-zero seed still advances."
    );
    let _ = writeln!(
        out,
        "    _rng_state = bitcast<u32>(uniforms.rand_frame.x) ^ bitcast<u32>(uniforms.rand_frame.y);"
    );
    let _ = writeln!(
        out,
        "    _rng_state = _rng_state * 747796405u + 2891336453u;"
    );
    let _ = writeln!(out, "    let n_entries = min(geom_plan[0], 4095u);");
    let _ = writeln!(out, "    for (var e: u32 = 0u; e < n_entries; e++) {{");
    let _ = writeln!(out, "        let b = 1u + e * 4u;");
    let _ = writeln!(out, "        switch geom_plan[b] {{");
    out.push_str(&cases);
    let _ = writeln!(out, "            default: {{}}");
    let _ = writeln!(out, "        }}");
    let _ = writeln!(out, "    }}");
    let _ = writeln!(out, "}}");

    Ok(GeometryModuleInfo {
        wgsl: out,
        state_slots: wst_cursor,
        state_layout,
        max_instances_per_shape: GEOM_MAX_INSTANCES,
        structure_static: true,
        custom_generators_covered: true,
    })
}

/// Hand-written WGSL port of the CPU engine's builtin wave (all 16 modes):
/// clip_waveform_edges, Catmull-Rom upsampling, scaling + spatial IIR and
/// every mode body. Fixed math — no EEL. Reads `geom_consts` (layout in
/// [`render_geometry_contract_wgsl`]), audio from `wave_data` @33, time from
/// uniforms; writes interleaved vertices at the plan's base offset.
const BUILTIN_WAVE_WGSL: &str = r#"
fn _bw_norm_mystery(v: f32) -> f32 {
    if ((v >= -1.0) && (v <= 1.0)) {
        return v;
    }
    var x = v * 0.5 + 0.5;
    x = x - floor(x);
    x = abs(x);
    return x * 2.0 - 1.0;
}

struct BwClip {
    ex: f32,
    ey: f32,
    dx: f32,
    dy: f32,
    pdx: f32,
    pdy: f32,
    off: u32,
}

fn _bw_clip(angle: f32, mwx: f32, samples: u32) -> BwClip {
    let dist_x = cos(angle);
    let dist_y = sin(angle);
    var edge_x = array<f32, 2u>(
        mwx * cos(angle + 1.57) - dist_x * 3.0,
        mwx * cos(angle + 1.57) + dist_x * 3.0
    );
    var edge_y = array<f32, 2u>(
        mwx * sin(angle + 1.57) - dist_y * 3.0,
        mwx * sin(angle + 1.57) + dist_y * 3.0
    );
    for (var i: u32 = 0u; i < 2u; i++) {
        for (var j: u32 = 0u; j < 4u; j++) {
            var t = 0.0;
            var clip = false;
            let oi = 1u - i;
            if (edge_x[i] > 1.1) { t = (1.1 - edge_x[oi]) / (edge_x[i] - edge_x[oi]); clip = true; }
            if (edge_x[i] < -1.1) { t = (-1.1 - edge_x[oi]) / (edge_x[i] - edge_x[oi]); clip = true; }
            if (edge_y[i] > 1.1) { t = (1.1 - edge_y[oi]) / (edge_y[i] - edge_y[oi]); clip = true; }
            if (edge_y[i] < -1.1) { t = (-1.1 - edge_y[oi]) / (edge_y[i] - edge_y[oi]); clip = true; }
            if (clip) {
                let diff_x = edge_x[i] - edge_x[oi];
                let diff_y = edge_y[i] - edge_y[oi];
                edge_x[i] = edge_x[oi] + diff_x * t;
                edge_y[i] = edge_y[oi] + diff_y * t;
            }
        }
    }
    let off = (480u - samples) / 2u;
    let ddx = (edge_x[1] - edge_x[0]) / f32(samples);
    let ddy = (edge_y[1] - edge_y[0]) / f32(samples);
    let angle2 = atan2(ddy, ddx);
    return BwClip(edge_x[0], edge_y[0], ddx, ddy, cos(angle2 + 1.57), sin(angle2 + 1.57), off);
}

// Scratch accessors into wave_data[2048..10752) so builtin_wave_exec allocates
// zero function-local arrays (avoiding multi-GB NVIDIA per-thread lmem).
// Layout:
//   [2048..2560)  pcm_l (512 f32)
//   [2560..3072)  pcm_r (512 f32)
//   [3072..4992)  w1    (960 vec2<f32>)
//   [4992..6912)  w2    (960 vec2<f32>)
//   [6912..8832)  sm1   (960 vec2<f32>)
//   [8832..10752) sm2   (960 vec2<f32>)
fn _bw_get2(base: u32, idx: u32) -> vec2<f32> {
    let o = base + idx * 2u;
    return vec2<f32>(wave_data[o], wave_data[o + 1u]);
}

fn _bw_set2(base: u32, idx: u32, v: vec2<f32>) {
    let o = base + idx * 2u;
    wave_data[o] = v.x;
    wave_data[o + 1u] = v.y;
}

// Catmull-Rom upsampling (CPU parity constants; output count = 2n - 1).
fn _bw_smooth(src_base: u32, dst_base: u32, n: u32) -> u32 {
    if (n == 0u) { return 0u; }
    let c1 = -0.15;
    let c2 = 1.15;
    let c3 = 1.15;
    let c4 = -0.15;
    let inv = 1.0 / ((c1 + c2 + c3 + c4));
    var out_i = 0u;
    var below = 0u;
    var above = 1u;
    var above2 = 1u;
    for (var i: u32 = 0u; i < (n - 1u); i++) {
        above = above2;
        above2 = min(n - 1u, i + 2u);
        let p_b = _bw_get2(src_base, below);
        let p_i = _bw_get2(src_base, i);
        let p_a = _bw_get2(src_base, above);
        let p_a2 = _bw_get2(src_base, above2);
        _bw_set2(dst_base, out_i, p_i);
        let mx = (c1 * p_b.x + c2 * p_i.x + c3 * p_a.x + c4 * p_a2.x) * inv;
        let my = (c1 * p_b.y + c2 * p_i.y + c3 * p_a.y + c4 * p_a2.y) * inv;
        _bw_set2(dst_base, out_i + 1u, vec2<f32>(mx, my));
        below = i;
        out_i += 2u;
    }
    _bw_set2(dst_base, out_i, _bw_get2(src_base, n - 1u));
    return out_i + 1u;
}

fn builtin_wave_exec(base_vtx: u32) {
    let aspectx = geom_consts[0];
    let aspecty = geom_consts[1];
    let time = uniforms.time;
    let wave_a_in = geom_consts[22];
    if (wave_a_in <= 0.0) { return; }

    let mode = u32(max(trunc(geom_consts[16]), 0.0)) % 16u;
    // Wave color is clamped to [0,1] before any processing (DrawWave parity).
    var cr = clamp(geom_consts[17], 0.0, 1.0);
    var cg = clamp(geom_consts[18], 0.0, 1.0);
    var cb = clamp(geom_consts[19], 0.0, 1.0);
    let wave_x = geom_consts[20];
    let wave_y = geom_consts[21];
    let wave_scale = geom_consts[2];
    var mystery = geom_consts[23];

    // Maximize color from live bands when all colors are zero.
    if ((geom_consts[24] != 0.0) && (cr == 0.0) && (cg == 0.0) && (cb == 0.0)) {
        cr = geom_consts[36];
        cg = geom_consts[37];
        cb = geom_consts[38];
    }

    let resolution_w = geom_consts[3];
    let texsize = max(geom_consts[3], geom_consts[4]);

    var final_alpha = wave_a_in;
    if ((mode == 2u) || (mode == 5u)) {
        // MilkDrop2 exact-match switches (CPU parity: builtin_waves.rs).
        var am = 0.15;
        let ts = u32(texsize);
        if (ts == 256u) { am = 0.07; } else if (ts == 512u) { am = 0.09; } else if (ts == 1024u) { am = 0.11; } else if (ts == 2048u) { am = 0.13; }
        final_alpha *= am;
    } else if (mode == 3u) {
        var am = 0.44;
        let ts = u32(texsize);
        if (ts == 256u) { am = 0.075; } else if (ts == 512u) { am = 0.15; } else if (ts == 1024u) { am = 0.22; } else if (ts == 2048u) { am = 0.33; }
        final_alpha *= am * 1.3 * pow(geom_consts[35], 2.0);
    } else if (mode == 1u) {
        // MilkDrop boosts the spiral's alpha before volume modulation.
        final_alpha *= 1.25;
    }

    // Modulate opacity by volume: multiply by the UNCLAMPED ratio, then
    // clamp below — loud passages push alpha toward 1 in every mode.
    if (geom_consts[29] != 0.0) {
        let vol = geom_consts[33];
        let startv = geom_consts[31];
        let endv = geom_consts[32];
        final_alpha *= (vol - startv) / (endv - startv);
    }
    final_alpha = clamp(final_alpha, 0.0, 1.0);

    if (geom_consts[25] > 0.0) {
        let mx = max(cr, max(cg, cb));
        if (mx > 0.01) {
            cr /= mx;
            cg /= mx;
            cb /= mx;
        }
    }

    let mwx = wave_x * 2.0 - 1.0;
    let mwy = wave_y * 2.0 - 1.0;
    if ((mode == 0u) || (mode == 1u) || (mode == 4u)) {
        mystery = _bw_norm_mystery(mystery);
    }

    if (mode == 8u) {
        for (var i: u32 = 0u; i < 512u; i++) {
            wave_data[2048u + i] = wave_data[i];
            wave_data[2560u + i] = wave_data[512u + i];
        }
    } else {
        for (var i: u32 = 0u; i < 480u; i++) {
            wave_data[2048u + i] = wave_data[1024u + i];
            wave_data[2560u + i] = wave_data[1536u + i];
        }
        for (var i: u32 = 480u; i < 512u; i++) {
            wave_data[2048u + i] = 0.0;
            wave_data[2560u + i] = 0.0;
        }
    }

    let mix2v = geom_consts[30];
    let mix1v = wave_scale * (1.0 - mix2v);
    wave_data[2048u] *= wave_scale;
    wave_data[2560u] *= wave_scale;
    for (var i: u32 = 1u; i < 512u; i++) {
        wave_data[2048u + i] = wave_data[2048u + i] * mix1v + wave_data[2048u + i - 1u] * mix2v;
        wave_data[2560u + i] = wave_data[2560u + i] * mix1v + wave_data[2560u + i - 1u] * mix2v;
    }

    var n1 = 0u;
    var n2 = 0u;

    if (mode == 0u) {
        // Circle (n-1 angle step + duplicate vertex 0 so the strip closes).
        n1 = 241u;
        let off = 120u;
        let inv = 1.0 / 239.0;
        for (var i: u32 = 0u; i < 240u; i++) {
            var radius = 0.5 + 0.4 * wave_data[2560u + i + off] + mystery;
            let ang = f32(i) * inv * 6.28 + time * 0.2;
            if (i < 24u) {
                var mixv = f32(i) / 24.0;
                mixv = 0.5 - 0.5 * cos(mixv * 3.1416);
                let radius2 = 0.5 + 0.4 * wave_data[2560u + i + 240u + off] + mystery;
                radius = radius2 * (1.0 - mixv) + radius * mixv;
            }
            _bw_set2(3072u, i, vec2<f32>(radius * cos(ang) * aspectx + mwx, radius * sin(ang) * aspecty + mwy));
        }
        _bw_set2(3072u, 240u, _bw_get2(3072u, 0u));
    } else if (mode == 1u) {
        // XYOscillationSpiral
        n1 = 240u;
        for (var i: u32 = 0u; i < 240u; i++) {
            let radius = 0.53 + 0.43 * wave_data[2560u + i] + mystery;
            let ang = wave_data[2048u + i + 32u] * 1.57 + time * 2.3;
            _bw_set2(3072u, i, vec2<f32>(radius * cos(ang) * aspectx + mwx, radius * sin(ang) * aspecty + mwy));
        }
    } else if ((mode == 2u) || (mode == 3u)) {
        // CenteredSpiro / CenteredSpiroVolume
        n1 = 480u;
        for (var i: u32 = 0u; i < 480u; i++) {
            _bw_set2(3072u, i, vec2<f32>(wave_data[2560u + i] * aspectx + mwx, wave_data[2048u + i + 32u] * aspecty + mwy));
        }
    } else if (mode == 4u) {
        // DerivativeLine
        var n = 480u;
        if (f32(n) > resolution_w / 3.0) { n /= 3u; }
        n1 = n;
        let off = (480u - n) / 2u;
        let wa = 0.45 + 0.5 * (mystery * 0.5 + 0.5);
        let wb = 1.0 - wa;
        let inv = 1.0 / f32(n);
        for (var i: u32 = 0u; i < n; i++) {
            let xr = -1.0 + 2.0 * (f32(i) * inv) + mwx + wave_data[2560u + i + 25u + off] * 0.44;
            let yr = wave_data[2048u + i + off] * 0.47 + mwy;
            if (i > 1u) {
                let p = _bw_get2(3072u, i - 1u);
                let pp = _bw_get2(3072u, i - 2u);
                _bw_set2(3072u, i, vec2<f32>(xr * wb + wa * (p.x * 2.0 - pp.x), yr * wb + wa * (p.y * 2.0 - pp.y)));
            } else {
                _bw_set2(3072u, i, vec2<f32>(xr, yr));
            }
        }
    } else if (mode == 5u) {
        // ExplosiveHash
        n1 = 480u;
        let rotc = cos(time * 0.3);
        let rots = sin(time * 0.3);
        for (var i: u32 = 0u; i < 480u; i++) {
            let x0 = wave_data[2560u + i] * wave_data[2048u + i + 32u] + wave_data[2048u + i] * wave_data[2560u + i + 32u];
            let y0 = wave_data[2560u + i] * wave_data[2560u + i] - wave_data[2048u + i + 32u] * wave_data[2048u + i + 32u];
            _bw_set2(3072u, i, vec2<f32>((x0 * rotc - y0 * rots) * aspectx + mwx, (x0 * rots + y0 * rotc) * aspecty + mwy));
        }
    } else if (mode == 6u) {
        // Line
        var n = 240u;
        if (f32(n) > resolution_w / 3.0) { n /= 3u; }
        n1 = n;
        let c = _bw_clip(1.57 * mystery, mwx, n);
        for (var i: u32 = 0u; i < n; i++) {
            _bw_set2(3072u, i, vec2<f32>(
                c.ex + c.dx * f32(i) + c.pdx * 0.25 * wave_data[2048u + i + c.off],
                c.ey + c.dy * f32(i) + c.pdy * 0.25 * wave_data[2048u + i + c.off]
            ));
        }
    } else if (mode == 7u) {
        // DoubleLine
        var n = 240u;
        if (f32(n) > resolution_w / 3.0) { n /= 3u; }
        n1 = n;
        n2 = n;
        let c = _bw_clip(1.57 * mystery, mwx, n);
        let sep = wave_y * wave_y;
        for (var i: u32 = 0u; i < n; i++) {
            _bw_set2(3072u, i, vec2<f32>(
                c.ex + c.dx * f32(i) + c.pdx * (0.25 * wave_data[2048u + i + c.off] + sep),
                c.ey + c.dy * f32(i) + c.pdy * (0.25 * wave_data[2048u + i + c.off] + sep)
            ));
            _bw_set2(4992u, i, vec2<f32>(
                c.ex + c.dx * f32(i) + c.pdx * (0.25 * wave_data[2560u + i + c.off] - sep),
                c.ey + c.dy * f32(i) + c.pdy * (0.25 * wave_data[2560u + i + c.off] - sep)
            ));
        }
    } else if (mode == 8u) {
        // SpectrumLine
        n1 = 256u;
        let c = _bw_clip(1.57 * mystery, mwx, 256u);
        for (var i: u32 = 0u; i < 256u; i++) {
            let val = max(wave_data[2048u + i * 2u] + wave_data[2048u + i * 2u + 1u], 1e-5);
            let f = 0.1 * log(val);
            _bw_set2(3072u, i, vec2<f32>(c.ex + c.dx * f32(i) + c.pdx * f, c.ey + c.dy * f32(i) + c.pdy * f));
        }
    } else if (mode == 9u) {
        // Line with larger amplitude
        var n = 240u;
        if (f32(n) > resolution_w / 3.0) { n /= 3u; }
        n1 = n;
        let c = _bw_clip(1.57 * mystery, mwx, n);
        for (var i: u32 = 0u; i < n; i++) {
            _bw_set2(3072u, i, vec2<f32>(
                c.ex + c.dx * f32(i) + c.pdx * 0.35 * wave_data[2048u + i + c.off],
                c.ey + c.dy * f32(i) + c.pdy * 0.35 * wave_data[2048u + i + c.off]
            ));
        }
    } else if (mode == 10u) {
        // Milkdrop2077WaveX
        var n = 240u;
        if (f32(n) > resolution_w / 3.0) { n /= 3u; }
        n1 = n;
        n2 = n;
        let ca = _bw_clip(-0.75 + mystery * 3.15, mwx, n);
        for (var i: u32 = 0u; i < n; i++) {
            _bw_set2(3072u, i, vec2<f32>(
                ca.ex + ca.dx * f32(i) + ca.pdx * 0.35 * wave_data[2048u + i + ca.off],
                ca.ey + ca.dy * f32(i) + ca.pdy * 0.35 * wave_data[2048u + i + ca.off]
            ));
        }
        let cb2 = _bw_clip(0.75 + mystery * 3.15, mwx, n);
        for (var i: u32 = 0u; i < n; i++) {
            _bw_set2(4992u, i, vec2<f32>(
                cb2.ex + cb2.dx * f32(i) + cb2.pdx * 0.35 * wave_data[2560u + i + cb2.off],
                cb2.ey + cb2.dy * f32(i) + cb2.pdy * 0.35 * wave_data[2560u + i + cb2.off]
            ));
        }
    } else if (mode == 11u) {
        // Milkdrop2077Wave11
        var n = 240u;
        if (f32(n) > resolution_w / 3.0) { n /= 3u; }
        n1 = n;
        n2 = n;
        let c = _bw_clip(1.57, mwx, n);
        for (var i: u32 = 0u; i < n; i++) {
            _bw_set2(3072u, i, vec2<f32>(
                c.ex - 0.45 + c.dx * f32(i) + c.pdx * 0.35 * wave_data[2048u + i + c.off],
                c.ey + c.dy * f32(i) + c.pdy * 0.35 * wave_data[2048u + i + c.off]
            ));
            _bw_set2(4992u, i, vec2<f32>(
                c.ex + 0.45 + c.dx * f32(i) + c.pdx * 0.35 * wave_data[2560u + i + c.off],
                c.ey + c.dy * f32(i) + c.pdy * 0.35 * wave_data[2560u + i + c.off]
            ));
        }
    } else if (mode == 12u) {
        // Milkdrop2077WaveSkewed
        var alpha = wave_a_in;
        if (geom_consts[29] != 0.0) {
            alpha *= geom_consts[34];
        }
        alpha = clamp(alpha, 0.0, 1.0);
        n1 = 240u;
        for (var i: u32 = 0u; i < 240u; i++) {
            let rad = 0.63 + 0.23 * wave_data[2560u + i] + mystery;
            let ang = wave_data[2048u + i + 32u] * 0.9 + time * 3.3;
            _bw_set2(3072u, i, vec2<f32>(rad * cos(ang + alpha) * aspectx + mwx, rad * sin(ang) * aspecty + mwy));
        }
    } else if (mode == 13u) {
        // Milkdrop2077WaveStar
        n1 = 240u;
        let off = 120u;
        let invm1 = 1.0 / 239.0;
        for (var s: u32 = 0u; s < 240u; s++) {
            var radius = 0.7 + 0.4 * wave_data[2560u + s + off] + mystery;
            let ang = f32(s) * invm1 * 6.28 + time * 0.2;
            if (f32(s) < 240.0 / radius) {
                var mixv = f32(s) / 24.0;
                mixv = 0.5 - 0.5 * cos(mixv * 3.1416);
                let radius2 = 0.7 + 0.4 * wave_data[2560u + s + off] + mystery;
                radius = radius2 * (1.0 - mixv) + radius * mixv;
            }
            _bw_set2(3072u, s, vec2<f32>(radius * cos(ang) * aspectx + mwx, radius * sin(ang) * aspecty + mwy));
        }
    } else if (mode == 14u) {
        // Milkdrop2077WaveFlower
        n1 = 240u;
        let off = 120u;
        let invm1 = 1.0 / 239.0;
        for (var s: u32 = 0u; s < 240u; s++) {
            var radius = 0.7 + 0.7 * wave_data[2560u + s + off] + mystery;
            let ang = f32(s) * invm1 * 6.28 + time * 0.2;
            if (f32(s) < 240.0 / radius) {
                var mixv = f32(s) / 24.0;
                mixv = 0.7 - 0.7 * cos(mixv * 3.1416);
                let radius2 = 0.7 + 0.7 * wave_data[2560u + s + 240u - off] + mystery;
                radius = radius2 * (1.0 - mixv) + radius * mixv * 0.25;
            }
            _bw_set2(3072u, s, vec2<f32>(
                radius * cos(ang * 3.1416) * aspectx / 1.5 + mwx * cos(3.1416),
                radius * sin(ang - time / 3.0) * aspecty / 1.5 + mwy * cos(3.1416)
            ));
        }
    } else {
        // mode 15: Milkdrop2077WaveLasso
        n1 = 240u;
        for (var s: u32 = 0u; s < 240u; s++) {
            let ang = wave_data[2048u + s + 32u] * 1.57 + time * 2.0;
            let x = cos(time) / 2.0 + cos(ang * 2.0 + tan(time / ang));
            let y = sin(time) * 2.0 * sin(ang * 3.14) * aspecty / 2.8 + mwy;
            _bw_set2(3072u, s, vec2<f32>(x, y));
        }
    }

    var vi = base_vtx * 8u;
    let c1s = _bw_smooth(3072u, 6912u, n1);
    for (var k: u32 = 0u; k < c1s; k++) {
        let pt = _bw_get2(6912u, k);
        geom_vertices[vi] = pt.x; vi++;
        geom_vertices[vi] = pt.y; vi++;
        geom_vertices[vi] = cr; vi++;
        geom_vertices[vi] = cg; vi++;
        geom_vertices[vi] = cb; vi++;
        geom_vertices[vi] = final_alpha; vi++;
        geom_vertices[vi] = 0.0; vi++;
        geom_vertices[vi] = 0.0; vi++;
    }
    let c2s = _bw_smooth(4992u, 8832u, n2);
    for (var k: u32 = 0u; k < c2s; k++) {
        let pt = _bw_get2(8832u, k);
        geom_vertices[vi] = pt.x; vi++;
        geom_vertices[vi] = pt.y; vi++;
        geom_vertices[vi] = cr; vi++;
        geom_vertices[vi] = cg; vi++;
        geom_vertices[vi] = cb; vi++;
        geom_vertices[vi] = final_alpha; vi++;
        geom_vertices[vi] = 0.0; vi++;
        geom_vertices[vi] = 0.0; vi++;
    }
}
"#;

/// Hand-written WGSL port of motion vectors, matching MilkDrop's
/// `DrawMotionVectors`: inset grid positions with fractional counts folded
/// into the denominator, reverse-direction trails scaled by mv_l with a
/// one-texel minimum length, and out-of-range vectors collapsed to
/// zero-length segments so the pair count stays mx*my (plan parity with the
/// CPU emitter). Runtime warp params read the Q storage (slots 32..40 are
/// exactly dx,dy,cx,cy,sx,sy,warp,zoom,rot).
const MOTION_VECTORS_WGSL: &str = r#"
fn motion_vectors_exec(base_vtx: u32) {
    let mv_a = geom_consts[46];
    if (mv_a < 0.001) { return; }
    let mv_x_raw = max(geom_consts[40], 0.0);
    let mv_y_raw = max(geom_consts[41], 0.0);
    var n_xf = trunc(mv_x_raw);
    var n_yf = trunc(mv_y_raw);
    var frac_x = mv_x_raw - n_xf;
    var frac_y = mv_y_raw - n_yf;
    if (n_xf > 64.0) { n_xf = 64.0; frac_x = 0.0; }
    if (n_yf > 48.0) { n_yf = 48.0; frac_y = 0.0; }
    // Reference clamps the fractional remainders into [0,1].
    frac_x = clamp(frac_x, 0.0, 1.0);
    frac_y = clamp(frac_y, 0.0, 1.0);
    if ((n_xf < 1.0) || (n_yf < 1.0)) { return; }
    let mx = u32(n_xf);
    let my = u32(n_yf);
    let mv_l = geom_consts[42];
    let mr = geom_consts[43];
    let mg = geom_consts[44];
    let mb = geom_consts[45];

    // Runtime warp params from the Q storage (GPU-authoritative after the
    // per-frame dispatch): 32=dx 33=dy 34=cx 35=cy 39=zoom 40=rot.
    let dx = q_vars[32];
    let dy = q_vars[33];
    let cxp = q_vars[34];
    let cyp = q_vars[35];
    let zoom = q_vars[39];
    let rot = q_vars[40];
    let mv_dx = geom_consts[47];
    let mv_dy = geom_consts[48];

    // Minimum trail length: one texel of the render target.
    let min_len = 1.0 / max(geom_consts[3], 1.0);

    var vi = base_vtx * 8u;
    for (var gy: u32 = 0u; gy < my; gy++) {
        let fy = (f32(gy) + 0.25) / (n_yf + frac_y + 0.25 - 1.0) - mv_dy;
        let row_visible = (fy > 0.0001) && (fy < 0.9999);
        for (var gx: u32 = 0u; gx < mx; gx++) {
            let fx = (f32(gx) + 0.25) / (n_xf + frac_x + 0.25 - 1.0) + mv_dx;

            if ((!row_visible) || (fx <= 0.0001) || (fx >= 0.9999)) {
                // Collapsed (degenerate) segment: keeps counts deterministic.
                geom_vertices[vi] = fx * 2.0 - 1.0; vi++;
                geom_vertices[vi] = fy * 2.0 - 1.0; vi++;
                geom_vertices[vi] = mr; vi++;
                geom_vertices[vi] = mg; vi++;
                geom_vertices[vi] = mb; vi++;
                geom_vertices[vi] = mv_a; vi++;
                geom_vertices[vi] = 0.0; vi++;
                geom_vertices[vi] = 0.0; vi++;
                geom_vertices[vi] = fx * 2.0 - 1.0; vi++;
                geom_vertices[vi] = fy * 2.0 - 1.0; vi++;
                geom_vertices[vi] = mr; vi++;
                geom_vertices[vi] = mg; vi++;
                geom_vertices[vi] = mb; vi++;
                geom_vertices[vi] = mv_a; vi++;
                geom_vertices[vi] = 0.0; vi++;
                geom_vertices[vi] = 0.0; vi++;
                continue;
            }

            // Reverse flow: trails point where the pixel CAME FROM
            // (CPU parity), scaled by mv_l with a one-texel minimum.
            // When the per-frame module filled the warp displacement field
            // (consts[49] flag), the flow is BILINEARLY INTERPOLATED from
            // it — MilkDrop2's mesh propagation; otherwise the first-order
            // analytic flow stands in. Field nodes live at consts
            // [64 + (j*32+i)*2], 32x24 grid (CPU `WARP_FIELD_NX/NY` parity).
            var flow_x = dx + (fx - cxp) * (zoom - 1.0) - (fy - cyp) * rot;
            var flow_y = dy + (fy - cyp) * (zoom - 1.0) + (fx - cxp) * rot;
            if (geom_consts[49] >= 0.5) {
                let u = clamp(fx, 0.0, 1.0) * 31.0;
                let v = clamp(fy, 0.0, 1.0) * 23.0;
                let iu = min(u32(floor(u)), 30u);
                let iv = min(u32(floor(v)), 22u);
                let du = u - f32(iu);
                let dv = v - f32(iv);
                let b00 = (iv * 32u + iu) * 2u;
                let b10 = (iv * 32u + iu + 1u) * 2u;
                let b01 = ((iv + 1u) * 32u + iu) * 2u;
                let b11 = ((iv + 1u) * 32u + iu + 1u) * 2u;
                let a0 = geom_consts[64u + b00];
                let a1 = geom_consts[65u + b00];
                let b0 = geom_consts[64u + b10];
                let b1 = geom_consts[65u + b10];
                let c0 = geom_consts[64u + b01];
                let c1 = geom_consts[65u + b01];
                let d0 = geom_consts[64u + b11];
                let d1 = geom_consts[65u + b11];
                let top0 = a0 * (1.0 - du) + b0 * du;
                let top1 = a1 * (1.0 - du) + b1 * du;
                let bot0 = c0 * (1.0 - du) + d0 * du;
                let bot1 = c1 * (1.0 - du) + d1 * du;
                flow_x = top0 * (1.0 - dv) + bot0 * dv;
                flow_y = top1 * (1.0 - dv) + bot1 * dv;
            }
            var d_x = -flow_x * mv_l;
            var d_y = -flow_y * mv_l;
            // NaN-vertex guard: flow derives from Q storage (raw EEL divs can
            // be NaN where the CPU scrubs to 0.0). Zero-length trail keeps
            // the pair degenerate, matching the collapsed-segment convention.
            d_x = _finite_or(d_x, 0.0);
            d_y = _finite_or(d_y, 0.0);
            let len = sqrt(d_x * d_x + d_y * d_y);
            if (len <= min_len) {
                if (len > 1e-8) {
                    let s = min_len / len;
                    d_x *= s;
                    d_y *= s;
                } else {
                    d_x = min_len;
                    d_y = min_len;
                }
            }

            geom_vertices[vi] = fx * 2.0 - 1.0; vi++;
            geom_vertices[vi] = fy * 2.0 - 1.0; vi++;
            geom_vertices[vi] = mr; vi++;
            geom_vertices[vi] = mg; vi++;
            geom_vertices[vi] = mb; vi++;
            geom_vertices[vi] = mv_a; vi++;
            geom_vertices[vi] = 0.0; vi++;
            geom_vertices[vi] = 0.0; vi++;
            geom_vertices[vi] = (fx + d_x) * 2.0 - 1.0; vi++;
            geom_vertices[vi] = (fy + d_y) * 2.0 - 1.0; vi++;
            geom_vertices[vi] = mr; vi++;
            geom_vertices[vi] = mg; vi++;
            geom_vertices[vi] = mb; vi++;
            geom_vertices[vi] = mv_a; vi++;
            geom_vertices[vi] = 0.0; vi++;
            geom_vertices[vi] = 0.0; vi++;
        }
    }
}
"#;

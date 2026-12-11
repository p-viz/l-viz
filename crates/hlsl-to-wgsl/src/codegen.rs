//! Lowering of the MilkDrop-HLSL AST to a naga-valid WGSL module.
//!
//! ## Mapping
//!
//! A MilkDrop shader body is a single entry body that reads shader inputs and
//! writes `ret`. The WGSL module generated here:
//!
//! - binds every *referenced* shader input (e.g. `uv`, `time`, `rad`,
//!   `texsize`) as a field of one `@uniform` block (`params`), then aliases each
//!   with a `var` so the shader code reads exactly as written;
//! - binds every referenced `sampler_*` as a 2D/3D texture plus a sampler;
//! - `tex2D(s, uv)` / `tex3D(s, uvw)` lower to `textureSample`; `GetPixel`
//!   lowers the same way;
//! - declares `ret` as a `var ret: vec3f` output (MilkDrop `ret` is the
//!   composite/warp output color).
//!
//! ## Typed lowering (the reason this is more than a syntactic rewrite)
//!
//! HLSL is loosely typed while WGSL is strict. The emitter tracks the `Shape`
//! (scalar / vec2 / vec3 / vec4) of every expression and re-inserts the casts
//! HLSL would do implicitly, so the output validates:
//!
//! - assigning a `float4` to a `float3` narrows with `.rgb` (in HLSL this is an
//!   implicit truncation);
//! - a scalar operand in a vector expression (`ret.xyz * 1.333`, `mix(a, s, t)`)
//!   is splat-broadcast with the vector constructor;
//! - a vector condition used as a boolean is reduced to its `.x` component;
//! - assignment to a *full* swizzle (`ret.xyz = ...`) is lowered to the whole
//!   variable (WGSL forbids swizzle-assignment).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use crate::contract;
use hlsl_frontend::{AssignOp, BinOp, Expr, Function, ShaderProgram, Stmt, Ty, UnOp};

/// Errors produced while lowering to WGSL.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum GenError {
    #[error("unknown variable `{0}` (not a local, shader input or constant)")]
    UnknownVariable(String),
    #[error("unknown function `{0}`")]
    UnknownFunction(String),
    #[error("unsupported constructor `{0}`")]
    UnsupportedConstructor(String),
    #[error("assignment target must be a variable, got `{0}`")]
    BadTarget(String),
    #[error("internal: {0}")]
    Internal(String),
}

/// WGSL identifiers that must not be reused verbatim (reserved words).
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

/// Make an identifier safe to emit as a WGSL name.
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

fn is_literal_zero(s: &str) -> bool {
    let trimmed = s.trim().trim_matches('(').trim_matches(')').trim();
    trimmed == "0"
        || trimmed == "0.0"
        || trimmed == "0."
        || trimmed == ".0"
        || trimmed == "-0.0"
        || trimmed == "+0.0"
        || trimmed == "-0."
        || trimmed == "+0."
        || trimmed == "vec2f(0.0)"
        || trimmed == "vec2f(0)"
        || trimmed == "vec3f(0.0)"
        || trimmed == "vec3f(0)"
        || trimmed == "vec4f(0.0)"
        || trimmed == "vec4f(0)"
}

fn is_literal_negative(s: &str) -> bool {
    let trimmed = s.trim().trim_matches('(').trim_matches(')').trim();
    trimmed.starts_with('-')
        || trimmed.starts_with("vec2f(-")
        || trimmed.starts_with("vec3f(-")
        || trimmed.starts_with("vec4f(-")
        || trimmed.starts_with("-(0")
        || trimmed.starts_with("-(1")
        || trimmed.starts_with("-(2")
        || trimmed.starts_with("-(3")
        || trimmed.starts_with("-(4")
        || trimmed.starts_with("-(5")
        || trimmed.starts_with("-(6")
        || trimmed.starts_with("-(7")
        || trimmed.starts_with("-(8")
        || trimmed.starts_with("-(9")
}

fn is_literal_non_positive(s: &str) -> bool {
    is_literal_zero(s) || is_literal_negative(s)
}

/// Format a number as a WGSL `f32` literal.
fn fmt_f32(x: f64) -> String {
    if !x.is_finite() {
        return "0.0".to_string();
    }
    if x == x.trunc() && x.abs() < 1e15 {
        format!("{x:.1}")
    } else {
        format!("{x}")
    }
}

/// WGSL type for a MilkDrop vector/scalar declaration type.
fn ty_wgsl(ty: Ty) -> &'static str {
    match ty {
        Ty::Scalar => "f32",
        Ty::Vec2 => "vec2f",
        Ty::Vec3 => "vec3f",
        Ty::Vec4 => "vec4f",
        Ty::Mat(2, 2) => "mat2x2<f32>",
        Ty::Mat(2, 3) => "mat3x2<f32>",
        Ty::Mat(3, 2) => "mat2x3<f32>",
        Ty::Mat(2, 4) => "mat4x2<f32>",
        Ty::Mat(4, 2) => "mat2x4<f32>",
        Ty::Mat(3, 3) => "mat3x3<f32>",
        Ty::Mat(3, 4) => "mat4x3<f32>",
        Ty::Mat(4, 3) => "mat3x4<f32>",
        Ty::Mat(_, _) => "mat4x4<f32>",
    }
}

fn shape_of_ty(ty: Ty) -> Shape {
    match ty {
        Ty::Scalar => Shape::S,
        Ty::Vec2 => Shape::V2,
        Ty::Vec3 => Shape::V3,
        Ty::Vec4 => Shape::V4,
        Ty::Mat(2, 2) => Shape::M2,
        Ty::Mat(2, 3) => Shape::M3x2,
        Ty::Mat(3, 2) => Shape::M2x3,
        Ty::Mat(3, 3) => Shape::M3,
        Ty::Mat(_, _) => Shape::M4,
    }
}

/// WGSL type for each known shader input.
fn input_type(name: &str) -> Option<&'static str> {
    match input_shape(name) {
        Some(Shape::S) => Some("f32"),
        Some(Shape::V2) => Some("vec2f"),
        Some(Shape::V3) => Some("vec3f"),
        Some(Shape::V4) => Some("vec4f"),
        Some(Shape::M2) => Some("mat2x2<f32>"),
        Some(Shape::M3x2) => Some("mat3x2<f32>"),
        Some(Shape::M2x3) => Some("mat2x3<f32>"),
        Some(Shape::M3) => Some("mat3x3<f32>"),
        Some(Shape::M4) => Some("mat4x4<f32>"),
        None => None,
    }
}

/// Shape of each referenced shader input.
fn input_shape(name: &str) -> Option<Shape> {
    let scalar = [
        "time", "fps", "frame", "progress", "rad", "ang", "bass", "mid", "treb", "vol", "bass_att",
        "mid_att", "treb_att", "vol_att",
    ];
    if scalar.contains(&name) {
        return Some(Shape::S);
    }
    if (1..=32).any(|i| name == format!("q{i}")) {
        return Some(Shape::S);
    }
    match name {
        "uv" | "uv_orig" => Some(Shape::V2),
        "hue_shader" => Some(Shape::V3),
        "aspect" | "texsize" | "rand_preset" | "rand_frame" | "slow_roam_cos" | "slow_roam_sin"
        | "roam_cos" | "roam_sin" | "g_fTexSize" => Some(Shape::V4),
        // Rotation matrices are mat4x4.
        _ if (1..=4).any(|i| {
            name == format!("rot_s{i}")
                || name == format!("rot_d{i}")
                || name == format!("rot_f{i}")
                || name == format!("rot_vf{i}")
                || name == format!("rot_uf{i}")
                || name == format!("rot_rand{i}")
        }) =>
        {
            Some(Shape::M4)
        }
        _ if name.starts_with("_qa") || name.starts_with("_qb") => Some(Shape::V4),
        // `texsize_*` family are all float4.
        _ if name.starts_with("texsize_") => Some(Shape::V4),
        _ if name.starts_with("blur") || name.starts_with("GetBlur") => Some(Shape::V3),
        _ if name.starts_with("roam") => Some(Shape::V4),
        _ => Some(Shape::S),
    }
}

/// The arithmetic shape of an expression: scalar, a vector of a given width, or
/// a 4x4 matrix. Used to re-insert HLSL's implicit conversions for WGSL.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Shape {
    S,
    V2,
    V3,
    V4,
    M2,
    M3x2,
    M2x3,
    M3,
    M4,
}

impl Shape {
    fn rank(self) -> u8 {
        match self {
            Shape::S => 0,
            Shape::V2 => 1,
            Shape::V3 => 2,
            Shape::V4 => 3,
            Shape::M2 | Shape::M3x2 | Shape::M2x3 | Shape::M3 | Shape::M4 => 4,
        }
    }
}

fn is_matrix(sh: Shape) -> bool {
    matches!(
        sh,
        Shape::M2 | Shape::M3x2 | Shape::M2x3 | Shape::M3 | Shape::M4
    )
}

fn vec_width(sh: Shape) -> Option<u32> {
    match sh {
        Shape::V2 => Some(2),
        Shape::V3 => Some(3),
        Shape::V4 => Some(4),
        _ => None,
    }
}

/// The "larger" of two shapes for scalar-broadcast coercion.
fn max_shape(a: Shape, b: Shape) -> Shape {
    if is_matrix(a) && is_matrix(b) {
        return Shape::M4;
    }
    if is_matrix(a) {
        return b;
    }
    if is_matrix(b) {
        return a;
    }
    if a.rank() >= b.rank() { a } else { b }
}

/// Insert the implicit HLSL cast converting a value of `from` shape to `to`.
fn coerce(v: String, from: Shape, to: Shape) -> String {
    if from == to {
        return v;
    }
    match (from, to) {
        (Shape::S, Shape::V2) => format!("vec2f({v})"),
        (Shape::S, Shape::V3) => format!("vec3f({v})"),
        (Shape::S, Shape::V4) => format!("vec4f({v})"),
        (Shape::V2, Shape::V3) => format!("vec3f({v}, 0.0)"),
        (Shape::V2, Shape::V4) => format!("vec4f({v}, 0.0, 0.0)"),
        (Shape::V3, Shape::V4) => format!("vec4f({v}, 0.0)"),
        (Shape::V4, Shape::V3) => format!("({v}).rgb"),
        (Shape::V4, Shape::V2) => format!("({v}).rg"),
        (Shape::V3, Shape::V2) => format!("({v}).rg"),
        (Shape::V2, Shape::S) => format!("({v}).x"),
        (Shape::V3, Shape::S) => format!("({v}).x"),
        (Shape::V4, Shape::S) => format!("({v}).x"),
        // HLSL fxc truncates a matrix to its top-left element when a scalar
        // is required (`ret.x -= rot_f3;` community presets).
        (Shape::M2, Shape::S) => format!("({v})[0][0]"),
        (Shape::M3, Shape::S) => format!("({v})[0][0]"),
        (Shape::M4, Shape::S) => format!("({v})[0][0]"),
        (Shape::M3x2, Shape::S) => format!("({v})[0][0]"),
        (Shape::M2x3, Shape::S) => format!("({v})[0][0]"),
        _ => v,
    }
}

/// Reduce a value of any shape to a scalar by taking its `.x` component.
fn scalarize(v: String, sh: Shape) -> String {
    if sh == Shape::S {
        v
    } else {
        format!("({v}).x")
    }
}

/// A numeric boolean (scalar) from a condition expression.
fn bool_num(cond: String) -> String {
    format!("select(0.0, 1.0, {cond})")
}

/// A numeric boolean from a condition expression for the given shape.
fn bool_num_shape(cond: String, sh: Shape) -> String {
    match sh {
        Shape::V2 => format!("select(vec2f(0.0), vec2f(1.0), {cond})"),
        Shape::V3 => format!("select(vec3f(0.0), vec3f(1.0), {cond})"),
        Shape::V4 => format!("select(vec4f(0.0), vec4f(1.0), {cond})"),
        _ => format!("select(0.0, 1.0, {cond})"),
    }
}

/// Signature of a user-defined function.
#[derive(Debug, Clone, PartialEq)]
struct FuncSig {
    ret: Shape,
    params: Vec<Ty>,
}

/// Type environment: name -> shape for declared locals, inputs and `ret`, plus
/// the table of user-defined function signatures.
#[derive(Default, Clone)]
struct Env {
    shapes: BTreeMap<String, Shape>,
    /// Fixed-size array variables (`float3 inp[5]`): element shape per name.
    /// The array var itself never flows into arithmetic — only indexed
    /// element access does — so the element shape lives beside `shapes`.
    array_elem: BTreeMap<String, Shape>,
    funcs: BTreeMap<String, FuncSig>,
    /// Contract-targeted emission: canonicalize sampler aliases to their fixed
    /// binding slots and lower `tex3D` to t-viz's 2D volume atlas.
    contract: bool,
}

impl Env {
    fn get(&self, name: &str) -> Shape {
        self.shapes.get(name).copied().unwrap_or(Shape::S)
    }
}

/// Swizzle / field shape for a member access on a base of shape `b`.
fn member_shape(b: Shape, field: &str) -> Shape {
    if is_matrix(b) {
        // Column access `.row` of a matrix is a vec4.
        Shape::V4
    } else {
        match field.len() {
            1 => Shape::S,
            2 => Shape::V2,
            3 => Shape::V3,
            4 => Shape::V4,
            _ => Shape::S,
        }
    }
}

fn paren_if_needed(base: &Expr, v: String) -> String {
    if matches!(base, Expr::Binary { .. } | Expr::Unary { .. }) {
        format!("({v})")
    } else {
        v
    }
}

/// Lower an expression to WGSL, returning its emitted text and shape.
fn texpr(e: &Expr, env: &Env) -> Result<(String, Shape), GenError> {
    match e {
        Expr::Num(n) => Ok((fmt_f32(*n), Shape::S)),
        Expr::Bool(b) => Ok((if *b { "1.0" } else { "0.0" }.to_string(), Shape::S)),
        Expr::Var(name) => {
            if let Some(c) = math_const(name) {
                return Ok((c.to_string(), Shape::S));
            }
            Ok((sanitize(name), env.get(name)))
        }
        Expr::Member { base, field } => {
            let (b, bs) = texpr(base, env)?;
            let b = paren_if_needed(base, b);
            let sh = member_shape(bs, field);
            if bs == Shape::S {
                match sh {
                    Shape::S => Ok((b, Shape::S)),
                    Shape::V2 => Ok((format!("vec2f({b})"), Shape::V2)),
                    Shape::V3 => Ok((format!("vec3f({b})"), Shape::V3)),
                    Shape::V4 => Ok((format!("vec4f({b})"), Shape::V4)),
                    _ => Ok((b, Shape::S)),
                }
            } else {
                let wgsl_field: String = field
                    .chars()
                    .map(|c| match c {
                        'r' => 'x',
                        'g' => 'y',
                        'b' => 'z',
                        'a' => 'w',
                        other => other,
                    })
                    .collect();
                Ok((format!("{b}.{wgsl_field}"), sh))
            }
        }
        Expr::Index { base, index } => {
            let (b, bsh) = texpr(base, env)?;
            let (idx, _) = texpr(index, env)?;
            let res_sh = match base.as_ref() {
                Expr::Var(name) => {
                    env.array_elem
                        .get(name)
                        .copied()
                        .unwrap_or(if bsh == Shape::M4 {
                            Shape::V4
                        } else {
                            Shape::S
                        })
                }
                _ => {
                    if bsh == Shape::M4 {
                        Shape::V4
                    } else {
                        Shape::S
                    }
                }
            };
            Ok((format!("{b}[i32({idx})]"), res_sh))
        }
        Expr::Unary { op, inner } => {
            let (v, vs) = texpr(inner, env)?;
            match op {
                UnOp::Neg => {
                    // WGSL has no unary minus for matrices — negate via
                    // scalar multiplication (any matrix shape).
                    if is_matrix(vs) {
                        Ok((format!("({v} * -1.0)"), vs))
                    } else {
                        Ok((format!("(-{v})"), vs))
                    }
                }
                UnOp::Not => Ok((bool_num(format!("{} == 0.0", scalarize(v, vs))), Shape::S)),
                UnOp::BitNot => Ok((format!("f32(i32({}) ^ -1)", scalarize(v, vs)), Shape::S)),
                UnOp::PostInc | UnOp::PreInc => Ok((format!("({v} + 1.0)"), vs)),
                UnOp::PostDec | UnOp::PreDec => Ok((format!("({v} - 1.0)"), vs)),
            }
        }
        Expr::Call { name, args } => tcall(name, args, env),
        Expr::Binary { op, l, r } => tbinary(*op, l, r, env),
        Expr::Ternary { cond, t, f } => {
            let (ccv, ccsh) = texpr(cond, env)?;
            let c = scalarize(ccv, ccsh);
            let (tv, ts) = texpr(t, env)?;
            let (fv, fs) = texpr(f, env)?;
            let to = max_shape(ts, fs);
            let tv = coerce(tv, ts, to);
            let fv = coerce(fv, fs, to);
            Ok((format!("select({fv}, {tv}, {c} != 0.0)"), to))
        }
    }
}

fn tbinary(op: BinOp, l: &Expr, r: &Expr, env: &Env) -> Result<(String, Shape), GenError> {
    use BinOp::*;
    match op {
        // Bitwise ops: operands coerced to scalar ints.
        BitAnd | BitOr | BitXor | ShiftL | ShiftR => {
            let (ls, lsh) = texpr(l, env)?;
            let (rs, rsh) = texpr(r, env)?;
            let sym = match op {
                BitAnd => "&",
                BitOr => "|",
                BitXor => "^",
                ShiftL => "<<",
                ShiftR => ">>",
                _ => unreachable!(),
            };
            let c = format!(
                "f32(i32({}) {sym} i32({}))",
                scalarize(ls, lsh),
                scalarize(rs, rsh)
            );
            Ok((c, Shape::S))
        }
        And | Or => {
            let (ls, lsh) = texpr(l, env)?;
            let (rs, rsh) = texpr(r, env)?;
            let ll = format!("{} != 0.0", scalarize(ls, lsh));
            let rr = format!("{} != 0.0", scalarize(rs, rsh));
            let cond = if op == And {
                format!("{ll} && {rr}")
            } else {
                format!("{ll} || {rr}")
            };
            Ok((bool_num(cond), Shape::S))
        }
        BinOp::Comma => {
            let mut flat = Vec::new();
            fn flatten<'a>(e: &'a Expr, out: &mut Vec<&'a Expr>) {
                if let Expr::Binary {
                    op: BinOp::Comma,
                    l,
                    r,
                } = e
                {
                    flatten(l, out);
                    flatten(r, out);
                } else {
                    out.push(e);
                }
            }
            flatten(l, &mut flat);
            flatten(r, &mut flat);
            let mut parts = Vec::new();
            let mut all_scalars = true;
            for item in &flat {
                let (s, sh) = texpr(item, env)?;
                if sh != Shape::S {
                    all_scalars = false;
                }
                parts.push((s, sh));
            }
            if all_scalars {
                match parts.len() {
                    2 => {
                        let p0 = &parts[0].0;
                        let p1 = &parts[1].0;
                        Ok((format!("vec2f({p0}, {p1})"), Shape::V2))
                    }
                    3 => {
                        let p0 = &parts[0].0;
                        let p1 = &parts[1].0;
                        let p2 = &parts[2].0;
                        Ok((format!("vec3f({p0}, {p1}, {p2})"), Shape::V3))
                    }
                    4 => {
                        let p0 = &parts[0].0;
                        let p1 = &parts[1].0;
                        let p2 = &parts[2].0;
                        let p3 = &parts[3].0;
                        Ok((format!("vec4f({p0}, {p1}, {p2}, {p3})"), Shape::V4))
                    }
                    _ => {
                        let (last_s, last_sh) = parts
                            .last()
                            .cloned()
                            .unwrap_or_else(|| ("0.0".to_string(), Shape::S));
                        Ok((last_s, last_sh))
                    }
                }
            } else if parts[0].1 != Shape::S {
                Ok((parts[0].0.clone(), parts[0].1))
            } else {
                let (last_s, last_sh) = parts
                    .last()
                    .cloned()
                    .unwrap_or_else(|| ("0.0".to_string(), Shape::S));
                Ok((last_s, last_sh))
            }
        }
        Lt | LtEq | Gt | GtEq | EqEq | NotEq => {
            let (ls, lsh) = texpr(l, env)?;
            let (rs, rsh) = texpr(r, env)?;
            let to = max_shape(lsh, rsh);
            let ls = coerce(ls, lsh, to);
            let rs = coerce(rs, rsh, to);
            let sym = match op {
                Lt => "<",
                LtEq => "<=",
                Gt => ">",
                GtEq => ">=",
                EqEq => "==",
                NotEq => "!=",
                _ => unreachable!(),
            };
            // Component-wise comparison; the select yields a number of the same
            // width. Consumed by a numeric boolean (scalarized upstream).
            Ok((bool_num_shape(format!("{ls} {sym} {rs}"), to), to))
        }
        // Arithmetic: broadcast scalars so both operands share a shape.
        Add | Sub | Mul | Div | Mod => {
            let (ls, lsh) = texpr(l, env)?;
            let (rs, rsh) = texpr(r, env)?;
            if matches!(op, Mul) && (is_matrix(lsh) || is_matrix(rsh)) {
                if is_matrix(lsh) && !is_matrix(rsh) {
                    // HLSL matrix * scalar is element-wise and keeps the
                    // matrix type; only a VECTOR operand is a mat-vec product
                    // ( WGSL `mat * vec` -> vec). Coercing a scalar to a
                    // vector here turned `mat2x2 * 4.0` into `mat * vec2`
                    // and broke module-level matrix state declarations
                    // (`the type of \`ofs\` is expected to be mat2x2...`).
                    if rsh == Shape::S {
                        return Ok((format!("({ls} * {rs})"), lsh));
                    }
                    match lsh {
                        Shape::M2 => {
                            let rs = coerce(rs, rsh, Shape::V2);
                            return Ok((format!("({ls} * {rs})"), Shape::V2));
                        }
                        Shape::M3 => {
                            let rs = coerce(rs, rsh, Shape::V3);
                            return Ok((format!("({ls} * {rs})"), Shape::V3));
                        }
                        Shape::M3x2 => {
                            let rs = coerce(rs, rsh, Shape::V3);
                            return Ok((format!("({ls} * {rs})"), Shape::V2));
                        }
                        Shape::M2x3 => {
                            let rs = coerce(rs, rsh, Shape::V2);
                            return Ok((format!("({ls} * {rs})"), Shape::V3));
                        }
                        _ => {
                            if ls.contains("mat3x2") || ls.contains("float2x3") {
                                let rs = coerce(rs, rsh, Shape::V3);
                                return Ok((format!("({ls} * {rs})"), Shape::V2));
                            } else if ls.contains("mat2x3") || ls.contains("float3x2") {
                                let rs = coerce(rs, rsh, Shape::V2);
                                return Ok((format!("({ls} * {rs})"), Shape::V3));
                            }
                            let rs = coerce(rs, rsh, Shape::V4);
                            return match rsh {
                                Shape::V2 => Ok((format!("(({ls} * {rs})).rg"), Shape::V2)),
                                Shape::V3 => Ok((format!("(({ls} * {rs})).rgb"), Shape::V3)),
                                _ => Ok((format!("({ls} * {rs})"), Shape::V4)),
                            };
                        }
                    }
                } else if is_matrix(rsh) && !is_matrix(lsh) {
                    // Matrix on the right: same element-wise rule for a
                    // scalar operand (`4.0 * mat` keeps the matrix shape).
                    if lsh == Shape::S {
                        return Ok((format!("({ls} * {rs})"), rsh));
                    }
                    match rsh {
                        Shape::M2 => {
                            let ls = coerce(ls, lsh, Shape::V2);
                            return Ok((format!("({ls} * {rs})"), Shape::V2));
                        }
                        Shape::M3 => {
                            let ls = coerce(ls, lsh, Shape::V3);
                            return Ok((format!("({ls} * {rs})"), Shape::V3));
                        }
                        Shape::M3x2 => {
                            let ls = coerce(ls, lsh, Shape::V2);
                            return Ok((format!("({ls} * {rs})"), Shape::V3));
                        }
                        Shape::M2x3 => {
                            let ls = coerce(ls, lsh, Shape::V3);
                            return Ok((format!("({ls} * {rs})"), Shape::V2));
                        }
                        _ => {
                            if rs.contains("mat3x2") || rs.contains("float2x3") {
                                let ls = coerce(ls, lsh, Shape::V2);
                                return Ok((format!("({ls} * {rs})"), Shape::V3));
                            } else if rs.contains("mat2x3") || rs.contains("float3x2") {
                                let ls = coerce(ls, lsh, Shape::V3);
                                return Ok((format!("({ls} * {rs})"), Shape::V2));
                            }
                            let ls = coerce(ls, lsh, Shape::V4);
                            return match lsh {
                                Shape::V2 => Ok((format!("(({ls} * {rs})).rg"), Shape::V2)),
                                Shape::V3 => Ok((format!("(({ls} * {rs})).rgb"), Shape::V3)),
                                _ => Ok((format!("({ls} * {rs})"), Shape::V4)),
                            };
                        }
                    }
                }
            }
            // Matrix ± / ÷ scalar (element-wise in HLSL). WGSL defines
            // `mat * s`, `mat / s` — but NOT `mat ± s`, which must be
            // expanded per column (`rot - 0.01` in community presets).
            if matches!(op, Add | Sub | Div)
                && (is_matrix(lsh) || is_matrix(rsh))
                && (lsh == Shape::S || rsh == Shape::S)
            {
                let (m, msh, s_val) = if is_matrix(lsh) {
                    (ls, lsh, rs)
                } else {
                    (rs, rsh, ls)
                };
                let (cols, _rows, ty) = match msh {
                    Shape::M2 => (2usize, 2usize, "mat2x2<f32>"),
                    Shape::M3 => (3, 3, "mat3x3<f32>"),
                    Shape::M3x2 => (3, 2, "mat3x2<f32>"),
                    Shape::M2x3 => (2, 3, "mat2x3<f32>"),
                    _ => (4, 4, "mat4x4<f32>"),
                };
                let sym = match op {
                    Add => "+",
                    Sub => "-",
                    _ => "/",
                };
                let mut col_exprs = Vec::new();
                for c in 0..cols {
                    let col = format!("({m})[{c}]");
                    let col_expr = if is_matrix(lsh) {
                        format!("({col} {sym} {s_val})")
                    } else {
                        format!("({s_val} {sym} {col})")
                    };
                    col_exprs.push(col_expr);
                }
                return Ok((format!("{ty}({})", col_exprs.join(", ")), msh));
            }
            let to = max_shape(lsh, rsh);
            let ls = coerce(ls, lsh, to);
            let rs = coerce(rs, rsh, to);
            let sym = match op {
                Add => "+",
                Sub => "-",
                Mul => "*",
                Div => "/",
                Mod => "%",
                _ => unreachable!(),
            };
            let rs = if env.contract && matches!(op, Div | Mod) && !is_nonzero_literal(&rs) {
                wrap_md_nz(&rs, to)
            } else {
                rs
            };
            Ok((format!("({ls} {sym} {rs})"), to))
        }
    }
}

fn is_nonzero_literal(s: &str) -> bool {
    let t = s.trim().trim_start_matches('(').trim_end_matches(')');
    let inner = t
        .strip_prefix("vec2f(")
        .or_else(|| t.strip_prefix("vec3f("))
        .or_else(|| t.strip_prefix("vec4f("))
        .and_then(|r| r.strip_suffix(')'))
        .unwrap_or(t);
    inner
        .trim()
        .parse::<f64>()
        .is_ok_and(|v| v.is_finite() && v.abs() >= 1e-6)
}

fn wrap_md_nz(expr: &str, sh: Shape) -> String {
    match sh {
        Shape::S => format!("_md_nz1({expr})"),
        Shape::V2 => format!("_md_nz2({expr})"),
        Shape::V3 => format!("_md_nz3({expr})"),
        Shape::V4 => format!("_md_nz4({expr})"),
        _ => expr.to_string(),
    }
}

/// Math constants MilkDrop exposes (inlined as literals).
/// MilkDrop2's HLSL preamble (`milkdropfs.cpp`) defines `M_PI_2 = 2*PI` and
/// `M_INV_PI_2 = 1/(2*PI)` (unlike C `<math.h>`'s `PI/2`).
fn math_const(name: &str) -> Option<&'static str> {
    let v = match name {
        "M_PI" => "3.141592653589793",
        "M_PI_2" | "M_PI2" | "M_TWOPI" | "M_2PI" => "6.283185307179586",
        "M_PI_4" => "0.7853981633974483",
        "M_INV_PI" | "M_1_PI" => "0.3183098861837907",
        "M_INV_PI_2" => "0.15915494309189535",
        "M_2_PI" | "M_INV_PI2" | "M_2_INV_PI" => "0.6366197723675814",
        "M_SQRTPI" => "1.772453850905516",
        "M_E" => "2.718281828459045",
        "M_LOG2E" => "1.4426950408889634",
        "M_LOG10E" => "0.4342944819032518",
        "M_LN2" => "0.6931471805599453",
        "M_LN10" => "2.302585092994046",
        "M_SQRT2" => "1.4142135623730951",
        "M_SQRT1_2" => "0.7071067811865476",
        "M_PHID" => "0.6180339887498949",
        _ => return None,
    };
    Some(v)
}

/// Analysis pass: declared locals (with types), referenced variables, and the
/// sampler -> is_3d texture bindings.
fn analyse(
    program: &ShaderProgram,
    env: &mut Env,
) -> (BTreeSet<String>, BTreeMap<String, bool>, BTreeSet<String>) {
    let mut referenced = BTreeSet::new();
    let mut samplers: BTreeMap<String, bool> = BTreeMap::new();

    fn walk_expr(
        e: &Expr,
        referenced: &mut BTreeSet<String>,
        samplers: &mut BTreeMap<String, bool>,
    ) {
        match e {
            Expr::Var(name) => {
                if !name.starts_with("sampler_") {
                    referenced.insert(name.clone());
                }
            }
            Expr::Call { name, args } => {
                let lower = name.to_ascii_lowercase();
                // GetBlur1/2/3 implicitly sample sampler_blur1/2/3.
                if let Some(idx) = ["getblur1", "getblur2", "getblur3"]
                    .iter()
                    .position(|g| *g == lower)
                {
                    samplers
                        .entry(format!("sampler_blur{}", idx + 1))
                        .or_insert(false);
                }
                // get_fft and get_fft_hz implicitly sample sampler_audio.
                if lower == "get_fft" || lower == "get_fft_hz" {
                    samplers.entry("sampler_audio".to_string()).or_insert(false);
                }
                let is_sample = matches!(
                    lower.as_str(),
                    "tex2d" | "tex3d" | "tex2dbias" | "tex3dbias" | "getpixel"
                );
                if is_sample {
                    let sampler_arg: Option<String> = if lower == "getpixel" {
                        // GetPixel(uv) samples sampler_main; GetPixel(s, uv) /
                        // (s, x, y) name the sampler explicitly.
                        if args.len() == 1 {
                            None
                        } else if let Some(Expr::Var(s)) = args.first() {
                            Some(s.clone())
                        } else {
                            None
                        }
                    } else {
                        match args.first() {
                            Some(Expr::Var(s)) => Some(s.clone()),
                            _ => None,
                        }
                    };
                    match sampler_arg {
                        Some(s) => {
                            let is3d = lower == "tex3d" || lower == "tex3dbias";
                            samplers.entry(s).and_modify(|v| *v |= is3d).or_insert(is3d);
                        }
                        None => {
                            let _ = samplers.entry("sampler_main".to_string()).or_insert(false);
                        }
                    }
                }
                for a in args {
                    walk_expr(a, referenced, samplers);
                }
            }
            Expr::Member { base, .. } => walk_expr(base, referenced, samplers),
            Expr::Index { base, index } => {
                walk_expr(base, referenced, samplers);
                walk_expr(index, referenced, samplers);
            }
            Expr::Unary { inner, .. } => walk_expr(inner, referenced, samplers),
            Expr::Binary { l, r, .. } => {
                walk_expr(l, referenced, samplers);
                walk_expr(r, referenced, samplers);
            }
            Expr::Ternary { cond, t, f } => {
                walk_expr(cond, referenced, samplers);
                walk_expr(t, referenced, samplers);
                walk_expr(f, referenced, samplers);
            }
            Expr::Num(_) | Expr::Bool(_) => {}
        }
    }

    fn walk_stmt(
        s: &Stmt,
        env: &mut Env,
        referenced: &mut BTreeSet<String>,
        samplers: &mut BTreeMap<String, bool>,
    ) {
        match s {
            Stmt::Decls(decls) => {
                for d in decls {
                    env.shapes.insert(d.name.clone(), shape_of_ty(d.ty));
                    if d.array_size.is_some() {
                        env.array_elem.insert(d.name.clone(), shape_of_ty(d.ty));
                    }
                    if let Some(init) = &d.init {
                        walk_expr(init, referenced, samplers);
                    }
                }
            }
            Stmt::Expr(e) => walk_expr(e, referenced, samplers),
            Stmt::Assign { lhs, rhs, .. } => {
                walk_expr(lhs, referenced, samplers);
                walk_expr(rhs, referenced, samplers);
            }
            Stmt::If { cond, then, else_ } => {
                walk_expr(cond, referenced, samplers);
                walk_stmt(then, env, referenced, samplers);
                if let Some(e) = else_ {
                    walk_stmt(e, env, referenced, samplers);
                }
            }
            Stmt::While { cond, body } => {
                walk_expr(cond, referenced, samplers);
                walk_stmt(body, env, referenced, samplers);
            }
            Stmt::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(i) = init {
                    walk_stmt(i, env, referenced, samplers);
                }
                if let Some(c) = cond {
                    walk_expr(c, referenced, samplers);
                }
                if let Some(s) = step {
                    walk_stmt(s, env, referenced, samplers);
                }
                walk_stmt(body, env, referenced, samplers);
            }
            Stmt::DoWhile { body, cond } => {
                walk_stmt(body, env, referenced, samplers);
                walk_expr(cond, referenced, samplers);
            }
            Stmt::Break | Stmt::Continue => {}
            Stmt::Return(e) => {
                if let Some(e) = e {
                    walk_expr(e, referenced, samplers);
                }
            }
            Stmt::Block(list) => {
                for s in list {
                    walk_stmt(s, env, referenced, samplers);
                }
            }
        }
    }

    for s in &program.body {
        walk_stmt(s, env, &mut referenced, &mut samplers);
    }
    let mut helper_referenced = BTreeSet::new();
    let mut helper_samplers: BTreeMap<String, bool> = BTreeMap::new();
    for f in &program.functions {
        let mut fenv = Env::default();
        for p in &f.params {
            fenv.shapes.insert(p.name.clone(), shape_of_ty(p.ty));
        }
        for s in &f.body {
            walk_stmt(s, &mut fenv, &mut helper_referenced, &mut helper_samplers);
        }
    }
    for r in &helper_referenced {
        referenced.insert(r.clone());
    }
    for (s, is3d) in helper_samplers {
        samplers.entry(s).and_modify(|v| *v |= is3d).or_insert(is3d);
    }
    (referenced, samplers, helper_referenced)
}

/// Collect every local declaration in a shader body (recursing through
/// blocks / if / loops), keyed by name. Used to hoist helper-referenced
/// declarations to module scope (WGSL helpers cannot see `fs_main` locals).
fn collect_body_decls(s: &Stmt, out: &mut BTreeMap<String, Ty>) {
    match s {
        Stmt::Decls(ds) => {
            for d in ds {
                // Array declarators stay at their declaration site — the
                // helper-globals hoist has no array typing.
                if d.array_size.is_some() {
                    continue;
                }
                out.insert(d.name.clone(), d.ty);
            }
        }
        Stmt::Block(list) => {
            for item in list {
                collect_body_decls(item, out);
            }
        }
        Stmt::If { then, else_, .. } => {
            collect_body_decls(then, out);
            if let Some(e) = else_ {
                collect_body_decls(e, out);
            }
        }
        Stmt::While { body, .. } | Stmt::For { body, .. } | Stmt::DoWhile { body, .. } => {
            collect_body_decls(body, out);
        }
        _ => {}
    }
}

/// Lower a whole shader to a naga-valid WGSL module.
pub fn render_wgsl(program: &ShaderProgram) -> Result<String, GenError> {
    let mut env = Env::default();
    env.shapes.insert("ret".to_string(), Shape::V3);
    for f in &program.functions {
        env.funcs.insert(
            f.name.clone(),
            FuncSig {
                ret: shape_of_ty(f.ret_ty),
                params: f.params.iter().map(|p| p.ty).collect(),
            },
        );
    }
    let (referenced, samplers, helper_referenced) = analyse(program, &mut env);

    // Inputs: referenced but neither declared nor constants nor `ret`.
    let mut inputs = BTreeSet::new();
    for name in referenced {
        if name == "ret" || env.shapes.contains_key(&name) || math_const(&name).is_some() {
            continue;
        }
        if input_shape(&name).is_none() {
            return Err(GenError::UnknownVariable(name));
        }
        // Record the input's shape so expression lowering types it correctly.
        if let Some(sh) = input_shape(&name) {
            env.shapes.insert(name.clone(), sh);
        }
        inputs.insert(name);
    }

    let mut wgsl = String::new();

    // Uniform input block.
    if !inputs.is_empty() {
        let _ = writeln!(wgsl, "struct Params {{");
        for name in &inputs {
            let _ = writeln!(
                wgsl,
                "    {}: {},",
                sanitize(name),
                input_type(name).unwrap()
            );
        }
        wgsl.push_str("}\n\n");
        let _ = writeln!(
            wgsl,
            "@group(0) @binding(0)\nvar<uniform> params: Params;\n"
        );
    }

    // Texture + sampler bindings.
    let mut binding = 1u32;
    for (sampler, is3d) in &samplers {
        let dim = if *is3d {
            "texture_3d<f32>"
        } else {
            "texture_2d<f32>"
        };
        let tex = format!("tex_{}", sanitize(sampler));
        let samp = format!("samp_{}", sanitize(sampler));
        let _ = writeln!(wgsl, "@group(0) @binding({binding})\nvar {tex}: {dim};");
        binding += 1;
        let _ = writeln!(wgsl, "@group(0) @binding({binding})\nvar {samp}: sampler;");
        binding += 1;
    }
    if !samplers.is_empty() {
        wgsl.push('\n');
    }

    // Module-scope working copies of the inputs (and the `ret` output) so that
    // helper functions can read them exactly as the (single-invocation) shader
    // would. They are populated from the uniform block at the start of the
    // compute entry point.
    let _ = writeln!(wgsl, "var<private> ret: vec3f = vec3f(0.0);");
    for name in &inputs {
        let _ = writeln!(
            wgsl,
            "var<private> {}: {};",
            sanitize(name),
            input_type(name).unwrap()
        );
    }

    let mut body_decls = BTreeMap::new();
    for s in &program.body {
        collect_body_decls(s, &mut body_decls);
    }

    let mut helper_globals = BTreeSet::new();
    for (name, ty) in body_decls {
        if helper_referenced.contains(&name) && !inputs.contains(&name) && name != "ret" {
            let _ = writeln!(
                wgsl,
                "var<private> {}: {} = {};",
                sanitize(&name),
                ty_wgsl(ty),
                ty_zero(ty)
            );
            env.shapes.insert(name.clone(), shape_of_ty(ty));
            helper_globals.insert(name);
        }
    }

    // Emit user-defined helper functions in topological order (WGSL requires a
    // function to be declared before it is called).
    for f in topo_order(&program.functions, &env) {
        emit_function(f, &mut wgsl, &env)?;
    }

    wgsl.push_str("@compute @workgroup_size(1)\nfn compute_main() {\n");

    for name in &inputs {
        let _ = writeln!(wgsl, "    {} = params.{};", sanitize(name), sanitize(name));
    }

    let mut declared = BTreeSet::new();
    declared.insert("ret".to_string());
    for name in &helper_globals {
        declared.insert(name.clone());
    }
    for s in &program.body {
        emit_stmt(s, 1, &mut wgsl, &mut env, &mut declared)?;
    }

    wgsl.push_str("}\n");
    Ok(wgsl)
}

/// Order `functions` so every callee precedes its callers (post-order DFS over
/// the user-function call graph). Cyclic references are broken arbitrarily.
fn topo_order<'a>(funcs: &'a [Function], env: &Env) -> Vec<&'a Function> {
    fn callees(f: &Function, funcs: &BTreeMap<String, FuncSig>) -> Vec<String> {
        let mut out = Vec::new();
        for s in &f.body {
            collect_calls(s, funcs, &mut out);
        }
        out.dedup();
        out
    }
    fn collect_calls(s: &Stmt, funcs: &BTreeMap<String, FuncSig>, out: &mut Vec<String>) {
        match s {
            Stmt::Expr(e) | Stmt::Assign { rhs: e, .. } => walk_calls_expr(e, funcs, out),
            Stmt::Decls(ds) => {
                for d in ds {
                    if let Some(i) = &d.init {
                        walk_calls_expr(i, funcs, out);
                    }
                }
            }
            Stmt::If { cond, then, else_ } => {
                walk_calls_expr(cond, funcs, out);
                collect_calls(then, funcs, out);
                if let Some(e) = else_ {
                    collect_calls(e, funcs, out);
                }
            }
            Stmt::While { cond, body } => {
                walk_calls_expr(cond, funcs, out);
                collect_calls(body, funcs, out);
            }
            Stmt::For {
                init,
                cond,
                step,
                body,
            } => {
                if let Some(i) = init {
                    collect_calls(i, funcs, out);
                }
                if let Some(c) = cond {
                    walk_calls_expr(c, funcs, out);
                }
                if let Some(s) = step {
                    collect_calls(s, funcs, out);
                }
                collect_calls(body, funcs, out);
            }
            Stmt::DoWhile { body, cond } => {
                collect_calls(body, funcs, out);
                walk_calls_expr(cond, funcs, out);
            }
            Stmt::Block(list) => {
                for s in list {
                    collect_calls(s, funcs, out);
                }
            }
            Stmt::Return(Some(e)) => walk_calls_expr(e, funcs, out),
            Stmt::Return(None) | Stmt::Break | Stmt::Continue => {}
        }
    }
    fn walk_calls_expr(e: &Expr, funcs: &BTreeMap<String, FuncSig>, out: &mut Vec<String>) {
        match e {
            Expr::Call { name, args } => {
                if funcs.contains_key(name) {
                    out.push(name.clone());
                }
                for a in args {
                    walk_calls_expr(a, funcs, out);
                }
            }
            Expr::Member { base, .. } => walk_calls_expr(base, funcs, out),
            Expr::Index { base, index } => {
                walk_calls_expr(base, funcs, out);
                walk_calls_expr(index, funcs, out);
            }
            Expr::Unary { inner, .. } => walk_calls_expr(inner, funcs, out),
            Expr::Binary { l, r, .. } => {
                walk_calls_expr(l, funcs, out);
                walk_calls_expr(r, funcs, out);
            }
            Expr::Ternary { cond, t, f } => {
                walk_calls_expr(cond, funcs, out);
                walk_calls_expr(t, funcs, out);
                walk_calls_expr(f, funcs, out);
            }
            _ => {}
        }
    }

    let mut order = Vec::new();
    let mut visited: BTreeSet<String> = BTreeSet::new();
    let name_to_idx: BTreeMap<&str, usize> = funcs
        .iter()
        .enumerate()
        .map(|(i, f)| (f.name.as_str(), i))
        .collect();
    fn visit<'a>(
        idx: usize,
        funcs: &'a [Function],
        env: &Env,
        name_to_idx: &BTreeMap<&str, usize>,
        visited: &mut BTreeSet<String>,
        order: &mut Vec<&'a Function>,
        stack: &mut BTreeSet<String>,
    ) {
        let f = &funcs[idx];
        if visited.contains(&f.name) {
            return;
        }
        if !stack.insert(f.name.clone()) {
            return; // cycle
        }
        for callee in callees(f, &env.funcs) {
            if let Some(&ci) = name_to_idx.get(callee.as_str()) {
                visit(ci, funcs, env, name_to_idx, visited, order, stack);
            }
        }
        stack.remove(&f.name);
        visited.insert(f.name.clone());
        order.push(&funcs[idx]);
    }
    for i in 0..funcs.len() {
        let mut stack: BTreeSet<String> = BTreeSet::new();
        visit(
            i,
            funcs,
            env,
            &name_to_idx,
            &mut visited,
            &mut order,
            &mut stack,
        );
    }
    order
}

fn emit_stmt(
    s: &Stmt,
    depth: usize,
    wgsl: &mut String,
    env: &mut Env,
    declared: &mut BTreeSet<String>,
) -> Result<(), GenError> {
    let indent = "    ".repeat(depth);
    match s {
        Stmt::Decls(decls) => {
            for d in decls {
                let tsh = shape_of_ty(d.ty);
                let ty = ty_wgsl(d.ty);
                // Array declarator (`float3 inp[5];` /
                // `const float4 samples[4] = { ... };`): fixed-size array var
                // whose initializer groups flat scalars into elements.
                if let Some(size_expr) = &d.array_size {
                    let Expr::Num(n) = size_expr else {
                        return Err(GenError::Internal(format!(
                            "array size for {} must be an integer literal",
                            d.name
                        )));
                    };
                    let n = *n as usize;
                    env.shapes.insert(d.name.clone(), tsh);
                    env.array_elem.insert(d.name.clone(), tsh);
                    if declared.contains(&d.name) {
                        continue;
                    }
                    declared.insert(d.name.clone());
                    let array_ty = format!("array<{ty}, {n}>");
                    match &d.init {
                        Some(init) => {
                            let Expr::Call { args, .. } = init else {
                                return Err(GenError::Internal(format!(
                                    "array initializer for {} must be a brace list",
                                    d.name
                                )));
                            };
                            let mut vals = Vec::new();
                            for a in args {
                                let (v, vsh) = texpr(a, env)?;
                                vals.push((v, vsh));
                            }
                            let width = vec_width(tsh).unwrap_or(1) as usize;
                            let elems: Vec<String> = if vals.len() == n {
                                vals.into_iter().map(|(v, vs)| coerce(v, vs, tsh)).collect()
                            } else if width > 1 && vals.len() == n * width {
                                // Flat scalar list — HLSL groups scalars into
                                // row vectors sequentially.
                                vals.chunks(width)
                                    .map(|chunk| {
                                        format!(
                                            "{ty}({})",
                                            chunk
                                                .iter()
                                                .map(|(v, _)| v.clone())
                                                .collect::<Vec<_>>()
                                                .join(", ")
                                        )
                                    })
                                    .collect()
                            } else {
                                return Err(GenError::Internal(format!(
                                    "array initializer for {} has {} elements, expected {n} (or {n}×{width})",
                                    d.name,
                                    vals.len()
                                )));
                            };
                            let _ = writeln!(
                                wgsl,
                                "{indent}var {}: {array_ty} = {array_ty}({});",
                                sanitize(&d.name),
                                elems.join(", ")
                            );
                        }
                        None => {
                            let _ =
                                writeln!(wgsl, "{indent}var {}: {array_ty};", sanitize(&d.name));
                        }
                    }
                    continue;
                }
                if declared.contains(&d.name) {
                    // Already declared. Keep the existing WGSL variable's shape!
                    let existing_sh = env.get(&d.name);
                    if let Some(init) = &d.init {
                        let (v, vsh) = texpr(init, env)?;
                        let v = coerce(v, vsh, existing_sh);
                        let _ = writeln!(wgsl, "{indent}{} = {v};", sanitize(&d.name));
                    }
                    continue;
                }
                env.shapes.insert(d.name.clone(), tsh);
                declared.insert(d.name.clone());
                match &d.init {
                    Some(init) => {
                        let (v, vsh) = texpr(init, env)?;
                        let v = coerce(v, vsh, tsh);
                        let _ = writeln!(wgsl, "{indent}var {}: {ty} = {v};", sanitize(&d.name));
                    }
                    None => {
                        let _ = writeln!(
                            wgsl,
                            "{indent}var {}: {ty} = {};",
                            sanitize(&d.name),
                            ty_zero(d.ty)
                        );
                    }
                }
            }
        }
        Stmt::Expr(e) => match e {
            Expr::Unary {
                op: UnOp::PostInc | UnOp::PreInc,
                inner,
            } => {
                let (target, _) = lvalue(inner, env)?;
                let _ = writeln!(wgsl, "{indent}{target} += 1.0;");
            }
            Expr::Unary {
                op: UnOp::PostDec | UnOp::PreDec,
                inner,
            } => {
                let (target, _) = lvalue(inner, env)?;
                let _ = writeln!(wgsl, "{indent}{target} -= 1.0;");
            }
            _ => {
                let (v, _) = texpr(e, env)?;
                let _ = writeln!(wgsl, "{indent}_ = {v};");
            }
        },
        Stmt::Assign { lhs, op, rhs } => {
            // A non-prefix swizzle (`v.yz = X`, `v.zyx = X`) is not assignable in
            // WGSL; decompose it into per-component assignments.
            if let Expr::Member { base, field } = lhs {
                let wgsl_field: String = field
                    .chars()
                    .map(|c| match c {
                        'r' => 'x',
                        'g' => 'y',
                        'b' => 'z',
                        'a' => 'w',
                        other => other,
                    })
                    .collect();
                let assignable = ["x", "xy", "xyz", "xyzw"].contains(&wgsl_field.as_str());
                if !assignable && wgsl_field.chars().count() >= 2 {
                    let (basev, _) = texpr(base, env)?;
                    let bv = paren_if_needed(base, basev);
                    let (rv, rsh) = texpr(rhs, env)?;
                    let rv = coerce(rv, rsh, Shape::V3); // index into any width
                    let sym = match op {
                        AssignOp::Eq => "=",
                        AssignOp::AddEq => "+=",
                        AssignOp::SubEq => "-=",
                        AssignOp::MulEq => "*=",
                        AssignOp::DivEq => "/=",
                        AssignOp::ModEq => "%=",
                    };
                    for (i, ch) in wgsl_field.chars().enumerate() {
                        let _ = writeln!(wgsl, "{indent}{bv}.{ch} {sym} ({rv})[{i}];");
                    }
                    return Ok(());
                }
            }
            let (target, tsh) = lvalue(lhs, env)?;
            if let Expr::Call { name, args } = rhs
                && name.eq_ignore_ascii_case("modf")
                && args.len() >= 2
                && *op == AssignOp::Eq
            {
                let (arg0, _) = texpr(arg_expr(args, 0)?, env)?;
                let (arg1, _) = lvalue(arg_expr(args, 1)?, env)?;
                let _ = writeln!(wgsl, "{indent}{arg1} = trunc({arg0});");
                let _ = writeln!(wgsl, "{indent}{target} = fract({arg0});");
                return Ok(());
            }
            let (rv, rsh) = texpr(rhs, env)?;
            let rv = coerce(rv, rsh, tsh);
            let assign = match op {
                AssignOp::Eq => format!("{target} = {rv};"),
                AssignOp::AddEq => format!("{target} += {rv};"),
                AssignOp::SubEq => format!("{target} -= {rv};"),
                AssignOp::MulEq => format!("{target} *= {rv};"),
                AssignOp::DivEq => format!("{target} /= {rv};"),
                AssignOp::ModEq => format!("{target} %= {rv};"),
            };
            let _ = writeln!(wgsl, "{indent}{assign}");
        }
        Stmt::If { cond, then, else_ } => {
            let (cv, csh) = texpr(cond, env)?;
            let cn = format!("({} != 0.0)", scalarize(cv, csh));
            let _ = writeln!(wgsl, "{indent}if ({cn}) {{");
            // WGSL scopes what it braces: declarations inside a branch must
            // not leak past it (HLSL re-declaring the same local in sibling
            // branches is common — e.g. per-block `ret7` accumulators).
            let saved = declared.clone();
            emit_stmt(then, depth + 1, wgsl, env, declared)?;
            *declared = saved;
            match else_ {
                Some(e) => {
                    let _ = writeln!(wgsl, "{indent}}} else {{");
                    let saved = declared.clone();
                    emit_stmt(e, depth + 1, wgsl, env, declared)?;
                    *declared = saved;
                    let _ = writeln!(wgsl, "{indent}}}");
                }
                None => {
                    let _ = writeln!(wgsl, "{indent}}}");
                }
            }
        }
        Stmt::While { cond, body } => {
            let (cv, csh) = texpr(cond, env)?;
            let cn = format!("({} != 0.0)", scalarize(cv, csh));
            let _ = writeln!(wgsl, "{indent}while ({cn}) {{");
            let saved = declared.clone();
            emit_stmt(body, depth + 1, wgsl, env, declared)?;
            *declared = saved;
            let _ = writeln!(wgsl, "{indent}}}");
        }
        Stmt::For {
            init,
            cond,
            step,
            body,
        } => {
            if let Some(i) = init {
                emit_stmt(i, depth, wgsl, env, declared)?;
            }
            let cond_str = if let Some(c) = cond {
                let (cv, csh) = texpr(c, env)?;
                format!("({} != 0.0)", scalarize(cv, csh))
            } else {
                "true".to_string()
            };
            let _ = writeln!(wgsl, "{indent}while ({cond_str}) {{");
            let saved = declared.clone();
            emit_stmt(body, depth + 1, wgsl, env, declared)?;
            *declared = saved;
            if let Some(s) = step {
                emit_stmt(s, depth + 1, wgsl, env, declared)?;
            }
            let _ = writeln!(wgsl, "{indent}}}");
        }
        Stmt::DoWhile { body, cond } => {
            let (cv, csh) = texpr(cond, env)?;
            let cn = format!("({} != 0.0)", scalarize(cv, csh));
            let _ = writeln!(wgsl, "{indent}loop {{");
            let saved = declared.clone();
            emit_stmt(body, depth + 1, wgsl, env, declared)?;
            *declared = saved;
            let _ = writeln!(wgsl, "{indent}    if (!({cn})) {{ break; }}");
            let _ = writeln!(wgsl, "{indent}}}");
        }
        Stmt::Break => {
            let _ = writeln!(wgsl, "{indent}break;");
        }
        Stmt::Continue => {
            let _ = writeln!(wgsl, "{indent}continue;");
        }
        Stmt::Return(None) => {
            let _ = writeln!(wgsl, "{indent}return;");
        }
        Stmt::Return(Some(e)) => {
            let (v, vs) = texpr(e, env)?;
            let v = if let Some(&target_shape) = env.shapes.get("__ret__") {
                coerce(v, vs, target_shape)
            } else {
                v
            };
            let _ = writeln!(wgsl, "{indent}return {v};");
        }
        Stmt::Block(list) => {
            let _ = writeln!(wgsl, "{indent}{{");
            let saved = declared.clone();
            for s in list {
                emit_stmt(s, depth + 1, wgsl, env, declared)?;
            }
            *declared = saved;
            let _ = writeln!(wgsl, "{indent}}}");
        }
    }
    Ok(())
}

/// Emit a user-defined helper function as a WGSL function.
fn emit_function(f: &Function, wgsl: &mut String, base_env: &Env) -> Result<(), GenError> {
    let mut env = base_env.clone();
    env.shapes
        .insert("__ret__".to_string(), shape_of_ty(f.ret_ty));
    let mut declared = BTreeSet::new();
    for p in &f.params {
        env.shapes.insert(p.name.clone(), shape_of_ty(p.ty));
        declared.insert(p.name.clone());
    }

    let ret = ty_wgsl(f.ret_ty);
    let params: Vec<String> = f
        .params
        .iter()
        .map(|p| format!("_param_{}: {}", sanitize(&p.name), ty_wgsl(p.ty)))
        .collect();
    let _ = writeln!(
        wgsl,
        "fn {}({}) -> {ret} {{",
        sanitize(&f.name),
        params.join(", ")
    );
    for p in &f.params {
        let sname = sanitize(&p.name);
        let ty = ty_wgsl(p.ty);
        let _ = writeln!(wgsl, "    var {sname}: {ty} = _param_{sname};");
    }
    for s in &f.body {
        emit_stmt(s, 1, wgsl, &mut env, &mut declared)?;
    }
    // Ensure every control path returns (WGSL rejects implicit fall-through).
    let _ = writeln!(wgsl, "    return {};", ty_zero(f.ret_ty));
    let _ = writeln!(wgsl, "}}");
    Ok(())
}

/// Render an assignment target (variable, or a member of one) and its shape.
fn lvalue(e: &Expr, env: &Env) -> Result<(String, Shape), GenError> {
    match e {
        Expr::Var(name) => Ok((sanitize(name), env.get(name))),
        Expr::Member { base, field } => {
            // WGSL forbids swizzle assignment. An in-order *full* swizzle of a
            // vector is equivalent to assigning the whole variable, so drop it.
            if matches!(
                field.as_str(),
                "xy" | "rg" | "xyz" | "rgb" | "xyzw" | "rgba"
            ) && let Expr::Var(name) = base.as_ref()
            {
                return Ok((sanitize(name), env.get(name)));
            }
            let (bv, bsh) = texpr(base, env)?;
            if bsh == Shape::S {
                return Ok((bv, Shape::S));
            }
            let sh = member_shape(bsh, field);
            Ok((format!("{bv}.{field}"), sh))
        }
        Expr::Index { base, index } => {
            let (b, bsh) = texpr(base, env)?;
            let (i, _) = texpr(index, env)?;
            let sh = match base.as_ref() {
                Expr::Var(name) => {
                    env.array_elem
                        .get(name)
                        .copied()
                        .unwrap_or(if bsh == Shape::M4 {
                            Shape::V4
                        } else {
                            Shape::S
                        })
                }
                _ => Shape::S,
            };
            Ok((format!("{b}[i32({i})]"), sh))
        }
        other => Err(GenError::BadTarget(hlsl_frontend::ast::expr(other))),
    }
}

fn tcall(name: &str, args: &[Expr], env: &Env) -> Result<(String, Shape), GenError> {
    // User-defined helper function call: coerce each argument to its declared
    // parameter type and emit a plain WGSL call.
    if let Some(sig) = env.funcs.get(name) {
        let mut parts = Vec::new();
        for (i, a) in args.iter().enumerate() {
            let (av, ash) = texpr(a, env)?;
            let psh = sig.params.get(i).map(|t| shape_of_ty(*t)).unwrap_or(ash);
            parts.push(coerce(av, ash, psh));
        }
        return Ok((format!("{}({})", sanitize(name), parts.join(", ")), sig.ret));
    }
    // Vector / matrix constructors.
    if (name == "float2x3" || name == "half2x3") && args.len() == 2 {
        let (t, _) = texpr(&args[0], env)?;
        let (s, _) = texpr(&args[1], env)?;
        return Ok((
            format!(
                "mat3x2<f32>(vec2f(({t}).x, ({s}).x), vec2f(({t}).y, ({s}).y), vec2f(({t}).z, ({s}).z))"
            ),
            Shape::M4,
        ));
    }
    if (name == "float3x2" || name == "half3x2") && args.len() == 3 {
        let (a, _) = texpr(&args[0], env)?;
        let (b, _) = texpr(&args[1], env)?;
        let (c, _) = texpr(&args[2], env)?;
        return Ok((
            format!(
                "mat2x3<f32>(vec3f(({a}).x, ({b}).x, ({c}).x), vec3f(({a}).y, ({b}).y, ({c}).y))"
            ),
            Shape::M4,
        ));
    }
    let constructor: Option<(&str, Shape)> = match name {
        "float2" | "half2" | "int2" | "bool2" => Some(("vec2f", Shape::V2)),
        "float3" | "half3" => Some(("vec3f", Shape::V3)),
        "float4" | "half4" => Some(("vec4f", Shape::V4)),
        "float2x2" | "half2x2" => Some(("mat2x2<f32>", Shape::M2)),
        "float2x3" | "half2x3" => Some(("mat3x2<f32>", Shape::M3x2)),
        "float3x2" | "half3x2" => Some(("mat2x3<f32>", Shape::M2x3)),
        "float2x4" | "half2x4" => Some(("mat4x2<f32>", Shape::M4)),
        "float4x2" | "half4x2" => Some(("mat2x4<f32>", Shape::M4)),
        "float3x3" | "half3x3" => Some(("mat3x3<f32>", Shape::M3)),
        "float3x4" | "half3x4" => Some(("mat4x3<f32>", Shape::M4)),
        "float4x3" | "half4x3" => Some(("mat3x4<f32>", Shape::M4)),
        "float4x4" | "half4x4" => Some(("mat4x4<f32>", Shape::M4)),
        _ => None,
    };
    if let Some((wgsl, sh)) = constructor {
        let mut flat_args: Vec<&Expr> = Vec::new();
        fn flatten_comma<'a>(e: &'a Expr, out: &mut Vec<&'a Expr>) {
            if let Expr::Binary {
                op: BinOp::Comma,
                l,
                r,
            } = e
            {
                flatten_comma(l, out);
                flatten_comma(r, out);
            } else {
                out.push(e);
            }
        }
        for a in args {
            flatten_comma(a, &mut flat_args);
        }

        // A matrix constructor given a single vector argument (`float2x2(v4)`)
        // must be decomposed into columns; WGSL cannot cast a vector to a matrix.
        if flat_args.len() == 1 && is_matrix(sh) {
            let (a, ash) = texpr(flat_args[0], env)?;
            let (m, n) = if wgsl.starts_with("mat2x2") {
                (2, 2)
            } else if wgsl.starts_with("mat3x3") {
                (3, 3)
            } else if wgsl.starts_with("mat2x3") {
                (2, 3)
            } else if wgsl.starts_with("mat3x2") {
                (3, 2)
            } else if wgsl.starts_with("mat2x4") {
                (2, 4)
            } else if wgsl.starts_with("mat4x2") {
                (4, 2)
            } else if wgsl.starts_with("mat3x4") {
                (3, 4)
            } else if wgsl.starts_with("mat4x3") {
                (4, 3)
            } else {
                (4, 4)
            };
            let width = vec_width(ash).unwrap_or(0);
            let mut cols = Vec::new();
            for c in 0..m {
                let mut elems = Vec::new();
                for r in 0..n {
                    let idx = (c * n + r) as usize;
                    let e = if ash == Shape::S {
                        if c == r { a.clone() } else { "0.0".to_string() }
                    } else if idx < width as usize {
                        format!("{a}[{idx}]")
                    } else {
                        "0.0".to_string()
                    };
                    elems.push(e);
                }
                cols.push(format!("vec{n}f({})", elems.join(", ")));
            }
            return Ok((format!("{wgsl}({})", cols.join(", ")), sh));
        }
        if flat_args.len() == 1 {
            let (av, ash) = texpr(flat_args[0], env)?;
            match (sh, ash) {
                (Shape::V2, Shape::V3 | Shape::V4) => return Ok((format!("({av}).xy"), Shape::V2)),
                (Shape::V3, Shape::V4) => return Ok((format!("({av}).xyz"), Shape::V3)),
                (Shape::V2, Shape::V2) | (Shape::V3, Shape::V3) | (Shape::V4, Shape::V4) => {
                    return Ok((av, sh));
                }
                _ => {}
            }
        }
        let mut parts = Vec::new();
        // Width budget: a vector constructor whose args are themselves
        // vectors must not overflow the target width (`vec2f(v2, v2)` —
        // community presets emit these; fxc flattens then truncates).
        let budget = vec_width(sh).map(|w| w as i32).unwrap_or(i32::MAX);
        let mut used = 0i32;
        for (i, a) in flat_args.iter().enumerate() {
            let (av, ash) = texpr(a, env)?;
            let aw = vec_width(ash).map(|w| w as i32).unwrap_or(1);
            let remaining = budget - used;
            if remaining <= 0 {
                continue;
            }
            let part = match (sh, flat_args.len(), ash) {
                (Shape::V3, 2, Shape::V3 | Shape::V4) if i == 0 => format!("({av}).xy"),
                (Shape::V4, 2, Shape::V4) if i == 0 => format!("({av}).xyz"),
                (Shape::V4, 3, Shape::V3 | Shape::V4) if i == 0 => format!("({av}).xy"),
                _ => {
                    let take = remaining.min(aw);
                    match take {
                        _ if aw == 1 || take >= aw => av,
                        1 => format!("({av}).x"),
                        2 => format!("({av}).x, ({av}).y"),
                        3 => format!("({av}).x, ({av}).y, ({av}).z"),
                        _ => av,
                    }
                }
            };
            used += aw.min(remaining);
            parts.push(part);
        }
        return Ok((format!("{wgsl}({})", parts.join(", ")), sh));
    }
    if name == "float" || name == "half" || name == "int" {
        let (v, vsh) = texpr(arg_expr(args, 0)?, env)?;
        if name == "int" {
            return Ok((format!("trunc({})", scalarize(v, vsh)), Shape::S));
        }
        return Ok((v, vsh));
    }

    // Texture sampling.
    let lower = name.to_ascii_lowercase();
    if lower == "tex2d" || lower == "tex3d" || lower == "tex2dbias" || lower == "tex3dbias" {
        let sampler = match args.first() {
            Some(Expr::Var(s)) => s,
            _ => {
                return Err(GenError::Internal(format!(
                    "{name} first argument must be a sampler variable"
                )));
            }
        };
        // Aliased sampler names resolve to their canonical binding-slot vars
        // in contract mode; the legacy path keeps per-sampler bindings.
        let canonical = if env.contract {
            contract::canonical_sampler(sampler)
        } else {
            sampler.clone()
        };
        let tex = format!("tex_{}", sanitize(&canonical));
        let samp = format!("samp_{}", sanitize(&canonical));
        let need3d = lower == "tex3d" || lower == "tex3dbias";
        let (uv, uvsh) = texpr(arg_expr(args, 1)?, env)?;
        let uv = coerce(uv, uvsh, if need3d { Shape::V3 } else { Shape::V2 });
        let sample = if env.contract && need3d {
            // t-viz stores the 32x32x32 noise volume as a 2D atlas (32 tiles
            // of 32x32 in one 1024x32 row). Wrap all three axes and linearly
            // blend adjacent Z slices so out-of-range uvw tiles seamlessly.
            format!("_tex3d_atlas({tex}, {samp}, {uv})")
        } else if env.contract {
            let uv_addr = match contract::sampler_uv_override(sampler) {
                Some("wrap") => format!("fract({uv})"),
                Some("clamp") => format!("clamp({uv}, vec2f(0.0), vec2f(1.0))"),
                _ => uv,
            };
            format!("textureSampleLevel({tex}, {samp}, {uv_addr}, 0.0)")
        } else {
            format!("textureSampleLevel({tex}, {samp}, {uv}, 0.0)")
        };
        return Ok((sample, Shape::V4));
    }
    // `GetPixel` reads a texel. Variants:
    // - `GetPixel(uv)` samples `sampler_main`;
    // - `GetPixel(sampler, uv)` samples the named sampler;
    // - `GetPixel(sampler, x, y)` samples at explicit scalar coords.
    if lower == "getpixel" {
        let (sampler, tx, args_used) = if args.len() == 1 {
            ("sampler_main", &args[0], 1)
        } else if let Some(Expr::Var(s)) = args.first() {
            (s.as_str(), &args[1], 2)
        } else {
            ("sampler_main", &args[0], 1)
        };
        let canonical = if env.contract {
            contract::canonical_sampler(sampler)
        } else {
            sampler.to_string()
        };
        let tex = format!("tex_{}", sanitize(&canonical));
        let samp = format!("samp_{}", sanitize(&canonical));
        let uv = if args_used == 1 {
            let (u, ush) = texpr(tx, env)?;
            coerce(u, ush, Shape::V2)
        } else if args.get(2).is_some() {
            format!("vec2f({}, {})", texpr(tx, env)?.0, texpr(&args[2], env)?.0)
        } else {
            let (u, ush) = texpr(tx, env)?;
            coerce(u, ush, Shape::V2)
        };
        let uv_addr = if env.contract {
            match contract::sampler_uv_override(sampler) {
                Some("wrap") => format!("fract({uv})"),
                Some("clamp") => format!("clamp({uv}, vec2f(0.0), vec2f(1.0))"),
                _ => uv,
            }
        } else {
            uv
        };
        return Ok((
            format!("textureSampleLevel({tex}, {samp}, {uv_addr}, 0.0)"),
            Shape::V4,
        ));
    }

    // Unary, component-wise math: shape is preserved from the argument.
    let (a, ash) = texpr(arg_expr(args, 0)?, env)?;
    let unary: Option<String> = match name {
        "abs" | "floor" | "sqrt" | "sin" | "cos" | "tan" | "asin" | "acos" | "ceil" | "sign"
        | "sinh" | "cosh" | "tanh" | "asinh" | "acosh" | "atanh" | "frac" | "log" | "log2"
        | "log10" | "exp" | "exp2" => {
            let f = match name {
                "frac" => "fract",
                other => other,
            };
            let safe_log = match ash {
                Shape::V2 => "vec2f(log(1e-6))",
                Shape::V3 => "vec3f(log(1e-6))",
                Shape::V4 => "vec4f(log(1e-6))",
                _ => "log(1e-6)",
            };
            let body = if name == "log10" {
                if is_literal_non_positive(&a) {
                    format!("({safe_log} / log(10.0))")
                } else {
                    format!("(log({a}) / log(10.0))")
                }
            } else if (name == "log" || name == "log2") && is_literal_non_positive(&a) {
                safe_log.to_string()
            } else {
                format!("{f}({a})")
            };
            Some(body)
        }
        "rcp" => {
            let denom = if env.contract && !is_nonzero_literal(&a) {
                wrap_md_nz(&a, ash)
            } else {
                a.clone()
            };
            Some(format!("(1.0 / ({denom}))"))
        }
        "rsqrt" => {
            let arg = if env.contract {
                let eps = coerce("1e-6".to_string(), Shape::S, ash);
                format!("max(abs({a}), {eps})")
            } else {
                a.clone()
            };
            Some(format!("(1.0 / sqrt({arg}))"))
        }
        "round" => Some(format!("round({a})")),
        "trunc" => Some(format!("trunc({a})")),
        "degrees" => Some(format!("degrees({a})")),
        "radians" => Some(format!("radians({a})")),
        "ddx" | "dpdx" => Some(format!("dpdx({a})")),
        "ddy" | "dpdy" => Some(format!("dpdy({a})")),
        "fwidth" => Some(format!("fwidth({a})")),
        "saturate" => {
            let lo = coerce("0.0".to_string(), Shape::S, ash);
            let hi = coerce("1.0".to_string(), Shape::S, ash);
            Some(format!("clamp({a}, {lo}, {hi})"))
        }
        "length" => None, // handled below
        "normalize" => {
            if ash == Shape::S {
                Some(format!("sign({a})"))
            } else {
                Some(format!("normalize({a})"))
            }
        }
        _ => None,
    };
    if let Some(u) = unary {
        let sh = if name == "length" { Shape::S } else { ash };
        return Ok((u, sh));
    }
    if name == "length" {
        return Ok((
            if ash == Shape::S {
                format!("abs({a})")
            } else {
                format!("length({a})")
            },
            Shape::S,
        ));
    }

    // Binary/ternary math with scalar-broadcast coercion.
    match name {
        "pow" => {
            let (b, bsh) = texpr(arg_expr(args, 1)?, env)?;
            let to = max_shape(ash, bsh);
            let a = coerce(a, ash, to);
            let b = coerce(b, bsh, to);
            if env.contract {
                let fn_name = match to {
                    Shape::S => "_md_pow1",
                    Shape::V2 => "_md_pow2",
                    Shape::V3 => "_md_pow3",
                    Shape::V4 => "_md_pow4",
                    _ => "pow",
                };
                Ok((format!("{fn_name}({a}, {b})"), to))
            } else {
                let a_abs = format!("abs({a})");
                Ok((format!("pow({a_abs}, {b})"), to))
            }
        }
        "fmod" | "mod" => {
            let (b, bsh) = texpr(arg_expr(args, 1)?, env)?;
            let to = max_shape(ash, bsh);
            let a = coerce(a, ash, to);
            let b = coerce(b, bsh, to);
            let b = if env.contract && !is_nonzero_literal(&b) {
                wrap_md_nz(&b, to)
            } else {
                b
            };
            Ok((format!("({a} % {b})"), to))
        }
        "smoothstep" => {
            let (b, bsh) = texpr(arg_expr(args, 1)?, env)?;
            let (c, csh) = texpr(arg_expr(args, 2)?, env)?;
            let to = max_shape(max_shape(ash, bsh), csh);
            let a = coerce(a, ash, to);
            let b = coerce(b, bsh, to);
            let c = coerce(c, csh, to);
            if env.contract {
                let fn_name = match to {
                    Shape::S => "_md_smoothstep1",
                    Shape::V2 => "_md_smoothstep2",
                    Shape::V3 => "_md_smoothstep3",
                    Shape::V4 => "_md_smoothstep4",
                    _ => "smoothstep",
                };
                Ok((format!("{fn_name}({a}, {b}, {c})"), to))
            } else {
                Ok((format!("smoothstep({a}, {b}, {c})"), to))
            }
        }
        "distance" => {
            let (b, bsh) = texpr(arg_expr(args, 1)?, env)?;
            let to = max_shape(ash, bsh);
            if to == Shape::S {
                Ok((format!("abs({a} - {b})"), Shape::S))
            } else {
                let a = coerce(a, ash, to);
                let b = coerce(b, bsh, to);
                Ok((format!("distance({a}, {b})"), Shape::S))
            }
        }
        "reflect" => {
            let (b, bsh) = texpr(arg_expr(args, 1)?, env)?;
            let to = max_shape(ash, bsh);
            if to == Shape::S {
                Ok((format!("({a} - 2.0 * ({b}) * ({a}) * ({b}))"), Shape::S))
            } else {
                let a = coerce(a, ash, to);
                let b = coerce(b, bsh, to);
                Ok((format!("reflect({a}, {b})"), to))
            }
        }
        "refract" => {
            let (b, bsh) = texpr(arg_expr(args, 1)?, env)?;
            let (eta, esh) = texpr(arg_expr(args, 2)?, env)?;
            let to = max_shape(ash, bsh);
            let eta = coerce(eta, esh, Shape::S);
            if to == Shape::S {
                let a2 = coerce(a, ash, Shape::V2);
                let b2 = coerce(b, bsh, Shape::V2);
                Ok((format!("refract({a2}, {b2}, {eta}).x"), Shape::S))
            } else {
                let a = coerce(a, ash, to);
                let b = coerce(b, bsh, to);
                Ok((format!("refract({a}, {b}, {eta})"), to))
            }
        }
        "all" | "any" => {
            let cond = if ash == Shape::S {
                format!("(({a}) != 0.0)")
            } else {
                let z = coerce("0.0".to_string(), Shape::S, ash);
                format!("{name}(({a}) != {z})")
            };
            Ok((format!("select(0.0, 1.0, {cond})"), Shape::S))
        }
        "max" | "min" => {
            let (b, bsh) = texpr(arg_expr(args, 1)?, env)?;
            let to = max_shape(ash, bsh);
            let a = coerce(a, ash, to);
            let b = coerce(b, bsh, to);
            let wg = if name == "max" { "max" } else { "min" };
            Ok((format!("{wg}({a}, {b})"), to))
        }
        "clamp" => {
            let (b, bsh) = texpr(arg_expr(args, 1)?, env)?;
            let (c, csh) = texpr(arg_expr(args, 2)?, env)?;
            let to = max_shape(max_shape(ash, bsh), csh);
            let a = coerce(a, ash, to);
            let b = coerce(b, bsh, to);
            let c = coerce(c, csh, to);
            Ok((format!("clamp({a}, {b}, {c})"), to))
        }
        "mix" | "lerp" => {
            let (b, bsh) = texpr(arg_expr(args, 1)?, env)?;
            let ab = max_shape(ash, bsh);
            let a = coerce(a, ash, ab);
            let b = coerce(b, bsh, ab);
            let (t, tsh) = texpr(arg_expr(args, 2)?, env)?;
            // WGSL mix allows a scalar `t`; a vector `t` must match a/b.
            let t = if tsh == ab || tsh == Shape::S {
                t
            } else {
                coerce(t, tsh, ab)
            };
            Ok((format!("mix({a}, {b}, {t})"), ab))
        }
        "atan2" => {
            let (b, bsh) = texpr(arg_expr(args, 1)?, env)?;
            let to = max_shape(ash, bsh);
            let a = coerce(a, ash, to);
            let b = coerce(b, bsh, to);
            Ok((format!("atan2({a}, {b})"), to))
        }
        "modf" => Ok((format!("fract({a})"), ash)),
        "atan" => {
            if args.len() >= 2 {
                let (b, bsh) = texpr(arg_expr(args, 1)?, env)?;
                let to = max_shape(ash, bsh);
                let a = coerce(a, ash, to);
                let b = coerce(b, bsh, to);
                Ok((format!("atan2({a}, {b})"), to))
            } else {
                Ok((format!("atan({a})"), ash))
            }
        }
        "step" => {
            let (b, bsh) = texpr(arg_expr(args, 1)?, env)?;
            let to = max_shape(ash, bsh);
            let a = coerce(a, ash, to);
            let b = coerce(b, bsh, to);
            Ok((format!("step({a}, {b})"), to))
        }
        "dot" => {
            let (b, bsh) = texpr(arg_expr(args, 1)?, env)?;
            let to = max_shape(ash, bsh);
            if to == Shape::S {
                Ok((format!("(f32({a}) * f32({b}))"), Shape::S))
            } else {
                let a = coerce(a, ash, to);
                let b = coerce(b, bsh, to);
                Ok((format!("dot({a}, {b})"), Shape::S))
            }
        }
        "mul" => {
            let (b, bsh) = texpr(arg_expr(args, 1)?, env)?;
            // matrix * vector -> vector; matrix * matrix -> matrix; else vec*vec/scalar.
            if is_matrix(ash) || is_matrix(bsh) {
                if is_matrix(ash) && !is_matrix(bsh) {
                    match ash {
                        Shape::M2 => {
                            let b = coerce(b, bsh, Shape::V2);
                            Ok((format!("({a} * {b})"), Shape::V2))
                        }
                        Shape::M3 => {
                            let b = coerce(b, bsh, Shape::V3);
                            Ok((format!("({a} * {b})"), Shape::V3))
                        }
                        Shape::M3x2 => {
                            let b = coerce(b, bsh, Shape::V3);
                            Ok((format!("({a} * {b})"), Shape::V2))
                        }
                        Shape::M2x3 => {
                            let b = coerce(b, bsh, Shape::V2);
                            Ok((format!("({a} * {b})"), Shape::V3))
                        }
                        _ => {
                            if a.contains("mat3x2") || a.contains("float2x3") {
                                let b = coerce(b, bsh, Shape::V3);
                                Ok((format!("({a} * {b})"), Shape::V2))
                            } else if a.contains("mat2x3") || a.contains("float3x2") {
                                let b = coerce(b, bsh, Shape::V2);
                                Ok((format!("({a} * {b})"), Shape::V3))
                            } else {
                                let b = coerce(b, bsh, Shape::V4);
                                match bsh {
                                    Shape::V2 => Ok((format!("(({a} * {b})).rg"), Shape::V2)),
                                    Shape::V3 => Ok((format!("(({a} * {b})).rgb"), Shape::V3)),
                                    _ => Ok((format!("({a} * {b})"), Shape::V4)),
                                }
                            }
                        }
                    }
                } else if is_matrix(bsh) && !is_matrix(ash) {
                    match bsh {
                        Shape::M2 => {
                            let a = coerce(a, ash, Shape::V2);
                            Ok((format!("({a} * {b})"), Shape::V2))
                        }
                        Shape::M3 => {
                            let a = coerce(a, ash, Shape::V3);
                            Ok((format!("({a} * {b})"), Shape::V3))
                        }
                        Shape::M3x2 => {
                            let a = coerce(a, ash, Shape::V2);
                            Ok((format!("({a} * {b})"), Shape::V3))
                        }
                        Shape::M2x3 => {
                            let a = coerce(a, ash, Shape::V3);
                            Ok((format!("({a} * {b})"), Shape::V2))
                        }
                        _ => {
                            if b.contains("mat3x2") || b.contains("float2x3") {
                                let a = coerce(a, ash, Shape::V2);
                                Ok((format!("({a} * {b})"), Shape::V3))
                            } else if b.contains("mat2x3") || b.contains("float3x2") {
                                let a = coerce(a, ash, Shape::V3);
                                Ok((format!("({a} * {b})"), Shape::V2))
                            } else {
                                let a = coerce(a, ash, Shape::V4);
                                match ash {
                                    Shape::V2 => Ok((format!("(({a} * {b})).rg"), Shape::V2)),
                                    Shape::V3 => Ok((format!("(({a} * {b})).rgb"), Shape::V3)),
                                    _ => Ok((format!("({a} * {b})"), Shape::V4)),
                                }
                            }
                        }
                    }
                } else {
                    Ok((format!("({a} * {b})"), max_shape(ash, bsh)))
                }
            } else {
                let to = max_shape(ash, bsh);
                let a = coerce(a, ash, to);
                let b = coerce(b, bsh, to);
                Ok((format!("({a} * {b})"), to))
            }
        }
        "cross" => {
            let (b, bsh) = texpr(arg_expr(args, 1)?, env)?;
            let a = coerce(a, ash, Shape::V3);
            let b = coerce(b, bsh, Shape::V3);
            Ok((format!("cross({a}, {b})"), Shape::V3))
        }
        "lum" => {
            // Rec.601 weights, matching t-viz's MilkDrop `lum` overloads.
            let body = match ash {
                Shape::V2 => format!("dot({}, vec2f(0.299, 0.587))", coerce(a, ash, Shape::V2)),
                Shape::V3 => format!("dot({}, vec3f(0.299, 0.587, 0.114))", a),
                Shape::V4 => format!(
                    "dot(({}).rgb, vec3f(0.299, 0.587, 0.114))",
                    coerce(a, ash, Shape::V4)
                ),
                _ => a.clone(),
            };
            Ok((body, Shape::S))
        }
        _ if lower == "getblur1" || lower == "getblur2" || lower == "getblur3" => {
            let idx = &lower[7..8];
            let tex = format!("tex_sampler_blur{idx}");
            let samp = format!("samp_sampler_blur{idx}");
            let uv = coerce(a, ash, Shape::V2);
            Ok((
                format!("textureSampleLevel({tex}, {samp}, {uv}, 0.0).xyz"),
                Shape::V3,
            ))
        }
        _ if lower == "get_fft" => {
            let pos = coerce(a, ash, Shape::S);
            Ok((
                format!(
                    "textureSampleLevel(tex_sampler_audio, samp_sampler_audio, vec2f(clamp({pos}, 0.0, 1.0), 0.25), 0.0).x"
                ),
                Shape::S,
            ))
        }
        _ if lower == "get_fft_hz" => {
            let freq = coerce(a, ash, Shape::S);
            let nyquist = if env.contract {
                "max(params.i_sample_rate * 0.5, 11025.0)"
            } else {
                "22050.0"
            };
            Ok((
                format!(
                    "textureSampleLevel(tex_sampler_audio, samp_sampler_audio, vec2f(clamp(({freq}) / {nyquist}, 0.0, 1.0), 0.25), 0.0).x"
                ),
                Shape::S,
            ))
        }
        _ => Ok(("vec4f(0.0)".to_string(), Shape::V4)),
    }
}

/// Fetch the `i`-th argument expression with a bounds check.
fn arg_expr(args: &[Expr], i: usize) -> Result<&Expr, GenError> {
    args.get(i)
        .ok_or_else(|| GenError::Internal(format!("missing argument {}", i + 1)))
}

/// Which MilkDrop shader stage a contract module is generated for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FragmentKind {
    /// Warp shader: run on the mesh, `uv`/`uv_orig` varyings only.
    Warp,
    /// Composite shader: run on the composite grid, with `rad`/`ang` in
    /// additional varying `rad_ang` (location 2).
    Composite,
}

/// Zero value for a type, used when a `var` has no initializer.
fn ty_zero(ty: Ty) -> &'static str {
    match ty {
        Ty::Scalar => "0.0",
        Ty::Vec2 => "vec2f(0.0)",
        Ty::Vec3 => "vec3f(0.0)",
        Ty::Vec4 => "vec4f(0.0)",
        Ty::Mat(2, 2) => "mat2x2<f32>(vec2f(0.0), vec2f(0.0))",
        Ty::Mat(2, 3) => "mat3x2<f32>(vec2f(0.0), vec2f(0.0), vec2f(0.0))",
        Ty::Mat(3, 2) => "mat2x3<f32>(vec3f(0.0), vec3f(0.0))",
        Ty::Mat(2, 4) => "mat4x2<f32>(vec2f(0.0), vec2f(0.0), vec2f(0.0), vec2f(0.0))",
        Ty::Mat(4, 2) => "mat2x4<f32>(vec4f(0.0), vec4f(0.0))",
        Ty::Mat(3, 3) => "mat3x3<f32>(vec3f(0.0), vec3f(0.0), vec3f(0.0))",
        Ty::Mat(3, 4) => "mat4x3<f32>(vec3f(0.0), vec3f(0.0), vec3f(0.0), vec3f(0.0))",
        Ty::Mat(4, 3) => "mat3x4<f32>(vec4f(0.0), vec4f(0.0), vec4f(0.0))",
        Ty::Mat(_, _) => "mat4x4<f32>(vec4f(0.0), vec4f(0.0), vec4f(0.0), vec4f(0.0))",
    }
}

/// Render a warp/composite shader as a **fragment** module targeting the frozen
/// render contract (see `docs/RENDER-CONTRACT.md`): the canonical `Uniforms`
/// struct at binding 0, feedback texture/sampler at 3/24, MilkDrop Q storage at
/// 25, and `uv`/`uv_orig` arrived as vertex varyings.
///
/// This is the contract-targeted emission path used by the t-viz vertical
/// slice: the host renderer is unchanged and simply binds its existing buffers
/// and bind group; webgpu-milk emits WGSL that reads exactly those bindings.
pub fn render_contract_wgsl(
    program: &ShaderProgram,
    kind: FragmentKind,
) -> Result<String, GenError> {
    let mut env = Env {
        contract: true,
        ..Env::default()
    };
    env.shapes.insert("ret".to_string(), Shape::V3);
    for f in &program.functions {
        env.funcs.insert(
            f.name.clone(),
            FuncSig {
                ret: shape_of_ty(f.ret_ty),
                params: f.params.iter().map(|p| p.ty).collect(),
            },
        );
    }
    let (referenced, samplers, helper_referenced) = analyse(program, &mut env);

    // Classify each referenced name into: ContractUniform / Computed / Varying
    // (uv, rad/ang) / QVar / PrivateFallback. Params the shader's own locals
    // are already in `env.shapes` (from analyse) and need no alias.
    let mut uniform_inputs: BTreeMap<String, &'static str> = BTreeMap::new();
    let mut computed_sources: BTreeMap<String, &'static str> = BTreeMap::new();
    let mut radials_used = false;
    let mut warp_radials_used = false;
    let mut hue_used = false;
    let mut grouped_q: BTreeMap<String, [u32; 4]> = BTreeMap::new();
    let mut q_vars_used = false;
    let mut fallback_shapes: BTreeMap<String, Shape> = BTreeMap::new();
    for name in &referenced {
        if name == "ret" || env.shapes.contains_key(name) || math_const(name).is_some() {
            continue;
        }
        if contract::is_radial_vertex(name) && kind == FragmentKind::Composite {
            // Composite mesh provides `rad`/`ang` at varying location 2.
            env.shapes.insert(name.clone(), Shape::S);
            radials_used = true;
            continue;
        }
        if contract::is_radial_vertex(name) && kind == FragmentKind::Warp {
            // The rewriter computes rad/ang in the warp fragment from
            // uv_orig + aspect (projectM behavior); mirror it.
            env.shapes.insert(name.clone(), Shape::S);
            warp_radials_used = true;
            continue;
        }
        if name == "hue_shader" && kind == FragmentKind::Composite {
            // The composite vertex shader tints each vertex (hue_color,
            // location 3); `hue_shader` reads it.
            env.shapes.insert(name.clone(), Shape::V3);
            hue_used = true;
            continue;
        }
        if let Some(idx) = grouped_q_vec(name) {
            // `_qa`..`_qh` = vec4 of q1..q32 (t-viz preamble macro).
            env.shapes.insert(name.clone(), Shape::V4);
            grouped_q.insert(name.to_string(), idx);
            q_vars_used = true;
            continue;
        }
        match contract::uniform_source(name) {
            Some("varying") if name == "uv" || name == "uv_orig" => {
                env.shapes.insert(name.clone(), Shape::V2);
            }
            Some(field) => {
                // A real field of the canonical Uniforms block (`field` can
                // differ from `name` for aliases: treb -> treble, vol -> ...).
                env.shapes
                    .insert(name.clone(), input_shape(name).unwrap_or(Shape::S));
                uniform_inputs.insert(name.clone(), field);
            }
            None => {
                if let Some(expr) = contract::computed_source(name) {
                    let sh = input_shape(name).unwrap_or(Shape::V4);
                    env.shapes.insert(name.clone(), sh);
                    computed_sources.insert(name.clone(), expr);
                } else if let Some(idx) = qvar_index(name) {
                    env.shapes.insert(name.clone(), Shape::S);
                    q_vars_used = true;
                    let _ = idx;
                } else {
                    let sh = input_shape(name).unwrap_or(Shape::S);
                    env.shapes.insert(name.clone(), sh);
                    fallback_shapes.insert(name.clone(), sh);
                }
            }
        }
    }
    // The warp prelude (zoom/rotate) always reads the q-vars storage buffer.
    if kind == FragmentKind::Warp {
        q_vars_used = true;
    }

    let mut wgsl = String::new();
    wgsl.push_str(&contract::uniforms_struct());
    wgsl.push_str("\n@group(0) @binding(0)\nvar<uniform> params: Uniforms;\n\n");

    // Fixed texture+sampler bindings for each referenced MilkDrop sampler,
    // named canonically so aliases share a binding (see contract.rs).
    let mut samplers_emitted: BTreeMap<String, (u32, u32)> = BTreeMap::new();
    for sampler in samplers.keys() {
        let canonical = contract::canonical_sampler(sampler);
        if let Some(slot) = contract::sampler_slot(&canonical) {
            samplers_emitted
                .entry(canonical.clone())
                .or_insert_with(|| {
                    let _ = writeln!(
                        wgsl,
                        "@group(0) @binding({})\nvar tex_{canonical}: texture_2d<f32>;",
                        slot.0
                    );
                    let _ = writeln!(
                        wgsl,
                        "@group(0) @binding({})\nvar samp_{canonical}: sampler;",
                        slot.1
                    );
                    slot
                });
        }
    }
    if !samplers_emitted.is_empty() {
        wgsl.push('\n');
    }

    // MilkDrop Q storage buffer at 25 (q1..q32 + dx..rot).
    if q_vars_used {
        wgsl.push_str(
            "@group(0) @binding(25)\nvar<storage, read_write> q_vars: array<f32, 44>;\n\n",
        );
    }
    // D-02(A): geometry consts buffer (binding 31, 1600 floats) — tail
    // holds the per-vertex warp displacement field sampled by the warp FS
    // when a per_vertex program is present (flag at [49]).
    if kind == FragmentKind::Warp {
        wgsl.push_str("@group(0) @binding(31) var<storage, read> geom_consts: array<f32>;\n\n");
    }

    let shape_ty = |sh: Shape| match sh {
        Shape::V2 => "vec2f",
        Shape::V3 => "vec3f",
        Shape::V4 => "vec4f",
        Shape::M2 => "mat2x2<f32>",
        Shape::M3x2 => "mat3x2<f32>",
        Shape::M2x3 => "mat2x3<f32>",
        Shape::M3 => "mat3x3<f32>",
        Shape::M4 => "mat4x4<f32>",
        _ => "f32",
    };
    // Zero initializer per shape. WGSL matrices have no single-scalar
    // constructor — declare them from zero columns so matrix inputs that are
    // not part of the contract (e.g. the implicit `rot_s*/rot_d*` family)
    // emit correctly typed fallbacks instead of a lying scalar.
    let shape_zero = |sh: Shape| match sh {
        Shape::M2 => "mat2x2<f32>(vec2f(0.0), vec2f(0.0))".to_string(),
        Shape::M3x2 => "mat3x2<f32>(vec2f(0.0), vec2f(0.0), vec2f(0.0))".to_string(),
        Shape::M2x3 => "mat2x3<f32>(vec3f(0.0), vec3f(0.0))".to_string(),
        Shape::M3 => "mat3x3<f32>(vec3f(0.0), vec3f(0.0), vec3f(0.0))".to_string(),
        Shape::M4 => "mat4x4<f32>(vec4f(0.0), vec4f(0.0), vec4f(0.0), vec4f(0.0))".to_string(),
        other => format!("{}(0.0)", shape_ty(other)),
    };

    // Module-scope private copies of every contract input, so helper functions
    // and the entry point both see them. Populated at the top of `fs_main`.
    // Fallback inputs (not in the contract) carry a zero initializer instead.
    // `module_decls` tracks every raw name already declared at module scope —
    // the helper-hoist pass below must not re-declare any of them (a body
    // local named like a q-var, e.g. `float zoom`, must not produce a second
    // `var<private> zoom` next to the q-var copy: WGSL rejects redefinition).
    let mut module_decls: BTreeSet<String> = BTreeSet::new();
    for name in uniform_inputs.keys() {
        let ty = shape_ty(env.get(name));
        let _ = writeln!(wgsl, "var<private> {}: {ty};", sanitize(name));
        module_decls.insert(name.clone());
    }
    for name in computed_sources.keys() {
        let ty = shape_ty(env.get(name));
        let _ = writeln!(wgsl, "var<private> {}: {ty};", sanitize(name));
        module_decls.insert(name.clone());
    }
    if radials_used || warp_radials_used {
        wgsl.push_str("var<private> rad: f32;\nvar<private> ang: f32;\n");
        module_decls.insert("rad".to_string());
        module_decls.insert("ang".to_string());
    }
    if hue_used {
        wgsl.push_str("var<private> hue_shader: vec3f;\n");
        module_decls.insert("hue_shader".to_string());
    }
    if referenced.contains("uv") || kind == FragmentKind::Warp {
        wgsl.push_str("var<private> uv: vec2f;\n");
        module_decls.insert("uv".to_string());
    }
    if referenced.contains("uv_orig") || warp_radials_used || kind == FragmentKind::Warp {
        wgsl.push_str("var<private> uv_orig: vec2f;\n");
        module_decls.insert("uv_orig".to_string());
    }
    if q_vars_used {
        for name in &referenced {
            if qvar_index(name).is_some() {
                let _ = writeln!(wgsl, "var<private> {}: f32;", sanitize(name));
                module_decls.insert(name.clone());
            }
        }
        for name in grouped_q.keys() {
            let _ = writeln!(wgsl, "var<private> {}: vec4f;", sanitize(name));
            module_decls.insert(name.clone());
        }
    }
    for (name, sh) in &fallback_shapes {
        let ty = shape_ty(*sh);
        let _ = writeln!(
            wgsl,
            "var<private> {}: {ty} = {};",
            sanitize(name),
            shape_zero(*sh)
        );
        module_decls.insert(name.clone());
    }

    // Helper-referenced shader-body declarations (community presets declare
    // module-level `float`/`static const` state — often seeded from q-vars —
    // that the AST folds into the body; helpers are emitted ahead of
    // `fs_main` and cannot see its locals). Hoist each to module scope with a
    // zero initializer; the body's declaration statement becomes an
    // assignment at its original position, preserving HLSL execution order
    // (the declarations sit at the top of the body, so they run before any
    // helper call). Names that already have a module-scope declaration
    // (q-vars, uniforms, fallbacks, rad/ang, uv…) are skipped: helpers read
    // the existing module copy (for q-var names that is the correct per-frame
    // value from `q_vars`), and the body's declaration stays a local that
    // shadows it — the pre-hoisting behavior.
    let mut body_decls = BTreeMap::new();
    for s in &program.body {
        collect_body_decls(s, &mut body_decls);
    }
    let mut hoisted: BTreeSet<String> = BTreeSet::new();
    for (name, ty) in &body_decls {
        if name == "ret" || !helper_referenced.contains(name) || module_decls.contains(name) {
            continue;
        }
        let ty_s = ty_wgsl(*ty);
        let _ = writeln!(
            wgsl,
            "var<private> {}: {ty_s} = {};",
            sanitize(name),
            ty_zero(*ty)
        );
        hoisted.insert(name.clone());
    }
    if !hoisted.is_empty() {
        wgsl.push('\n');
    }
    wgsl.push('\n');

    // Helper functions precede the entry points (WGSL declaration order).
    // D3D9-safe math guards: keep zero denominators and pow(0, <=0) finite so
    // `Inf * 0.0` / `sin(Inf)` / `fract(Inf)` never NaN-poison feedback frames,
    // and support HLSL smoothstep with arbitrary edge ordering (including e0 >= e1).
    wgsl.push_str(
        "fn _md_nz1(x: f32) -> f32 { return select(x, 1e-6, abs(x) < 1e-6); }\n\
         fn _md_nz2(x: vec2f) -> vec2f { return select(x, vec2f(1e-6), abs(x) < vec2f(1e-6)); }\n\
         fn _md_nz3(x: vec3f) -> vec3f { return select(x, vec3f(1e-6), abs(x) < vec3f(1e-6)); }\n\
         fn _md_nz4(x: vec4f) -> vec4f { return select(x, vec4f(1e-6), abs(x) < vec4f(1e-6)); }\n\
         fn _md_pow1(a: f32, b: f32) -> f32 { return pow(max(abs(a), select(0.0, 1e-6, b <= 0.0)), b); }\n\
         fn _md_pow2(a: vec2f, b: vec2f) -> vec2f { return pow(max(abs(a), select(vec2f(0.0), vec2f(1e-6), b <= vec2f(0.0))), b); }\n\
         fn _md_pow3(a: vec3f, b: vec3f) -> vec3f { return pow(max(abs(a), select(vec3f(0.0), vec3f(1e-6), b <= vec3f(0.0))), b); }\n\
         fn _md_pow4(a: vec4f, b: vec4f) -> vec4f { return pow(max(abs(a), select(vec4f(0.0), vec4f(1e-6), b <= vec4f(0.0))), b); }\n\
         fn _md_smoothstep1(e0: f32, e1: f32, x: f32) -> f32 { let t = clamp((x - e0) / _md_nz1(e1 - e0), 0.0, 1.0); return t * t * (3.0 - 2.0 * t); }\n\
         fn _md_smoothstep2(e0: vec2f, e1: vec2f, x: vec2f) -> vec2f { let t = clamp((x - e0) / _md_nz2(e1 - e0), vec2f(0.0), vec2f(1.0)); return t * t * (vec2f(3.0) - 2.0 * t); }\n\
         fn _md_smoothstep3(e0: vec3f, e1: vec3f, x: vec3f) -> vec3f { let t = clamp((x - e0) / _md_nz3(e1 - e0), vec3f(0.0), vec3f(1.0)); return t * t * (vec3f(3.0) - 2.0 * t); }\n\
         fn _md_smoothstep4(e0: vec4f, e1: vec4f, x: vec4f) -> vec4f { let t = clamp((x - e0) / _md_nz4(e1 - e0), vec4f(0.0), vec4f(1.0)); return t * t * (vec4f(3.0) - 2.0 * t); }\n\n",
    );
    if samplers.values().any(|&is3d| is3d) {
        wgsl.push_str(
            "fn _tex3d_atlas(t: texture_2d<f32>, s: sampler, p: vec3f) -> vec4f {\n\
             \x20   let u = clamp(fract(p.x), 0.5 / 32.0, 31.5 / 32.0);\n\
             \x20   let v = fract(p.y);\n\
             \x20   let wz = fract(p.z) * 32.0;\n\
             \x20   let z0 = floor(wz);\n\
             \x20   let z1 = (z0 + 1.0) % 32.0;\n\
             \x20   let fz = wz - z0;\n\
             \x20   let c0 = textureSampleLevel(t, s, vec2f((z0 + u) / 32.0, v), 0.0);\n\
             \x20   let c1 = textureSampleLevel(t, s, vec2f((z1 + u) / 32.0, v), 0.0);\n\
             \x20   return mix(c0, c1, fz);\n\
             }\n\n",
        );
    }
    {
        let fenv = env.clone();
        for f in topo_order(&program.functions, &env) {
            emit_function(f, &mut wgsl, &fenv)?;
        }
    }

    // The host renderer supplies its own vertex shader (t-viz feeds `uv` /
    // `uv_orig` to the fragment), so this module is fragment-only. The
    // fragment entry consumes those varyings and writes `ret`.
    let rad_ang_param = if radials_used {
        ", @location(2) vs_rad_ang: vec2f"
    } else {
        ""
    };
    let hue_param = if hue_used {
        ", @location(3) vs_vcolor: vec4f"
    } else {
        ""
    };
    wgsl.push_str(&format!(
        "@fragment\nfn fs_main(@location(0) vs_uv: vec2f, @location(1) vs_uv_orig: vec2f{rad_ang_param}{hue_param}) -> @location(0) vec4f {{\n"
    ));
    for (name, field) in &uniform_inputs {
        if *field == "frame" || *field == "beat" || *field == "i_mouse_button" {
            let _ = writeln!(
                wgsl,
                "    {} = f32(params.{});",
                sanitize(name),
                sanitize(field)
            );
        } else {
            let _ = writeln!(wgsl, "    {} = params.{};", sanitize(name), sanitize(field));
        }
    }
    for (name, expr) in &computed_sources {
        let _ = writeln!(wgsl, "    {} = {expr};", sanitize(name));
    }
    if hue_used {
        wgsl.push_str("    hue_shader = vs_vcolor.rgb;\n");
    }
    if referenced.contains("uv") || kind == FragmentKind::Warp {
        wgsl.push_str("    uv = vs_uv;\n");
    }
    if referenced.contains("uv_orig") || warp_radials_used || kind == FragmentKind::Warp {
        wgsl.push_str("    uv_orig = vs_uv_orig;\n");
    }
    if kind == FragmentKind::Warp {
        // D-02(A): Mesh-equivalent warp via the per-vertex displacement field
        // when the preset has a per_vertex program (flag at geom_consts[49]),
        // otherwise the classic analytic (projectM parity) from uniform q_vars.
        // The field is the 32x24 grid built by the per-frame compute module
        // (binding 31 alias at 35, float offset 64, 1536 values) and
        // bilinearly sampled exactly like the motion-vector kernel.
        wgsl.push_str(
            r#"    {
        if (geom_consts[49] >= 0.5) {
            let u = clamp(uv.x, 0.0, 1.0) * 31.0;
            let v = clamp(uv.y, 0.0, 1.0) * 23.0;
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
            let flow_x = top0 * (1.0 - dv) + bot0 * dv;
            let flow_y = top1 * (1.0 - dv) + bot1 * dv;
            uv = vec2f(uv.x - flow_x, uv.y - flow_y);
            if (q_vars[38] > 0.0) {
                uv.x += sin((uv.x * 30.0 + uv.y * 25.0)) * 0.002 * q_vars[38];
                uv.y += cos((uv.x * 25.0 + uv.y * 30.0)) * 0.002 * q_vars[38];
            }
        } else {
            let tw = uv - vec2f(q_vars[34], q_vars[35]);
            let tc = cos(q_vars[40]);
            let ts = sin(q_vars[40]);
            let trot = vec2f((tw.x * tc - tw.y * ts), (tw.x * ts + tw.y * tc));
            let _z = select(q_vars[39], 0.001, abs(q_vars[39]) < 0.001);
            var tzoom = trot / _z;
            if (q_vars[36] != 0.0) { tzoom.x /= q_vars[36]; }
            if (q_vars[37] != 0.0) { tzoom.y /= q_vars[37]; }
            if (q_vars[38] > 0.0) {
                tzoom.x += sin((uv.x * 30.0 + uv.y * 25.0)) * 0.002 * q_vars[38];
                tzoom.y += cos((uv.x * 25.0 + uv.y * 30.0)) * 0.002 * q_vars[38];
            }
            uv = tzoom + vec2f(q_vars[34], q_vars[35]) - vec2f(q_vars[32], q_vars[33]);
        }
    }
"#,
        );
    }
    if warp_radials_used {
        // projectM warp: polar coords from uv_orig scaled by aspect.
        wgsl.push_str(
            "    let warp_ax = select(1.0, min(1.0, params.resolution.y / max(params.resolution.x, 1.0)), (params.resolution.x > 0.0 && params.resolution.y > 0.0));\n\
             \x20   let warp_ay = select(1.0, min(1.0, params.resolution.x / max(params.resolution.y, 1.0)), (params.resolution.x > 0.0 && params.resolution.y > 0.0));\n\
             \x20   rad = length((uv_orig - vec2f(0.5)) * vec2f(warp_ax, warp_ay));\n\
             \x20   ang = atan2((uv_orig.y - 0.5) * warp_ay, (uv_orig.x - 0.5) * warp_ax);\n",
        );
    }
    if radials_used {
        wgsl.push_str("    rad = vs_rad_ang.x;\n    ang = vs_rad_ang.y;\n");
    }
    if q_vars_used {
        for name in &referenced {
            if let Some(idx) = qvar_index(name) {
                let _ = writeln!(wgsl, "    {} = q_vars[{}];", sanitize(name), idx);
            }
        }
        for (name, idx) in &grouped_q {
            let _ = writeln!(
                wgsl,
                "    {} = vec4f(q_vars[{}], q_vars[{}], q_vars[{}], q_vars[{}]);",
                sanitize(name),
                idx[0],
                idx[1],
                idx[2],
                idx[3]
            );
        }
    }
    wgsl.push_str("    var ret: vec3f = vec3f(0.0);\n");
    let mut declared = BTreeSet::new();
    declared.insert("ret".to_string());
    // Hoisted declarations are module-scope now: emit assignment, not `var`.
    for name in &hoisted {
        declared.insert(name.clone());
    }
    for s in &program.body {
        emit_stmt(s, 1, &mut wgsl, &mut env, &mut declared)?;
    }
    wgsl.push_str("    return vec4f(ret, 1.0);\n");
    wgsl.push_str("}\n");
    Ok(wgsl)
}

/// MilkDrop Q-variable storage index (0-based into `q_vars[44]`), or `None`.
fn qvar_index(name: &str) -> Option<u32> {
    if let Some(rest) = name.strip_prefix('q')
        && let Ok(n) = rest.parse::<u32>()
        && (1..=32).contains(&n)
    {
        return Some(n - 1);
    }
    match name {
        "dx" => Some(32),
        "dy" => Some(33),
        "cx" => Some(34),
        "cy" => Some(35),
        "sx" => Some(36),
        "sy" => Some(37),
        "warp" => Some(38),
        "zoom" => Some(39),
        "rot" => Some(40),
        _ => None,
    }
}

/// `_qa.._qh` grouped-Q macro: the q-indices (0-based) each macro spans.
fn grouped_q_vec(name: &str) -> Option<[u32; 4]> {
    let letter = name.strip_prefix("_q")?;
    let offset = match letter.chars().next()? {
        'a' => 0,
        'b' => 4,
        'c' => 8,
        'd' => 12,
        'e' => 16,
        'f' => 20,
        'g' => 24,
        'h' => 28,
        _ => return None,
    };
    Some([offset, offset + 1, offset + 2, offset + 3])
}

#[cfg(test)]
mod tests {
    use super::*;
    use hlsl_frontend::parse;

    fn render(src: &str) -> String {
        let program = parse(src).unwrap();
        render_wgsl(&program).unwrap()
    }

    #[test]
    fn emits_composite_noise_lq() {
        let wgsl = render(
            "shader_body {
                ret = tex2D(sampler_fw_noise_lq, uv).xyz;
            }",
        );
        assert!(wgsl.contains("var<private> ret: vec3f = vec3f(0.0);"));
        assert!(wgsl.contains(
            "textureSampleLevel(tex_sampler_fw_noise_lq, samp_sampler_fw_noise_lq, uv, 0.0)"
        ));
        assert!(wgsl.contains("var<private> uv: vec2f;"));
        assert!(wgsl.contains("var tex_sampler_fw_noise_lq: texture_2d<f32>;"));
    }

    #[test]
    fn binds_unknown_variable_as_uniform() {
        let program = parse("shader_body { ret = mystery + 1.0; }").unwrap();
        let wgsl = render_wgsl(&program).unwrap();
        assert!(wgsl.contains("mystery: f32"));
    }

    #[test]
    fn inlines_math_constants() {
        let wgsl = render("shader_body { float a = M_PI_2 * M_INV_PI_2; ret = float3(a); }");
        assert!(wgsl.contains("6.283185307179586 * 0.15915494309189535"));
    }

    #[test]
    fn lowers_smoothstep_fmod_distance_reflect_and_safe_div_pow() {
        let program = parse(
            "shader_body {
                float s = smoothstep(1.0, 0.0, uv.x);
                float m = fmod(uv.x, uv.y);
                float d = distance(uv, float2(0.5, 0.5));
                float2 rf = reflect(uv, float2(0.0, 1.0));
                float p = pow(uv.x, -0.5);
                float q = 0.4 / uv.y;
                float f = all(uv) + any(uv);
                ret = float3(s + m + d + p + q + f, rf.x, rf.y);
            }",
        )
        .unwrap();
        let wgsl = render_contract_wgsl(&program, FragmentKind::Warp).unwrap();
        assert!(wgsl.contains("_md_smoothstep1("));
        assert!(wgsl.contains("_md_nz1(uv.y)"));
        assert!(wgsl.contains("distance("));
        assert!(wgsl.contains("reflect("));
        assert!(wgsl.contains("_md_pow1("));
        assert!(naga_ok(&wgsl), "contract WGSL must be naga-valid:\n{wgsl}");
    }

    #[test]
    fn narrows_vec4_to_vec3_on_assignment() {
        // `ret` is vec3; `float4 -> vec3` narrowing must insert `.rgb`.
        let wgsl = render("shader_body { ret = tex2D(sampler_main, uv); }");
        assert!(
            wgsl.contains("(textureSampleLevel(tex_sampler_main, samp_sampler_main, uv, 0.0)).rgb")
        );
    }

    #[test]
    fn broadcasts_scalars_in_vector_arithmetic() {
        let wgsl = render("shader_body { ret = float4(uv, 0.0, 1.0) * 1.333; }");
        assert!(wgsl.contains("* vec4f(1.333)"));
    }

    #[test]
    fn lowers_getpixel_and_texsize_family() {
        let wgsl = render(
            "shader_body { \
               float4 n = GetPixel(sampler_main, uv); \
               float2 s = texsize_noise_lq.xy; \
               ret = float3(n.xyz); }",
        );
        assert!(wgsl.contains("texsize_noise_lq: vec4f"));
        assert!(wgsl.contains("textureSampleLevel(tex_sampler_main, samp_sampler_main, uv, 0.0)"));
    }

    #[test]
    fn lowers_clamp_mul_log10() {
        let wgsl = render(
            "shader_body { \
               float a = 0.5; float b = 1.0; float x = 2.0; float y = 3.0; \
               float c = clamp(a, 0.0, b); \
               float m = mul(x, y); \
               float l = log10(a); \
               ret = float3(c, m, l); }",
        );
        assert!(wgsl.contains("clamp"));
        assert!(wgsl.contains("(x * y)"));
        assert!(wgsl.contains("log("));
    }

    #[test]
    fn inputs_are_mutable_copies() {
        let wgsl = render("shader_body { uv += 0.1; ret = float3(uv, 0.0); }");
        assert!(wgsl.contains("var<private> uv: vec2f;"));
        assert!(wgsl.contains("uv += vec2f(0.1);"));
    }

    #[test]
    fn full_swizzle_assign_lowers_to_whole_var() {
        let wgsl = render("shader_body { ret.xyz = float3(1.0); }");
        assert!(wgsl.contains("ret = vec3f(1.0);"));
    }

    fn naga_ok(wgsl: &str) -> bool {
        let module = naga::front::wgsl::parse_str(wgsl).unwrap();
        let mut v = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        v.validate(&module).is_ok()
    }

    #[test]
    fn contract_warp_is_naga_valid() {
        let program = parse(
            "shader_body {
                float2 uv2 = uv - 0.5;
                float r = length(uv2) * texsize.z;
                ret = saturate(lerp(tex2D(sampler_main, uv).rgb, vec3(r), 0.5));
            }",
        )
        .unwrap();
        let wgsl = render_contract_wgsl(&program, FragmentKind::Warp).unwrap();
        assert!(wgsl.contains("struct Uniforms"));
        assert!(wgsl.contains("@group(0) @binding(0)\nvar<uniform> params: Uniforms;"));
        assert!(wgsl.contains("@group(0) @binding(3)"));
        assert!(wgsl.contains("vec4f(ret, 1.0)"));
        assert!(
            wgsl.contains("= vec4f(max(params.resolution.x, 1.0), max(params.resolution.y, 1.0)"),
            "texsize is the real render-target size (projectM _c7 parity)"
        );
        assert!(naga_ok(&wgsl), "contract WGSL must be naga-valid:\n{wgsl}");
    }

    #[test]
    fn contract_targets_fixed_bindings_flat_layout() {
        let program =
            parse("shader_body { float t = time * 2.0; ret = vec3(t, bass, uv.x); }").unwrap();
        let wgsl = render_contract_wgsl(&program, FragmentKind::Warp).unwrap();
        assert!(wgsl.contains("params.time"));
        assert!(wgsl.contains("params.bass"));
        assert!(naga_ok(&wgsl), "contract WGSL must be naga-valid:\n{wgsl}");
    }

    #[test]
    fn contract_composite_maps_rad_ang_varying() {
        let program = parse("shader_body { float z = rad * ang; ret = vec3(z * uv.x); }").unwrap();
        let wgsl = render_contract_wgsl(&program, FragmentKind::Composite).unwrap();
        assert!(
            wgsl.contains("@location(2) vs_rad_ang"),
            "composite rad/ang varying"
        );
        assert!(wgsl.contains("rad = vs_rad_ang.x;"));
        assert!(wgsl.contains("ang = vs_rad_ang.y;"));
        assert!(naga_ok(&wgsl), "contract WGSL must be naga-valid:\n{wgsl}");
    }

    #[test]
    fn contract_lowers_get_fft_and_get_fft_hz_with_audio_sampler() {
        let program = parse(
            "shader_body {
                float v1 = get_fft(uv.x);
                float v2 = get_fft_hz(1000.0);
                ret = vec3(v1, v2, 0.0);
            }",
        )
        .unwrap();
        let wgsl = render_contract_wgsl(&program, FragmentKind::Warp).unwrap();
        assert!(wgsl.contains("@group(0) @binding(4)\nvar tex_sampler_audio: texture_2d<f32>;"));
        assert!(wgsl.contains("@group(0) @binding(5)\nvar samp_sampler_audio: sampler;"));
        assert!(wgsl.contains("textureSampleLevel(tex_sampler_audio, samp_sampler_audio, vec2f(clamp(uv.x, 0.0, 1.0), 0.25), 0.0).x"));
        assert!(wgsl.contains("max(params.i_sample_rate * 0.5, 11025.0)"));
        assert!(
            naga_ok(&wgsl),
            "contract WGSL with get_fft must be naga-valid:\n{wgsl}"
        );
    }
}

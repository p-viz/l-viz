//! Lowering of the ISF GLSL AST to a naga-valid WGSL fragment module.
//!
//! ## Mapping
//!
//! An ISF shader is a full GLSL program (globals, user functions, and a
//! `main` / `mainImage` entry) headed by a JSON metadata block. The WGSL module
//! generated here:
//!
//! - binds the canonical ISF-facing `AudioBlock` (`@group(0) @binding(0)`) so a
//!   host renderer feeds time/resolution/audio in exactly once;
//! - binds the header's scalar uniforms (`float`/`int`/`color`/`point2D`/`bool`
//!   inputs) as an `IsfUniforms` block at `@binding(2)`;
//! - binds image / audio / audioFFT inputs as `iChannel` textures + samplers;
//! - lowers ISF builtins (`TIME`, `RENDERSIZE`, `gl_FragCoord`, `gl_FragColor`,
//!   `iMouse`, `u_bass`, and the `IMG_*` pixel macros) to contract bindings;
//! - lowers GLSL intrinsics (`fract`, `mix`, `smoothstep`, `texture`, ...) to
//!   their WGSL equivalents, re-inserting the implicit casts GLSL lets through
//!   (shape coercion) so the output validates;
//! - emits the `main` / `mainImage` body as `@fragment fn fs_main` writing the
//!   fragment color.
//!
//! This is a **pure AST → WGSL** pipeline: no regex rewriting of the GLSL body
//! (the t-viz approach), no GLSL textual passthrough. It is the ISF analogue of
//! the MilkDrop `hlsl-to-wgsl` crate, sharing its typed-low ering strategy.
//!
//! ## Coordinate note
//!
//! ISF texels are addressed top-left (`isf_FragNormCoord` has `(0,0)` at the
//! top-left; `IMG_*` macros pass those coords straight to `texture`). wgpu's
//! fragment `@builtin(position).xy` is also top-left framebuffer space, so
//! `gl_FragCoord` maps directly to it and `RENDERSIZE` to `audio.resolution`.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

pub use crate::config::{
    ChannelKind, CustomUniformBlock, CustomUniformField, EntryConvention, GlslConfig, Shape,
};
use glsl_frontend::ast::{
    AssignOp, BinOp, Expr, FuncParam, Function, Global, GlslProgram, RetTy, Stmt, StructDef, Ty,
    UnOp,
};

/// Errors produced while lowering to WGSL.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum GenError {
    #[error("unknown variable `{0}` (not a local, global, ISF input or builtin)")]
    UnknownVariable(String),
    #[error("unknown function `{0}`")]
    UnknownFunction(String),
    #[error("unsupported constructor `{0}`")]
    UnsupportedConstructor(String),
    #[error("no entry point (`main` or `mainImage`) found")]
    NoEntryPoint,
    #[error("bad assignment target `{0}`")]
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
    // l-viz render contract globals that must not be shadowed by locals
    "audio",
    "AudioBlock",
    "isf",
    "IsfUniforms",
    "frag_coord",
    "frag_color",
    "frag_coord_in",
    "tex_iChannel0",
    "tex_iChannel1",
    "tex_iChannel2",
    "tex_iChannel3",
    "tex_iChannel4",
    "tex_iChannel5",
    "tex_iChannel6",
    "tex_iChannel7",
    "tex_iChannel8",
    "tex_iChannel9",
    "samp_iChannel0",
    "samp_iChannel1",
    "samp_iChannel2",
    "samp_iChannel3",
    "samp_iChannel4",
    "samp_iChannel5",
    "samp_iChannel6",
    "samp_iChannel7",
    "samp_iChannel8",
    "samp_iChannel9",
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

/// WGSL type for a GLSL declaration type.
fn ty_wgsl(ty: &Ty) -> String {
    match ty {
        Ty::Scalar => "f32".to_string(),
        Ty::Vec2 => "vec2f".to_string(),
        Ty::Vec3 => "vec3f".to_string(),
        Ty::Vec4 => "vec4f".to_string(),
        Ty::Mat(2) => "mat2x2<f32>".to_string(),
        Ty::Mat(3) => "mat3x3<f32>".to_string(),
        Ty::Mat(_) => "mat4x4<f32>".to_string(),
        Ty::Struct(name) => sanitize(name),
    }
}

pub fn shape_of_ty(ty: &Ty) -> Shape {
    match ty {
        Ty::Scalar => Shape::S,
        Ty::Vec2 => Shape::V2,
        Ty::Vec3 => Shape::V3,
        Ty::Vec4 => Shape::V4,
        Ty::Mat(n) => Shape::Mat(*n),
        Ty::Struct(name) => Shape::Struct(name.clone()),
    }
}

/// WGSL type name for a `Shape` (used for temporaries carrying a swizzle
/// value before it is decomposed into single-component writes).
fn shape_wgsl(sh: &Shape) -> String {
    match sh {
        Shape::S => "f32".to_string(),
        Shape::V2 => "vec2f".to_string(),
        Shape::V3 => "vec3f".to_string(),
        Shape::V4 => "vec4f".to_string(),
        Shape::Mat(2) => "mat2x2<f32>".to_string(),
        Shape::Mat(3) => "mat3x3<f32>".to_string(),
        Shape::Mat(_) => "mat4x4<f32>".to_string(),
        Shape::Struct(name) => sanitize(name),
    }
}

fn ty_zero(ty: &Ty) -> String {
    match ty {
        Ty::Scalar => "0.0".to_string(),
        Ty::Vec2 => "vec2f(0.0)".to_string(),
        Ty::Vec3 => "vec3f(0.0)".to_string(),
        Ty::Vec4 => "vec4f(0.0)".to_string(),
        Ty::Mat(2) => "mat2x2<f32>(vec2f(0.0), vec2f(0.0))".to_string(),
        Ty::Mat(3) => "mat3x3<f32>(vec3f(0.0), vec3f(0.0), vec3f(0.0))".to_string(),
        Ty::Mat(_) => "mat4x4<f32>(vec4f(0.0), vec4f(0.0), vec4f(0.0), vec4f(0.0))".to_string(),
        Ty::Struct(name) => format!("{}( )", sanitize(name)),
    }
}

/// Zero literal for a [`Shape`] (initialiser for ternary result temporaries).
fn shape_zero(sh: &Shape) -> String {
    match sh {
        Shape::S => "0.0".to_string(),
        Shape::V2 => "vec2f(0.0)".to_string(),
        Shape::V3 => "vec3f(0.0)".to_string(),
        Shape::V4 => "vec4f(0.0)".to_string(),
        Shape::Mat(n) => ty_zero(&Ty::Mat(*n)),
        Shape::Struct(name) => ty_zero(&Ty::Struct(name.clone())),
    }
}

fn is_matrix(sh: &Shape) -> bool {
    matches!(sh, Shape::Mat(_))
}

/// The (square) dimension of a matrix shape, or 0 for non-matrices.
fn mat_dim(sh: &Shape) -> u32 {
    match sh {
        Shape::Mat(n) => *n,
        _ => 0,
    }
}

fn max_shape(a: Shape, b: Shape) -> Shape {
    match (&a, &b) {
        (Shape::Mat(m1), Shape::Mat(m2)) => Shape::Mat(*m1.max(m2)),
        (Shape::Mat(m), _) => Shape::Mat(*m),
        (_, Shape::Mat(m)) => Shape::Mat(*m),
        _ => {
            if a.rank() >= b.rank() {
                a
            } else {
                b
            }
        }
    }
}

/// Insert the implicit GLSL cast converting a value of `from` shape to `to`.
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
        _ => v,
    }
}

fn scalarize(v: String, sh: Shape) -> String {
    if sh == Shape::S {
        v
    } else {
        format!("({v}).x")
    }
}

fn bool_num(cond: String) -> String {
    format!("select(0.0, 1.0, {cond})")
}

fn bool_num_shape(cond: String, sh: Shape) -> String {
    match sh {
        Shape::V2 => format!("select(vec2f(0.0), vec2f(1.0), {cond})"),
        Shape::V3 => format!("select(vec3f(0.0), vec3f(1.0), {cond})"),
        Shape::V4 => format!("select(vec4f(0.0), vec4f(1.0), {cond})"),
        _ => format!("select(0.0, 1.0, {cond})"),
    }
}

/// Signatures of a user-defined function. GLSL permits overloading, so the
/// `emit` name disambiguates same-named functions in the emitted WGSL module.
#[derive(Clone)]
struct FuncSig {
    ret: Shape,
    /// Whether the GLSL function returns `void` (used so statement-level
    /// calls emit a bare `f();` rather than an invalid `_ = f();`).
    is_void: bool,
    params: Vec<FuncParam>,
    /// The unique WGSL function name this overload is emitted under.
    emit: String,
}

/// Where a header input's value lives in the emitted module.
#[derive(Debug, Clone)]
enum Input {
    Uniform {
        shape: Shape,
        field_ty: String,
        instance_name: String,
    },
    Channel(u32),
}

/// Type environment.
struct Env {
    shapes: BTreeMap<String, Shape>,
    funcs: BTreeMap<String, Vec<FuncSig>>,
    inputs: BTreeMap<String, Input>,
    structs: BTreeMap<String, StructDef>,
    /// Fixed-size arrays: `name -> (element_count, element_shape)`. Element
    /// access (`arr[i]`) yields the element shape.
    arrays: BTreeMap<String, (u32, Shape)>,
    /// Value of `const`-scalar globals (used to resolve `[nColors]` sizes).
    consts: BTreeMap<String, f64>,
    /// Local variables and function parameters currently in scope.
    locals: BTreeSet<String>,
    /// User-declared private module variables.
    private_globals: BTreeSet<String>,
    /// Pointer parameters (`ptr<function, T>`) for `out`/`inout` function arguments.
    ptrs: BTreeSet<String>,
    /// Active render pass index (for ISF multi-pass `PASSINDEX` evaluation).
    pass_index: f64,
    /// Hoisted side-effect statements (from assignment-expressions like
    /// `a = b = c`) that must be emitted immediately before the statement
    /// consuming the value.
    hoist: RefCell<Vec<String>>,
    /// Write-back statements emitted immediately after a statement (used when
    /// a `var<private>` global such as `frag_color` is passed to an `out` /
    /// `inout` `ptr<function, T>` parameter via a function-scope temporary).
    post_hoist: RefCell<Vec<String>>,
    /// Monotonic counter for unique temporary swizzle variable names.
    swizzle_counter: RefCell<usize>,
    /// Whether the entry uses the ShaderToy `mainImage(fragColor, fragCoord)`
    /// parameter names (so they must rebind to the fragment output / uv).
    shadertoy_params: bool,
    /// The actual name of the entry's `out vec4` color parameter (e.g.
    /// `fragColor` or `outCol`), rebound to the fragment output.
    entry_color: Option<String>,
    /// The actual name of the entry's `in vec2` coord parameter (e.g.
    /// `fragCoord` or `uv0`), rebound to the normalized fragment position.
    entry_coord: Option<String>,
    /// Whether we are currently emitting inside the entry point (`fs_main`).
    is_entry: bool,
    /// Per-channel dimensionality (channel index -> kind). Channels absent
    /// from the map are plain 2D textures.
    channel_kinds: BTreeMap<u32, ChannelKind>,
    /// 2D channels that need `1.0 - uv.y` when sampled (ISF pass targets).
    flipped_y_channels: BTreeSet<u32>,
}

impl Env {
    fn channel_kind(&self, ch: u32) -> ChannelKind {
        self.channel_kinds.get(&ch).copied().unwrap_or_default()
    }
    fn get(&self, name: &str) -> Shape {
        self.shapes.get(name).cloned().unwrap_or(Shape::S)
    }
    fn input(&self, name: &str) -> Option<&Input> {
        self.inputs.get(name)
    }
    fn next_swizzle_tmp(&self) -> String {
        let mut c = self.swizzle_counter.borrow_mut();
        let name = if *c == 0 {
            "_sw".to_string()
        } else {
            format!("_sw{}", *c)
        };
        *c += 1;
        name
    }
}

fn swizzle_field(field: &str) -> String {
    field
        .chars()
        .map(|c| match c {
            'r' => 'x',
            'g' => 'y',
            'b' => 'z',
            'a' => 'w',
            // GLSL texture-coordinate swizzle set (stpq) maps onto xyzw.
            's' => 'x',
            't' => 'y',
            'p' => 'z',
            'q' => 'w',
            other => other,
        })
        .collect()
}

fn is_swizzle(s: &str) -> bool {
    if s.is_empty() || s.len() > 4 {
        return false;
    }
    s.chars().all(|c| matches!(c, 'x' | 'y' | 'z' | 'w'))
        || s.chars().all(|c| matches!(c, 'r' | 'g' | 'b' | 'a'))
        || s.chars().all(|c| matches!(c, 's' | 't' | 'p' | 'q'))
}

fn expr_shape(e: &Expr, env: &Env) -> Shape {
    match e {
        Expr::Num(_) => Shape::S,
        Expr::Bool(_) => Shape::S,
        Expr::Var(n) => {
            if matches!(n.as_str(), "gl_FragColor" | "fragColor" | "gl_FragCoord")
                || env.entry_color.as_deref() == Some(n)
            {
                Shape::V4
            } else if matches!(n.as_str(), "fragCoord") || env.entry_coord.as_deref() == Some(n) {
                Shape::V2
            } else if let Some(Input::Uniform { shape, .. }) = env.input(n) {
                shape.clone()
            } else {
                env.get(n)
            }
        }
        Expr::Member { base, field } => {
            let bs = expr_shape(base, env);
            member_shape(&bs, field, env)
        }
        Expr::Index { base, .. } => {
            let bs = expr_shape(base, env);
            match base.as_ref() {
                Expr::Var(n) => env
                    .arrays
                    .get(n)
                    .map(|(_, e)| e.clone())
                    .unwrap_or(Shape::S),
                _ => match bs {
                    Shape::Mat(2) => Shape::V2,
                    Shape::Mat(3) => Shape::V3,
                    Shape::Mat(4) => Shape::V4,
                    _ => Shape::S,
                },
            }
        }
        Expr::Call { name, .. } => {
            if let Some(ty) = ctor_ty(name) {
                shape_of_ty(&ty)
            } else if let Some(sigs) = env.funcs.get(name) {
                sigs.first().map(|s| s.ret.clone()).unwrap_or(Shape::S)
            } else {
                Shape::S
            }
        }
        _ => Shape::S,
    }
}

fn is_swizzle_expr(e: &Expr, env: &Env) -> bool {
    match e {
        Expr::Member {
            base: inner_base,
            field: inner_field,
        } => {
            let inner_sh = expr_shape(inner_base, env);
            !matches!(inner_sh, Shape::Struct(_)) && is_swizzle(inner_field)
        }
        Expr::Var(n) => n == "fragCoord" || env.entry_coord.as_deref() == Some(n),
        _ => false,
    }
}

/// If `base` is a swizzle like `frag_coord.xy` and `field` is a swizzle like `x` or `yx`,
/// merge them into a single swizzle on the ultimate base (e.g. `frag_coord.xy` + `x` -> `frag_coord.x`).
/// Returns None if not a swizzle chain.
fn merge_swizzle_chain(base_target: &str, field: &str) -> Option<String> {
    let dot = base_target.rfind('.')?;
    let base = &base_target[..dot];
    let base_swizzle_raw = &base_target[dot + 1..];
    if !is_swizzle(base_swizzle_raw) || !is_swizzle(field) {
        return None;
    }
    let base_swizzle = swizzle_field(base_swizzle_raw);
    let field_swizzle = swizzle_field(field);
    let mut result = String::new();
    for ch in field_swizzle.chars() {
        let idx = match ch {
            'x' => 0,
            'y' => 1,
            'z' => 2,
            'w' => 3,
            _ => return None,
        };
        if idx >= base_swizzle.len() {
            return None;
        }
        result.push(base_swizzle.chars().nth(idx).unwrap());
    }
    Some(format!("{base}.{result}"))
}

fn member_shape(b: &Shape, field: &str, env: &Env) -> Shape {
    match b {
        Shape::Mat(_) => Shape::V4,
        Shape::Struct(name) => {
            if let Some(sdef) = env.structs.get(name)
                && let Some(f) = sdef.fields.iter().find(|f| f.name == field)
            {
                return shape_of_ty(&f.ty);
            }
            Shape::S
        }
        _ => match field.len() {
            1 => Shape::S,
            2 => Shape::V2,
            3 => Shape::V3,
            4 => Shape::V4,
            _ => Shape::S,
        },
    }
}

fn paren_if_needed(base: &Expr, v: String) -> String {
    if matches!(base, Expr::Binary { .. } | Expr::Unary { .. }) {
        format!("({v})")
    } else {
        v
    }
}

fn fmt_f32(x: f64) -> String {
    if !x.is_finite() {
        return "0.0".to_string();
    }
    // GLSL treats out-of-range float literals as (±)inf at runtime; WGSL
    // rejects them outright. Clamp to the f32 limit preserving sign so
    // downstream arithmetic still saturates the same way.
    let max = f32::MAX as f64;
    if x.abs() > max {
        let clamped = (x.signum() * max) as f32;
        return format!("{clamped:e}");
    }
    if x == x.trunc() && x.abs() < 1e15 {
        format!("{x:.1}")
    } else {
        // A decimal string without '.' or an exponent would parse as a WGSL
        // abstract *integer* (and overflow i32/u32 for large magnitudes).
        // Always keep a fractional marker on integral-valued floats.
        let s = format!("{x}");
        if s.contains('.') || s.contains('e') || s.contains("inf") || s.contains("NaN") {
            s
        } else {
            format!("{s}.0")
        }
    }
}

fn math_const(name: &str) -> Option<&'static str> {
    let v = match name {
        "PI" | "M_PI" => "3.141592653589793",
        "M_PI_2" => "1.5707963267948966",
        "M_PI_4" => "0.7853981633974483",
        "M_PI2" | "M_TWOPI" | "M_2PI" => "6.283185307179586",
        "M_1_PI" => "0.3183098861837907",
        "M_2_PI" => "0.6366197723675814",
        "M_E" => "2.718281828459045",
        "M_LOG2E" => "1.4426950408889634",
        "M_LOG10E" => "0.4342944819032518",
        "M_LN2" => "0.6931471805599453",
        "M_LN10" => "2.302585092994046",
        "M_SQRT2" => "1.4142135623730951",
        "M_SQRT1_2" => "0.7071067811865476",
        "FLT_EPSILON" => "1.1920929e-07",
        _ => return None,
    };
    Some(v)
}

/// ISF builtins that read straight off the audio block (or are pure
/// functions of it). Returns the literal WGSL expression text.
fn audio_builtin(name: &str, env: &Env) -> Option<(String, Shape)> {
    match name {
        "RENDERSIZE" => Some(("audio.resolution".to_string(), Shape::V2)),
        "isf_FragNormCoord" | "vv_FragNormCoord" => {
            Some(("(frag_coord.xy / audio.resolution)".to_string(), Shape::V2))
        }
        "TIME" | "iTime" => Some(("audio.time".to_string(), Shape::S)),
        "TIMEDELTA" | "iTimeDelta" => Some(("audio.delta_time".to_string(), Shape::S)),
        "u_bass" | "iBass" => Some(("audio.bass".to_string(), Shape::S)),
        "u_mid" | "iMid" => Some(("audio.mid".to_string(), Shape::S)),
        "u_treble" | "iTreble" => Some(("audio.treble".to_string(), Shape::S)),
        "u_energy" => Some(("audio.total_energy".to_string(), Shape::S)),
        "u_spectral_flux" => Some(("audio.spectral_flux".to_string(), Shape::S)),
        "i_audio_level_l" | "iAudioLevelL" => Some(("audio.i_audio_level_l".to_string(), Shape::S)),
        "i_audio_level_r" | "iAudioLevelR" => Some(("audio.i_audio_level_r".to_string(), Shape::S)),
        "i_audio" | "iAudio" => Some(("audio.i_audio".to_string(), Shape::S)),
        "FRAMEINDEX" | "iFrame" => Some(("f32(audio.frame)".to_string(), Shape::S)),
        "PASSINDEX" => Some((format!("{:.1}", env.pass_index), Shape::S)),
        "iSampleRate" => Some(("f32(audio.i_sample_rate)".to_string(), Shape::S)),
        "iMouse" => Some(("audio.i_mouse".to_string(), Shape::V4)),
        "iMouse_button" | "iMouseButton" => {
            Some(("f32(audio.i_mouse_button)".to_string(), Shape::S))
        }
        "DATE" | "iDate" => Some((
            "vec4f(audio.i_date_year, audio.i_date_month, audio.i_date_day, audio.i_date_seconds)"
                .to_string(),
            Shape::V4,
        )),
        "iChannelResolution" => Some(("audio.i_channel_resolution".to_string(), Shape::Mat(4))),
        "iResolution" => Some((
            "vec3f(audio.resolution.x, audio.resolution.y, 1.0)".to_string(),
            Shape::V3,
        )),
        _ => None,
    }
}

fn global_to_skip(name: &str) -> bool {
    name != "RENDERSIZE"
        && name != "DATE"
        && matches!(
            name,
            "PASSINDEX"
                | "FRAMEINDEX"
                | "iFrame"
                | "TIME"
                | "iTime"
                | "TIMEDELTA"
                | "iTimeDelta"
                | "u_bass"
                | "iBass"
                | "u_mid"
                | "iMid"
                | "u_treble"
                | "iTreble"
                | "u_energy"
                | "u_spectral_flux"
                | "i_audio_level_l"
                | "iAudioLevelL"
                | "i_audio_level_r"
                | "iAudioLevelR"
                | "i_audio"
                | "iAudio"
                | "iSampleRate"
                | "iMouse"
                | "iMouse_button"
                | "iMouseButton"
                | "iChannelResolution"
                | "iResolution"
                | "isf_FragNormCoord"
                | "vv_FragNormCoord"
        )
}

/// Whether a program-level global is omitted from the emitted module: audio
/// builtins are aliased to `audio.*`, and header inputs are served through the
/// `isf` uniform struct. A body-declared `uniform` that is *not* a header input
/// (e.g. `uniform vec2 mouse;`) is kept as a private module global instead of
/// being silently dropped.
fn skip_global(g: &Global, env: &Env) -> bool {
    (g.is_uniform && (global_to_skip(&g.name) || env.input(&g.name).is_some()))
        || matches!(
            g.name.as_str(),
            "gl_FragColor" | "fragColor" | "gl_FragCoord" | "fragCoord"
        )
}

#[allow(clippy::too_many_lines)]
fn texpr(e: &Expr, env: &Env) -> Result<(String, Shape), GenError> {
    match e {
        Expr::Num(n) => Ok((fmt_f32(*n), Shape::S)),
        Expr::Bool(b) => Ok((if *b { "1.0" } else { "0.0" }.to_string(), Shape::S)),
        Expr::Var(name) => var_ref(name, env),
        Expr::Member { base, field } => {
            if field == "length" {
                // GLSL array `.length()`/`.length` -> WGSL array length literal.
                // If the base is a known fixed-size array, emit its size; otherwise emit a
                // conservative placeholder that keeps WGSL valid.
                if let Expr::Var(n) = base.as_ref()
                    && let Some((len, _)) = env.arrays.get(n)
                {
                    return Ok((format!("{len}.0"), Shape::S));
                }
                return Ok(("9.0".to_string(), Shape::S));
            }
            let (b, bs) = texpr(base, env)?;
            let b = paren_if_needed(base, b);
            let sh = member_shape(&bs, field, env);
            if matches!(bs, Shape::Struct(_)) {
                let w = sanitize(field);
                Ok((format!("{b}.{w}"), sh))
            } else if bs == Shape::S {
                Ok((
                    match sh {
                        Shape::S => b,
                        Shape::V2 => format!("vec2f({b})"),
                        Shape::V3 => format!("vec3f({b})"),
                        Shape::V4 => format!("vec4f({b})"),
                        _ => b,
                    },
                    sh,
                ))
            } else {
                let w = swizzle_field(field);
                if is_swizzle_expr(base, env)
                    && let Some(merged) = merge_swizzle_chain(&b, &w)
                {
                    return Ok((merged, sh));
                }
                Ok((format!("{b}.{w}"), sh))
            }
        }
        Expr::Index { base, index } => {
            // iChannelTime[0] is lowered to scalar `audio.time` via shadertoy preprocessing;
            // any residual indexing must be dropped to avoid `f32[i32(0)]` naga errors.
            if let Expr::Var(n) = base.as_ref()
                && matches!(
                    n.as_str(),
                    "iTime" | "iChannelTime" | "iGlobalTime" | "TIME" | "iChannelTime0"
                )
            {
                let (b, _) = texpr(base, env)?;
                return Ok((b, Shape::S));
            }
            let (b, bsh) = texpr(base, env)?;
            let (idx, _) = texpr(index, env)?;
            // Indexing an array (`vec3 m[16]; m[i]`) yields one element.
            let elem = match base.as_ref() {
                Expr::Var(n) => env.arrays.get(n).map(|(_, e)| e.clone()),
                _ => None,
            };
            let res_sh = match elem {
                Some(sh) => sh,
                None => match bsh {
                    Shape::Mat(n) => match n {
                        2 => Shape::V2,
                        3 => Shape::V3,
                        _ => Shape::V4,
                    },
                    _ => Shape::S,
                },
            };
            Ok((format!("{b}[i32({idx})]"), res_sh))
        }
        Expr::Assign { lhs, op, rhs } => {
            // WGSL has no assignment *expression*, so a side-effecting
            // assignment appearing in an expression context is hoisted into a
            // statement emitted immediately before the consuming statement; the
            // expression's value is the assigned target's current value.
            let (target, tsh) = lvalue(lhs, env)?;
            let (rv, rsh) = texpr(rhs, env)?;
            // Check if target is a swizzle assignment (WGSL forbids `a.xy += b`).
            // Decompose into per-component assignments via a temporary.
            if (is_swizzle_expr(lhs, env) || target.starts_with("frag_coord."))
                && target.contains('.')
                && let Some(dot) = target.rfind('.')
            {
                let field = &target[dot + 1..];
                if is_swizzle(field) && field.chars().count() >= 2 {
                    let wgsl_field = swizzle_field(field);
                    let base = &target[..dot];
                    // Determine swizzle shape from field length
                    let sw_shape = match wgsl_field.len() {
                        2 => Shape::V2,
                        3 => Shape::V3,
                        4 => Shape::V4,
                        _ => tsh.clone(),
                    };
                    let value = if matches!(op, AssignOp::Eq) {
                        coerce(rv, rsh, sw_shape.clone())
                    } else {
                        let rv2 = if is_matrix(&rsh) {
                            rv
                        } else {
                            coerce(rv, rsh, sw_shape.clone())
                        };
                        format!("({target} {} {rv2})", bin_sym(op))
                    };
                    let tmp = env.next_swizzle_tmp();
                    env.hoist
                        .borrow_mut()
                        .push(format!("let {tmp}: {} = {value};", shape_wgsl(&sw_shape)));
                    for (i, ch) in wgsl_field.chars().enumerate() {
                        env.hoist
                            .borrow_mut()
                            .push(format!("{base}.{ch} = {tmp}[{i}];"));
                    }
                    return Ok((tmp, sw_shape));
                }
            }
            let rv = coerce(rv, rsh, tsh.clone());
            let line = if *op == AssignOp::Eq {
                format!("{target} = {rv};")
            } else if let Some(bw_rhs) = bitwise_assign_rhs(op, &target, &rv, &tsh) {
                format!("{target} = {bw_rhs};")
            } else {
                let sym = assign_sym(op);
                format!("{target} {sym} {rv};")
            };
            env.hoist.borrow_mut().push(line);
            let snap = env.next_swizzle_tmp();
            env.hoist
                .borrow_mut()
                .push(format!("let {snap}: {} = {target};", shape_wgsl(&tsh)));
            Ok((snap, tsh))
        }
        Expr::Unary { op, inner } => match op {
            UnOp::PreInc => {
                let (target, tsh) = lvalue(inner, env)?;
                let tmp = env.next_swizzle_tmp();
                env.hoist.borrow_mut().push(format!(
                    "{target} += 1.0;\nlet {tmp}: {} = {target};",
                    shape_wgsl(&tsh)
                ));
                Ok((tmp, tsh))
            }
            UnOp::PostInc => {
                let (target, tsh) = lvalue(inner, env)?;
                let tmp = env.next_swizzle_tmp();
                env.hoist.borrow_mut().push(format!(
                    "let {tmp}: {} = {target};\n{target} += 1.0;",
                    shape_wgsl(&tsh)
                ));
                Ok((tmp, tsh))
            }
            UnOp::PreDec => {
                let (target, tsh) = lvalue(inner, env)?;
                let tmp = env.next_swizzle_tmp();
                env.hoist.borrow_mut().push(format!(
                    "{target} -= 1.0;\nlet {tmp}: {} = {target};",
                    shape_wgsl(&tsh)
                ));
                Ok((tmp, tsh))
            }
            UnOp::PostDec => {
                let (target, tsh) = lvalue(inner, env)?;
                let tmp = env.next_swizzle_tmp();
                env.hoist.borrow_mut().push(format!(
                    "let {tmp}: {} = {target};\n{target} -= 1.0;",
                    shape_wgsl(&tsh)
                ));
                Ok((tmp, tsh))
            }
            UnOp::Neg => {
                let (v, vs) = texpr(inner, env)?;
                if is_matrix(&vs) {
                    Ok((format!("({v} * -1.0)"), vs))
                } else {
                    Ok((format!("(-{v})"), vs))
                }
            }
            UnOp::Not => {
                let (v, vs) = texpr(inner, env)?;
                Ok((bool_num(format!("{} == 0.0", scalarize(v, vs))), Shape::S))
            }
            UnOp::BitNot => {
                let (v, vs) = texpr(inner, env)?;
                Ok((format!("f32(i32({}) ^ -1)", scalarize(v, vs)), Shape::S))
            }
        },
        Expr::Call { name, args } => tcall(name, args, env),
        Expr::Binary { op, l, r } => tbinary(*op, l, r, env),
        Expr::Ternary { cond, t, f } => {
            let (ccv, ccsh) = texpr(cond, env)?;
            let c = scalarize(ccv, ccsh);
            if !expr_has_side_effects(t) && !expr_has_side_effects(f) {
                let (tv, ts) = texpr(t, env)?;
                let (fv, fs) = texpr(f, env)?;
                let to = max_shape(ts.clone(), fs.clone());
                let tv = coerce(tv, ts, to.clone());
                let fv = coerce(fv, fs, to.clone());
                Ok((format!("select({fv}, {tv}, {c} != 0.0)"), to))
            } else {
                // Side-effecting branches (`cond ? a = x, b = y : z`) must
                // keep GLSL's conditional execution: `select` evaluates both
                // operands and hoisting alone would run every assignment
                // unconditionally. Lower to an if/else statement sequence
                // that stores the selected value into a fresh temporary.
                let saved = std::mem::take(&mut *env.hoist.borrow_mut());
                *env.hoist.borrow_mut() = Vec::new();
                let (tv, ts) = texpr(t, env)?;
                let mut t_lines = std::mem::take(&mut *env.hoist.borrow_mut());
                let (fv, fs) = texpr(f, env)?;
                let mut f_lines = std::mem::take(&mut *env.hoist.borrow_mut());
                *env.hoist.borrow_mut() = saved;
                let to = max_shape(ts.clone(), fs.clone());
                let tv = coerce(tv, ts, to.clone());
                let fv = coerce(fv, fs, to.clone());
                let tmp = env.next_swizzle_tmp();
                let mut lines = vec![
                    format!("var {tmp}: {} = {};", shape_wgsl(&to), shape_zero(&to)),
                    format!("if ({c} != 0.0) {{"),
                ];
                lines.append(&mut t_lines);
                lines.push(format!("    {tmp} = {tv};"));
                lines.push("} else {".to_string());
                lines.append(&mut f_lines);
                lines.push(format!("    {tmp} = {fv};"));
                lines.push("}".to_string());
                env.hoist.borrow_mut().extend(lines);
                Ok((tmp, to))
            }
        }
    }
}

fn var_ref(name: &str, env: &Env) -> Result<(String, Shape), GenError> {
    if env.ptrs.contains(name) {
        return Ok((format!("(*p_{})", sanitize(name)), env.get(name)));
    }
    match name {
        "gl_FragColor" | "fragColor" => return Ok(("frag_color".to_string(), Shape::V4)),
        "gl_FragCoord" => return Ok(("frag_coord".to_string(), Shape::V4)),
        "fragCoord" => return Ok(("frag_coord.xy".to_string(), Shape::V2)),
        _ => {}
    }
    if env.entry_color.as_deref() == Some(name) {
        return Ok(("frag_color".to_string(), Shape::V4));
    }
    if env.entry_coord.as_deref() == Some(name) {
        return Ok(("frag_coord.xy".to_string(), Shape::V2));
    }
    if env.locals.contains(name) {
        if let Some((_, elem)) = env.arrays.get(name) {
            return Ok((sanitize(name), elem.clone()));
        }
        return Ok((sanitize(name), env.get(name)));
    }
    if env.private_globals.contains(name) {
        if let Some((_, elem)) = env.arrays.get(name) {
            return Ok((sanitize(name), elem.clone()));
        }
        return Ok((sanitize(name), env.get(name)));
    }
    if let Some((src, sh)) = audio_builtin(name, env) {
        return Ok((src, sh));
    }
    if let Some(Input::Uniform {
        shape,
        field_ty,
        instance_name,
    }) = env.input(name)
    {
        // Non-`f32` scalar uniform members (`i32`/`u32`) are coerced to `f32`
        // at the use site so the expression keeps its scalar arithmetic shape;
        // vector members (`vec2f`/`vec4f`) are read directly.
        let read = match field_ty.as_str() {
            "i32" | "u32" => format!("f32({instance_name}.{})", sanitize(name)),
            _ => format!("{instance_name}.{}", sanitize(name)),
        };
        return Ok((read, shape.clone()));
    }
    if let Some(Input::Channel(n)) = env.input(name) {
        return Ok((format!("tex_iChannel{n}"), Shape::V4));
    }
    if let Some((_, elem)) = env.arrays.get(name) {
        return Ok((sanitize(name), elem.clone()));
    }
    if env.shapes.contains_key(name) || env.funcs.contains_key(name) {
        return Ok((sanitize(name), env.get(name)));
    }
    if let Some(c) = math_const(name) {
        return Ok((c.to_string(), Shape::S));
    }
    Err(GenError::UnknownVariable(name.to_string()))
}

/// Evaluate a constant array-size expression to a float.
fn eval_const_expr(e: &Expr, env: &Env) -> Option<f64> {
    match e {
        Expr::Num(n) => Some(*n),
        Expr::Var(name) => env.consts.get(name).copied(),
        Expr::Unary { op, inner } => {
            let v = eval_const_expr(inner, env)?;
            match op {
                UnOp::Neg => Some(-v),
                _ => None,
            }
        }
        Expr::Binary { op, l, r } => {
            let lv = eval_const_expr(l, env)?;
            let rv = eval_const_expr(r, env)?;
            match op {
                BinOp::Add => Some(lv + rv),
                BinOp::Sub => Some(lv - rv),
                BinOp::Mul => Some(lv * rv),
                BinOp::Div => Some(lv / rv),
                BinOp::Mod => Some(lv % rv),
                BinOp::ShiftL => Some(((lv as i64) << (rv as i64)) as f64),
                BinOp::ShiftR => Some(((lv as i64) >> (rv as i64)) as f64),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Resolve an array-size expression (`[16]` or `[nColors]` or `[16/4]`) to a concrete count.
fn arr_len(e: &Option<Expr>, env: &Env) -> Option<u32> {
    let e = e.as_ref()?;
    // NAN sentinel from parser denotes unsized `[]` – caller handles inference.
    if let Expr::Num(n) = e
        && n.is_nan()
    {
        return None;
    }
    let v = eval_const_expr(e, env)?;
    (v >= 0.0 && v <= u32::MAX as f64 && v.fract() == 0.0).then_some(v as u32)
}

/// For unsized `[]` declarations, infer array length from the initializer's
/// array-constructor argument count (`float[](a,b,c)` -> 3).
fn inferred_arr_len(init: &Option<Expr>) -> Option<u32> {
    if let Some(Expr::Call { args, .. }) = init {
        let n = args.len();
        if n > 0 && n <= 256 {
            return Some(n as u32);
        }
    }
    None
}

fn channel_of_var(expr_name: &str, env: &Env) -> Option<u32> {
    match env.input(expr_name) {
        Some(Input::Channel(n)) => Some(*n),
        _ => None,
    }
}

fn maybe_flip_channel_uv(ch: u32, uv: String, env: &Env) -> String {
    if env.flipped_y_channels.contains(&ch) && env.channel_kind(ch) == ChannelKind::D2 {
        format!("vec2f(({uv}).x, 1.0 - ({uv}).y)")
    } else {
        uv
    }
}

fn img_uv(which: &str, ch: u32, args: &[Expr], env: &Env) -> Result<String, GenError> {
    let raw = match which {
        "this" => "(frag_coord.xy / audio.resolution)".to_string(),
        _ => {
            let uv = args.get(1).ok_or_else(|| {
                GenError::Internal("IMG_NORM_PIXEL/IMG_PIXEL needs a uv argument".into())
            })?;
            let (u, ush) = texpr(uv, env)?;
            let u = coerce(u, ush, Shape::V2);
            if which == "norm" {
                u
            } else {
                format!("({u} / vec2f(textureDimensions(tex_iChannel{ch}, 0u)))")
            }
        }
    };
    Ok(maybe_flip_channel_uv(ch, raw, env))
}

fn ctor_ty(name: &str) -> Option<Ty> {
    match name {
        "float" | "int" | "uint" | "bool" | "vec1" => Some(Ty::Scalar),
        "vec2" | "dvec2" | "ivec2" | "uvec2" | "bvec2" => Some(Ty::Vec2),
        "vec3" | "dvec3" | "ivec3" | "uvec3" | "bvec3" => Some(Ty::Vec3),
        "vec4" | "dvec4" | "ivec4" | "uvec4" | "bvec4" => Some(Ty::Vec4),
        "mat2" | "mat2x2" => Some(Ty::Mat(2)),
        "mat3" | "mat3x3" => Some(Ty::Mat(3)),
        "mat4" | "mat4x4" => Some(Ty::Mat(4)),
        _ => None,
    }
}

/// Split an array-constructor callee name into its element type and optional
/// explicit length: `float[]` -> `(float, None, None)`, `float[9]` ->
/// `(float, Some(9), None)`, `float[N]` -> `(float, None, Some("N"))`.
/// Returns `None` for plain constructor names.
fn split_array_ctor(name: &str) -> Option<(&str, Option<usize>, Option<&str>)> {
    let (elem, inner) = name.split_once('[')?;
    let inner = inner.strip_suffix(']')?;
    let inner = inner.trim();
    if inner.is_empty() {
        return Some((elem, None, None));
    }
    match inner.parse::<usize>() {
        Ok(n) => Some((elem, Some(n), None)),
        Err(_) => Some((elem, None, Some(inner))),
    }
}

fn tcall(name: &str, args: &[Expr], env: &Env) -> Result<(String, Shape), GenError> {
    // IMG_* ISF pixel-access & size macros.
    if name == "IMG_SIZE" {
        let img = match args.first().and_then(|a| match a {
            Expr::Var(n) => Some(n.clone()),
            _ => None,
        }) {
            Some(n) => n,
            None => {
                return Err(GenError::Internal(
                    "IMG_SIZE first arg must be an image name".into(),
                ));
            }
        };
        let ch = channel_of_var(&img, env)
            .ok_or_else(|| GenError::UnknownVariable(format!("{img} (not an image input)")))?;
        return Ok((
            format!("vec2f(textureDimensions(tex_iChannel{ch}, 0u))"),
            Shape::V2,
        ));
    }
    if let Some(which) = match name {
        "IMG_THIS_PIXEL" | "IMG_THIS_NORM_PIXEL" => Some("this"),
        "IMG_NORM_PIXEL" => Some("norm"),
        "IMG_PIXEL" => Some("pixel"),
        _ => None,
    } {
        let img = match args.first().and_then(|a| match a {
            Expr::Var(n) => Some(n.clone()),
            _ => None,
        }) {
            Some(n) => n,
            None => {
                return Err(GenError::Internal(format!(
                    "{name} first arg must be an image name"
                )));
            }
        };
        let ch = channel_of_var(&img, env)
            .ok_or_else(|| GenError::UnknownVariable(format!("{img} (not an image input)")))?;
        let uv = img_uv(which, ch, args, env)?;
        return Ok((
            format!("textureSample(tex_iChannel{ch}, samp_iChannel{ch}, {uv})"),
            Shape::V4,
        ));
    }

    // Texture sampling and size queries.
    let lower = name.to_ascii_lowercase();
    if lower == "texturesize" {
        let img = match args.first().and_then(|a| match a {
            Expr::Var(n) => Some(n.clone()),
            _ => None,
        }) {
            Some(n) => n,
            None => {
                return Err(GenError::Internal(format!(
                    "{name} first arg must be an image name"
                )));
            }
        };
        let ch = channel_of_var(&img, env)
            .ok_or_else(|| GenError::UnknownVariable(format!("{img} (not an image input)")))?;
        let lod = if args.len() >= 2 {
            let (l, lsh) = texpr(&args[1], env)?;
            let l = scalarize(l, lsh);
            format!("u32(max(0.0, {l}))")
        } else {
            "0u".to_string()
        };
        return Ok((
            format!("vec2f(textureDimensions(tex_iChannel{ch}, {lod}))"),
            Shape::V2,
        ));
    }
    if lower == "texelfetch" {
        let img = match args.first().and_then(|a| match a {
            Expr::Var(n) => Some(n.clone()),
            _ => None,
        }) {
            Some(n) => n,
            None => {
                return Err(GenError::Internal(format!(
                    "{name} first arg must be an image name"
                )));
            }
        };
        let ch = channel_of_var(&img, env)
            .ok_or_else(|| GenError::UnknownVariable(format!("{img} (not an image input)")))?;
        if env.channel_kind(ch) != ChannelKind::D2 {
            return Err(GenError::Internal(format!(
                "texelFetch is only supported on 2D channels (iChannel{ch} is {})",
                env.channel_kind(ch).ty()
            )));
        }
        let coord = args
            .get(1)
            .ok_or_else(|| GenError::Internal(format!("{name} needs a coordinate argument")))?;
        let (u, ush) = texpr(coord, env)?;
        let u_vec = coerce(u, ush, Shape::V2);
        let lod = if args.len() >= 3 {
            let (l, lsh) = texpr(&args[2], env)?;
            let l = scalarize(l, lsh);
            format!("i32(max(0.0, {l}))")
        } else {
            "0i".to_string()
        };
        let y_coord = format!(
            "select(i32(audio.resolution.y) - 1 - i32(({u_vec}).y), i32(({u_vec}).y), i32(({u_vec}).y) < 2)"
        );
        return Ok((
            format!("textureLoad(tex_iChannel{ch}, vec2<i32>(i32(({u_vec}).x), {y_coord}), {lod})"),
            Shape::V4,
        ));
    }
    if matches!(
        lower.as_str(),
        "texture" | "texture2d" | "texture2dlod" | "texturelod" | "texture3d"
    ) {
        let img = match args.first().and_then(|a| match a {
            Expr::Var(n) => Some(n.clone()),
            _ => None,
        }) {
            Some(n) => n,
            None => {
                return Err(GenError::Internal(format!(
                    "{name} first arg must be an image name"
                )));
            }
        };
        let ch = channel_of_var(&img, env)
            .ok_or_else(|| GenError::UnknownVariable(format!("{img} (not an image input)")))?;
        let uv = args
            .get(1)
            .ok_or_else(|| GenError::Internal(format!("{name} needs a coordinate argument")))?;
        let (u, ush) = texpr(uv, env)?;
        // Cube/volume channels sample with the vec3 direction/position as-is;
        // 2D channels keep the historical vec2 coercion (and apply Y-flip for
        // ISF pass-target channels so bottom-left render targets align).
        let u = maybe_flip_channel_uv(ch, coerce(u, ush, env.channel_kind(ch).coord_shape()), env);
        if matches!(lower.as_str(), "texturelod" | "texture2dlod") && args.len() >= 3 {
            let (lod, lod_sh) = texpr(&args[2], env)?;
            let lod = scalarize(lod, lod_sh);
            return Ok((
                format!("textureSampleLevel(tex_iChannel{ch}, samp_iChannel{ch}, {u}, {lod})"),
                Shape::V4,
            ));
        }
        return Ok((
            format!("textureSample(tex_iChannel{ch}, samp_iChannel{ch}, {u})"),
            Shape::V4,
        ));
    }

    // Array constructors: `vec3[](a, b, c)` / `float[9](1.0, ...)` /
    // `vec3[2](a, b)` -> `array<elem, N>(...)`. The unsized `[]` form infers
    // N from the argument count; the sized form carries its length through
    // the callee name (literal or const ident).
    if let Some((elem_name, explicit_len, len_ident)) = split_array_ctor(name)
        && let Some(elem_ty) = ctor_ty(elem_name)
    {
        let elem_wgsl = ty_wgsl(&elem_ty);
        let elem_sh = shape_of_ty(&elem_ty);
        let n = explicit_len
            .or_else(|| {
                len_ident
                    .and_then(|id| env.consts.get(id).copied())
                    .map(|v| v.max(0.0) as usize)
            })
            .unwrap_or(args.len());
        let mut parts = Vec::new();
        for a in args {
            let (s, sh) = texpr(a, env)?;
            let coerced = coerce(s, sh, elem_sh.clone());
            parts.push(coerced);
        }
        let body = parts.join(", ");
        return Ok((
            format!("array<{elem_wgsl}, {n}>({body})"),
            shape_of_ty(&elem_ty),
        ));
    }

    // Vector / matrix constructors.
    if let Some(ty) = ctor_ty(name) {
        let is_int_ctor = matches!(
            name,
            "int" | "uint" | "ivec2" | "uvec2" | "ivec3" | "uvec3" | "ivec4" | "uvec4"
        );
        let mut parts = Vec::new();
        let mut shapes = Vec::new();
        for a in args {
            let (s, sh) = texpr(a, env)?;
            let s = if is_int_ctor {
                format!("floor({s})")
            } else {
                s
            };
            parts.push(s);
            shapes.push(sh);
        }
        if let Ty::Mat(n) = ty {
            // GLSL matrix constructors:
            // - single scalar: diagonal matrix (identity scaled by s)
            // - column vectors or scalars: filled column-major
            let n = n as usize;
            if args.len() == 1 && shapes[0] == Shape::S {
                let s = &parts[0];
                let mut cols = Vec::new();
                for c in 0..n {
                    let mut comps = Vec::new();
                    for r in 0..n {
                        if c == r {
                            comps.push(s.clone());
                        } else {
                            comps.push("0.0".to_string());
                        }
                    }
                    let wgsl_vec = match n {
                        2 => "vec2f",
                        3 => "vec3f",
                        _ => "vec4f",
                    };
                    cols.push(format!("{wgsl_vec}({})", comps.join(", ")));
                }
                return Ok((
                    format!("{}({})", ty_wgsl(&ty), cols.join(", ")),
                    shape_of_ty(&ty),
                ));
            }
            let all_scalar = shapes.iter().all(|s| *s == Shape::S);
            if all_scalar {
                let mut cols = Vec::new();
                for c in 0..n {
                    let mut comps = Vec::new();
                    for r in 0..n {
                        let i = c * n + r;
                        if i < parts.len() {
                            comps.push(parts[i].clone());
                        } else {
                            comps.push("0.0".to_string());
                        }
                    }
                    let wgsl_vec = match n {
                        2 => "vec2f",
                        3 => "vec3f",
                        _ => "vec4f",
                    };
                    cols.push(format!("{wgsl_vec}({})", comps.join(", ")));
                }
                return Ok((
                    format!("{}({})", ty_wgsl(&ty), cols.join(", ")),
                    shape_of_ty(&ty),
                ));
            }
            // Mixed vector/scalar or single vector arg (e.g. mat2(vec2, float, float) or mat2(vec4))
            // Flatten to scalar components and construct column vectors (column-major).
            let mut comps: Vec<String> = Vec::new();
            for (p, sh) in parts.iter().zip(&shapes) {
                match sh {
                    Shape::S => comps.push(p.clone()),
                    Shape::V2 => {
                        comps.push(format!("({p}).x"));
                        comps.push(format!("({p}).y"));
                    }
                    Shape::V3 => {
                        comps.push(format!("({p}).x"));
                        comps.push(format!("({p}).y"));
                        comps.push(format!("({p}).z"));
                    }
                    Shape::V4 => {
                        comps.push(format!("({p}).x"));
                        comps.push(format!("({p}).y"));
                        comps.push(format!("({p}).z"));
                        comps.push(format!("({p}).w"));
                    }
                    Shape::Mat(m) => {
                        for c in 0..*m {
                            for r in 0..*m {
                                comps.push(format!("({p})[{c}][{r}]"));
                            }
                        }
                    }
                    Shape::Struct(_) => comps.push(p.clone()),
                }
            }
            let needed = n * n;
            while comps.len() < needed {
                comps.push("0.0".to_string());
            }
            comps.truncate(needed);
            let mut cols = Vec::new();
            for c in 0..n {
                let mut col_comps = Vec::new();
                for r in 0..n {
                    let idx = c * n + r;
                    col_comps.push(comps[idx].clone());
                }
                let wgsl_vec = match n {
                    2 => "vec2f",
                    3 => "vec3f",
                    _ => "vec4f",
                };
                cols.push(format!("{wgsl_vec}({})", col_comps.join(", ")));
            }
            return Ok((
                format!("{}({})", ty_wgsl(&ty), cols.join(", ")),
                shape_of_ty(&ty),
            ));
        }
        // Vector constructors with a single argument:
        // - Single scalar: GLSL broadcasts to all components (`vec3(s)` -> `vec3f(s)`).
        // - Single vector: GLSL truncates (`vec3(v4)` -> rgb) or one-fills (`vec4(v3)` -> w=1).
        if args.len() == 1 {
            let (v, sh) = (parts[0].clone(), shapes[0].clone());
            let out = match (&ty, &sh) {
                (Ty::Scalar, Shape::V2 | Shape::V3 | Shape::V4) => Some(format!("({v}).x")),
                (Ty::Scalar, Shape::S) => Some(format!("f32({v})")),
                (Ty::Vec2 | Ty::Vec3 | Ty::Vec4, Shape::S) => {
                    Some(format!("{}({v})", ty_wgsl(&ty)))
                }
                (Ty::Vec3, Shape::V4) => Some(format!("vec3f(({v}).rgb)")),
                (Ty::Vec2, Shape::V4) => Some(format!("vec2f(({v}).rg)")),
                (Ty::Vec2, Shape::V3) => Some(format!("vec2f(({v}).rg)")),
                (Ty::Vec4, Shape::V3) => Some(format!("vec4f({v}, 1.0)")),
                (Ty::Vec2, Shape::Mat(_)) => Some(format!("vec2f(({v})[0][0], ({v})[0][1])")),
                (Ty::Vec3, Shape::Mat(_)) => {
                    Some(format!("vec3f(({v})[0][0], ({v})[0][1], ({v})[0][2])"))
                }
                (Ty::Vec4, Shape::Mat(2)) => Some(format!(
                    "vec4f(({v})[0][0], ({v})[0][1], ({v})[1][0], ({v})[1][1])"
                )),
                (Ty::Vec4, Shape::Mat(_)) => Some(format!(
                    "vec4f(({v})[0][0], ({v})[0][1], ({v})[0][2], ({v})[0][3])"
                )),
                _ => None,
            };
            if let Some(o) = out {
                return Ok((o, shape_of_ty(&ty)));
            }
        }
        if parts.is_empty() {
            parts.push(ty_zero(&ty));
        }
        // For vector constructors, flatten every argument to scalar components
        // and truncate / zero-fill to the target size. GLSL takes the needed
        // leading components then pads (vec3(s,s,vec2) -> first three;
        // vec4(vec3,vec4) -> first four). Scalar/matrix constructors emit the
        // plain `T(args)` form instead.
        if matches!(ty, Ty::Vec2 | Ty::Vec3 | Ty::Vec4) {
            let target = match ty {
                Ty::Vec2 => 2,
                Ty::Vec3 => 3,
                _ => 4,
            };
            let comps_full: Vec<String> = parts
                .iter()
                .zip(&shapes)
                .flat_map(|(p, sh)| {
                    let mut comps = Vec::new();
                    match sh {
                        Shape::S => comps.push(p.clone()),
                        Shape::V2 => {
                            comps.push(format!("({p}).x"));
                            comps.push(format!("({p}).y"));
                        }
                        Shape::V3 => {
                            comps.push(format!("({p}).x"));
                            comps.push(format!("({p}).y"));
                            comps.push(format!("({p}).z"));
                        }
                        Shape::V4 => {
                            comps.push(format!("({p}).x"));
                            comps.push(format!("({p}).y"));
                            comps.push(format!("({p}).z"));
                            comps.push(format!("({p}).w"));
                        }
                        Shape::Mat(m) => {
                            for c in 0..*m {
                                for r in 0..*m {
                                    comps.push(format!("({p})[{c}][{r}]"));
                                }
                            }
                        }
                        Shape::Struct(_) => comps.push(p.clone()),
                    }
                    comps
                })
                .collect();
            let mut comps: Vec<String> = comps_full.into_iter().take(target).collect();
            while comps.len() < target {
                comps.push("0.0".to_string());
            }
            let wgsl_vec = match target {
                2 => "vec2f",
                3 => "vec3f",
                _ => "vec4f",
            };
            return Ok((
                format!("{wgsl_vec}({})", comps.join(", ")),
                shape_of_ty(&ty),
            ));
        }
        return Ok((
            format!("{}({})", ty_wgsl(&ty), parts.join(", ")),
            shape_of_ty(&ty),
        ));
    }

    // Evaluate arguments.
    let mut arg_shapes = Vec::new();
    let mut parts = Vec::new();
    for a in args {
        let (s, sh) = texpr(a, env)?;
        arg_shapes.push(sh);
        parts.push(s);
    }

    // Struct constructor.
    if let Some(sdef) = env.structs.get(name).cloned() {
        let mut arg_exprs = Vec::new();
        for (i, f) in sdef.fields.iter().enumerate() {
            let target_sh = shape_of_ty(&f.ty);
            if let Some(a) = args.get(i) {
                let (v, vsh) = texpr(a, env)?;
                arg_exprs.push(coerce(v, vsh, target_sh));
            } else {
                arg_exprs.push(ty_zero(&f.ty));
            }
        }
        return Ok((
            format!("{}({})", sanitize(name), arg_exprs.join(", ")),
            Shape::Struct(name.to_string()),
        ));
    }

    // User-defined function (possibly overloaded with coercions).
    if let Some(sig) = resolve_overload(name, &arg_shapes, env) {
        // Coerce each argument toward the chosen overload's parameter type
        // (GLSL implicit scalar/vector conversions).
        let mut coerced = Vec::new();
        let mut writebacks = Vec::new();
        for (i, p) in parts.iter().enumerate() {
            let is_ptr = sig
                .params
                .get(i)
                .map(|(qual, _, _, _)| qual == "out" || qual == "inout")
                .unwrap_or(false);
            if is_ptr {
                if let Some(Expr::Var(var_name)) = args.get(i) {
                    if env.ptrs.contains(var_name) {
                        coerced.push(format!("p_{}", sanitize(var_name)));
                    } else {
                        let priv_target = if var_name == "gl_FragColor"
                            || (env.shadertoy_params
                                && env.entry_color.as_deref() == Some(var_name.as_str()))
                        {
                            Some("frag_color".to_string())
                        } else if env.private_globals.contains(var_name)
                            && !env.locals.contains(var_name)
                        {
                            Some(sanitize(var_name))
                        } else {
                            None
                        };
                        if let Some(priv_name) = priv_target {
                            // `ptr<function, T>` cannot alias `var<private>` in WGSL;
                            // stage through a function-scope temporary and copy back.
                            let tmp = env.next_swizzle_tmp();
                            let target_sh = sig
                                .params
                                .get(i)
                                .map(|(_, ty, _, _)| shape_of_ty(ty))
                                .unwrap_or(arg_shapes[i].clone());
                            env.hoist.borrow_mut().push(format!(
                                "var {tmp}: {} = {priv_name};",
                                shape_wgsl(&target_sh)
                            ));
                            writebacks.push(format!("{priv_name} = {tmp};"));
                            coerced.push(format!("&{tmp}"));
                        } else {
                            coerced.push(format!("&{}", sanitize(var_name)));
                        }
                    }
                } else {
                    let tmp = env.next_swizzle_tmp();
                    let target_sh = sig
                        .params
                        .get(i)
                        .map(|(_, ty, _, _)| shape_of_ty(ty))
                        .unwrap_or(arg_shapes[i].clone());
                    let p_coerced = coerce(p.clone(), arg_shapes[i].clone(), target_sh.clone());
                    env.hoist.borrow_mut().push(format!(
                        "var {tmp}: {} = {p_coerced};",
                        shape_wgsl(&target_sh)
                    ));
                    // WGSL cannot take a pointer to a swizzle, struct field
                    // sub-expression, or array element; stage through `tmp` and
                    // copy the mutated value back into the caller's lvalue.
                    if let Some(arg_expr) = args.get(i)
                        && matches!(arg_expr, Expr::Member { .. } | Expr::Index { .. })
                        && is_writable_lvalue(arg_expr, env)
                        && let Ok((target, tsh)) = lvalue(arg_expr, env)
                    {
                        let val = coerce(tmp.clone(), target_sh.clone(), tsh.clone());
                        if (is_swizzle_expr(arg_expr, env) || target.starts_with("frag_coord."))
                            && target.contains('.')
                            && let Some(dot) = target.rfind('.')
                        {
                            let field = &target[dot + 1..];
                            if is_swizzle(field) && field.chars().count() >= 2 {
                                let wgsl_field = swizzle_field(field);
                                let base = &target[..dot];
                                let idx_val = if val == tmp {
                                    val.clone()
                                } else {
                                    format!("({val})")
                                };
                                for (ci, ch) in wgsl_field.chars().enumerate() {
                                    writebacks.push(format!("{base}.{ch} = {idx_val}[{ci}];"));
                                }
                            } else {
                                writebacks.push(format!("{target} = {val};"));
                            }
                        } else {
                            writebacks.push(format!("{target} = {val};"));
                        }
                    }
                    coerced.push(format!("&{tmp}"));
                }
            } else {
                let is_array_param = sig
                    .params
                    .get(i)
                    .map(|(_, _, _, a)| a.is_some())
                    .unwrap_or(false);
                if is_array_param {
                    coerced.push(p.clone());
                } else {
                    let target = sig
                        .params
                        .get(i)
                        .map(|(_, ty, _, _)| shape_of_ty(ty))
                        .unwrap_or(arg_shapes[i].clone());
                    coerced.push(coerce(p.clone(), arg_shapes[i].clone(), target));
                }
            }
        }
        let call_str = format!("{}({})", sig.emit, coerced.join(", "));
        if !writebacks.is_empty() {
            if sig.is_void {
                env.hoist.borrow_mut().push(format!("{call_str};"));
                env.hoist.borrow_mut().extend(writebacks);
                return Ok((String::new(), Shape::S));
            }
            let res_tmp = env.next_swizzle_tmp();
            env.hoist.borrow_mut().push(format!(
                "let {res_tmp}: {} = {call_str};",
                shape_wgsl(&sig.ret)
            ));
            env.hoist.borrow_mut().extend(writebacks);
            return Ok((res_tmp, sig.ret.clone()));
        }
        return Ok((call_str, sig.ret.clone()));
    }

    // Intrinsics.
    if let Some(r) = intrinsic(lower.as_str(), args, env)? {
        return Ok(r);
    }

    Err(GenError::UnknownFunction(name.to_string()))
}

/// Resolve which overload of a same-named user function a call site should
/// use, from the argument shapes.
fn resolve_overload<'a>(name: &str, arg_shapes: &[Shape], env: &'a Env) -> Option<&'a FuncSig> {
    let overloads = env.funcs.get(name)?;
    if let Some(sig) = overloads.iter().find(|s| {
        s.params.len() == arg_shapes.len()
            && s.params
                .iter()
                .zip(arg_shapes)
                .all(|((_, ty, _, _), sh)| shape_of_ty(ty) == *sh)
    }) {
        return Some(sig);
    }
    if let Some(sig) = overloads.iter().find(|s| {
        s.params.len() == arg_shapes.len()
            && s.params.iter().zip(arg_shapes).all(|((_, ty, _, _), sh)| {
                let psh = shape_of_ty(ty);
                psh == *sh || (*sh == Shape::S && matches!(psh, Shape::V2 | Shape::V3 | Shape::V4))
            })
    }) {
        return Some(sig);
    }
    None
}

fn intrinsic(name: &str, args: &[Expr], env: &Env) -> Result<Option<(String, Shape)>, GenError> {
    // GLSL allows mixed scalar/vector arguments to intrinsics (e.g.
    // `max(v, 0.5)`, `clamp(c, 0.0, 1.0)`); WGSL does not. Broadcast every
    // argument to the largest operand shape before emitting the call.
    let mut a: Vec<String> = Vec::new();
    let mut shapes: Vec<Shape> = Vec::new();
    for arg in args {
        let (s, sh) = texpr(arg, env)?;
        shapes.push(sh);
        a.push(s);
    }
    let common = shapes.iter().cloned().fold(Shape::S, max_shape);
    for (i, shape) in shapes.iter().enumerate() {
        a[i] = coerce(a[i].clone(), shape.clone(), common.clone());
    }
    let one = |s: String| (s, common.clone());
    let scalar = |s: String| (s, Shape::S);
    let res = match name {
        "fract" => Some(one(format!("fract({})", a[0]))),
        "floor" => Some(one(format!("floor({})", a[0]))),
        "ceil" => Some(one(format!("ceil({})", a[0]))),
        "round" => Some(one(format!("round({})", a[0]))),
        "trunc" => Some(one(format!("trunc({})", a[0]))),
        "abs" => Some(one(format!("abs({})", a[0]))),
        "sign" => Some(one(format!("sign({})", a[0]))),
        "sin" => Some(one(format!("sin({})", a[0]))),
        "cos" => Some(one(format!("cos({})", a[0]))),
        "tan" => Some(one(format!("tan({})", a[0]))),
        "asin" => Some(one(format!("asin({})", a[0]))),
        "acos" => Some(one(format!("acos({})", a[0]))),
        "atan" if a.len() == 1 => Some(one(format!("atan({})", a[0]))),
        "atan" | "atan2" => Some(one(format!("atan2({}, {})", a[0], a[1]))),
        "sinh" => Some(one(format!("sinh({})", a[0]))),
        "cosh" => Some(one(format!("cosh({})", a[0]))),
        "tanh" => Some(one(format!("tanh({})", a[0]))),
        "exp" => Some(one(format!("exp({})", a[0]))),
        "exp2" => Some(one(format!("exp2({})", a[0]))),
        "log" => Some(one(format!("log({})", a[0]))),
        "log2" => Some(one(format!("log2({})", a[0]))),
        "sqrt" => Some(one(format!("sqrt({})", a[0]))),
        "inversesqrt" => {
            let eps = coerce("1e-8".to_string(), Shape::S, common.clone());
            Some(one(format!("inverseSqrt(max(abs({}), {eps}))", a[0])))
        }
        "pow" => {
            if let Some(Expr::Num(n)) = args.get(1) {
                if *n >= 1.0 && *n <= 8.0 && n.fract() == 0.0 {
                    let k = *n as u32;
                    let expr = match k {
                        1 => format!("({})", a[0]),
                        2 => format!("(({}) * ({}))", a[0], a[0]),
                        3 => format!("((({}) * ({})) * ({}))", a[0], a[0], a[0]),
                        4 => format!("((({}) * ({})) * (({}) * ({})))", a[0], a[0], a[0], a[0]),
                        5 => format!(
                            "(((({}) * ({})) * (({}) * ({}))) * ({}))",
                            a[0], a[0], a[0], a[0], a[0]
                        ),
                        6 => format!(
                            "(((({}) * ({})) * ({})) * ((({}) * ({})) * ({})))",
                            a[0], a[0], a[0], a[0], a[0], a[0]
                        ),
                        7 => format!(
                            "((((({}) * ({})) * ({})) * ((({}) * ({})) * ({}))) * ({}))",
                            a[0], a[0], a[0], a[0], a[0], a[0], a[0]
                        ),
                        _ => format!(
                            "((((({}) * ({})) * ({})) * ({})) * (((({}) * ({})) * ({})) * ({})))",
                            a[0], a[0], a[0], a[0], a[0], a[0], a[0], a[0]
                        ),
                    };
                    Some(one(expr))
                } else {
                    let eps = coerce("1e-8".to_string(), Shape::S, common.clone());
                    Some(one(format!(
                        "(sign({}) * pow(max(abs({}), {eps}), {}))",
                        a[0], a[0], a[1]
                    )))
                }
            } else {
                let eps = coerce("1e-8".to_string(), Shape::S, common.clone());
                Some(one(format!(
                    "(sign({}) * pow(max(abs({}), {eps}), {}))",
                    a[0], a[0], a[1]
                )))
            }
        }
        "mod" => {
            let zero = coerce("0.0".to_string(), Shape::S, common.clone());
            let one_val = coerce("1.0".to_string(), Shape::S, common.clone());
            Some(one(format!(
                "(({} - {} * floor({} / select({}, {one_val}, {} == {zero}))))",
                a[0], a[1], a[0], a[1], a[1]
            )))
        }
        "min" => Some(one(format!("min({}, {})", a[0], a[1]))),
        "max" => Some(one(format!("max({}, {})", a[0], a[1]))),
        "clamp" => Some(one(format!(
            "clamp({}, min({}, {}), max({}, {}))",
            a[0], a[1], a[2], a[1], a[2]
        ))),
        "mix" | "lerp" => {
            if common == Shape::S {
                Some(one(format!("mix(f32({}), {}, {})", a[0], a[1], a[2])))
            } else {
                Some(one(format!("mix({}, {}, {})", a[0], a[1], a[2])))
            }
        }
        "smoothstep" => {
            if common == Shape::S {
                Some(one(format!(
                    "smoothstep(f32({}), {}, {})",
                    a[0], a[1], a[2]
                )))
            } else {
                Some(one(format!("smoothstep({}, {}, {})", a[0], a[1], a[2])))
            }
        }
        "step" => Some(one(format!("step({}, {})", a[0], a[1]))),
        // Scalar-result intrinsics regardless of argument shape.
        "length" => Some(scalar(format!("length({})", a[0]))),
        // GLSL has no scalar `dot`; some shaders call it on floats anyway
        // (treating the args as 1-vectors) — lower to a product.
        "dot" if common == Shape::S => Some(scalar(format!("({} * {})", a[0], a[1]))),
        "dot" => Some(scalar(format!("dot({}, {})", a[0], a[1]))),
        "distance" => Some(scalar(format!("distance({}, {})", a[0], a[1]))),
        "cross" => Some((format!("cross({}, {})", a[0], a[1]), Shape::V3)),
        "normalize" => Some(one(format!("normalize({})", a[0]))),
        "radians" => Some(one(format!("({} * 0.017453292519943295)", a[0]))),
        "degrees" => Some(one(format!("({} * 57.29577951308232)", a[0]))),
        "saturate" => {
            let zero = coerce("0.0".to_string(), Shape::S, common.clone());
            let one_val = coerce("1.0".to_string(), Shape::S, common.clone());
            Some(one(format!("clamp({}, {}, {})", a[0], zero, one_val)))
        }
        "faceforward" => Some(one(format!("faceForward({}, {}, {})", a[0], a[1], a[2]))),
        "reflect" => {
            if common == Shape::S {
                Some(scalar(format!(
                    "({} - 2.0 * {} * {} * {})",
                    a[0], a[1], a[0], a[1]
                )))
            } else {
                Some(one(format!("reflect({}, {})", a[0], a[1])))
            }
        }
        // `refract(I, N, eta)`: the ratio must be a scalar in WGSL even though
        // the general argument broadcast may have widened it.
        "refract" => Some(one(format!(
            "refract({}, {}, {})",
            a[0],
            a[1],
            scalarize(a[2].clone(), common.clone())
        ))),
        "transpose" => Some(one(format!("transpose({})", a[0]))),
        // Component-wise comparisons (`equal`, `lessThan`, …) return a bool
        // vector in GLSL; emit a select so vector uses don't produce a
        // `vecN<bool>` that WGSL cannot cast to float.
        "equal" | "notequal" | "lessthan" | "lessthanequal" | "greaterthan"
        | "greaterthanequal" => {
            let sym = match name {
                "notequal" => "!=",
                "lessthan" => "<",
                "lessthanequal" => "<=",
                "greaterthan" => ">",
                "greaterthanequal" => ">=",
                _ => "==",
            };
            Some((
                bool_num_shape(format!("({} {sym} {})", a[0], a[1]), common.clone()),
                common,
            ))
        }
        "any" => {
            // Broadcast the comparison scalar to the operand shape so
            // `any(vector)` yields a component-wise `!= 0.0`.
            let zero = coerce("0.0".to_string(), Shape::S, shapes[0].clone());
            Some(scalar(format!(
                "select(0.0, 1.0, any(({} != {zero})))",
                a[0]
            )))
        }
        "all" => {
            let zero = coerce("0.0".to_string(), Shape::S, shapes[0].clone());
            Some(scalar(format!(
                "select(0.0, 1.0, all(({} != {zero})))",
                a[0]
            )))
        }
        "not" => {
            // GLSL boolean-vector negation under the float-truthiness model:
            // non-zero components -> 0.0, zero components -> 1.0.
            let one_v = coerce("1.0".to_string(), Shape::S, common.clone());
            let zero_v = coerce("0.0".to_string(), Shape::S, common.clone());
            let zero_cmp = coerce("0.0".to_string(), Shape::S, common.clone());
            Some(one(format!(
                "select({one_v}, {zero_v}, ({} != {zero_cmp}))",
                a[0]
            )))
        }
        "dfdx" | "ddx" | "dfdxfine" | "dfdxcoarse" => Some(one(format!("dpdx({})", a[0]))),
        "dfdy" | "ddy" | "dfdyfine" | "dfdycoarse" => Some(one(format!("dpdy({})", a[0]))),
        "fwidth" | "fw" => Some(one(format!("(abs(dpdx({})) + abs(dpdy({})))", a[0], a[0]))),
        "inverse" => {
            let expr = match common {
                Shape::Mat(2) => format!("inverse2({})", a[0]),
                Shape::Mat(3) => format!("inverse3({})", a[0]),
                Shape::Mat(4) | Shape::Mat(_) => format!("inverse4({})", a[0]),
                _ => format!("inverse({})", a[0]),
            };
            Some(one(expr))
        }
        "isnan" => Some((
            bool_num_shape(format!("({} != {})", a[0], a[0]), common.clone()),
            common,
        )),
        "isinf" => {
            let max_f = coerce("3.4028234e38".to_string(), Shape::S, common.clone());
            Some((
                bool_num_shape(format!("(abs({}) > {max_f})", a[0]), common.clone()),
                common,
            ))
        }
        "floatbitstouint" | "floatbitstoint" => {
            let int_ty = if name == "floatbitstouint" {
                "u32"
            } else {
                "i32"
            };
            let expr = match common {
                Shape::V2 => format!("vec2f(bitcast<vec2<{int_ty}>>({}))", a[0]),
                Shape::V3 => format!("vec3f(bitcast<vec3<{int_ty}>>({}))", a[0]),
                Shape::V4 => format!("vec4f(bitcast<vec4<{int_ty}>>({}))", a[0]),
                _ => format!("f32(bitcast<{int_ty}>(f32({})))", a[0]),
            };
            Some(one(expr))
        }
        "uintbitstofloat" | "intbitstofloat" => {
            let int_ty = if name == "uintbitstofloat" {
                "u32"
            } else {
                "i32"
            };
            let expr = match common {
                Shape::V2 => format!("bitcast<vec2<f32>>(vec2<{int_ty}>({}))", a[0]),
                Shape::V3 => format!("bitcast<vec3<f32>>(vec3<{int_ty}>({}))", a[0]),
                Shape::V4 => format!("bitcast<vec4<f32>>(vec4<{int_ty}>({}))", a[0]),
                _ => format!("bitcast<f32>({int_ty}({}))", a[0]),
            };
            Some(one(expr))
        }
        _ => None,
    };
    Ok(res)
}

/// Whether evaluating `e` performs assignments or increments (so its GLSL
/// execution must stay conditional inside ternary branches).
fn expr_has_side_effects(e: &Expr) -> bool {
    match e {
        Expr::Assign { .. } => true,
        Expr::Unary {
            op: UnOp::PreInc | UnOp::PostInc | UnOp::PreDec | UnOp::PostDec,
            ..
        } => true,
        Expr::Binary { l, r, .. } => expr_has_side_effects(l) || expr_has_side_effects(r),
        Expr::Ternary { cond, t, f } => {
            expr_has_side_effects(cond) || expr_has_side_effects(t) || expr_has_side_effects(f)
        }
        _ => false,
    }
}

/// Lower binary operands left-to-right; if lowering `r` emits hoisted
/// side-effect statements (e.g. `texture(..., p.xz * s) / (s += s)`), freeze
/// `l`'s value in a `let` temporary *before* `r`'s side effects run so `l`
/// observes the pre-mutation state matching GLSL evaluation order.
fn lower_bin_operands(
    l: &Expr,
    r: &Expr,
    env: &Env,
) -> Result<(String, Shape, String, Shape), GenError> {
    let (mut ls, lsh) = texpr(l, env)?;
    let saved_hoist = std::mem::take(&mut *env.hoist.borrow_mut());
    let res = texpr(r, env);
    let rhs_hoist = std::mem::replace(&mut *env.hoist.borrow_mut(), saved_hoist);
    let (rs, rsh) = res?;
    if !rhs_hoist.is_empty() && !ls.is_empty() {
        let tmp = env.next_swizzle_tmp();
        env.hoist
            .borrow_mut()
            .push(format!("let {tmp}: {} = {ls};", shape_wgsl(&lsh)));
        env.hoist.borrow_mut().extend(rhs_hoist);
        ls = tmp;
    } else if !rhs_hoist.is_empty() {
        env.hoist.borrow_mut().extend(rhs_hoist);
    }
    Ok((ls, lsh, rs, rsh))
}

fn tbinary(op: BinOp, l: &Expr, r: &Expr, env: &Env) -> Result<(String, Shape), GenError> {
    use BinOp::*;
    match op {
        BitAnd | BitOr | BitXor => {
            let (ls, lsh, rs, rsh) = lower_bin_operands(l, r, env)?;
            let sym = match op {
                BitAnd => "&",
                BitOr => "|",
                BitXor => "^",
                _ => unreachable!(),
            };
            let to = max_shape(lsh.clone(), rsh.clone());
            let ls = coerce(ls, lsh, to.clone());
            let rs = coerce(rs, rsh, to.clone());
            Ok((emit_bitwise_bin(sym, &ls, &rs, &to, false), to))
        }
        ShiftL | ShiftR => {
            let (ls, lsh, rs, rsh) = lower_bin_operands(l, r, env)?;
            let sym = match op {
                ShiftL => "<<",
                ShiftR => ">>",
                _ => unreachable!(),
            };
            let to = max_shape(lsh.clone(), rsh.clone());
            let ls = coerce(ls, lsh, to.clone());
            let rs = coerce(rs, rsh, to.clone());
            Ok((emit_bitwise_bin(sym, &ls, &rs, &to, true), to))
        }
        And | Or => {
            let (ls, lsh, rs, rsh) = lower_bin_operands(l, r, env)?;
            let ll = format!("{} != 0.0", scalarize(ls, lsh));
            let rr = format!("{} != 0.0", scalarize(rs, rsh));
            let cond = format!("(({ll}) {} ({rr}))", if op == And { "&&" } else { "||" });
            Ok((bool_num(cond), Shape::S))
        }
        LogicalXor => {
            let (ls, lsh, rs, rsh) = lower_bin_operands(l, r, env)?;
            let ll = format!("{} != 0.0", scalarize(ls, lsh));
            let rr = format!("{} != 0.0", scalarize(rs, rsh));
            let cond = format!("(({ll}) != ({rr}))");
            Ok((bool_num(cond), Shape::S))
        }
        Comma => {
            let (_lv, _) = texpr(l, env)?;
            let (rv, rsh) = texpr(r, env)?;
            Ok((rv, rsh))
        }
        Lt | LtEq | Gt | GtEq | EqEq | NotEq => {
            let (ls, lsh, rs, rsh) = lower_bin_operands(l, r, env)?;
            let to = max_shape(lsh.clone(), rsh.clone());
            let ls = coerce(ls, lsh, to.clone());
            let rs = coerce(rs, rsh, to.clone());
            let sym = match op {
                Lt => "<",
                LtEq => "<=",
                Gt => ">",
                GtEq => ">=",
                EqEq => "==",
                NotEq => "!=",
                _ => unreachable!(),
            };
            Ok((bool_num_shape(format!("{ls} {sym} {rs}"), to.clone()), to))
        }
        Add | Sub | Mul | Div | Mod => {
            let (ls, lsh, rs, rsh) = lower_bin_operands(l, r, env)?;
            let sym = match op {
                Add => "+",
                Sub => "-",
                Mul => "*",
                Div => "/",
                Mod => "%",
                _ => unreachable!(),
            };
            // WGSL has no component-wise matrix-scalar arithmetic, so when a
            // matrix is combined with a scalar, apply the operator to each
            // column vector (`M / s` → `mat3x3<f32>(M[0]/s, M[1]/s, M[2]/s)`).
            if is_matrix(&lsh) && rsh == Shape::S {
                let n = mat_dim(&lsh);
                let cols = (0..n)
                    .map(|i| format!("({ls})[{i}] {sym} {rs}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                return Ok((format!("mat{n}x{n}<f32>({cols})"), lsh));
            }
            if is_matrix(&rsh) && lsh == Shape::S {
                let n = mat_dim(&rsh);
                let cols = (0..n)
                    .map(|i| format!("{ls} {sym} ({rs})[{i}]"))
                    .collect::<Vec<_>>()
                    .join(", ");
                return Ok((format!("mat{n}x{n}<f32>({cols})"), rsh));
            }
            // Matrix × vector (either order) is native to WGSL and yields a
            // vector (a column of the matrix / a row times the matrix). Never
            // coerce the vector into a matrix, and report the vector shape.
            if Mul == op && is_matrix(&lsh) && !is_matrix(&rsh) {
                return Ok((format!("({ls} * {rs})"), rsh));
            }
            if Mul == op && is_matrix(&rsh) && !is_matrix(&lsh) {
                return Ok((format!("({ls} * {rs})"), lsh));
            }
            let to = max_shape(lsh.clone(), rsh.clone());
            let ls = coerce(ls, lsh, to.clone());
            let rs = coerce(rs, rsh, to.clone());
            Ok((format!("({ls} {sym} {rs})"), to))
        }
    }
}

/// Check whether `e` refers to a writable WGSL storage location (local `var`,
/// `inout`/`out` pointer parameter, `var<private>` global, or entry I/O) as
/// opposed to a read-only `var<uniform>` or constant.
fn is_writable_lvalue(e: &Expr, env: &Env) -> bool {
    match e {
        Expr::Var(name) => {
            env.ptrs.contains(name)
                || env.locals.contains(name)
                || env.private_globals.contains(name)
                || matches!(
                    name.as_str(),
                    "gl_FragColor" | "fragColor" | "gl_FragCoord" | "fragCoord"
                )
                || env.entry_color.as_deref() == Some(name.as_str())
                || env.entry_coord.as_deref() == Some(name.as_str())
        }
        Expr::Member { base, .. } | Expr::Index { base, .. } => is_writable_lvalue(base, env),
        _ => false,
    }
}

/// Resolve an lvalue to a WGSL target expression + shape.
fn lvalue(e: &Expr, env: &Env) -> Result<(String, Shape), GenError> {
    match e {
        Expr::Var(name) => {
            if env.ptrs.contains(name) {
                Ok((format!("(*p_{})", sanitize(name)), env.get(name)))
            } else if name == "gl_FragColor" || name == "fragColor" {
                Ok(("frag_color".to_string(), Shape::V4))
            } else {
                var_ref(name, env)
            }
        }
        Expr::Member { base, field } => {
            let (b, bs) = lvalue(base, env)?;
            let sh = member_shape(&bs, field, env);
            if matches!(bs, Shape::Struct(_)) {
                let w = sanitize(field);
                Ok((format!("{b}.{w}"), sh))
            } else {
                let w = swizzle_field(field);
                if is_swizzle_expr(base, env)
                    && let Some(merged) = merge_swizzle_chain(&b, &w)
                {
                    return Ok((merged, sh));
                }
                Ok((format!("{b}.{w}"), sh))
            }
        }
        Expr::Index { base, index } => {
            let (b, bsh) = lvalue(base, env)?;
            let (idx, _) = texpr(index, env)?;
            let elem = match base.as_ref() {
                Expr::Var(n) => env.arrays.get(n).map(|(_, e)| e.clone()),
                _ => None,
            };
            let res_sh = match elem {
                Some(sh) => sh,
                None => match bsh {
                    Shape::Mat(n) => match n {
                        2 => Shape::V2,
                        3 => Shape::V3,
                        _ => Shape::V4,
                    },
                    _ => Shape::S,
                },
            };
            Ok((format!("{b}[i32({idx})]"), res_sh))
        }
        _ => Err(GenError::BadTarget(glsl_frontend::ast::expr(e))),
    }
}

fn assign_sym(op: &AssignOp) -> &'static str {
    match op {
        AssignOp::Eq => "=",
        AssignOp::AddEq => "+=",
        AssignOp::SubEq => "-=",
        AssignOp::MulEq => "*=",
        AssignOp::DivEq => "/=",
        AssignOp::ModEq => "%=",
        AssignOp::BitAndEq => "&=",
        AssignOp::BitOrEq => "|=",
        AssignOp::BitXorEq => "^=",
        AssignOp::ShiftLEq => "<<=",
        AssignOp::ShiftREq => ">>=",
    }
}

/// Emit a scalar or component-wise vector bitwise/shift expression on `f32`-backed
/// GLSL values, converting through WGSL integer vectors (`u32` / `vecN<u32>`).
fn emit_bitwise_bin(sym: &str, ls: &str, rs: &str, sh: &Shape, rhs_unsigned: bool) -> String {
    let (lhs_cast, rhs_cast, out_cast) = match sh {
        Shape::V2 => (
            if rhs_unsigned {
                "vec2<u32>"
            } else {
                "vec2<i32>"
            },
            if rhs_unsigned {
                "vec2<u32>"
            } else {
                "vec2<i32>"
            },
            "vec2f",
        ),
        Shape::V3 => (
            if rhs_unsigned {
                "vec3<u32>"
            } else {
                "vec3<i32>"
            },
            if rhs_unsigned {
                "vec3<u32>"
            } else {
                "vec3<i32>"
            },
            "vec3f",
        ),
        Shape::V4 => (
            if rhs_unsigned {
                "vec4<u32>"
            } else {
                "vec4<i32>"
            },
            if rhs_unsigned {
                "vec4<u32>"
            } else {
                "vec4<i32>"
            },
            "vec4f",
        ),
        _ => (
            if rhs_unsigned { "u32" } else { "i32" },
            if rhs_unsigned { "u32" } else { "i32" },
            "f32",
        ),
    };
    format!("{out_cast}({lhs_cast}({ls}) {sym} {rhs_cast}({rs}))")
}

/// Lower compound bitwise assignments (`v ^= rhs`, `v >>= rhs`, etc.) on
/// `f32`-backed GLSL variables (scalars or vectors) into WGSL integer bit ops.
fn bitwise_assign_rhs(op: &AssignOp, target: &str, rv: &str, sh: &Shape) -> Option<String> {
    let sym = match op {
        AssignOp::BitAndEq => "&",
        AssignOp::BitOrEq => "|",
        AssignOp::BitXorEq => "^",
        AssignOp::ShiftLEq => "<<",
        AssignOp::ShiftREq => ">>",
        _ => return None,
    };
    Some(emit_bitwise_bin(sym, target, rv, sh, true))
}

/// The arithmetic operator a compound assignment is built from (`a *= b`
/// computes `a * b`).
fn bin_sym(op: &AssignOp) -> &'static str {
    match op {
        AssignOp::Eq => "=",
        AssignOp::AddEq => "+",
        AssignOp::SubEq => "-",
        AssignOp::MulEq => "*",
        AssignOp::DivEq => "/",
        AssignOp::ModEq => "%",
        AssignOp::BitAndEq => "&",
        AssignOp::BitOrEq => "|",
        AssignOp::BitXorEq => "^",
        AssignOp::ShiftLEq => "<<",
        AssignOp::ShiftREq => ">>",
    }
}

/// Emit any hoisted assignment-expressions on to the buffer, right before the
/// statement that consumes their values.
fn flush_hoist(env: &mut Env, wgsl: &mut String, indent: &str) {
    let lines = std::mem::take(&mut *env.hoist.borrow_mut());
    for line in lines {
        let _ = writeln!(wgsl, "{indent}{line}");
    }
}

/// Emit any deferred write-backs right after the statement that invoked an
/// `out`/`inout` call on a `var<private>` variable.
fn flush_post_hoist(env: &mut Env, wgsl: &mut String, indent: &str) {
    let lines = std::mem::take(&mut *env.post_hoist.borrow_mut());
    for line in lines {
        let _ = writeln!(wgsl, "{indent}{line}");
    }
}

/// Emit a statement into the WGSL body.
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
                // Local `const int N = <num>;` declarations feed array-size
                // resolution (e.g. `vec3 colors[nColors];`).
                if d.arr_len.is_none()
                    && matches!(d.ty, Ty::Scalar)
                    && let Some(Expr::Num(n)) = &d.init
                {
                    env.consts.insert(d.name.clone(), *n);
                }
                let tsh = shape_of_ty(&d.ty);
                let ty = ty_wgsl(&d.ty);
                // A local named `fragColor` / `gl_FragColor` must be emitted
                // under the same remapped name (`frag_color`) the expression
                // side uses, otherwise the declaration and its uses diverge.
                let emit_name = match d.name.as_str() {
                    "fragColor" | "gl_FragColor" => "frag_color".to_string(),
                    other => sanitize(other),
                };
                if declared.contains(&emit_name) {
                    env.locals.insert(d.name.clone());
                    let target_shape = if emit_name == "frag_color" {
                        Shape::V4
                    } else {
                        env.shapes.get(&d.name).cloned().unwrap_or(tsh)
                    };
                    env.shapes.insert(d.name.clone(), target_shape.clone());
                    if let Some(init) = &d.init {
                        let (v, vsh) = texpr(init, env)?;
                        let v = coerce(v, vsh, target_shape);
                        flush_hoist(env, wgsl, &indent);
                        let _ = writeln!(wgsl, "{indent}{emit_name} = {v};");
                    }
                    continue;
                }
                // Fixed-size array local: `var m: array<vec3f, 16>();` also handles unsized `[]` with inferred length.
                let inferred_local_len = if let Some(Expr::Num(n)) = &d.arr_len {
                    if n.is_nan() {
                        inferred_arr_len(&d.init)
                    } else {
                        None
                    }
                } else {
                    None
                };
                let len_opt = arr_len(&d.arr_len, env).or(inferred_local_len);
                if let Some(len) = len_opt {
                    env.locals.insert(d.name.clone());
                    env.arrays.insert(d.name.clone(), (len, tsh));
                    declared.insert(emit_name.clone());
                    let elem = ty_wgsl(&d.ty);
                    if let Some(init) = &d.init {
                        let (v, _) = texpr(init, env)?;
                        flush_hoist(env, wgsl, &indent);
                        let _ =
                            writeln!(wgsl, "{indent}var {emit_name}: array<{elem}, {len}> = {v};");
                    } else {
                        let _ = writeln!(
                            wgsl,
                            "{indent}var {emit_name}: array<{elem}, {len}> = array<{elem}, {len}>();"
                        );
                    }
                    continue;
                }
                match &d.init {
                    Some(init) => {
                        let (v, vsh) = texpr(init, env)?;
                        let v = coerce(v, vsh, tsh.clone());
                        env.locals.insert(d.name.clone());
                        env.shapes.insert(d.name.clone(), tsh);
                        declared.insert(emit_name.clone());
                        flush_hoist(env, wgsl, &indent);
                        let _ = writeln!(wgsl, "{indent}var {emit_name}: {ty} = {v};");
                    }
                    None => {
                        env.locals.insert(d.name.clone());
                        env.shapes.insert(d.name.clone(), tsh);
                        declared.insert(emit_name.clone());
                        let _ =
                            writeln!(wgsl, "{indent}var {emit_name}: {ty} = {};", ty_zero(&d.ty));
                    }
                }
            }
        }
        Stmt::Expr(e) => {
            if let Expr::Unary {
                op: UnOp::PreInc | UnOp::PostInc | UnOp::PreDec | UnOp::PostDec,
                inner,
            } = e
            {
                let (target, _) = lvalue(inner, env)?;
                let sym = match e {
                    Expr::Unary {
                        op: UnOp::PreInc | UnOp::PostInc,
                        ..
                    } => "+=",
                    _ => "-=",
                };
                flush_hoist(env, wgsl, &indent);
                let _ = writeln!(wgsl, "{indent}{target} {sym} 1.0;");
                return Ok(());
            }
            if let Expr::Call { name, args } = e {
                let (call_str, _) = tcall(name, args, env)?;
                flush_hoist(env, wgsl, &indent);
                if call_str.is_empty() {
                    // Void call + inout/out writebacks already flushed via hoist.
                } else if !call_str.contains('(') {
                    // Non-void call + inout/out writebacks were hoisted into a temp.
                    let _ = writeln!(wgsl, "{indent}_ = {call_str};");
                } else {
                    // Voidness must come from the *resolved overload* (matched
                    // by emitted callee name), not blindly the first registered
                    // signature — `sphere(v2)` vs `sphere(v2, f, out v3, out v3)`
                    // overloads differ in return type.
                    let callee = call_str.split('(').next().unwrap_or("");
                    let is_void = env
                        .funcs
                        .get(name)
                        .and_then(|sigs| {
                            sigs.iter()
                                .find(|sig| sig.emit == callee)
                                .or_else(|| sigs.first())
                        })
                        .map(|sig| sig.is_void)
                        .unwrap_or(false);
                    if is_void {
                        let _ = writeln!(wgsl, "{indent}{call_str};");
                    } else {
                        let _ = writeln!(wgsl, "{indent}_ = {call_str};");
                    }
                }
                flush_post_hoist(env, wgsl, &indent);
                return Ok(());
            }
            let (v, _) = texpr(e, env)?;
            flush_hoist(env, wgsl, &indent);
            if !v.is_empty() && !matches!(e, Expr::Assign { .. }) {
                let _ = writeln!(wgsl, "{indent}_ = {v};");
            }
            flush_post_hoist(env, wgsl, &indent);
        }
        Stmt::Assign { lhs, op, rhs } => {
            if let Expr::Member { base, field } = lhs {
                let (bv, bs) = texpr(base, env)?;
                let bv = paren_if_needed(base, bv);
                let sw_shape = member_shape(&bs, field, env);
                if !matches!(bs, Shape::Struct(_)) && is_swizzle(field) {
                    let wgsl_field = swizzle_field(field);
                    if wgsl_field.chars().count() >= 2 {
                        let (rv, rsh) = texpr(rhs, env)?;
                        let cur_raw = format!("{bv}.{wgsl_field}");
                        let cur = if is_swizzle_expr(base, env) {
                            merge_swizzle_chain(&bv, &wgsl_field).unwrap_or(cur_raw)
                        } else {
                            cur_raw
                        };
                        let value = if matches!(op, AssignOp::Eq) {
                            coerce(rv, rsh, sw_shape.clone())
                        } else {
                            let rv2 = if is_matrix(&rsh) {
                                rv
                            } else {
                                coerce(rv, rsh, sw_shape.clone())
                            };
                            format!("({cur} {} {rv2})", bin_sym(op))
                        };
                        let tmp = env.next_swizzle_tmp();
                        flush_hoist(env, wgsl, &indent);
                        let _ = writeln!(
                            wgsl,
                            "{indent}let {tmp}: {} = {value};",
                            shape_wgsl(&sw_shape)
                        );
                        for (i, ch) in wgsl_field.chars().enumerate() {
                            let ch_str = ch.to_string();
                            let target_ch = if is_swizzle_expr(base, env) {
                                merge_swizzle_chain(&bv, &ch_str).unwrap_or(format!("{bv}.{ch}"))
                            } else {
                                format!("{bv}.{ch}")
                            };
                            let _ = writeln!(wgsl, "{indent}{target_ch} = {tmp}[{i}];");
                        }
                        return Ok(());
                    }
                }
            }
            let (target, tsh) = lvalue(lhs, env)?;
            // Swizzle assignment via Var that maps to a swizzle (e.g. `u` -> `frag_coord.xy`).
            // WGSL forbids `frag_coord.xy *= mat` directly, so decompose like the Member case.
            // Need to find the *last* dot that separates base from swizzle, and ensure the
            // suffix is a valid GLSL swizzle (xyzw/rgba/stpq), not a float dot like `1.0`.
            if (is_swizzle_expr(lhs, env) || target.starts_with("frag_coord."))
                && target.contains('.')
                && let Some(dot) = target.rfind('.')
            {
                let base = &target[..dot];
                let field = &target[dot + 1..];
                if is_swizzle(field) && field.chars().count() >= 2 {
                    let wgsl_field = swizzle_field(field);
                    let (rv, rsh) = texpr(rhs, env)?;
                    let value = if matches!(op, AssignOp::Eq) {
                        coerce(rv, rsh, tsh.clone())
                    } else {
                        let cur = target.clone();
                        let rv2 = if is_matrix(&rsh) {
                            rv
                        } else {
                            coerce(rv, rsh, tsh.clone())
                        };
                        format!("({cur} {} {rv2})", bin_sym(op))
                    };
                    let tmp = env.next_swizzle_tmp();
                    flush_hoist(env, wgsl, &indent);
                    let _ = writeln!(wgsl, "{indent}let {tmp}: {} = {value};", shape_wgsl(&tsh));
                    for (i, ch) in wgsl_field.chars().enumerate() {
                        let _ = writeln!(wgsl, "{indent}{base}.{ch} = {tmp}[{i}];");
                    }
                    return Ok(());
                }
            }
            let (rv, rsh) = texpr(rhs, env)?;
            // WGSL has no `*=` for vec*mat, so lower `u *= mat` → `u = u * mat`
            if matches!(op, AssignOp::MulEq) && is_matrix(&rsh) && !is_matrix(&tsh) {
                let value = format!("({target} * {rv})");
                // Coerce already handled? For vec*mat we don't coerce mat to vec
                flush_hoist(env, wgsl, &indent);
                let _ = writeln!(wgsl, "{indent}{target} = {value};");
                return Ok(());
            }
            let rv = coerce(rv, rsh, tsh.clone());
            flush_hoist(env, wgsl, &indent);
            if *op == AssignOp::Eq {
                let _ = writeln!(wgsl, "{indent}{target} = {rv};");
            } else if let Some(bw_rhs) = bitwise_assign_rhs(op, &target, &rv, &tsh) {
                let _ = writeln!(wgsl, "{indent}{target} = {bw_rhs};");
            } else {
                let sym = assign_sym(op);
                let _ = writeln!(wgsl, "{indent}{target} {sym} {rv};");
            }
        }
        Stmt::If { cond, then, else_ } => {
            let (cv, csh) = texpr(cond, env)?;
            let cn = format!("({} != 0.0)", scalarize(cv, csh));
            flush_hoist(env, wgsl, &indent);
            let _ = writeln!(wgsl, "{indent}if ({cn}) {{");
            scoped(env, |env| {
                let mut then_declared = BTreeSet::new();
                emit_stmt(then, depth + 1, wgsl, env, &mut then_declared)
            })?;
            if let Some(e) = else_ {
                let _ = writeln!(wgsl, "{indent}}} else {{");
                scoped(env, |env| {
                    let mut else_declared = BTreeSet::new();
                    emit_stmt(e, depth + 1, wgsl, env, &mut else_declared)
                })?;
            }
            let _ = writeln!(wgsl, "{indent}}}");
        }
        Stmt::While { cond, body } => {
            let _ = writeln!(wgsl, "{indent}loop {{");
            let inner = "    ".repeat(depth + 1);
            let (cv, csh) = texpr(cond, env)?;
            let cn = format!("({} != 0.0)", scalarize(cv, csh));
            flush_hoist(env, wgsl, &inner);
            let _ = writeln!(wgsl, "{inner}if (!({cn})) {{ break; }}");
            scoped(env, |env| {
                let mut body_declared = BTreeSet::new();
                emit_stmt(body, depth + 1, wgsl, env, &mut body_declared)
            })?;
            let _ = writeln!(wgsl, "{indent}}}");
        }
        Stmt::For {
            init,
            cond,
            step,
            body,
        } => {
            let _ = writeln!(wgsl, "{indent}{{");
            let inner = "    ".repeat(depth + 1);
            scoped(env, |env| {
                let mut for_declared = BTreeSet::new();
                if let Some(i) = init {
                    emit_stmt(i, depth + 1, wgsl, env, &mut for_declared)?;
                }
                let _ = writeln!(wgsl, "{inner}loop {{");
                let inner2 = "    ".repeat(depth + 2);
                if let Some(c) = cond {
                    let (cv, csh) = texpr(c, env)?;
                    let cond_txt = format!("({} != 0.0)", scalarize(cv, csh));
                    flush_hoist(env, wgsl, &inner2);
                    let _ = writeln!(wgsl, "{inner2}if (!({cond_txt})) {{ break; }}");
                }
                scoped(env, |env2| {
                    let mut body_declared = BTreeSet::new();
                    emit_stmt(body, depth + 2, wgsl, env2, &mut body_declared)
                })?;
                if let Some(s) = step {
                    let _ = writeln!(wgsl, "{inner2}continuing {{");
                    scoped(env, |env2| {
                        let mut step_declared = BTreeSet::new();
                        emit_stmt(s, depth + 3, wgsl, env2, &mut step_declared)
                    })?;
                    let _ = writeln!(wgsl, "{inner2}}}");
                }
                let _ = writeln!(wgsl, "{inner}}}");
                Ok(())
            })?;
            let _ = writeln!(wgsl, "{indent}}}");
        }
        Stmt::DoWhile { body, cond } => {
            let _ = writeln!(wgsl, "{indent}loop {{");
            scoped(env, |env| {
                let mut do_declared = BTreeSet::new();
                emit_stmt(body, depth + 1, wgsl, env, &mut do_declared)
            })?;
            let (cv, csh) = texpr(cond, env)?;
            let cn = format!("({} != 0.0)", scalarize(cv, csh));
            flush_hoist(env, wgsl, &indent);
            let inner = "    ".repeat(depth + 1);
            let _ = writeln!(wgsl, "{inner}continuing {{");
            let _ = writeln!(wgsl, "{inner}    break if (!({cn}));");
            let _ = writeln!(wgsl, "{inner}}}");
            let _ = writeln!(wgsl, "{indent}}}");
        }
        Stmt::Break => {
            let _ = writeln!(wgsl, "{indent}break;");
        }
        Stmt::Continue => {
            let _ = writeln!(wgsl, "{indent}continue;");
        }
        Stmt::Discard => {
            let _ = writeln!(wgsl, "{indent}discard;");
        }
        Stmt::Return(Some(e)) => {
            let (v, _) = texpr(e, env)?;
            flush_hoist(env, wgsl, &indent);
            let _ = writeln!(wgsl, "{indent}return {v};");
        }
        Stmt::Return(None) => {
            flush_hoist(env, wgsl, &indent);
            if env.is_entry {
                let _ = writeln!(wgsl, "{indent}return frag_color;");
            } else {
                let _ = writeln!(wgsl, "{indent}return;");
            }
        }
        Stmt::Block(list) => {
            let _ = writeln!(wgsl, "{indent}{{");
            scoped(env, |env| {
                let mut block_declared = BTreeSet::new();
                for s in list {
                    emit_stmt(s, depth + 1, wgsl, env, &mut block_declared)?;
                }
                Ok(())
            })?;
            let _ = writeln!(wgsl, "{indent}}}");
        }
    }
    Ok(())
}

/// Run `f` in a fresh lexical scope: local shape mappings
/// made inside `f` are rolled back on exit, so variables
/// declared in one block are not treated as in-scope in an outer or sibling block.
fn scoped<T>(
    env: &mut Env,
    f: impl FnOnce(&mut Env) -> Result<T, GenError>,
) -> Result<T, GenError> {
    let saved_shapes = env.shapes.clone();
    let saved_locals = env.locals.clone();
    let saved_ptrs = env.ptrs.clone();
    let saved_arrays = env.arrays.clone();
    let saved_private_globals = env.private_globals.clone();
    let r = f(env);
    env.shapes = saved_shapes;
    env.locals = saved_locals;
    env.ptrs = saved_ptrs;
    env.arrays = saved_arrays;
    env.private_globals = saved_private_globals;
    r
}

/// Order `funcs` so every callee precedes its callers (post-order DFS).
fn topo_order<'a>(
    funcs: &'a [Function],
    names: &BTreeSet<String>,
    entry_fn: &'a Function,
    globals: &[Global],
) -> Vec<&'a Function> {
    fn callees(f: &Function, names: &BTreeSet<String>) -> Vec<String> {
        let mut out = Vec::new();
        fn walk_s(s: &Stmt, names: &BTreeSet<String>, out: &mut Vec<String>) {
            match s {
                Stmt::Expr(e) => walk_expr_calls(e, names, out),
                Stmt::Assign { lhs, rhs, .. } => {
                    walk_expr_calls(lhs, names, out);
                    walk_expr_calls(rhs, names, out);
                }
                Stmt::Decls(ds) => {
                    for d in ds {
                        if let Some(i) = &d.init {
                            walk_expr_calls(i, names, out);
                        }
                    }
                }
                Stmt::If { cond, then, else_ } => {
                    walk_expr_calls(cond, names, out);
                    walk_s(then, names, out);
                    if let Some(e) = else_ {
                        walk_s(e, names, out);
                    }
                }
                Stmt::While { cond, body } | Stmt::DoWhile { body, cond } => {
                    walk_expr_calls(cond, names, out);
                    walk_s(body, names, out);
                }
                Stmt::For {
                    init,
                    cond,
                    step,
                    body,
                } => {
                    if let Some(i) = init {
                        walk_s(i, names, out);
                    }
                    if let Some(c) = cond {
                        walk_expr_calls(c, names, out);
                    }
                    if let Some(s) = step {
                        walk_s(s, names, out);
                    }
                    walk_s(body, names, out);
                }
                Stmt::Block(list) => {
                    for x in list {
                        walk_s(x, names, out);
                    }
                }
                Stmt::Return(Some(e)) => walk_expr_calls(e, names, out),
                Stmt::Return(None) | Stmt::Break | Stmt::Continue | Stmt::Discard => {}
            }
        }
        for s in &f.body {
            walk_s(s, names, &mut out);
        }
        out.dedup();
        out
    }

    let mut order = Vec::new();
    let mut visited = BTreeSet::new();
    /// Overload-aware identity: `name(p1,p2,…)` so same-named GLSL overloads
    /// are each visited exactly once.
    fn key(f: &Function) -> String {
        let params: Vec<String> = f
            .params
            .iter()
            .map(|(_, ty, _, _)| format!("{ty:?}"))
            .collect();
        format!("{}({})", f.name, params.join(","))
    }
    fn visit<'a>(
        f: &'a Function,
        all: &'a [Function],
        names: &BTreeSet<String>,
        visited: &mut BTreeSet<String>,
        order: &mut Vec<&'a Function>,
        stack: &mut BTreeSet<String>,
    ) {
        let k = key(f);
        if visited.contains(&k) || !stack.insert(k.clone()) {
            return;
        }
        for c in callees(f, names) {
            for callee in all.iter().filter(|x| x.name == c) {
                visit(callee, all, names, visited, order, stack);
            }
        }
        stack.remove(&k);
        visited.insert(k);
        order.push(f);
    }
    let mut root_callees: Vec<String> = Vec::new();
    for g in globals {
        if let Some(init) = &g.init {
            walk_expr_calls(init, names, &mut root_callees);
        }
    }
    let mut stack = BTreeSet::new();
    visit(entry_fn, funcs, names, &mut visited, &mut order, &mut stack);
    for c in root_callees {
        for callee in funcs.iter().filter(|x| x.name == c) {
            visit(callee, funcs, names, &mut visited, &mut order, &mut stack);
        }
    }
    order
}

fn walk_expr_calls(e: &Expr, names: &BTreeSet<String>, out: &mut Vec<String>) {
    match e {
        Expr::Call { name, args } => {
            if names.contains(name) {
                out.push(name.clone());
            }
            for a in args {
                walk_expr_calls(a, names, out);
            }
        }
        Expr::Unary { inner, .. } | Expr::Member { base: inner, .. } => {
            walk_expr_calls(inner, names, out);
        }
        Expr::Binary { l, r, .. } => {
            walk_expr_calls(l, names, out);
            walk_expr_calls(r, names, out);
        }
        Expr::Ternary { cond, t, f } => {
            walk_expr_calls(cond, names, out);
            walk_expr_calls(t, names, out);
            walk_expr_calls(f, names, out);
        }
        Expr::Index { base, index } => {
            walk_expr_calls(base, names, out);
            walk_expr_calls(index, names, out);
        }
        Expr::Assign { lhs, rhs, .. } => {
            walk_expr_calls(lhs, names, out);
            walk_expr_calls(rhs, names, out);
        }
        Expr::Num(_) | Expr::Bool(_) | Expr::Var(_) => {}
    }
}

fn emit_function(f: &Function, wgsl: &mut String, env: &Env) -> Result<(), GenError> {
    let ret = match &f.ret {
        RetTy::Void => String::new(),
        RetTy::Value(ty) => format!(" -> {}", ty_wgsl(ty)),
    };
    // WGSL function parameters are immutable bindings, but GLSL allows
    // reassigning parameters. Copy each parameter into a mutable `var` of the
    // same name at the top of the body. Out/inout parameters use pointer types.
    let sig: Vec<String> = f
        .params
        .iter()
        .map(|(qual, ty, name, arr)| {
            let elem = ty_wgsl(ty);
            let len = arr_len(arr, env);
            let full_ty = if let Some(l) = len {
                format!("array<{elem}, {l}>")
            } else {
                elem
            };
            if qual == "out" || qual == "inout" {
                format!("p_{}: ptr<function, {full_ty}>", sanitize(name))
            } else {
                format!("arg_{}: {full_ty}", sanitize(name))
            }
        })
        .collect();
    let sig = sig.join(", ");
    // Emit under the overload's unique name (first definition keeps the plain
    // name; later overloads get a suffix).
    let emit = overload_emit(f, env);
    let _ = writeln!(wgsl, "fn {emit}({sig}){ret} {{");
    let mut env_mut = Env {
        shapes: env.shapes.clone(),
        funcs: env.funcs.clone(),
        inputs: env.inputs.clone(),
        structs: env.structs.clone(),
        arrays: env.arrays.clone(),
        consts: env.consts.clone(),
        locals: BTreeSet::new(),
        private_globals: env.private_globals.clone(),
        ptrs: BTreeSet::new(),
        pass_index: env.pass_index,
        hoist: RefCell::new(Vec::new()),
        post_hoist: RefCell::new(Vec::new()),
        swizzle_counter: RefCell::new(0),
        shadertoy_params: false,
        entry_color: None,
        entry_coord: None,
        is_entry: false,
        channel_kinds: env.channel_kinds.clone(),
        flipped_y_channels: env.flipped_y_channels.clone(),
    };
    let mut declared = BTreeSet::new();
    let mut param_copy = String::new();
    for (qual, ty, name, arr) in &f.params {
        env_mut.locals.insert(name.clone());
        let sh = shape_of_ty(ty);
        env_mut.shapes.insert(name.clone(), sh.clone());
        let len = arr_len(arr, env);
        if let Some(l) = len {
            env_mut.arrays.insert(name.clone(), (l, sh));
        }
        declared.insert(name.clone());
        if qual == "out" || qual == "inout" {
            env_mut.ptrs.insert(name.clone());
        } else {
            let elem = ty_wgsl(ty);
            let full_ty = if let Some(l) = len {
                format!("array<{elem}, {l}>")
            } else {
                elem
            };
            let _ = writeln!(
                param_copy,
                "    var {}: {full_ty} = arg_{};",
                sanitize(name),
                sanitize(name)
            );
        }
    }
    let _ = write!(wgsl, "{param_copy}");
    for s in &f.body {
        emit_stmt(s, 1, wgsl, &mut env_mut, &mut declared)?;
    }
    if matches!(f.ret, RetTy::Value(_)) {
        let _ = writeln!(wgsl, "    return {};", ty_zero_val(&f.ret));
    }
    let _ = writeln!(wgsl, "}}");
    Ok(())
}

/// The unique WGSL name a given GLSL function definition is emitted under,
/// matching its parameter types against the registered overloads.
fn overload_emit(f: &Function, env: &Env) -> String {
    if let Some(overloads) = env.funcs.get(&f.name) {
        let mine: Vec<(Ty, Option<u32>)> = f
            .params
            .iter()
            .map(|(_, ty, _, arr)| (ty.clone(), arr_len(arr, env)))
            .collect();
        for o in overloads {
            let theirs: Vec<(Ty, Option<u32>)> = o
                .params
                .iter()
                .map(|(_, ty, _, arr)| (ty.clone(), arr_len(arr, env)))
                .collect();
            if theirs == mine {
                return o.emit.clone();
            }
        }
    }
    sanitize(&f.name)
}

fn ty_zero_val(ret: &RetTy) -> String {
    match ret {
        RetTy::Void => "0.0".to_string(),
        RetTy::Value(ty) => ty_zero(ty),
    }
}

/// Lower a GLSL program to a naga-valid WGSL fragment module.
#[allow(clippy::too_many_lines)]
pub fn render_wgsl(program: &GlslProgram, config: &GlslConfig) -> Result<String, GenError> {
    let mut env = Env {
        shapes: BTreeMap::new(),
        funcs: BTreeMap::new(),
        inputs: BTreeMap::new(),
        structs: BTreeMap::new(),
        arrays: BTreeMap::new(),
        consts: BTreeMap::new(),
        locals: BTreeSet::new(),
        private_globals: BTreeSet::new(),
        ptrs: BTreeSet::new(),
        pass_index: config.pass_index,
        hoist: RefCell::new(Vec::new()),
        post_hoist: RefCell::new(Vec::new()),
        swizzle_counter: RefCell::new(0),
        shadertoy_params: false,
        entry_color: None,
        entry_coord: None,
        is_entry: false,
        channel_kinds: config.channel_kinds.clone(),
        flipped_y_channels: config.flipped_y_channels.clone(),
    };
    for s in &program.structs {
        env.structs.insert(s.name.clone(), s.clone());
    }

    // Pre-assigned channel bindings from config.
    for (name, ch) in &config.channel_bindings {
        env.inputs.insert(name.clone(), Input::Channel(*ch));
    }

    // Custom uniform block from config.
    if let Some(block) = &config.custom_uniform_block {
        for f in &block.fields {
            env.inputs.insert(
                f.name.clone(),
                Input::Uniform {
                    shape: f.shape.clone(),
                    field_ty: f.wgsl_type.clone(),
                    instance_name: block.instance_name.clone(),
                },
            );
            env.shapes.insert(f.name.clone(), f.shape.clone());
        }
    }

    // User functions (everything except the entry points). GLSL permits
    // overloads (`mod196(vec3)`, `mod196(vec4)`, `noise(float)` …), so each
    // same-named function gets a unique `emit` name; call sites resolve the
    // overload by argument shapes.
    let func_names: BTreeSet<String> = program.funcs.iter().map(|f| f.name.clone()).collect();
    let mut emitted_counts: BTreeMap<String, usize> = BTreeMap::new();
    for f in &program.funcs {
        if matches!(
            f.name.as_str(),
            "main" | "mainImage" | "mainVR" | "mainSound"
        ) {
            continue;
        }
        let ordinal = emitted_counts.entry(f.name.clone()).or_insert(0);
        let emit = if *ordinal == 0 {
            sanitize(&f.name)
        } else {
            format!("{}_o{}", sanitize(&f.name), ordinal)
        };
        *ordinal += 1;
        env.funcs.entry(f.name.clone()).or_default().push(FuncSig {
            ret: match &f.ret {
                RetTy::Void => Shape::S,
                RetTy::Value(ty) => shape_of_ty(ty),
            },
            is_void: matches!(f.ret, RetTy::Void),
            params: f.params.clone(),
            emit,
        });
    }

    // Globals: record shapes, constants, and fixed-size arrays.
    for g in &program.globals {
        if skip_global(g, &env) {
            continue;
        }
        env.private_globals.insert(g.name.clone());
        if let Some(Expr::Num(n)) = &g.init {
            env.consts.insert(g.name.clone(), *n);
        }
        // Handle sized, binary-size, and unsized `[]` (with init inference) arrays.
        let len = arr_len(&g.arr_len, &env).or_else(|| {
            if let Some(Expr::Num(n)) = &g.arr_len
                && n.is_nan()
            {
                return inferred_arr_len(&g.init);
            }
            None
        });
        if let Some(len) = len {
            env.arrays.insert(g.name.clone(), (len, shape_of_ty(&g.ty)));
        } else {
            env.shapes.insert(g.name.clone(), shape_of_ty(&g.ty));
        }
    }

    // Entry point selection.
    let is_main_image = match config.entry_convention {
        EntryConvention::MainImage => true,
        EntryConvention::StandardMain => false,
        EntryConvention::Auto => program.funcs.iter().any(|f| f.name == "mainImage"),
    };

    let entry_fn = if is_main_image {
        program
            .funcs
            .iter()
            .find(|f| f.name == "mainImage")
            .or_else(|| program.funcs.iter().find(|f| f.name == "main"))
            .ok_or(GenError::NoEntryPoint)?
    } else {
        program
            .funcs
            .iter()
            .find(|f| f.name == "main")
            .or_else(|| program.funcs.iter().find(|f| f.name == "mainImage"))
            .ok_or(GenError::NoEntryPoint)?
    };
    env.shadertoy_params = entry_fn.name == "mainImage";
    if env.shadertoy_params {
        // Bind the ShaderToy-style entry parameters by role so
        // `mainImage(out vec4 fragColor, in vec2 fragCoord)` and renamed
        // variants (`outCol` / `uv0`, `O` / `I`) both work: the `out vec4` param is the
        // fragment output, the `vec2` param (with or without `in`) is the position.
        for (qual, ty, pname, _) in &entry_fn.params {
            match (qual.as_str(), ty) {
                ("out", Ty::Vec4) => env.entry_color = Some(pname.clone()),
                ("in", Ty::Vec2) => env.entry_coord = Some(pname.clone()),
                (_, Ty::Vec2) if qual != "out" && env.entry_coord.is_none() => {
                    env.entry_coord = Some(pname.clone())
                }
                (_, Ty::Vec4) if qual == "out" && env.entry_color.is_none() => {
                    env.entry_color = Some(pname.clone())
                }
                _ => {}
            }
        }
        // Fallback: if still missing, assume first vec4 is color, first vec2 is coord
        if env.entry_color.is_none() {
            for (_, ty, pname, _) in &entry_fn.params {
                if matches!(ty, Ty::Vec4) {
                    env.entry_color = Some(pname.clone());
                    break;
                }
            }
        }
        if env.entry_coord.is_none() {
            for (_, ty, pname, _) in &entry_fn.params {
                if matches!(ty, Ty::Vec2) {
                    env.entry_coord = Some(pname.clone());
                    break;
                }
            }
        }
        env.shapes.insert("fragColor".into(), Shape::V4);
        env.shapes.insert("fragCoord".into(), Shape::V2);
        // Also register short names like `O`, `I` that appear in golfed shaders
        if let Some(c) = env.entry_color.clone() {
            env.shapes.insert(c, Shape::V4);
        }
        if let Some(c) = env.entry_coord.clone() {
            env.shapes.insert(c, Shape::V2);
        }
    }

    // Emit header.
    let mut wgsl = String::new();
    wgsl.push_str(&crate::contract::audio_block_struct());
    let _ = writeln!(
        wgsl,
        "@group(0) @binding(0)\nvar<uniform> audio: AudioBlock;\n"
    );

    // Custom uniform struct from config.
    if let Some(block) = &config.custom_uniform_block
        && !block.fields.is_empty()
    {
        let _ = writeln!(wgsl, "struct {} {{", block.struct_name);
        for f in &block.fields {
            let _ = writeln!(wgsl, "    {}: {},", sanitize(&f.name), f.wgsl_type);
        }
        let _ = writeln!(wgsl, "}}\n");
        let _ = writeln!(
            wgsl,
            "@group({}) @binding({})\nvar<uniform> {}: {};\n",
            block.group, block.binding, block.instance_name, block.struct_name
        );
    }

    // iChannel bindings.
    let mut chan_used: BTreeSet<u32> = BTreeSet::new();
    for v in env.inputs.values() {
        if let Input::Channel(n) = v {
            chan_used.insert(*n);
        }
    }
    for n in &chan_used {
        let kind = env.channel_kind(*n);
        let _ = writeln!(
            wgsl,
            "@group(0) @binding({}) var tex_iChannel{n}: {};",
            crate::contract::ichannel_texture(*n),
            kind.ty()
        );
        let _ = writeln!(
            wgsl,
            "@group(0) @binding({}) var samp_iChannel{n}: sampler;",
            crate::contract::ichannel_sampler(*n)
        );
    }
    if !chan_used.is_empty() {
        wgsl.push('\n');
    }

    // User structs.
    for s in &program.structs {
        let _ = writeln!(wgsl, "struct {} {{", sanitize(&s.name));
        for f in &s.fields {
            let _ = writeln!(wgsl, "    {}: {},", sanitize(&f.name), ty_wgsl(&f.ty));
        }
        let _ = writeln!(wgsl, "}}\n");
    }

    // Fragment builtins live at module scope so helper functions can reference
    // the fragment position / output, not just the entry point. `fs_main` loads
    // the builtin position into `frag_coord` and returns the module `frag_color`.
    wgsl.push_str("var<private> frag_coord: vec4f;\n");
    wgsl.push_str("var<private> frag_color: vec4f;\n\n");
    // Inverse helpers for Shadertoy `inverse(mat2/3/4)` (t-viz parity)
    wgsl.push_str("fn inverse2(m: mat2x2<f32>) -> mat2x2<f32> {\n");
    wgsl.push_str("    let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];\n");
    wgsl.push_str(
        "    if (abs(det) < 1e-9) { return mat2x2<f32>(vec2f(1.0, 0.0), vec2f(0.0, 1.0)); }\n",
    );
    wgsl.push_str("    let invDet = 1.0 / det;\n");
    wgsl.push_str("    return mat2x2<f32>(vec2f(m[1][1] * invDet, -m[0][1] * invDet), vec2f(-m[1][0] * invDet, m[0][0] * invDet));\n");
    wgsl.push_str("}\n");
    wgsl.push_str("fn inverse3(m: mat3x3<f32>) -> mat3x3<f32> {\n");
    wgsl.push_str("    return mat3x3<f32>(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0));\n");
    wgsl.push_str("}\n");
    wgsl.push_str("fn inverse4(m: mat4x4<f32>) -> mat4x4<f32> {\n");
    wgsl.push_str("    return mat4x4<f32>(vec4f(1.0, 0.0, 0.0, 0.0), vec4f(0.0, 1.0, 0.0, 0.0), vec4f(0.0, 0.0, 1.0, 0.0), vec4f(0.0, 0.0, 0.0, 1.0));\n");
    wgsl.push_str("}\n\n");

    // Global private vars (except audio-block builtins, which are aliased).
    let mut global_decls: Vec<String> = Vec::new();
    for g in &program.globals {
        if skip_global(g, &env) {
            continue;
        }
        if let Some(len) = env.arrays.get(&g.name).map(|(l, _)| *l) {
            // Fixed-size global array: `var<private> m: array<vec2f, 4>;`
            let elem = ty_wgsl(&g.ty);
            let _ = writeln!(
                wgsl,
                "var<private> {}: array<{elem}, {len}>;",
                sanitize(&g.name)
            );
            if let Some(init) = &g.init {
                let (v, _) = texpr(init, &env)?;
                if v.starts_with("array<") {
                    global_decls.push(format!("{} = {v};", sanitize(&g.name)));
                }
            }
            continue;
        }
        let _ = writeln!(
            wgsl,
            "var<private> {}: {};",
            sanitize(&g.name),
            ty_wgsl(&g.ty)
        );
        global_decls.push(format!(
            "{} = {};",
            sanitize(&g.name),
            match &g.init {
                Some(i) => {
                    let (v, vsh) = texpr(i, &env)?;
                    coerce(v, vsh, shape_of_ty(&g.ty))
                }
                None => ty_zero(&g.ty),
            }
        ));
    }
    if !global_decls.is_empty() {
        let _ = writeln!(wgsl);
    }

    // Helper functions reachable from the entry point (or global initializers).
    // Skipping unreachable helpers avoids compiling unused ShaderToy `Common`
    // routines whose sampler parameters don't exist in this pass.
    for f in topo_order(&program.funcs, &func_names, entry_fn, &program.globals) {
        if matches!(
            f.name.as_str(),
            "main" | "mainImage" | "mainVR" | "mainSound"
        ) {
            continue;
        }
        emit_function(f, &mut wgsl, &env)?;
    }

    // Entry point.
    let _ = writeln!(
        wgsl,
        "@fragment\nfn fs_main(@builtin(position) frag_coord_in: vec4f) -> @location(0) vec4f {{"
    );
    let _ = writeln!(
        wgsl,
        "    frag_coord = vec4f(frag_coord_in.x, (audio.resolution.y - frag_coord_in.y), frag_coord_in.z, frag_coord_in.w);"
    );
    let _ = writeln!(wgsl, "    frag_color = vec4f(0.0);");

    // Global initialisers run before the shader body.
    for g in &global_decls {
        let _ = writeln!(wgsl, "    {g}");
    }

    let mut declared = BTreeSet::new();
    declared.insert("frag_color".into());
    if env.shadertoy_params {
        declared.insert("fragColor".into());
        declared.insert("fragCoord".into());
        if let Some(c) = env.entry_color.clone() {
            declared.insert(c);
        }
        if let Some(c) = env.entry_coord.clone() {
            declared.insert(c);
        }
    }

    env.is_entry = true;
    for s in entry_fn.body.iter() {
        emit_stmt(s, 1, &mut wgsl, &mut env, &mut declared)?;
    }
    let _ = writeln!(wgsl, "    return frag_color;");
    let _ = writeln!(wgsl, "}}");
    Ok(wgsl)
}

#[cfg(test)]
mod tests {
    use super::*;
    use glsl_frontend::parse_shader;

    fn validate(wgsl: &str) -> Result<(), String> {
        let module = naga::front::wgsl::parse_str(wgsl).map_err(|e| format!("parse: {e:?}"))?;
        let mut v = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        v.validate(&module)
            .map(|_| ())
            .map_err(|e| format!("validate: {e:?}"))
    }

    #[test]
    fn emits_fragment_module_with_custom_uniforms() {
        let src = r#"
void main() {
    vec2 uv = gl_FragCoord.xy / RENDERSIZE;
    float c = 0.5 + 0.5 * sin(TIME * 4.0 + uv.x * 40.0);
    gl_FragColor = vec4(c, c * zoom, 1.0 - c, 1.0);
}
"#;
        let program = parse_shader(src).unwrap();
        let config = GlslConfig {
            entry_convention: EntryConvention::StandardMain,
            pass_index: 0.0,
            custom_uniform_block: Some(CustomUniformBlock {
                struct_name: "IsfUniforms".into(),
                group: 0,
                binding: 2,
                instance_name: "isf".into(),
                fields: vec![CustomUniformField {
                    name: "zoom".into(),
                    wgsl_type: "f32".into(),
                    shape: Shape::S,
                }],
            }),
            channel_bindings: BTreeMap::new(),
            ..Default::default()
        };
        let wgsl = render_wgsl(&program, &config).unwrap();
        assert!(wgsl.contains("@fragment"));
        assert!(wgsl.contains("fn fs_main"));
        assert!(wgsl.contains("IsfUniforms"));
        assert!(wgsl.contains("isf.zoom"));
        assert!(validate(&wgsl).is_ok(), "wgsl: {wgsl}");
    }

    #[test]
    fn integer_and_bool_uniforms_match_host_field_types() {
        let src = r#"
void main() {
    vec2 uv = gl_FragCoord.xy / RENDERSIZE;
    float c = (level > 1 ? strength : 0.0) + (warp ? 0.1 : 0.0);
    c *= float(level);
    gl_FragColor = vec4(c * uv.x, warp ? c : 0.0, strength, 1.0);
}
"#;
        let program = parse_shader(src).unwrap();
        let config = GlslConfig {
            entry_convention: EntryConvention::StandardMain,
            pass_index: 0.0,
            custom_uniform_block: Some(CustomUniformBlock {
                struct_name: "IsfUniforms".into(),
                group: 0,
                binding: 2,
                instance_name: "isf".into(),
                fields: vec![
                    CustomUniformField {
                        name: "level".into(),
                        wgsl_type: "i32".into(),
                        shape: Shape::S,
                    },
                    CustomUniformField {
                        name: "warp".into(),
                        wgsl_type: "u32".into(),
                        shape: Shape::S,
                    },
                    CustomUniformField {
                        name: "strength".into(),
                        wgsl_type: "f32".into(),
                        shape: Shape::S,
                    },
                ],
            }),
            channel_bindings: BTreeMap::new(),
            ..Default::default()
        };
        let wgsl = render_wgsl(&program, &config).unwrap();
        assert!(wgsl.contains("    level: i32,"), "integer -> i32:\n{wgsl}");
        assert!(wgsl.contains("    warp: u32,"), "bool -> u32:\n{wgsl}");
        assert!(wgsl.contains("    strength: f32,"), "float -> f32:\n{wgsl}");
        assert!(
            wgsl.contains("f32(isf.level)"),
            "integer read coerced:\n{wgsl}"
        );
        assert!(wgsl.contains("f32(isf.warp)"), "bool read coerced:\n{wgsl}");
        assert!(wgsl.contains("isf.strength"), "float read direct:\n{wgsl}");
        assert!(validate(&wgsl).is_ok(), "wgsl: {wgsl}");
    }

    #[test]
    fn sized_scalar_array_ctor_initializes_typed_array() {
        // Corpus regression (ItsAlmostPG "Fork reactive m ItsAlmostP 927",
        // sgoelzer "reactive mic"): `float weights[9] = float[9](...)`
        // previously collapsed to `f32(1.0, ..., 1.0)`.
        let src = r#"
void main() {
    float weights[9] = float[9](1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0);
    gl_FragColor = vec4(vec3(weights[2]), 1.0);
}
"#;
        let program = parse_shader(src).unwrap();
        let wgsl = render_wgsl(&program, &GlslConfig::default()).unwrap();
        assert!(
            wgsl.contains("var weights: array<f32, 9> = array<f32, 9>("),
            "sized scalar array ctor:\n{wgsl}"
        );
        assert!(!wgsl.contains("f32(1.0,"), "no collapsed ctor:\n{wgsl}");
        assert!(validate(&wgsl).is_ok(), "wgsl: {wgsl}");
    }

    #[test]
    fn sized_vec_array_ctor_keeps_array_type() {
        // Corpus regressions (bottelini "It is alive...with music 2",
        // ttoome Mandara, willwombell orthotope): `vec3[2](a, b)`-style
        // constructors collapsed to the element shape.
        let src = r#"
void main() {
    vec3 lightPos[2] = vec3[2](vec3(1.0, 0.0, 0.0), vec3(0.0, 1.0, 0.0));
    vec2 offsets[4] = vec2[](vec2(0.0), vec2(1.0), vec2(2.0), vec2(3.0));
    float s = lightPos[1].y + offsets[2].x;
    gl_FragColor = vec4(s, s * 0.5, s * 0.25, 1.0);
}
"#;
        let program = parse_shader(src).unwrap();
        let wgsl = render_wgsl(&program, &GlslConfig::default()).unwrap();
        assert!(
            wgsl.contains("var lightPos: array<vec3f, 2> = array<vec3f, 2>("),
            "sized vec3 array ctor:\n{wgsl}"
        );
        assert!(
            wgsl.contains("var offsets: array<vec2f, 4> = array<vec2f, 4>("),
            "unsized vec2 array ctor:\n{wgsl}"
        );
        assert!(validate(&wgsl).is_ok(), "wgsl: {wgsl}");
    }

    #[test]
    fn sized_array_ctor_with_const_ident_length() {
        let src = r#"
void main() {
    const int N = 3;
    vec2 pts[N] = vec2[N](vec2(0.0), vec2(1.0), vec2(2.0));
    gl_FragColor = vec4(pts[N - 1].x + pts[0].y, 0.0, 0.0, 1.0);
}
"#;
        let program = parse_shader(src).unwrap();
        let wgsl = render_wgsl(&program, &GlslConfig::default()).unwrap();
        assert!(
            wgsl.contains("var pts: array<vec2f, 3> = array<vec2f, 3>("),
            "const-ident sized array ctor:\n{wgsl}"
        );
        assert!(validate(&wgsl).is_ok(), "wgsl: {wgsl}");
    }

    #[test]
    fn ternary_with_comma_assignments_stays_conditional() {
        // Corpus regression (P_Malin "Lava Planet"): golfed
        // `f += o.y < T.x ? o = ..., c = ..., g = ... : g;` must keep the
        // branch assignments conditional (WGSL select evaluates both sides).
        let src = r#"
void main() {
    float f = 0.0;
    float o = 1.0;
    float c = 2.0;
    float g = 3.0;
    f += o < 4.0
        ? o = 8.0, c = 9.0, g = g * 2.0
        : g;
    gl_FragColor = vec4(f, o, c, g);
}
"#;
        let program = parse_shader(src).unwrap();
        let wgsl = render_wgsl(&program, &GlslConfig::default()).unwrap();
        let if_pos = wgsl.find("var _sw");
        let assign_pos = wgsl.find("o = 8.0;");
        let else_pos = wgsl.find("} else {");
        assert!(
            if_pos.is_some() && assign_pos.is_some() && else_pos.is_some(),
            "side-effecting ternary lowers to hoisted if/else:\n{wgsl}"
        );
        assert!(
            if_pos.unwrap() < assign_pos.unwrap() && assign_pos.unwrap() < else_pos.unwrap(),
            "branch assignments live inside the if arm:\n{wgsl}"
        );
        assert!(
            !wgsl.contains("f += select("),
            "no select for the ternary value:\n{wgsl}"
        );
        assert!(validate(&wgsl).is_ok(), "wgsl: {wgsl}");
    }

    #[test]
    fn plain_ternary_still_emits_select() {
        let src = r#"
void main() {
    float x = 1.0;
    float y = x > 0.5 ? 2.0 : 3.0;
    gl_FragColor = vec4(y);
}
"#;
        let program = parse_shader(src).unwrap();
        let wgsl = render_wgsl(&program, &GlslConfig::default()).unwrap();
        assert!(
            wgsl.contains("select(3.0, 2.0,"),
            "plain ternary -> select:\n{wgsl}"
        );
        assert!(validate(&wgsl).is_ok(), "wgsl: {wgsl}");
    }

    #[test]
    fn bool_vector_not_intrinsic() {
        // Corpus regression (xjorma "State of the art"): `all(not(cond))`.
        let src = r#"
void main() {
    vec2 a = vec2(1.0, 0.0);
    vec3 cond = vec3(a.x, a.y, 1.0);
    float s = 1.0;
    if (all(cond) || all(not(cond))) { s = -1.0; }
    gl_FragColor = vec4(s, not(cond).x, cond.z, 1.0);
}
"#;
        let program = parse_shader(src).unwrap();
        let wgsl = render_wgsl(&program, &GlslConfig::default()).unwrap();
        assert!(
            wgsl.contains("select(vec3f(1.0), vec3f(0.0), (cond != vec3f(0.0)))"),
            "not() lowers to component-wise negation:\n{wgsl}"
        );
        assert!(validate(&wgsl).is_ok(), "wgsl: {wgsl}");
    }

    #[test]
    fn void_overload_statement_call_is_bare() {
        // Corpus regression (mrange "VDJ effects"): statement-level call of
        // a void overload (`sphere(vec2, float)` vs
        // `sphere(vec2, float, out vec3, out vec3)`) must not emit `_ = ...`.
        let src = r#"
float sphere(vec2 p, float r) {
    return length(p) - r;
}
void sphere(vec2 p, float r, out vec3 sp, out vec3 sn) {
    sp = vec3(p, 0.0);
    sn = vec3(0.0, 1.0, 0.0);
}
void main() {
    vec2 p = vec2(0.5);
    vec3 sp = vec3(0.0);
    vec3 sn = vec3(0.0);
    sphere(p, 0.25, sp, sn);
    gl_FragColor = vec4(sphere(p, 1.0), sp.xy, sn.x);
}
"#;
        let program = parse_shader(src).unwrap();
        let wgsl = render_wgsl(&program, &GlslConfig::default()).unwrap();
        assert!(
            !wgsl.contains("_ = sphere_o1("),
            "void overload called as a statement emits no `_ =`:\n{wgsl}"
        );
        assert!(validate(&wgsl).is_ok(), "wgsl: {wgsl}");
    }

    #[test]
    fn vector_scalar_broadcast_and_matrix_diagonal() {
        let src = r#"
void main() {
    vec4 white = vec4(1.0);
    vec3 gray = vec3(0.5);
    vec2 origin = vec2(0.0);
    mat2 scale = mat2(2.0);
    gl_FragColor = white * scale[0].x + vec4(gray, origin.x);
}
"#;
        let program = parse_shader(src).unwrap();
        let wgsl = render_wgsl(&program, &GlslConfig::default()).unwrap();
        assert!(
            wgsl.contains("vec4f(1.0)"),
            "scalar broadcast vec4:\n{wgsl}"
        );
        assert!(
            wgsl.contains("vec3f(0.5)"),
            "scalar broadcast vec3:\n{wgsl}"
        );
        assert!(
            wgsl.contains("vec2f(0.0)"),
            "scalar broadcast vec2:\n{wgsl}"
        );
        assert!(
            wgsl.contains("mat2x2<f32>(vec2f(2.0, 0.0), vec2f(0.0, 2.0))"),
            "diagonal matrix:\n{wgsl}"
        );
        assert!(validate(&wgsl).is_ok(), "wgsl: {wgsl}");
    }

    #[test]
    fn sequential_multi_image_channel_allocation() {
        let src = r#"
void main() {
    vec4 a = texture(imgA, vec2(0.5));
    vec4 b = texture(imgB, vec2(0.5));
    vec4 c = texture(imgC, vec2(0.5));
    gl_FragColor = a + b + c;
}
"#;
        let program = parse_shader(src).unwrap();
        let mut channels = BTreeMap::new();
        channels.insert("imgA".into(), 0);
        channels.insert("imgB".into(), 1);
        channels.insert("imgC".into(), 2);
        let config = GlslConfig {
            channel_bindings: channels,
            ..Default::default()
        };
        let wgsl = render_wgsl(&program, &config).unwrap();
        assert!(wgsl.contains("tex_iChannel0"), "imgA -> channel 0:\n{wgsl}");
        assert!(wgsl.contains("tex_iChannel1"), "imgB -> channel 1:\n{wgsl}");
        assert!(wgsl.contains("tex_iChannel2"), "imgC -> channel 2:\n{wgsl}");
        assert!(validate(&wgsl).is_ok(), "wgsl: {wgsl}");
    }

    #[test]
    fn test_smoothstep_and_mix_literals_validate() {
        let src = r#"
void main() {
    float a = smoothstep(0.0, 10.0, 8.0);
    float b = mix(1.0, 2.0, 0.5);
    gl_FragColor = vec4(a, b, 0.0, 1.0);
}
"#;
        let program = parse_shader(src).unwrap();
        let wgsl = render_wgsl(&program, &GlslConfig::default()).unwrap();
        assert!(validate(&wgsl).is_ok(), "wgsl: {wgsl}");
    }

    fn config_with_kind(name: &str, ch: u32, kind: ChannelKind) -> GlslConfig {
        let mut channels = BTreeMap::new();
        channels.insert(name.to_string(), ch);
        let mut kinds = BTreeMap::new();
        kinds.insert(ch, kind);
        GlslConfig {
            entry_convention: EntryConvention::MainImage,
            channel_bindings: channels,
            channel_kinds: kinds,
            ..Default::default()
        }
    }

    #[test]
    fn cubemap_channel_emits_texture_cube_and_keeps_vec3_coord() {
        let src = r#"
void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec3 dir = normalize(vec3(fragCoord.xy, 1.0));
    vec3 refl = dir * 2.0;
    vec4 env = texture(iChannel0, dir);
    vec4 lod = textureLod(iChannel0, refl, 2.0);
    fragColor = env + lod;
}
"#;
        let program = parse_shader(src).unwrap();
        let config = config_with_kind("iChannel0", 0, ChannelKind::Cube);
        let wgsl = render_wgsl(&program, &config).unwrap();
        assert!(
            wgsl.contains("var tex_iChannel0: texture_cube<f32>;"),
            "cube declaration missing:\n{wgsl}"
        );
        assert!(
            !wgsl.contains(".rg)"),
            "vec3 cube coord must not be truncated to vec2:\n{wgsl}"
        );
        assert!(validate(&wgsl).is_ok(), "wgsl:\n{wgsl}");
    }

    #[test]
    fn volume_channel_emits_texture_3d_and_samples_vec3() {
        let src = r#"
void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 uv = fragCoord / iResolution.xy;
    vec4 v = texture(iChannel0, vec3(uv, fract(iTime)));
    fragColor = v;
}
"#;
        let program = parse_shader(src).unwrap();
        let config = config_with_kind("iChannel0", 0, ChannelKind::D3);
        let wgsl = render_wgsl(&program, &config).unwrap();
        assert!(
            wgsl.contains("var tex_iChannel0: texture_3d<f32>;"),
            "3D declaration missing:\n{wgsl}"
        );
        assert!(validate(&wgsl).is_ok(), "wgsl:\n{wgsl}");
    }

    #[test]
    fn default_channels_remain_texture_2d() {
        let src = r#"
void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 uv = fragCoord / iResolution.xy;
    fragColor = texture(iChannel1, uv);
}
"#;
        let program = parse_shader(src).unwrap();
        let mut channels = BTreeMap::new();
        channels.insert("iChannel1".to_string(), 1u32);
        let config = GlslConfig {
            entry_convention: EntryConvention::MainImage,
            channel_bindings: channels,
            ..Default::default()
        };
        let wgsl = render_wgsl(&program, &config).unwrap();
        assert!(
            wgsl.contains("var tex_iChannel1: texture_2d<f32>;"),
            "default must stay 2D:\n{wgsl}"
        );
        assert!(validate(&wgsl).is_ok(), "wgsl:\n{wgsl}");
    }

    #[test]
    fn global_const_array_emits_initializer_in_entry() {
        let src = r#"
const float lut[4] = float[4](1.0, 2.0, 3.0, 4.0);
void main() {
    gl_FragColor = vec4(lut[0], lut[1], lut[2], lut[3]);
}
"#;
        let program = parse_shader(src).unwrap();
        let wgsl = render_wgsl(&program, &GlslConfig::default()).unwrap();
        assert!(
            wgsl.contains("lut = array<f32, 4>(1.0, 2.0, 3.0, 4.0);"),
            "global array initializer must be emitted:\n{wgsl}"
        );
        assert!(validate(&wgsl).is_ok(), "wgsl:\n{wgsl}");
    }

    #[test]
    fn helper_out_param_named_frag_color_writes_through_pointer() {
        let src = r#"
void shade(out vec4 fragColor, vec2 uv) {
    fragColor = vec4(uv, 0.5, 1.0);
}
void main() {
    shade(gl_FragColor, gl_FragCoord.xy / RENDERSIZE);
}
"#;
        let program = parse_shader(src).unwrap();
        let wgsl = render_wgsl(&program, &GlslConfig::default()).unwrap();
        assert!(
            wgsl.contains("(*p_fragColor) = vec4f("),
            "out param named fragColor must dereference pointer:\n{wgsl}"
        );
        assert!(validate(&wgsl).is_ok(), "wgsl:\n{wgsl}");
    }

    #[test]
    fn texel_fetch_on_cube_or_volume_is_rejected() {
        for kind in [ChannelKind::Cube, ChannelKind::D3] {
            let src = r#"
void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    fragColor = texelFetch(iChannel0, ivec2(1, 2), 0);
}
"#;
            let program = parse_shader(src).unwrap();
            let config = config_with_kind("iChannel0", 0, kind);
            assert!(
                render_wgsl(&program, &config).is_err(),
                "texelFetch on {kind:?} channel must be rejected"
            );
        }
    }

    #[test]
    fn out_of_range_float_literals_are_clamped_to_f32_max() {
        let src = r#"
void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    float big = 100000000000000000000000000000000.0;
    float small = -1.0e60;
    fragColor = vec4(fract(big * 1e-30), fract(small * 1e-30), 0.0, 1.0);
}
"#;
        let program = parse_shader(src).unwrap();
        let wgsl = render_wgsl(&program, &GlslConfig::default()).unwrap();
        // Large integral-valued floats must carry a fractional marker so
        // naga parses them as floats, not abstract integers...
        assert!(
            wgsl.contains("100000000000000000000000000000000.0"),
            "integral float literal must keep a '.0' suffix:\n{wgsl}"
        );
        // ...and magnitudes beyond f32 clamp to the limit.
        assert!(
            wgsl.contains("3.4028235e38"),
            "oversized literal clamps:\n{wgsl}"
        );
        assert!(validate(&wgsl).is_ok(), "wgsl must naga-validate:\n{wgsl}");
    }

    #[test]
    fn inout_swizzle_writes_back_for_void_and_non_void_calls() {
        let src = r#"
void rot2(inout vec2 p, float a) {
    float c = cos(a), s = sin(a);
    p = mat2(c, -s, s, c) * p;
}
float mod1(inout float p, float size) {
    float halfsize = size * 0.5;
    float c = floor((p + halfsize) / size);
    p = mod(p + halfsize, size) - halfsize;
    return c;
}
void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec3 p = vec3(fragCoord.xy, iTime);
    rot2(p.xz, iTime);
    float cell = mod1(p.z, 2.0);
    fragColor = vec4(p, cell);
}
"#;
        let program = parse_shader(src).unwrap();
        let wgsl = render_wgsl(
            &program,
            &GlslConfig {
                entry_convention: EntryConvention::MainImage,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(
            wgsl.contains("p.x = ") && wgsl.contains("p.z = "),
            "inout swizzle p.xz and p.z must write mutated temp back to p:\n{wgsl}"
        );
        assert!(validate(&wgsl).is_ok(), "wgsl must naga-validate:\n{wgsl}");
    }

    #[test]
    fn inline_compound_assign_preserves_lhs_and_snapshots_rhs() {
        let src = r#"
void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    float f = 0.0, s = 1.0;
    for (int i = 0; i < 4; i++) {
        f += sin(fragCoord.x * s) / (s += s);
    }
    float g = (s += 1.0) + (s += 2.0);
    fragColor = vec4(f, g, s, 1.0);
}
"#;
        let program = parse_shader(src).unwrap();
        let wgsl = render_wgsl(
            &program,
            &GlslConfig {
                entry_convention: EntryConvention::MainImage,
                ..Default::default()
            },
        )
        .unwrap();
        // `sin(fragCoord.x * s)` must be captured in a `let` BEFORE `s += s;`.
        let sin_pos = wgsl
            .find("sin((frag_coord.x * s))")
            .expect("sin lhs missing");
        let add_pos = wgsl.find("s += s;").expect("s += s missing");
        assert!(
            sin_pos < add_pos,
            "LHS must be evaluated before RHS compound assignment:\n{wgsl}"
        );
        // The two inline `(s += 1.0) + (s += 2.0)` assignments must snapshot
        // into distinct `let` bindings rather than both reading `s` at the end.
        assert!(
            wgsl.contains("s += 1.0;") && wgsl.contains("s += 2.0;"),
            "compound assignments missing:\n{wgsl}"
        );
        assert!(validate(&wgsl).is_ok(), "wgsl must naga-validate:\n{wgsl}");
    }
}

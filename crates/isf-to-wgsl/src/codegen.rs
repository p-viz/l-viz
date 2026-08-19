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

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use isf_frontend::ast::{
    AssignOp, BinOp, Expr, Function, IsfInput, IsfProgram, RetTy, Stmt, Ty, UnOp,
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
fn ty_wgsl(ty: Ty) -> &'static str {
    match ty {
        Ty::Scalar => "f32",
        Ty::Vec2 => "vec2f",
        Ty::Vec3 => "vec3f",
        Ty::Vec4 => "vec4f",
        Ty::Mat(2) => "mat2x2<f32>",
        Ty::Mat(3) => "mat3x3<f32>",
        Ty::Mat(_) => "mat4x4<f32>",
    }
}

fn shape_of_ty(ty: Ty) -> Shape {
    match ty {
        Ty::Scalar => Shape::S,
        Ty::Vec2 => Shape::V2,
        Ty::Vec3 => Shape::V3,
        Ty::Vec4 => Shape::V4,
        Ty::Mat(n) => Shape::Mat(n),
    }
}

fn ty_zero(ty: Ty) -> &'static str {
    match ty {
        Ty::Scalar => "0.0",
        Ty::Vec2 => "vec2f(0.0)",
        Ty::Vec3 => "vec3f(0.0)",
        Ty::Vec4 => "vec4f(0.0)",
        Ty::Mat(2) => "mat2x2<f32>(vec2f(0.0), vec2f(0.0))",
        Ty::Mat(3) => "mat3x3<f32>(vec3f(0.0), vec3f(0.0), vec3f(0.0))",
        Ty::Mat(_) => "mat4x4<f32>(vec4f(0.0), vec4f(0.0), vec4f(0.0), vec4f(0.0))",
    }
}

/// The arithmetic shape of an expression.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Shape {
    S,
    V2,
    V3,
    V4,
    Mat(u32),
}

impl Shape {
    fn rank(self) -> u8 {
        match self {
            Shape::S => 0,
            Shape::V2 => 1,
            Shape::V3 => 2,
            Shape::V4 => 3,
            Shape::Mat(_) => 4,
        }
    }
}

fn is_matrix(sh: Shape) -> bool {
    matches!(sh, Shape::Mat(_))
}

fn max_shape(a: Shape, b: Shape) -> Shape {
    if is_matrix(a) || is_matrix(b) {
        return Shape::Mat(4);
    }
    if a.rank() >= b.rank() {
        a
    } else {
        b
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

/// Signatures of a user-defined function.
#[derive(Clone)]
struct FuncSig {
    ret: Shape,
    params: Vec<(Ty, String)>,
}

/// Where a header input's value lives in the emitted module.
#[derive(Debug, Clone)]
enum Input {
    /// Scalar/vector uniform stored in `IsfUniforms` (binding 2).
    Uniform(Shape),
    /// An image / audio / audioFFT input mapped to an iChannel.
    Channel(u32),
}

/// Type environment.
struct Env {
    shapes: BTreeMap<String, Shape>,
    funcs: BTreeMap<String, FuncSig>,
    inputs: BTreeMap<String, Input>,
    /// Whether the entry uses the ShaderToy `mainImage(fragColor, fragCoord)`
    /// parameter names (so they must rebind to the fragment output / uv).
    shadertoy_params: bool,
}

impl Env {
    fn get(&self, name: &str) -> Shape {
        self.shapes.get(name).copied().unwrap_or(Shape::S)
    }
    fn input(&self, name: &str) -> Option<&Input> {
        self.inputs.get(name)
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
            other => other,
        })
        .collect()
}

fn member_shape(b: Shape, field: &str) -> Shape {
    match b {
        Shape::Mat(_) => Shape::V4,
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
    if x == x.trunc() && x.abs() < 1e15 {
        format!("{x:.1}")
    } else {
        format!("{x}")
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
fn audio_builtin(name: &str) -> Option<(&'static str, Shape)> {
    match name {
        "RENDERSIZE" => Some(("audio.resolution", Shape::V2)),
        "isf_FragNormCoord" | "vv_FragNormCoord" => {
            Some(("(frag_coord.xy / audio.resolution)", Shape::V2))
        }
        "TIME" | "iTime" => Some(("audio.time", Shape::S)),
        "TIMEDELTA" | "iTimeDelta" => Some(("audio.delta_time", Shape::S)),
        "u_bass" => Some(("audio.bass", Shape::S)),
        "u_mid" => Some(("audio.mid", Shape::S)),
        "u_treble" => Some(("audio.treble", Shape::S)),
        "u_energy" => Some(("audio.total_energy", Shape::S)),
        "u_spectral_flux" => Some(("audio.spectral_flux", Shape::S)),
        "FRAMEINDEX" => Some(("i32(audio.time * 60.0)", Shape::S)),
        "iSampleRate" => Some(("f32(audio.i_sample_rate)", Shape::S)),
        "iMouse" => Some(("vec2f(audio.i_mouse.xy)", Shape::V2)),
        "DATE" | "iDate" => Some((
            "vec4f(audio.i_date_year, audio.i_date_month, audio.i_date_day, audio.i_date_seconds)",
            Shape::V4,
        )),
        "iChannelResolution" => Some(("audio.i_channel_resolution", Shape::Mat(4))),
        "iResolution" => Some((
            "vec3f(audio.resolution.x, audio.resolution.y, 1.0)",
            Shape::V3,
        )),
        _ => None,
    }
}

fn global_to_skip(name: &str) -> bool {
    audio_builtin(name).is_some() && name != "RENDERSIZE" && name != "DATE"
}

#[allow(clippy::too_many_lines)]
fn texpr(e: &Expr, env: &Env) -> Result<(String, Shape), GenError> {
    match e {
        Expr::Num(n) => Ok((fmt_f32(*n), Shape::S)),
        Expr::Bool(b) => Ok((if *b { "1.0" } else { "0.0" }.to_string(), Shape::S)),
        Expr::Var(name) => var_ref(name, env),
        Expr::Member { base, field } => {
            let (b, bs) = texpr(base, env)?;
            let b = paren_if_needed(base, b);
            let sh = member_shape(bs, field);
            if bs == Shape::S {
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
                Ok((format!("{b}.{w}"), sh))
            }
        }
        Expr::Index { base, index } => {
            let (b, bsh) = texpr(base, env)?;
            let (idx, _) = texpr(index, env)?;
            let res_sh = match bsh {
                Shape::Mat(n) => match n {
                    2 => Shape::V2,
                    3 => Shape::V3,
                    _ => Shape::V4,
                },
                _ => Shape::S,
            };
            Ok((format!("{b}[i32({idx})]"), res_sh))
        }
        Expr::Unary { op, inner } => {
            let (v, vs) = texpr(inner, env)?;
            match op {
                UnOp::Neg => {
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

fn var_ref(name: &str, env: &Env) -> Result<(String, Shape), GenError> {
    if let Some(c) = math_const(name) {
        return Ok((c.to_string(), Shape::S));
    }
    match name {
        "gl_FragColor" | "fragColor" => return Ok(("frag_color".to_string(), Shape::V4)),
        "gl_FragCoord" => return Ok(("frag_coord".to_string(), Shape::V4)),
        "fragCoord" => return Ok(("frag_coord.xy".to_string(), Shape::V2)),
        _ => {}
    }
    if let Some((src, sh)) = audio_builtin(name) {
        return Ok((src.to_string(), sh));
    }
    if let Some(Input::Uniform(shape)) = env.input(name) {
        return Ok((format!("isf.{}", sanitize(name)), *shape));
    }
    if let Some(Input::Channel(n)) = env.input(name) {
        return Ok((format!("tex_iChannel{n}"), Shape::V4));
    }
    if env.funcs.contains_key(name) || env.shapes.contains_key(name) {
        return Ok((sanitize(name), env.get(name)));
    }
    Err(GenError::UnknownVariable(name.to_string()))
}

fn channel_of_var(expr_name: &str, env: &Env) -> Option<u32> {
    match env.input(expr_name) {
        Some(Input::Channel(n)) => Some(*n),
        _ => None,
    }
}

fn img_uv(which: &str, args: &[Expr], env: &Env) -> Result<String, GenError> {
    match which {
        "this" => Ok("(frag_coord.xy / audio.resolution)".to_string()),
        _ => {
            let uv = args.get(1).ok_or_else(|| {
                GenError::Internal("IMG_NORM_PIXEL/IMG_PIXEL needs a uv argument".into())
            })?;
            let (u, ush) = texpr(uv, env)?;
            let u = coerce(u, ush, Shape::V2);
            if which == "norm" {
                Ok(u)
            } else {
                Ok(format!("({u} / audio.resolution)"))
            }
        }
    }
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

fn tcall(name: &str, args: &[Expr], env: &Env) -> Result<(String, Shape), GenError> {
    // IMG_* ISF pixel-access macros.
    if let Some(which) = match name {
        "IMG_THIS_PIXEL" => Some("this"),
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
                )))
            }
        };
        let ch = channel_of_var(&img, env)
            .ok_or_else(|| GenError::UnknownVariable(format!("{img} (not an image input)")))?;
        let uv = img_uv(which, args, env)?;
        return Ok((
            format!("textureSample(tex_iChannel{ch}, samp_iChannel{ch}, {uv})"),
            Shape::V4,
        ));
    }

    // Texture sampling.
    let lower = name.to_ascii_lowercase();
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
                )))
            }
        };
        let ch = channel_of_var(&img, env)
            .ok_or_else(|| GenError::UnknownVariable(format!("{img} (not an image input)")))?;
        let uv = args
            .get(1)
            .ok_or_else(|| GenError::Internal(format!("{name} needs a coordinate argument")))?;
        let (u, ush) = texpr(uv, env)?;
        let u = coerce(u, ush, Shape::V2);
        return Ok((
            format!("textureSample(tex_iChannel{ch}, samp_iChannel{ch}, {u})"),
            Shape::V4,
        ));
    }

    // Vector / matrix constructors.
    if let Some(ty) = ctor_ty(name) {
        let mut parts = Vec::new();
        let mut shapes = Vec::new();
        for a in args {
            let (s, sh) = texpr(a, env)?;
            parts.push(s);
            shapes.push(sh);
        }
        if let Ty::Mat(n) = ty {
            // GLSL matrix constructors take column-major scalars or column
            // vectors. WGSL matrices are built from column vectors, so flatten
            // scalar arguments into columns (GLSL zero-fills the tail).
            let n = n as usize;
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
                    format!("{}({})", ty_wgsl(ty), cols.join(", ")),
                    shape_of_ty(ty),
                ));
            }
            // Vector-column form: columns already provided.
            let joined = if parts.is_empty() {
                ty_zero(ty).to_string()
            } else {
                parts.join(", ")
            };
            return Ok((format!("{}({joined})", ty_wgsl(ty)), shape_of_ty(ty)));
        }
        if parts.is_empty() {
            parts.push(ty_zero(ty).to_string());
        }
        return Ok((
            format!("{}({})", ty_wgsl(ty), parts.join(", ")),
            shape_of_ty(ty),
        ));
    }

    // Intrinsics.
    if let Some(r) = intrinsic(lower.as_str(), args, env)? {
        return Ok(r);
    }

    // User-defined function.
    if env.funcs.contains_key(name) {
        let sig = env.funcs.get(name).unwrap();
        if args.len() != sig.params.len() {
            return Err(GenError::Internal(format!(
                "call to {name} has {} args, expected {}",
                args.len(),
                sig.params.len()
            )));
        }
        let mut parts = Vec::new();
        for a in args {
            let (s, _) = texpr(a, env)?;
            parts.push(s);
        }
        return Ok((format!("{}({})", sanitize(name), parts.join(", ")), sig.ret));
    }

    Err(GenError::UnknownFunction(name.to_string()))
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
    let common = shapes.iter().copied().fold(Shape::S, max_shape);
    for (i, shape) in shapes.iter().enumerate() {
        a[i] = coerce(a[i].clone(), *shape, common);
    }
    let one = |s: String| (s, common);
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
        "atan" | "atan2" => Some(one(format!("atan2({}, {})", a[1], a[0]))),
        "sinh" => Some(one(format!("sinh({})", a[0]))),
        "cosh" => Some(one(format!("cosh({})", a[0]))),
        "tanh" => Some(one(format!("tanh({})", a[0]))),
        "exp" => Some(one(format!("exp({})", a[0]))),
        "exp2" => Some(one(format!("exp2({})", a[0]))),
        "log" => Some(one(format!("log({})", a[0]))),
        "log2" => Some(one(format!("log2({})", a[0]))),
        "sqrt" => Some(one(format!("sqrt({})", a[0]))),
        "inversesqrt" => Some(one(format!("inverseSqrt({})", a[0]))),
        "pow" => Some(one(format!("pow({}, {})", a[0], a[1]))),
        "mod" => Some(one(format!(
            "(({} - {} * floor({} / {})))",
            a[0], a[1], a[0], a[1]
        ))),
        "min" => Some(one(format!("min({}, {})", a[0], a[1]))),
        "max" => Some(one(format!("max({}, {})", a[0], a[1]))),
        "clamp" => Some(one(format!("clamp({}, {}, {})", a[0], a[1], a[2]))),
        "mix" | "lerp" => Some(one(format!("mix({}, {}, {})", a[0], a[1], a[2]))),
        "smoothstep" => Some(one(format!("smoothstep({}, {}, {})", a[0], a[1], a[2]))),
        "step" => Some(one(format!("step({}, {})", a[0], a[1]))),
        // Scalar-result intrinsics regardless of argument shape.
        "length" => Some(scalar(format!("length({})", a[0]))),
        "dot" => Some(scalar(format!("dot({}, {})", a[0], a[1]))),
        "distance" => Some(scalar(format!("distance({}, {})", a[0], a[1]))),
        "cross" => Some((format!("cross({}, {})", a[0], a[1]), Shape::V3)),
        "normalize" => Some(one(format!("normalize({})", a[0]))),
        "radians" => Some(one(format!("({} * 0.017453292519943295)", a[0]))),
        "degrees" => Some(one(format!("({} * 57.29577951308232)", a[0]))),
        "saturate" => Some(one(format!("clamp({}, 0.0, 1.0)", a[0]))),
        "faceforward" => Some(one(format!("faceForward({}, {}, {})", a[0], a[1], a[2]))),
        "reflect" => Some(one(format!("reflect({}, {})", a[0], a[1]))),
        "refract" => Some(one(format!("refract({}, {}, {})", a[0], a[1], a[2]))),
        "transpose" => Some(one(format!("transpose({})", a[0]))),
        "equal" | "lessThanEqual" => Some(scalar(format!(
            "(f32({} == {}) - f32({} == {}))",
            a[0], a[1], a[0], a[1]
        ))),
        "any" => Some(scalar(format!("select(0.0, 1.0, any(({} != 0.0)))", a[0]))),
        "all" => Some(scalar(format!("select(0.0, 1.0, all(({} != 0.0)))", a[0]))),
        _ => None,
    };
    Ok(res)
}

fn tbinary(op: BinOp, l: &Expr, r: &Expr, env: &Env) -> Result<(String, Shape), GenError> {
    use BinOp::*;
    match op {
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
            let cond = format!("{ll} {} {rr}", if op == And { "&&" } else { "||" });
            Ok((bool_num(cond), Shape::S))
        }
        Comma => {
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
            let parts: Vec<String> = flat
                .iter()
                .map(|e| texpr(e, env).map(|(s, _)| s))
                .collect::<Result<_, _>>()?;
            match parts.len() {
                2 => Ok((format!("vec2f({}, {})", parts[0], parts[1]), Shape::V2)),
                3 => Ok((
                    format!("vec3f({}, {}, {})", parts[0], parts[1], parts[2]),
                    Shape::V3,
                )),
                4 => Ok((
                    format!(
                        "vec4f({}, {}, {}, {})",
                        parts[0], parts[1], parts[2], parts[3]
                    ),
                    Shape::V4,
                )),
                _ => Ok((
                    parts.last().cloned().unwrap_or_else(|| "0.0".to_string()),
                    Shape::S,
                )),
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
            Ok((bool_num_shape(format!("{ls} {sym} {rs}"), to), to))
        }
        Add | Sub | Mul | Div | Mod => {
            let (ls, lsh) = texpr(l, env)?;
            let (rs, rsh) = texpr(r, env)?;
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
            Ok((format!("({ls} {sym} {rs})"), to))
        }
    }
}

/// Resolve an lvalue to a WGSL target expression + shape.
fn lvalue(e: &Expr, env: &Env) -> Result<(String, Shape), GenError> {
    match e {
        Expr::Var(name) => {
            if name == "gl_FragColor" || name == "fragColor" {
                Ok(("frag_color".to_string(), Shape::V4))
            } else {
                var_ref(name, env)
            }
        }
        Expr::Member { base, field } => {
            let (b, bs) = lvalue(base, env)?;
            let sh = member_shape(bs, field);
            Ok((format!("{b}.{}", swizzle_field(field)), sh))
        }
        Expr::Index { base, index } => {
            let (b, bsh) = lvalue(base, env)?;
            let (idx, _) = texpr(index, env)?;
            let res_sh = match bsh {
                Shape::Mat(n) => match n {
                    2 => Shape::V2,
                    3 => Shape::V3,
                    _ => Shape::V4,
                },
                _ => Shape::S,
            };
            Ok((format!("{b}[i32({idx})]"), res_sh))
        }
        _ => Err(GenError::BadTarget(isf_frontend::ast::expr(e))),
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
                let tsh = shape_of_ty(d.ty);
                let ty = ty_wgsl(d.ty);
                if declared.contains(&d.name) {
                    if let Some(init) = &d.init {
                        let (v, vsh) = texpr(init, env)?;
                        let v = coerce(v, vsh, env.get(&d.name));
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
        Stmt::Expr(e) => {
            if let Expr::Unary {
                op: UnOp::PostInc | UnOp::PreInc,
                inner,
            } = e
            {
                let (target, _) = lvalue(inner, env)?;
                let _ = writeln!(wgsl, "{indent}{target} += 1.0;");
                return Ok(());
            }
            if let Expr::Unary {
                op: UnOp::PostDec | UnOp::PreDec,
                inner,
            } = e
            {
                let (target, _) = lvalue(inner, env)?;
                let _ = writeln!(wgsl, "{indent}{target} -= 1.0;");
                return Ok(());
            }
            let (v, _) = texpr(e, env)?;
            let _ = writeln!(wgsl, "{indent}_ = {v};");
        }
        Stmt::Assign { lhs, op, rhs } => {
            if let Expr::Member { base, field } = lhs {
                let wgsl_field = swizzle_field(field);
                // WGSL rejects *all* swizzle assignment except single-component
                // (`v.x = ...`). Decompose multi-component writes into one
                // assignment per component.
                if wgsl_field.chars().count() >= 2 {
                    let (basev, _) = texpr(base, env)?;
                    let bv = paren_if_needed(base, basev);
                    let (rv, rsh) = texpr(rhs, env)?;
                    let rv = coerce(rv, rsh, Shape::V4);
                    let sym = assign_sym(op);
                    for (i, ch) in wgsl_field.chars().enumerate() {
                        let _ = writeln!(wgsl, "{indent}{bv}.{ch} {sym} ({rv})[{i}];");
                    }
                    return Ok(());
                }
            }
            let (target, tsh) = lvalue(lhs, env)?;
            let (rv, rsh) = texpr(rhs, env)?;
            let rv = coerce(rv, rsh, tsh);
            let sym = assign_sym(op);
            let _ = writeln!(wgsl, "{indent}{target} {sym} {rv};");
        }
        Stmt::If { cond, then, else_ } => {
            let (cv, csh) = texpr(cond, env)?;
            let cn = format!("({} != 0.0)", scalarize(cv, csh));
            let _ = writeln!(wgsl, "{indent}if ({cn}) {{");
            emit_stmt(then, depth + 1, wgsl, env, declared)?;
            match else_ {
                Some(e) => {
                    let _ = writeln!(wgsl, "{indent}}} else {{");
                    emit_stmt(e, depth + 1, wgsl, env, declared)?;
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
            emit_stmt(body, depth + 1, wgsl, env, declared)?;
            let _ = writeln!(wgsl, "{indent}}}");
        }
        Stmt::For {
            init,
            cond,
            step,
            body,
        } => {
            // Lower `for (init; cond; step) body` to `init; while (cond) {
            // body; step; }`. WGSL's own `for` continuing clause is restricted
            // (no arbitrary expressions), so a while loop is safer and
            // semantically identical for the GLSL subset ISF uses.
            if let Some(i) = init {
                emit_stmt(i, depth, wgsl, env, declared)?;
            }
            let mut cond_txt = String::new();
            if let Some(c) = cond {
                let (cv, csh) = texpr(c, env)?;
                cond_txt = format!("({} != 0.0)", scalarize(cv, csh));
            }
            let _ = writeln!(wgsl, "{indent}while ({cond_txt}) {{");
            emit_stmt(body, depth + 1, wgsl, env, declared)?;
            if let Some(s) = step {
                emit_stmt(s, depth + 1, wgsl, env, declared)?;
            }
            let _ = writeln!(wgsl, "{indent}}}");
        }
        Stmt::DoWhile { body, cond } => {
            let _ = writeln!(wgsl, "{indent}loop {{");
            emit_stmt(body, depth + 1, wgsl, env, declared)?;
            let (cv, csh) = texpr(cond, env)?;
            let cn = format!("({} != 0.0)", scalarize(cv, csh));
            let _ = writeln!(wgsl, "{indent}if (!({cn})) {{ break; }}");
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
            let _ = writeln!(wgsl, "{indent}return {v};");
        }
        Stmt::Return(None) => {
            let _ = writeln!(wgsl, "{indent}return;");
        }
        Stmt::Block(list) => {
            let _ = writeln!(wgsl, "{indent}{{");
            for s in list {
                emit_stmt(s, depth + 1, wgsl, env, declared)?;
            }
            let _ = writeln!(wgsl, "{indent}}}");
        }
    }
    Ok(())
}

fn shape_of_input(type_: &str) -> Option<(Shape, Ty)> {
    match type_ {
        "float" | "integer" | "long" | "bool" | "event" => Some((Shape::S, Ty::Scalar)),
        "point2D" => Some((Shape::V2, Ty::Vec2)),
        "color" => Some((Shape::V4, Ty::Vec4)),
        _ => None,
    }
}

/// Order `funcs` so every callee precedes its callers (post-order DFS).
fn topo_order<'a>(funcs: &'a [Function], names: &BTreeSet<String>) -> Vec<&'a Function> {
    fn callees(f: &Function, names: &BTreeSet<String>) -> Vec<String> {
        let mut out = Vec::new();
        fn walk(e: &Expr, names: &BTreeSet<String>, out: &mut Vec<String>) {
            if let Expr::Call { name, args } = e {
                if names.contains(name) {
                    out.push(name.clone());
                }
                for a in args {
                    walk(a, names, out);
                }
            }
        }
        fn walk_s(s: &Stmt, names: &BTreeSet<String>, out: &mut Vec<String>) {
            match s {
                Stmt::Expr(e) | Stmt::Assign { rhs: e, .. } => walk(e, names, out),
                Stmt::Decls(ds) => {
                    for d in ds {
                        if let Some(i) = &d.init {
                            walk(i, names, out);
                        }
                    }
                }
                Stmt::If { cond, then, else_ } => {
                    walk(cond, names, out);
                    walk_s(then, names, out);
                    if let Some(e) = else_ {
                        walk_s(e, names, out);
                    }
                }
                Stmt::While { cond, body } | Stmt::DoWhile { body, cond } => {
                    walk(cond, names, out);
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
                        walk(c, names, out);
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
                Stmt::Return(Some(e)) => walk(e, names, out),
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
    fn visit<'a>(
        f: &'a Function,
        all: &'a [Function],
        names: &BTreeSet<String>,
        visited: &mut BTreeSet<String>,
        order: &mut Vec<&'a Function>,
        stack: &mut BTreeSet<String>,
    ) {
        if visited.contains(&f.name) || !stack.insert(f.name.clone()) {
            return;
        }
        for c in callees(f, names) {
            if let Some(callee) = all.iter().find(|x| x.name == c) {
                visit(callee, all, names, visited, order, stack);
            }
        }
        stack.remove(&f.name);
        visited.insert(f.name.clone());
        order.push(f);
    }
    for f in funcs {
        let mut stack = BTreeSet::new();
        visit(f, funcs, names, &mut visited, &mut order, &mut stack);
    }
    order
}

fn emit_function(f: &Function, wgsl: &mut String, env: &Env) -> Result<(), GenError> {
    let ret = match f.ret {
        RetTy::Void => String::new(),
        RetTy::Value(ty) => format!(" -> {}", ty_wgsl(ty)),
    };
    // WGSL function parameters are immutable bindings, but GLSL allows
    // reassigning parameters. Copy each parameter into a mutable `var` of the
    // same name at the top of the body.
    let sig: Vec<String> = f
        .params
        .iter()
        .map(|(_, ty, name)| format!("arg_{}: {}", sanitize(name), ty_wgsl(*ty)))
        .collect();
    let sig = sig.join(", ");
    let _ = writeln!(wgsl, "fn {}({sig}){ret} {{", sanitize(&f.name));
    let mut env_mut = Env {
        shapes: env.shapes.clone(),
        funcs: env.funcs.clone(),
        inputs: env.inputs.clone(),
        shadertoy_params: false,
    };
    let mut declared = BTreeSet::new();
    let mut param_copy = String::new();
    for (_, ty, name) in &f.params {
        env_mut.shapes.insert(name.clone(), shape_of_ty(*ty));
        declared.insert(name.clone());
        let _ = writeln!(
            param_copy,
            "    var {}: {} = arg_{};",
            sanitize(name),
            ty_wgsl(*ty),
            sanitize(name)
        );
    }
    let _ = write!(wgsl, "{param_copy}");
    for s in &f.body {
        emit_stmt(s, 1, wgsl, &mut env_mut, &mut declared)?;
    }
    if matches!(f.ret, RetTy::Value(_)) {
        let _ = writeln!(wgsl, "    return {};", ty_zero_val(f.ret));
    }
    let _ = writeln!(wgsl, "}}");
    Ok(())
}

fn ty_zero_val(ret: RetTy) -> String {
    match ret {
        RetTy::Void => "0.0".to_string(),
        RetTy::Value(ty) => ty_zero(ty).to_string(),
    }
}

/// Lower a whole ISF program to a naga-valid WGSL fragment module.
#[allow(clippy::too_many_lines)]
pub fn render_wgsl(program: &IsfProgram) -> Result<String, GenError> {
    let mut env = Env {
        shapes: BTreeMap::new(),
        funcs: BTreeMap::new(),
        inputs: BTreeMap::new(),
        shadertoy_params: false,
    };

    // Header metadata (only the first block is honoured; later blocks are
    // typically absent).
    let header = program.metadata.first();
    let has_audio = header
        .map(|m| {
            m.inputs
                .iter()
                .any(|p| matches!(p.type_.as_str(), "audio" | "audioFFT"))
        })
        .unwrap_or(false);

    // Allocate iChannel indices: 0 = audio, 1 = audioFFT, images follow.
    let mut next_channel = 8u32; // ISF allows up to 8 image inputs.
    let mut first_image = true;
    if let Some(m) = header {
        for p in &m.inputs {
            match p.type_.as_str() {
                "audio" => {
                    env.inputs.insert(p.name.clone(), Input::Channel(0));
                }
                "audioFFT" => {
                    env.inputs.insert(p.name.clone(), Input::Channel(1));
                }
                "image" | "texture" => {
                    let ch = if !has_audio && first_image {
                        first_image = false;
                        0
                    } else {
                        let c = next_channel.min(9);
                        next_channel += 1;
                        c
                    };
                    env.inputs.insert(p.name.clone(), Input::Channel(ch));
                }
                _ => {}
            }
        }
        // Pass targets (`PASSES[].TARGET`) act as feedback image inputs.
        for p in &m.passes {
            if let Some(ref target) = p.target {
                let ch = next_channel.min(9);
                next_channel += 1;
                env.inputs.insert(target.clone(), Input::Channel(ch));
            }
        }
    }

    // Scalar/vector uniforms.
    let mut uniform_inputs: Vec<IsfInput> = Vec::new();
    if let Some(m) = header {
        for p in &m.inputs {
            if let Some((shape, _)) = shape_of_input(&p.type_) {
                env.inputs.insert(p.name.clone(), Input::Uniform(shape));
                env.shapes.insert(p.name.clone(), shape);
                uniform_inputs.push(p.clone());
            }
        }
    }

    // User functions (everything except the entry points).
    let func_names: BTreeSet<String> = program.funcs.iter().map(|f| f.name.clone()).collect();
    for f in &program.funcs {
        if matches!(f.name.as_str(), "main" | "mainImage") {
            continue;
        }
        env.funcs.insert(
            f.name.clone(),
            FuncSig {
                ret: match f.ret {
                    RetTy::Void => Shape::S,
                    RetTy::Value(ty) => shape_of_ty(ty),
                },
                params: f.params.iter().map(|(_, ty, n)| (*ty, n.clone())).collect(),
            },
        );
    }

    // Globals: record shapes.
    for g in &program.globals {
        env.shapes.insert(g.name.clone(), shape_of_ty(g.ty));
    }

    // Entry point selection.
    let entry_fn = program
        .funcs
        .iter()
        .find(|f| f.name == "mainImage")
        .or_else(|| program.funcs.iter().find(|f| f.name == "main"))
        .ok_or(GenError::NoEntryPoint)?;
    env.shadertoy_params = entry_fn.name == "mainImage";
    if env.shadertoy_params {
        env.shapes.insert("fragColor".into(), Shape::V4);
        env.shapes.insert("fragCoord".into(), Shape::V2);
    }

    // Emit header.
    let mut wgsl = String::new();
    wgsl.push_str(&crate::contract::audio_block_struct());
    let _ = writeln!(
        wgsl,
        "@group(0) @binding(0)\nvar<uniform> audio: AudioBlock;\n"
    );

    // ISF uniform struct.
    if !uniform_inputs.is_empty() {
        let _ = writeln!(wgsl, "struct IsfUniforms {{");
        for p in &uniform_inputs {
            let (_, ty) = shape_of_input(&p.type_).unwrap();
            let _ = writeln!(wgsl, "    {}: {},", sanitize(&p.name), ty_wgsl(ty));
        }
        let _ = writeln!(wgsl, "}}\n");
        let _ = writeln!(
            wgsl,
            "@group(0) @binding(2)\nvar<uniform> isf: IsfUniforms;\n"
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
        let _ = writeln!(
            wgsl,
            "@group(0) @binding({}) var tex_iChannel{n}: texture_2d<f32>;",
            crate::contract::ichannel_texture(*n)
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

    // Global private vars (except audio-block builtins, which are aliased).
    let mut global_decls: Vec<String> = Vec::new();
    for g in &program.globals {
        if g.is_uniform || global_to_skip(&g.name) {
            continue;
        }
        let _ = writeln!(
            wgsl,
            "var<private> {}: {};",
            sanitize(&g.name),
            ty_wgsl(g.ty)
        );
        global_decls.push(format!(
            "{} = {};",
            sanitize(&g.name),
            match &g.init {
                Some(i) => {
                    let (v, vsh) = texpr(i, &env)?;
                    coerce(v, vsh, shape_of_ty(g.ty))
                }
                None => ty_zero(g.ty).to_string(),
            }
        ));
    }
    if !global_decls.is_empty() {
        let _ = writeln!(wgsl);
    }

    // Helper functions.
    for f in topo_order(&program.funcs, &func_names) {
        if matches!(f.name.as_str(), "main" | "mainImage") {
            continue;
        }
        emit_function(f, &mut wgsl, &env)?;
    }

    // Entry point.
    let _ = writeln!(
        wgsl,
        "@fragment\nfn fs_main(@builtin(position) frag_coord: vec4f) -> @location(0) vec4f {{"
    );
    let _ = writeln!(wgsl, "    var frag_color: vec4f = vec4f(0.0);");

    // Global initialisers run before the shader body.
    for g in &global_decls {
        let _ = writeln!(wgsl, "    {g}");
    }

    let mut declared = BTreeSet::new();
    declared.insert("frag_color".into());
    if env.shadertoy_params {
        declared.insert("fragColor".into());
        declared.insert("fragCoord".into());
    }
    // Register module globals as declared so local decls reuse them rather than
    // redeclaring.
    for g in &program.globals {
        if !g.is_uniform && !global_to_skip(&g.name) {
            declared.insert(g.name.clone());
        }
    }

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
    use isf_frontend::parse_shader;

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

    const TEST: &str = r#"/*{
  "INPUTS": [
    { "NAME": "zoom", "TYPE": "float", "DEFAULT": 0.5 }
  ],
  "ISFVSN": "2"
}*/
void main() {
    vec2 uv = gl_FragCoord.xy / RENDERSIZE;
    float c = 0.5 + 0.5 * sin(TIME * 4.0 + uv.x * 40.0);
    gl_FragColor = vec4(c, c * zoom, 1.0 - c, 1.0);
}
"#;

    #[test]
    fn emits_fragment_module() {
        let program = parse_shader(TEST).unwrap();
        let wgsl = render_wgsl(&program).unwrap();
        assert!(wgsl.contains("@fragment"));
        assert!(wgsl.contains("fn fs_main"));
        assert!(wgsl.contains("IsfUniforms"));
        assert!(wgsl.contains("isf.zoom"));
        assert!(validate(&wgsl).is_ok(), "wgsl: {wgsl}");
    }
}

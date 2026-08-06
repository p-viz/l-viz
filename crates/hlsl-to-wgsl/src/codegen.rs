//! Lowering of the MilkDrop-HLSL AST to a naga-valid WGSL module.
//!
//! ## Mapping
//!
//! A MilkDrop shader body is a single entry body that reads shader inputs and
//! writes `ret`. The WGSL module generated here:
//!
//! - binds every *referenced* shader input (e.g. `uv`, `time`, `rad`,
//!   `texsize`) as a field of one `@uniform` block (`params`), then aliases each
//!   with a `let` so the shader code reads exactly as written;
//! - binds every referenced `sampler_*` as a 2D/3D texture plus a sampler;
//! - `tex2D(s, uv)` / `tex3D(s, uvw)` lower to `textureSample`;
//! - declares `ret` as a `var ret: vec3f` output (MilkDrop `ret` is the
//!   composite/warp output color).
//!
//! Semantics are preserved syntactically; the compute entry point exists only so
//! the module passes naga validation — a real renderer drives the bindings.
//!
//! ## Known gaps (documented for the 9,802-preset gate)
//!
//! - `ret` is typed `vec3f`; assigning a `float4` RHS is not yet handled.
//! - `for` loops, matrices (`float3x3`, ...) and `discard` are not supported.
//! - `GetBlur*` helpers are stubbed to `vec3f(0.0)`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use hlsl_frontend::{AssignOp, BinOp, Expr, ShaderProgram, Stmt, Ty, UnOp};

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
const WGSL_RESERVED: &[&str] = &["mod", "array", "vec2", "vec3", "vec4", "bool", "f32", "i32"];

/// Make an identifier safe to emit as a WGSL name.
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
    }
}

/// Zero value for a type, used when a `var` has no initializer.
fn ty_zero(ty: Ty) -> &'static str {
    match ty {
        Ty::Scalar => "0.0",
        Ty::Vec2 => "vec2f(0.0)",
        Ty::Vec3 => "vec3f(0.0)",
        Ty::Vec4 => "vec4f(0.0)",
    }
}

/// WGSL type for each known shader input.
fn input_type(name: &str) -> Option<&'static str> {
    let scalar = [
        "time", "fps", "frame", "progress", "rad", "ang", "bass", "mid", "treb", "vol", "bass_att",
        "mid_att", "treb_att", "vol_att",
    ];
    if scalar.contains(&name) {
        return Some("f32");
    }
    if (1..=32).any(|i| name == format!("q{i}")) {
        return Some("f32");
    }
    match name {
        "uv" | "uv_orig" => Some("vec2f"),
        "hue_shader" => Some("vec3f"),
        "aspect" | "texsize" | "rand_preset" | "rand_frame" | "slow_roam_cos" | "slow_roam_sin"
        | "roam_cos" | "roam_sin" => Some("vec4f"),
        _ if name.starts_with("_qa") || name.starts_with("_qb") => Some("vec4f"),
        _ => None,
    }
}

/// Math constants MilkDrop exposes (inlined as literals).
fn math_const(name: &str) -> Option<&'static str> {
    let v = match name {
        "M_PI" => "3.141592653589793",
        "M_PI_2" => "1.5707963267948966",
        "M_PI_4" => "0.7853981633974483",
        "M_PI2" | "M_TWOPI" | "M_2PI" => "6.283185307179586",
        "M_INV_PI" => "0.3183098861837907",
        "M_INV_PI2" | "M_2_INV_PI" => "0.6366197723675814",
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

/// Every non-type identifier read/written by the program.
///
/// Returns declared locals, referenced variables, and (sampler -> is_3d)
/// texture bindings.
fn analyse(
    program: &ShaderProgram,
) -> (BTreeSet<String>, BTreeSet<String>, BTreeMap<String, bool>) {
    let mut declared = BTreeSet::new();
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
                if name == "tex2D" || name == "tex3D" {
                    if let Some(Expr::Var(s)) = args.first() {
                        samplers
                            .entry(s.clone())
                            .and_modify(|is3d| *is3d |= name == "tex3D")
                            .or_insert(name == "tex3D");
                    }
                }
                for a in args {
                    walk_expr(a, referenced, samplers);
                }
            }
            Expr::Member { base, .. } => walk_expr(base, referenced, samplers),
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
        declared: &mut BTreeSet<String>,
        referenced: &mut BTreeSet<String>,
        samplers: &mut BTreeMap<String, bool>,
    ) {
        match s {
            Stmt::Decls(decls) => {
                for d in decls {
                    declared.insert(d.name.clone());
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
                walk_stmt(then, declared, referenced, samplers);
                if let Some(e) = else_ {
                    walk_stmt(e, declared, referenced, samplers);
                }
            }
            Stmt::Block(list) => {
                for s in list {
                    walk_stmt(s, declared, referenced, samplers);
                }
            }
        }
    }

    for s in &program.body {
        walk_stmt(s, &mut declared, &mut referenced, &mut samplers);
    }
    (declared, referenced, samplers)
}

/// Lower a whole shader to a naga-valid WGSL module.
pub fn render_wgsl(program: &ShaderProgram) -> Result<String, GenError> {
    let (declared, referenced, samplers) = analyse(program);

    // Inputs: referenced but neither declared nor constants nor `ret`.
    let mut inputs = BTreeSet::new();
    for name in referenced {
        if name == "ret" || declared.contains(&name) || math_const(&name).is_some() {
            continue;
        }
        if input_type(&name).is_none() {
            return Err(GenError::UnknownVariable(name));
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

    wgsl.push_str("@compute @workgroup_size(1)\nfn compute_main() {\n");

    // Alias the referenced inputs.
    for name in &inputs {
        let _ = writeln!(
            wgsl,
            "    let {} = params.{};",
            sanitize(name),
            sanitize(name)
        );
    }

    // `ret` is the shader output color.
    wgsl.push_str("    var ret: vec3f = vec3f(0.0);\n");

    for s in &program.body {
        emit_stmt(s, 1, &mut wgsl)?;
    }

    wgsl.push_str("}\n");
    Ok(wgsl)
}

fn emit_stmt(s: &Stmt, depth: usize, wgsl: &mut String) -> Result<(), GenError> {
    let indent = "    ".repeat(depth);
    match s {
        Stmt::Decls(decls) => {
            for d in decls {
                let ty = ty_wgsl(d.ty);
                match &d.init {
                    Some(init) => {
                        let v = expr(init)?;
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
            let _ = writeln!(wgsl, "{indent}let _ = {};", expr(e)?);
        }
        Stmt::Assign { lhs, op, rhs } => {
            let target = lvalue(lhs)?;
            let rhs = expr(rhs)?;
            let assign = match op {
                AssignOp::Eq => format!("{target} = {rhs};"),
                AssignOp::AddEq => format!("{target} += {rhs};"),
                AssignOp::SubEq => format!("{target} -= {rhs};"),
                AssignOp::MulEq => format!("{target} *= {rhs};"),
                AssignOp::DivEq => format!("{target} /= {rhs};"),
                AssignOp::ModEq => format!("{target} %= {rhs};"),
            };
            let _ = writeln!(wgsl, "{indent}{assign}");
        }
        Stmt::If { cond, then, else_ } => {
            let cond = cond_expr(cond)?;
            let _ = writeln!(wgsl, "{indent}if ({cond}) {{");
            emit_stmt(then, depth + 1, wgsl)?;
            match else_ {
                Some(e) => {
                    let _ = writeln!(wgsl, "{indent}}} else {{");
                    emit_stmt(e, depth + 1, wgsl)?;
                    let _ = writeln!(wgsl, "{indent}}}");
                }
                None => {
                    let _ = writeln!(wgsl, "{indent}}}");
                }
            }
        }
        Stmt::Block(list) => {
            let _ = writeln!(wgsl, "{indent}{{");
            for s in list {
                emit_stmt(s, depth + 1, wgsl)?;
            }
            let _ = writeln!(wgsl, "{indent}}}");
        }
    }
    Ok(())
}

/// Render an assignment target (variable, or a member of one).
fn lvalue(e: &Expr) -> Result<String, GenError> {
    match e {
        Expr::Var(name) => Ok(sanitize(name)),
        Expr::Member { base, field } => {
            if let Expr::Var(name) = base.as_ref() {
                Ok(format!("{}.{field}", sanitize(name)))
            } else {
                Err(GenError::BadTarget(field.clone()))
            }
        }
        other => Err(GenError::BadTarget(hlsl_frontend::ast::expr(other))),
    }
}

/// Render a condition (scalar non-zero test).
fn cond_expr(e: &Expr) -> Result<String, GenError> {
    Ok(format!("({} != 0.0)", expr(e)?))
}

fn expr(e: &Expr) -> Result<String, GenError> {
    let out = match e {
        Expr::Num(n) => fmt_f32(*n),
        Expr::Bool(b) => if *b { "1.0" } else { "0.0" }.to_string(),
        Expr::Var(name) => {
            if let Some(c) = math_const(name) {
                c.to_string()
            } else {
                sanitize(name)
            }
        }
        Expr::Member { base, field } => {
            let b = expr(base)?;
            let b = if matches!(base.as_ref(), Expr::Binary { .. } | Expr::Unary { .. }) {
                format!("({b})")
            } else {
                b
            };
            format!("{b}.{field}")
        }
        Expr::Call { name, args } => call(name, args)?,
        Expr::Unary { op, inner } => {
            let v = expr(inner)?;
            match op {
                UnOp::Neg => format!("(-{v})"),
                UnOp::Not => format!("select(0.0, 1.0, {v} == 0.0)"),
            }
        }
        Expr::Binary { op, l, r } => binary(*op, expr(l)?, expr(r)?),
        Expr::Ternary { cond, t, f } => {
            let c = cond_expr(cond)?;
            format!("select({}, {}, {c})", expr(f)?, expr(t)?)
        }
    };
    Ok(out)
}

fn bool_num(cond: String) -> String {
    format!("select(0.0, 1.0, {cond})")
}

fn binary(op: BinOp, l: String, r: String) -> String {
    match op {
        BinOp::Add => format!("({l} + {r})"),
        BinOp::Sub => format!("({l} - {r})"),
        BinOp::Mul => format!("({l} * {r})"),
        BinOp::Div => format!("({l} / {r})"),
        BinOp::Mod => format!("({l} % {r})"),
        BinOp::Lt => bool_num(format!("{l} < {r}")),
        BinOp::LtEq => bool_num(format!("{l} <= {r}")),
        BinOp::Gt => bool_num(format!("{l} > {r}")),
        BinOp::GtEq => bool_num(format!("{l} >= {r}")),
        BinOp::EqEq => bool_num(format!("{l} == {r}")),
        BinOp::NotEq => bool_num(format!("{l} != {r}")),
        BinOp::And => bool_num(format!("{l} != 0.0 && {r} != 0.0")),
        BinOp::Or => bool_num(format!("{l} != 0.0 || {r} != 0.0")),
        BinOp::BitAnd => format!("f32(i32({l}) & i32({r}))"),
        BinOp::BitOr => format!("f32(i32({l}) | i32({r}))"),
        BinOp::BitXor => format!("f32(i32({l}) ^ i32({r}))"),
        BinOp::ShiftL => format!("f32(i32({l}) << i32({r}))"),
        BinOp::ShiftR => format!("f32(i32({l}) >> i32({r}))"),
    }
}

fn call(name: &str, args: &[Expr]) -> Result<String, GenError> {
    // Vector constructors.
    let constructor = match name {
        "float2" | "half2" => Some("vec2f"),
        "float3" | "half3" => Some("vec3f"),
        "float4" | "half4" => Some("vec4f"),
        _ => None,
    };
    if let Some(wgsl) = constructor {
        let parts: Result<Vec<String>, GenError> = args.iter().map(expr).collect();
        let parts = parts?;
        return Ok(format!("{wgsl}({})", parts.join(", ")));
    }
    if name == "float" || name == "half" {
        let v = expr(&args[0])?;
        return Ok(v);
    }
    if name == "int" {
        let v = expr(&args[0])?;
        return Ok(format!("trunc({v})"));
    }

    // Texture sampling.
    if name == "tex2D" || name == "tex3D" {
        let sampler = match args.first() {
            Some(Expr::Var(s)) => s,
            _ => {
                return Err(GenError::Internal(format!(
                    "{name} first argument must be a sampler variable"
                )))
            }
        };
        let tex = format!("tex_{}", sanitize(sampler));
        let samp = format!("samp_{}", sanitize(sampler));
        let uv = expr(&args[1])?;
        let _ = tex;
        // `textureSample` is fragment-only; the compute-stage equivalent with an
        // explicit LOD keeps the module naga-valid.
        return Ok(format!("textureSampleLevel({tex}, {samp}, {uv}, 0.0)"));
    }

    // Math intrinsics.
    let a = expr(&args[0])?;
    let out = match name {
        "abs" | "floor" | "sqrt" | "sin" | "cos" | "tan" | "asin" | "acos" | "ceil" | "sign"
        | "frac" | "exp" | "log" => {
            let f = match name {
                "frac" => "fract",
                "exp" => "exp2",
                "log" => "log2",
                other => other,
            };
            format!("{f}({a})")
        }
        "saturate" => format!("clamp({a}, 0.0, 1.0)"),
        "atan" => {
            if args.len() >= 2 {
                format!("atan2({a}, {})", expr(&args[1])?)
            } else {
                format!("atan({a})")
            }
        }
        "pow" => format!("pow({a}, {})", expr(&args[1])?),
        "max" => format!("max({a}, {})", expr(&args[1])?),
        "min" => format!("min({a}, {})", expr(&args[1])?),
        "lerp" => format!("mix({a}, {}, {})", expr(&args[1])?, expr(&args[2])?),
        "atan2" => format!("atan2({a}, {})", expr(&args[1])?),
        "dot" => format!("dot({a}, {})", expr(&args[1])?),
        "length" => format!("length({a})"),
        "normalize" => format!("normalize({a})"),
        "cross" => format!("cross({a}, {})", expr(&args[1])?),
        "lum" => format!("dot({a}, vec3f(0.2126, 0.7152, 0.0722))"),
        "step" => format!("step({a}, {})", expr(&args[1])?),
        "GetBlur1" | "GetBlur2" | "GetBlur3" => "vec3f(0.0)".to_string(),
        _ => return Err(GenError::UnknownFunction(name.to_string())),
    };
    Ok(out)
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
        assert!(wgsl.contains("var ret: vec3f"));
        assert!(wgsl.contains(
            "textureSampleLevel(tex_sampler_fw_noise_lq, samp_sampler_fw_noise_lq, uv, 0.0)"
        ));
        assert!(wgsl.contains("let uv = params.uv;"));
        assert!(wgsl.contains("var tex_sampler_fw_noise_lq: texture_2d<f32>;"));
    }

    #[test]
    fn rejects_unknown_variable() {
        let program = parse("shader_body { ret = mystery + 1.0; }").unwrap();
        let err = render_wgsl(&program).unwrap_err();
        assert!(matches!(err, GenError::UnknownVariable(_)));
    }

    #[test]
    fn inlines_math_constants() {
        let wgsl = render("shader_body { float a = M_PI_2 * 2.0; ret = float3(a); }");
        assert!(wgsl.contains("1.5707963267948966 * 2.0"));
    }
}

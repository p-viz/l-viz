//! Mapping of ISF metadata to `GlslConfig` and lowering via `glsl-to-wgsl`.

use std::collections::{BTreeMap, BTreeSet};

pub use glsl_to_wgsl::{
    CustomUniformBlock, CustomUniformField, EntryConvention, GenError, GlslConfig, Shape, sanitize,
    shape_of_ty,
};
use isf_frontend::ast::{IsfProgram, Ty};

fn shape_of_input(type_: &str) -> Option<(Shape, Ty)> {
    match type_ {
        "float" | "integer" | "long" | "bool" | "event" => Some((Shape::S, Ty::Scalar)),
        "point2D" => Some((Shape::V2, Ty::Vec2)),
        "point3D" => Some((Shape::V3, Ty::Vec3)),
        "color" => Some((Shape::V4, Ty::Vec4)),
        _ => None,
    }
}

/// The WGSL uniform-field type a scalar `IsfUniforms` member is emitted under,
/// matching the type the host writes for that ISF input kind (integer → `i32`,
/// bool → `u32`, everything else `f32`).
fn uniform_field_type(type_: &str) -> &'static str {
    match type_ {
        "integer" | "long" => "i32",
        "bool" => "u32",
        _ => "f32",
    }
}

/// The WGSL uniform-field type for a non-scalar input's declared `Ty`.
fn uniform_field_type_of(ty: &Ty) -> String {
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

fn build_isf_config(program: &IsfProgram, pass_index: f64) -> GlslConfig {
    let header = program.metadata.first();

    let has_audio = header
        .map(|m| {
            m.inputs
                .iter()
                .any(|p| matches!(p.type_.as_str(), "audio" | "audioFFT"))
        })
        .unwrap_or(false);

    let mut channel_bindings = BTreeMap::new();
    let mut flipped_y_channels = BTreeSet::new();
    let mut next_channel = if has_audio { 2u32 } else { 0u32 };
    if let Some(m) = header {
        for p in &m.inputs {
            match p.type_.as_str() {
                "audio" => {
                    channel_bindings.insert(p.name.clone(), 0);
                }
                "audioFFT" => {
                    channel_bindings.insert(p.name.clone(), 1);
                }
                "image" | "texture" => {
                    let ch = next_channel.min(9);
                    next_channel += 1;
                    channel_bindings.insert(p.name.clone(), ch);
                }
                _ => {}
            }
        }
        for p in &m.passes {
            if let Some(ref target) = p.target {
                let ch = next_channel.min(9);
                next_channel += 1;
                channel_bindings.insert(target.clone(), ch);
                // Render-target pass buffers are written with bottom-left GLSL
                // coordinates (`frag_coord.y = H - pos.y`), so sampling them
                // in subsequent passes flips `v` to align with wgpu's top-left
                // texture UV origin.
                flipped_y_channels.insert(ch);
            }
        }
    }

    let mut uniform_fields = Vec::new();
    if let Some(m) = header {
        for p in &m.inputs {
            if let Some((shape, ty)) = shape_of_input(&p.type_) {
                let field_ty = if matches!(ty, Ty::Scalar) {
                    uniform_field_type(&p.type_).to_string()
                } else {
                    uniform_field_type_of(&ty)
                };
                uniform_fields.push(CustomUniformField {
                    name: p.name.clone(),
                    wgsl_type: field_ty,
                    shape,
                });
            }
        }
    }

    let custom_uniform_block = if uniform_fields.is_empty() {
        None
    } else {
        Some(CustomUniformBlock {
            struct_name: "IsfUniforms".into(),
            group: 0,
            binding: 2,
            instance_name: "isf".into(),
            fields: uniform_fields,
        })
    };

    GlslConfig {
        entry_convention: EntryConvention::Auto,
        pass_index,
        custom_uniform_block,
        channel_bindings,
        channel_kinds: Default::default(),
        flipped_y_channels,
    }
}

/// Lower a whole ISF program to a single naga-valid WGSL fragment module
/// (specializing `PASSINDEX` to the final pass when `PASSES` is declared).
pub fn render_wgsl(program: &IsfProgram) -> Result<String, GenError> {
    let header = program.metadata.first();
    let last_pass_index = header
        .map(|m| m.passes.len().saturating_sub(1) as f64)
        .unwrap_or(0.0);
    let config = build_isf_config(program, last_pass_index);
    glsl_to_wgsl::render_wgsl(&program.to_glsl(), &config)
}

/// Lower every pass declared in `PASSES` to its own WGSL fragment module
/// (`pass_index = 0.0, 1.0, ..., N - 1`).
///
/// Returns an empty `Vec` when the shader declares no `PASSES` block.
pub fn render_passes_wgsl(program: &IsfProgram) -> Result<Vec<String>, GenError> {
    let pass_count = program
        .metadata
        .first()
        .map(|m| m.passes.len())
        .unwrap_or(0);
    if pass_count == 0 {
        return Ok(Vec::new());
    }
    let glsl = program.to_glsl();
    let mut out = Vec::with_capacity(pass_count);
    for idx in 0..pass_count {
        let config = build_isf_config(program, idx as f64);
        out.push(glsl_to_wgsl::render_wgsl(&glsl, &config)?);
    }
    Ok(out)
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

    #[test]
    fn integer_and_bool_uniforms_match_host_field_types() {
        let src = r#"/*{
  "INPUTS": [
    { "NAME": "level", "TYPE": "integer", "DEFAULT": 3 },
    { "NAME": "warp", "TYPE": "bool", "DEFAULT": true },
    { "NAME": "strength", "TYPE": "float", "DEFAULT": 0.5 }
  ],
  "ISFVSN": "2"
}*/
void main() {
    vec2 uv = gl_FragCoord.xy / RENDERSIZE;
    float c = (level > 1 ? strength : 0.0) + (warp ? 0.1 : 0.0);
    c *= float(level);
    gl_FragColor = vec4(c * uv.x, warp ? c : 0.0, strength, 1.0);
}
"#;
        let wgsl = render_wgsl(&parse_shader(src).unwrap()).unwrap();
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
        let wgsl = render_wgsl(&parse_shader(src).unwrap()).unwrap();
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
        let src = r#"/*{
  "INPUTS": [
    { "NAME": "imgA", "TYPE": "image" },
    { "NAME": "imgB", "TYPE": "image" },
    { "NAME": "imgC", "TYPE": "image" }
  ],
  "ISFVSN": "2"
}*/
void main() {
    vec4 a = IMG_THIS_PIXEL(imgA);
    vec4 b = IMG_THIS_PIXEL(imgB);
    vec4 c = IMG_THIS_PIXEL(imgC);
    gl_FragColor = a + b + c;
}
"#;
        let wgsl = render_wgsl(&parse_shader(src).unwrap()).unwrap();
        assert!(wgsl.contains("tex_iChannel0"), "imgA -> channel 0:\n{wgsl}");
        assert!(wgsl.contains("tex_iChannel1"), "imgB -> channel 1:\n{wgsl}");
        assert!(wgsl.contains("tex_iChannel2"), "imgC -> channel 2:\n{wgsl}");
        assert!(validate(&wgsl).is_ok(), "wgsl: {wgsl}");
    }

    #[test]
    fn local_variable_shadows_module_global() {
        let src = r#"
float col = 1.0;
void main() {
    vec3 col = vec3(0.1, 0.2, 0.3);
    gl_FragColor = vec4(col, 1.0);
}
"#;
        let wgsl = render_wgsl(&parse_shader(src).unwrap()).unwrap();
        assert!(
            wgsl.contains("var<private> col: f32;"),
            "global declared:\n{wgsl}"
        );
        assert!(
            wgsl.contains("var col: vec3f = vec3f(0.1, 0.2, 0.3);"),
            "local shadows global:\n{wgsl}"
        );
        assert!(validate(&wgsl).is_ok(), "wgsl: {wgsl}");
    }

    #[test]
    fn local_variable_shadows_isf_uniform() {
        let src = r#"/*{
  "INPUTS": [
    { "NAME": "mouse", "TYPE": "point2D" }
  ],
  "ISFVSN": "2"
}*/
vec4 customMouse = vec4(mouse, 0.0, 1.0);
void main() {
    vec2 mouse = vec2(0.5, 0.5);
    if (customMouse.z < 1.0) {
        mouse = vec2(0.0, -0.05);
    }
    gl_FragColor = vec4(mouse, 0.0, 1.0);
}
"#;
        let wgsl = render_wgsl(&parse_shader(src).unwrap()).unwrap();
        assert!(
            wgsl.contains("isf.mouse"),
            "top-level uses isf.mouse:\n{wgsl}"
        );
        assert!(
            wgsl.contains("var mouse: vec2f = vec2f(0.5, 0.5);"),
            "local declared:\n{wgsl}"
        );
        assert!(
            wgsl.contains("mouse = vec2f(0.0, (-0.05));"),
            "local assigned:\n{wgsl}"
        );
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
        let wgsl = render_wgsl(&parse_shader(src).unwrap()).unwrap();
        assert!(validate(&wgsl).is_ok(), "wgsl: {wgsl}");
    }

    #[test]
    fn multipass_isf_emits_per_pass_wgsl_with_frameindex_and_flipped_y() {
        let src = r#"/*{
  "INPUTS": [
    { "NAME": "speed", "TYPE": "float", "DEFAULT": 1.0 }
  ],
  "PASSES": [
    { "TARGET": "timeBuffer", "PERSISTENT": true, "FLOAT": true, "WIDTH": 1, "HEIGHT": 1 },
    { "TARGET": "sceneBuffer", "FLOAT": true },
    { "TARGET": "finalOutput" }
  ],
  "ISFVSN": "2"
}*/
vec4 blur(sampler2D tex, vec2 uv) {
    return texture(tex, uv);
}
void main() {
    if (PASSINDEX == 0) {
        vec4 prev = IMG_NORM_PIXEL(timeBuffer, vec2(0.5));
        float t = (FRAMEINDEX == 0) ? 0.0 : prev.r + speed * TIMEDELTA;
        gl_FragColor = vec4(t, 0.0, 0.0, 1.0);
    } else if (PASSINDEX == 1) {
        float t = IMG_PIXEL(timeBuffer, vec2(0.5)).r;
        vec2 sz = IMG_SIZE(timeBuffer);
        gl_FragColor = vec4(sin(t), sz.x, 0.0, 1.0);
    } else {
        gl_FragColor = blur(sceneBuffer, isf_FragNormCoord);
    }
}
"#;
        let program = parse_shader(src).unwrap();
        let passes = render_passes_wgsl(&program).unwrap();
        assert_eq!(passes.len(), 3);
        for (idx, wgsl) in passes.iter().enumerate() {
            assert!(
                validate(wgsl).is_ok(),
                "pass {idx} failed naga validation:\n{wgsl}"
            );
            assert!(
                wgsl.contains("f32(audio.frame)"),
                "pass {idx} should lower FRAMEINDEX to f32(audio.frame):\n{wgsl}"
            );
            assert!(
                wgsl.contains("textureDimensions(tex_iChannel0, 0u)"),
                "pass {idx} should use textureDimensions for IMG_PIXEL/IMG_SIZE:\n{wgsl}"
            );
            assert!(
                wgsl.contains("1.0 - ("),
                "pass {idx} should flip Y when sampling pass targets:\n{wgsl}"
            );
        }
        assert_ne!(passes[0], passes[1], "pass 0 and pass 1 must differ");
        assert_ne!(passes[1], passes[2], "pass 1 and pass 2 must differ");
        assert!(
            passes[0].contains("0.0 == 0.0") || passes[0].contains("0.0 == 0"),
            "pass 0 should specialize PASSINDEX to 0.0:\n{}",
            passes[0]
        );
        assert!(
            passes[1].contains("1.0 == 1.0") || passes[1].contains("1.0 == 1"),
            "pass 1 should specialize PASSINDEX to 1.0:\n{}",
            passes[1]
        );
        assert!(
            passes[2].contains("2.0 == 1.0") || passes[2].contains("2.0 == 1"),
            "pass 2 should specialize PASSINDEX to 2.0:\n{}",
            passes[2]
        );
    }
}

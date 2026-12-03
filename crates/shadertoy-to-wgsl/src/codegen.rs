//! Lowering of Shadertoy programs to WGSL fragment shaders.

use std::collections::{BTreeMap, BTreeSet};

use glsl_frontend::ast::GlslProgram;
pub use glsl_to_wgsl::{
    ChannelKind, CustomUniformBlock, CustomUniformField, EntryConvention, GenError, GlslConfig,
    Shape, sanitize, shape_of_ty,
};
use shadertoy_frontend::{ShadertoyPass, ShadertoyProgram, detect_ichannels};

/// Render WGSL for a single Shadertoy pass.
pub fn render_pass_wgsl(pass: &ShadertoyPass) -> Result<String, GenError> {
    let mut channel_bindings = BTreeMap::new();
    for inp in &pass.inputs {
        channel_bindings.insert(format!("iChannel{}", inp.channel), inp.channel as u32);
    }
    for ch in detect_ichannels(&pass.code) {
        channel_bindings.insert(format!("iChannel{ch}"), ch as u32);
    }
    // Channel dimensionality follows the JSON input type: `cubemap` channels
    // are cube-sampled (vec3 direction) and `volume` channels are 3D textures;
    // everything else is a plain 2D texture.
    let mut channel_kinds = BTreeMap::new();
    let mut flipped_y_channels = BTreeSet::new();
    for inp in &pass.inputs {
        let kind = match inp.type_.as_str() {
            "cubemap" => ChannelKind::Cube,
            "volume" => ChannelKind::D3,
            _ => ChannelKind::D2,
        };
        channel_kinds.insert(inp.channel as u32, kind);
        // Buffer passes render with OpenGL bottom-left coordinates
        // (`frag_coord.y = H - pos.y`), so sampling a buffer channel must flip
        // `v` (`1.0 - uv.y`) to align with wgpu's top-left texture origin.
        if inp.type_ == "buffer" {
            flipped_y_channels.insert(inp.channel as u32);
        }
    }
    let config = GlslConfig {
        entry_convention: EntryConvention::MainImage,
        pass_index: pass.pass_index as f64,
        custom_uniform_block: None,
        channel_bindings,
        channel_kinds,
        flipped_y_channels,
    };
    glsl_to_wgsl::render_wgsl(&pass.program, &config)
}

/// Render WGSL for a single GlslProgram (used for raw GLSL fallback).
pub fn render_wgsl(program: &GlslProgram) -> Result<String, GenError> {
    let config = GlslConfig::shadertoy_default();
    glsl_to_wgsl::render_wgsl(program, &config)
}

/// Render WGSL for an entire ShadertoyProgram, returning per-pass WGSL.
pub fn render_effect_wgsl(program: &ShadertoyProgram) -> Result<Vec<(String, String)>, GenError> {
    let mut out = Vec::new();
    for pass in &program.passes {
        let wgsl = render_pass_wgsl(pass)?;
        out.push((pass.name.clone(), wgsl));
    }
    Ok(out)
}

/// Convenience: render the Image pass only (or the first pass) as a single WGSL module.
pub fn render_image_wgsl(program: &ShadertoyProgram) -> Result<String, GenError> {
    let image_pass = program
        .passes
        .iter()
        .find(|p| p.ty == "image")
        .or(program.passes.first())
        .ok_or(GenError::NoEntryPoint)?;
    render_pass_wgsl(image_pass)
}

#[cfg(test)]
mod tests {
    use super::*;
    use shadertoy_frontend::parse_json;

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
    fn renders_shadertoy_main_image() {
        let src = r#"
void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec2 uv = fragCoord / iResolution.xy;
    fragColor = vec4(uv, 0.5 + 0.5 * sin(iTime), 1.0);
}
"#;
        let prog = parse_json(src).unwrap();
        let wgsl = render_image_wgsl(&prog).unwrap();
        assert!(wgsl.contains("@fragment"));
        assert!(wgsl.contains("fn fs_main"));
        assert!(validate(&wgsl).is_ok(), "wgsl:\n{wgsl}");
    }

    #[test]
    fn cubemap_input_emits_cube_binding() {
        let json = r#"{"ver":"0.1","renderpass":[{"name":"Image","type":"image","code":"void mainImage(out vec4 fragColor, in vec2 fragCoord){ vec3 d = normalize(vec3(fragCoord.xy, 1.0)); fragColor = texture(iChannel1, d); }","inputs":[{"channel":0,"type":"musicstream","id":123456,"filepath":"https://soundcloud.com/a/track"},{"channel":1,"type":"cubemap","id":"XdX3zn","filepath":"/media/a/488bd40303a2e2b9a71987e48c66ef41f5e937174bf316d3ed0e86410784b919.jpg"}],"outputs":[{"channel":0,"id":"4dfGRr"}]}]}"#;
        let prog = parse_json(json).unwrap();
        let wgsl = render_image_wgsl(&prog).unwrap();
        assert!(
            wgsl.contains("var tex_iChannel1: texture_cube<f32>;"),
            "cubemap input must emit texture_cube binding:\n{wgsl}"
        );
        assert!(
            !wgsl.contains(".rg)"),
            "vec3 cube coord must not be truncated:\n{wgsl}"
        );
        assert!(validate(&wgsl).is_ok(), "wgsl:\n{wgsl}");
    }

    #[test]
    fn volume_input_emits_3d_binding() {
        let json = r#"{"ver":"0.1","renderpass":[{"name":"Image","type":"image","code":"void mainImage(out vec4 fragColor, in vec2 fragCoord){ vec2 uv = fragCoord / iResolution.xy; fragColor = texture(iChannel0, vec3(uv, fract(iTime))); }","inputs":[{"channel":0,"type":"volume","id":"0","filepath":"/media/a/27012b4eadd0c3ce12498b867058e4f717ce79e10a99568cca461682d84a4b04.bin"}],"outputs":[{"channel":0,"id":"4dfGRr"}]}]}"#;
        let prog = parse_json(json).unwrap();
        let wgsl = render_image_wgsl(&prog).unwrap();
        assert!(
            wgsl.contains("var tex_iChannel0: texture_3d<f32>;"),
            "volume input must emit texture_3d binding:\n{wgsl}"
        );
        assert!(validate(&wgsl).is_ok(), "wgsl:\n{wgsl}");
    }

    #[test]
    fn explicit_sampler_declarations_are_stripped() {
        let src = r#"
uniform samplerCube iChannel1;
uniform sampler3D iChannel0;
void mainImage(out vec4 fragColor, in vec2 fragCoord) {
    vec3 d = normalize(vec3(fragCoord.xy, 1.0));
    fragColor = texture(iChannel1, d) + texture(iChannel0, vec3(0.5));
}
"#;
        let prog = parse_json(src).unwrap();
        assert_eq!(prog.passes.len(), 1, "explicit declarations should parse");
        let wgsl = render_image_wgsl(&prog).unwrap();
        assert!(
            !wgsl.contains("samplerCube") && !wgsl.contains("sampler3D"),
            "GLSL sampler type names must not leak into WGSL:\n{wgsl}"
        );
    }

    #[test]
    fn buffer_channel_flips_y_while_audio_channel_does_not() {
        let json = r#"{"ver":"0.1","renderpass":[
            {"name":"Buffer A","type":"buffer","code":"void mainImage(out vec4 fragColor, in vec2 fragCoord){ vec2 uv = fragCoord / iResolution.xy; vec4 a = texture(iChannel0, vec2(uv.x, 0.0)); vec4 prev = texture(iChannel3, uv); fragColor = a + prev; }","inputs":[{"channel":0,"type":"mic","id":"XdXGRr"},{"channel":3,"type":"buffer","id":"4dXGR8"}],"outputs":[{"channel":0,"id":"4dXGR8"}]},
            {"name":"Image","type":"image","code":"void mainImage(out vec4 fragColor, in vec2 fragCoord){ vec2 uv = fragCoord / iResolution.xy; fragColor = texture(iChannel0, uv); }","inputs":[{"channel":0,"type":"buffer","id":"4dXGR8"}],"outputs":[{"channel":0,"id":"4dfGRr"}]}
        ]}"#;
        let prog = parse_json(json).unwrap();
        let passes = render_effect_wgsl(&prog).unwrap();
        assert_eq!(passes.len(), 2);
        let (_, buf_wgsl) = passes.iter().find(|(n, _)| n == "Buffer A").unwrap();
        let (_, img_wgsl) = passes.iter().find(|(n, _)| n == "Image").unwrap();
        assert!(validate(buf_wgsl).is_ok(), "buf_wgsl:\n{buf_wgsl}");
        assert!(validate(img_wgsl).is_ok(), "img_wgsl:\n{img_wgsl}");
        assert!(
            buf_wgsl.contains("textureSample(tex_iChannel3, samp_iChannel3, vec2f(")
                && buf_wgsl.contains("1.0 - ("),
            "Buffer A feedback channel 3 must flip Y:\n{buf_wgsl}"
        );
        assert!(
            buf_wgsl.contains("textureSample(tex_iChannel0, samp_iChannel0, vec2f(uv.x, 0.0))"),
            "Buffer A audio channel 0 must NOT flip Y:\n{buf_wgsl}"
        );
        assert!(
            img_wgsl.contains("1.0 - ("),
            "Image buffer channel 0 must flip Y:\n{img_wgsl}"
        );
    }
}

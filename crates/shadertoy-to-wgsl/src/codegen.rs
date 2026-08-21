//! Lowering of Shadertoy programs to WGSL fragment shaders.

use std::collections::BTreeMap;

use glsl_frontend::ast::GlslProgram;
pub use glsl_to_wgsl::{
    sanitize, shape_of_ty, CustomUniformBlock, CustomUniformField, EntryConvention, GenError,
    GlslConfig, Shape,
};
use shadertoy_frontend::{detect_ichannels, ShadertoyPass, ShadertoyProgram};

/// Render WGSL for a single Shadertoy pass.
pub fn render_pass_wgsl(pass: &ShadertoyPass) -> Result<String, GenError> {
    let mut channel_bindings = BTreeMap::new();
    for inp in &pass.inputs {
        channel_bindings.insert(format!("iChannel{}", inp.channel), inp.channel as u32);
    }
    for ch in detect_ichannels(&pass.code) {
        channel_bindings.insert(format!("iChannel{ch}"), ch as u32);
    }
    let config = GlslConfig {
        entry_convention: EntryConvention::MainImage,
        pass_index: pass.pass_index as f64,
        custom_uniform_block: None,
        channel_bindings,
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
}

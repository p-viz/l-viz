//! Shadertoy WGSL-IN pipeline.
//!
//! Parses a Shadertoy shader (JSON with renderpass array or raw GLSL) into
//! an AST via [`shadertoy_frontend`], lowers it to a naga-valid WGSL fragment
//! module via [`shadertoy_to_wgsl`], returning a structured outcome. This mirrors
//! the ISF migration but for the Shadertoy format (Image / Buffer / Common passes).

use shadertoy_frontend::ShadertoyProgram;

/// Outcome of transpiling a single Shadertoy shader (one JSON file).
#[derive(Debug, Clone)]
pub struct ShadertoyOutcome {
    /// The parsed program (passes, inputs).
    pub program: Option<ShadertoyProgram>,
    /// The emitted fragment WGSL module for the Image pass (primary).
    pub wgsl: String,
    /// Per-pass WGSL modules (name, wgsl) for multipass effects.
    pub passes: Vec<(String, String)>,
    /// Emitted module passes naga validation.
    pub validated: bool,
    /// Human-readable diagnostic when validation failed.
    pub error: Option<String>,
}

fn naga_validate(wgsl: &str) -> Result<(), String> {
    let module = naga::front::wgsl::parse_str(wgsl).map_err(|e| format!("wgsl parse: {e:?}"))?;
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    validator
        .validate(&module)
        .map(|_| ())
        .map_err(|e| format!("naga validate: {e:?}"))
}

/// Transpile a Shadertoy source string (JSON or raw GLSL) to WGSL.
/// Emits the Image pass as `wgsl`; all passes are available in `passes`.
pub fn transpile_shadertoy(src: &str) -> Result<ShadertoyOutcome, String> {
    let program = shadertoy_frontend::parse_shader(src).map_err(|e| e.to_string())?;
    let passes = shadertoy_to_wgsl::render_effect_wgsl(&program).map_err(|e| e.to_string())?;
    // The Image pass is the primary output; fallback to first pass
    let wgsl = passes
        .iter()
        .find(|(name, _)| name == "Image")
        .or(passes.first())
        .map(|(_, w)| w.clone())
        .unwrap_or_default();
    // Validate every emitted pass (Image + all Buffer passes) so `validated == true`
    // guarantees the full multipass effect is naga-valid.
    let mut validated = true;
    let mut error = None;
    for (pass_name, pass_wgsl) in &passes {
        if let Err(e) = naga_validate(pass_wgsl) {
            validated = false;
            error = Some(format!("pass '{pass_name}': {e}"));
            break;
        }
    }
    Ok(ShadertoyOutcome {
        program: Some(program),
        wgsl,
        passes,
        validated,
        error,
    })
}

/// Convenience: parse shadertoy JSON/GLSL and return the program.
pub fn shadertoy_program(src: &str) -> Result<ShadertoyProgram, String> {
    shadertoy_frontend::parse_shader(src).map_err(|e| e.to_string())
}

/// Convenience: list iChannel inputs for a Shadertoy source (for host bind-group).
pub fn shadertoy_inputs(src: &str) -> Result<Vec<shadertoy_frontend::ShaderToyInput>, String> {
    let program = shadertoy_frontend::parse_shader(src).map_err(|e| e.to_string())?;
    Ok(program
        .passes
        .iter()
        .find(|p| p.ty == "image")
        .or(program.passes.first())
        .map(|p| p.inputs.clone())
        .unwrap_or_default())
}

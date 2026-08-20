use shadertoy_frontend::{ShadertoyPass, ShadertoyProgram};
use isf_frontend::IsfProgram;

/// Errors produced while lowering to WGSL.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum GenError {
    #[error("unknown variable `{0}`")]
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

impl From<isf_to_wgsl::GenError> for GenError {
    fn from(e: isf_to_wgsl::GenError) -> Self {
        match e {
            isf_to_wgsl::GenError::UnknownVariable(s) => GenError::UnknownVariable(s),
            isf_to_wgsl::GenError::UnknownFunction(s) => GenError::UnknownFunction(s),
            isf_to_wgsl::GenError::UnsupportedConstructor(s) => GenError::UnsupportedConstructor(s),
            isf_to_wgsl::GenError::NoEntryPoint => GenError::NoEntryPoint,
            isf_to_wgsl::GenError::BadTarget(s) => GenError::BadTarget(s),
            isf_to_wgsl::GenError::Internal(s) => GenError::Internal(s),
        }
    }
}

/// Make an identifier safe for WGSL.
pub fn sanitize(name: &str) -> String {
    isf_to_wgsl::sanitize(name)
}

/// Preprocess Shadertoy-specific GLSL quirks before handing to isf parser/codegen.
/// This is a lightweight textual pass for builtins that isf doesn't yet alias.
fn preprocess_shadertoy_program(prog: &IsfProgram) -> IsfProgram {
    // Currently no AST-level rewriting needed; text-level preprocessing was done
    // in shadertoy-frontend. This hook exists for future shadertoy-specific
    // lowering (e.g. iChannelTime -> iTime) if the parser ever sees those.
    prog.clone()
}

/// Render WGSL for a single Shadertoy pass (its pre-parsed IsfProgram).
pub fn render_pass_wgsl(pass: &ShadertoyPass) -> Result<String, GenError> {
    let prog = preprocess_shadertoy_program(&pass.program);
    isf_to_wgsl::render_wgsl(&prog).map_err(GenError::from)
}

/// Render WGSL for a single IsfProgram (used for raw GLSL fallback tests).
pub fn render_wgsl(program: &IsfProgram) -> Result<String, GenError> {
    let prog = preprocess_shadertoy_program(program);
    isf_to_wgsl::render_wgsl(&prog).map_err(GenError::from)
}

/// Render WGSL for an entire ShadertoyProgram, returning per-pass WGSL.
/// The first non-common pass (Image) is typically the one a single-pass host uses.
pub fn render_effect_wgsl(program: &ShadertoyProgram) -> Result<Vec<(String, String)>, GenError> {
    let mut out = Vec::new();
    for pass in &program.passes {
        let wgsl = render_pass_wgsl(pass)?;
        out.push((pass.name.clone(), wgsl));
    }
    Ok(out)
}

/// Convenience: render the Image pass only (or the first pass) as a single WGSL module.
/// This is what the CLI's `shadertoy-transpile` uses for single-file output.
pub fn render_image_wgsl(program: &ShadertoyProgram) -> Result<String, GenError> {
    let image_pass = program
        .passes
        .iter()
        .find(|p| p.ty == "image")
        .or(program.passes.first())
        .ok_or(GenError::NoEntryPoint)?;
    render_pass_wgsl(image_pass)
}

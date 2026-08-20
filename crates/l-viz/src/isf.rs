//! ISF (Interactive Shader Format 2.x) WGSL-IN pipeline.
//!
//! Parses an ISF shader (GLSL body + JSON metadata header) into an AST via
//! [`isf_frontend`], lowers it to a naga-valid WGSL fragment module via
//! [`isf_to_wgsl`], returning a structured outcome. This is the migration of
//! t-viz's regex/GLSL-text rewriter (GLSL-IN) onto the same
//! tokenizer/parser/AST/codegen architecture the MilkDrop path uses.

use isf_frontend::ast::{IsfInput, IsfMetadata};

/// Outcome of transpiling a single ISF shader.
#[derive(Debug, Clone, PartialEq)]
pub struct IsfOutcome {
    /// The ISF metadata header (inputs, passes, version), if any.
    pub metadata: Option<IsfMetadata>,
    /// The emitted fragment WGSL module.
    pub wgsl: String,
    /// Emitted module passes naga validation.
    pub validated: bool,
    /// Human-readable diagnostic when validation failed.
    pub error: Option<String>,
}

/// Validate WGSL with naga (same validator used by the MilkDrop pipeline).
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

/// Transpile an ISF shader source string (`.fs`) to a naga-valid WGSL module.
///
/// Returns `Err` on structural failure (GLSL parse or codegen); a successful
/// module that fails naga validation is reported through [`IsfOutcome`] fields
/// (`validated = false`, `error` set) rather than aborting, mirroring the
/// MilkDrop pipeline's tolerant block-report design.
pub fn transpile_isf(src: &str) -> Result<IsfOutcome, String> {
    let program = isf_frontend::parse_shader(src).map_err(|e| e.to_string())?;
    let metadata = program.metadata.first().cloned();
    let wgsl = isf_to_wgsl::render_wgsl(&program).map_err(|e| e.to_string())?;
    let validated = naga_validate(&wgsl);
    let (validated, error) = match validated {
        Ok(()) => (true, None),
        Err(e) => (false, Some(e)),
    };
    Ok(IsfOutcome {
        metadata,
        wgsl,
        validated,
        error,
    })
}

/// Convenience: the declared input uniforms of an ISF shader (for host
/// bind-group construction).
pub fn isf_inputs(src: &str) -> Result<Vec<IsfInput>, String> {
    let program = isf_frontend::parse_shader(src).map_err(|e| e.to_string())?;
    Ok(program
        .metadata
        .first()
        .map(|m| m.inputs.clone())
        .unwrap_or_default())
}

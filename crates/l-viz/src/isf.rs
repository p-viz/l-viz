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
    /// The emitted fragment WGSL module for the final (or sole) pass.
    pub wgsl: String,
    /// Per-pass WGSL modules (one per entry in `metadata.passes`), empty for
    /// single-pass shaders that declare no `PASSES` array.
    pub passes: Vec<String>,
    /// All emitted pass modules pass naga validation.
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

/// Transpile an ISF shader source string (`.fs`) to naga-valid WGSL module(s).
///
/// Multi-pass ISF shaders (those declaring `PASSES`) emit one specialized WGSL
/// fragment module per pass in [`IsfOutcome::passes`] and validate every pass;
/// [`IsfOutcome::wgsl`] holds the final pass (or sole pass when no `PASSES`
/// array is present).
///
/// Returns `Err` on structural failure (GLSL parse or codegen); a successful
/// module that fails naga validation is reported through [`IsfOutcome`] fields
/// (`validated = false`, `error` set) rather than aborting, mirroring the
/// MilkDrop pipeline's tolerant block-report design.
pub fn transpile_isf(src: &str) -> Result<IsfOutcome, String> {
    let program = isf_frontend::parse_shader(src).map_err(|e| e.to_string())?;
    let metadata = program.metadata.first().cloned();
    let passes = isf_to_wgsl::render_passes_wgsl(&program).map_err(|e| e.to_string())?;
    let (wgsl, validated, error) = if passes.is_empty() {
        let wgsl = isf_to_wgsl::render_wgsl(&program).map_err(|e| e.to_string())?;
        let (validated, error) = match naga_validate(&wgsl) {
            Ok(()) => (true, None),
            Err(e) => (false, Some(e)),
        };
        (wgsl, validated, error)
    } else {
        let mut validated = true;
        let mut error = None;
        for (idx, pass_wgsl) in passes.iter().enumerate() {
            if let Err(e) = naga_validate(pass_wgsl) {
                validated = false;
                error = Some(format!("pass {idx}: {e}"));
                break;
            }
        }
        let wgsl = passes.last().cloned().unwrap_or_default();
        (wgsl, validated, error)
    };
    Ok(IsfOutcome {
        metadata,
        wgsl,
        passes,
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

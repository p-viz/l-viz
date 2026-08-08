//! Contract-targeted transpile entry point for host renderers (see
//! `docs/RENDER-CONTRACT.md`).
//!
//! Unlike [`crate::transpile`], which emits per-block compute modules with
//! bespoke bindings, this entry point emits the **warp and composite** shaders
//! as fragment modules that target the fixed host bindings (canonical
//! `Uniforms` at binding 0, `sampler_main` at 3/24, MilkDrop Q at 25). A host
//! renderer (e.g. t-viz) can bind its existing buffers and bind group
//! unchanged.

/// The contract-targeted warp / composite WGSL for one preset.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ContractOutput {
    /// Warp fragment shader WGSL, if the preset defines a warp shader.
    pub warp: Option<String>,
    /// Composite fragment shader WGSL, if the preset defines one.
    pub composite: Option<String>,
}

/// Transpile a `.milk` preset into contract-targeted warp/composite WGSL.
pub fn transpile_contract(src: &str) -> Result<ContractOutput, String> {
    let ir = crate::parse_preset(src)?;

    let render = |body: &str, kind: hlsl_to_wgsl::FragmentKind| -> Result<String, String> {
        let program = hlsl_frontend::parse(body).map_err(|e| e.to_string())?;
        hlsl_to_wgsl::render_contract_wgsl(&program, kind).map_err(|e| e.to_string())
    };

    let warp = if ir.shaders.warp.is_empty() {
        None
    } else {
        Some(render(&ir.shaders.warp, hlsl_to_wgsl::FragmentKind::Warp)?)
    };
    let composite = if ir.shaders.composite.is_empty() {
        None
    } else {
        Some(render(
            &ir.shaders.composite,
            hlsl_to_wgsl::FragmentKind::Composite,
        )?)
    };
    Ok(ContractOutput { warp, composite })
}

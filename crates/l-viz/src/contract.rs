//! Contract-targeted transpile entry point for host renderers (see
//! `docs/RENDER-CONTRACT.md`).
//!
//! Unlike [`crate::transpile`], which emits per-block compute modules with
//! bespoke bindings, this entry point emits the **warp and composite** shaders
//! as fragment modules that target the fixed host bindings (canonical
//! `Uniforms` at binding 0, `sampler_main` at 3/24, MilkDrop Q at 25). A host
//! renderer (e.g. t-viz) can bind its existing buffers and bind group
//! unchanged.

/// The contract-targeted warp / composite / per-pixel WGSL for one preset.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ContractOutput {
    /// Warp fragment shader WGSL, if the preset defines a warp shader.
    pub warp: Option<String>,
    /// Composite fragment shader WGSL, if the preset defines one.
    pub composite: Option<String>,
    /// Per-pixel fragment shader WGSL, if the preset defines per-pixel equations.
    pub per_pixel: Option<String>,
}

/// Transpile a `.milk` preset into contract-targeted warp/composite/per-pixel WGSL.
pub fn transpile_contract(src: &str) -> Result<ContractOutput, String> {
    let ir = crate::parse_preset(src)?;

    let render = |body: &str, kind: hlsl_to_wgsl::FragmentKind| -> Result<String, String> {
        let program = hlsl_frontend::parse(body).map_err(|e| e.to_string())?;
        hlsl_to_wgsl::render_contract_wgsl(&program, kind).map_err(|e| e.to_string())
    };

    let warp = if ir.shaders.warp.is_empty() {
        Some(render(
            "shader_body { ret = tex2D(sampler_main, uv); }",
            hlsl_to_wgsl::FragmentKind::Warp,
        )?)
    } else {
        Some(render(&ir.shaders.warp, hlsl_to_wgsl::FragmentKind::Warp)?)
    };
    let composite = if ir.shaders.composite.is_empty() {
        Some(render(
            "shader_body { ret = tex2D(sampler_main, uv); }",
            hlsl_to_wgsl::FragmentKind::Composite,
        )?)
    } else {
        Some(render(
            &ir.shaders.composite,
            hlsl_to_wgsl::FragmentKind::Composite,
        )?)
    };
    let per_pixel = if ir.per_pixel.trim().is_empty() {
        None
    } else {
        let program = nseel2::parse(&ir.per_pixel).map_err(|e| e.to_string())?;
        Some(nseel2_to_wgsl::render_per_pixel_contract_wgsl(&program).map_err(|e| e.to_string())?)
    };
    Ok(ContractOutput {
        warp,
        composite,
        per_pixel,
    })
}

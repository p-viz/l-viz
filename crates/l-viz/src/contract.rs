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

/// Build the MilkDrop 1.x default composite HLSL body from preset parameters
/// (`fGammaAdj`, `fShader`, `bBrighten`, `bDarken`, `bSolarize`, `bInvert`,
/// `bDarkenCenter`) when the preset omits a custom `comp_*` shader.
fn default_composite_hlsl(params: &[(String, String)]) -> String {
    let get = |key: &str, default: f32| -> f32 {
        params
            .iter()
            .rev()
            .find(|(k, _)| k.eq_ignore_ascii_case(key))
            .and_then(|(_, v)| v.trim().parse::<f32>().ok())
            .unwrap_or(default)
    };
    let gamma = get("fGammaAdj", 2.0);
    let fshader = get("fShader", 0.0).clamp(0.0, 1.0);
    let brighten = get("bBrighten", 0.0) != 0.0;
    let darken = get("bDarken", 0.0) != 0.0;
    let solarize = get("bSolarize", 0.0) != 0.0;
    let invert = get("bInvert", 0.0) != 0.0;
    let darken_center = get("bDarkenCenter", 0.0) != 0.0;

    let mut body = String::from("shader_body {\n    ret = tex2D(sampler_main, uv).xyz;\n");
    if darken_center {
        body.push_str("    ret *= saturate(1.0 - 0.15 * exp(-rad * rad * 10.0));\n");
    }
    if fshader > 0.0 {
        body.push_str(&format!(
            "    ret *= lerp(float3(1.0, 1.0, 1.0), hue_shader, {fshader:.6});\n"
        ));
    }
    if (gamma - 1.0).abs() > 1e-4 {
        body.push_str(&format!("    ret *= {gamma:.6};\n"));
    }
    if brighten {
        body.push_str("    ret = sqrt(saturate(ret));\n");
    }
    if darken {
        body.push_str("    ret = ret * ret;\n");
    }
    if solarize {
        body.push_str("    ret = ret * (1.0 - ret) * 4.0;\n");
    }
    if invert {
        body.push_str("    ret = 1.0 - ret;\n");
    }
    body.push_str("}\n");
    body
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
        let default_comp = default_composite_hlsl(&ir.params);
        Some(render(
            &default_comp,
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
        let (program, _warnings) = nseel2::parse_block_tolerant(&ir.per_pixel);
        Some(nseel2_to_wgsl::render_per_pixel_contract_wgsl(&program).map_err(|e| e.to_string())?)
    };
    Ok(ContractOutput {
        warp,
        composite,
        per_pixel,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_composite_applies_milkdrop1_flags_and_validates() {
        let preset = "[preset00]\nfGammaAdj=2.500\nfShader=1.000\nbBrighten=1\nbDarken=1\nbSolarize=1\nbInvert=1\nbDarkenCenter=1\n";
        let out = transpile_contract(preset).expect("transpile_contract");
        let comp = out.composite.expect("default composite");
        assert!(comp.contains("2.5"), "fGammaAdj missing: {comp}");
        assert!(comp.contains("sqrt("), "bBrighten missing: {comp}");
        assert!(comp.contains("1.0 -"), "bInvert missing: {comp}");
        naga::front::wgsl::parse_str(&comp).expect("default composite WGSL must parse in naga");
    }
}

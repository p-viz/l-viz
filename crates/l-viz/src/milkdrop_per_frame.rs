//! P1 MilkDrop per-frame compute module composition.
//!
//! Glues the pieces together for hosts: resolved standard-parameter seeding
//! ([`milkdrop_engine::defaults`] + preset overrides) plus NS-EEL2 parsing of
//! the per-frame equation block, feeding
//! [`nseel2_to_wgsl::render_per_frame_contract_wgsl`].

use std::collections::{BTreeMap, HashMap};

use milkdrop_engine::defaults::MILKDROP_DEFAULTS;
use milkdrop_engine::math_expr::rewrite_buffer_expressions;
use nseel2_to_wgsl::render_per_frame_contract_wgsl;

/// Compose the contract-shaped per-frame compute WGSL for one preset.
///
/// * `per_frame_src` — raw EEL source of the `per_frame_*` code block.
/// * `preset_params` — the preset's numeric parameter map (overrides the
///   built-in defaults when seeding referenced standard names).
///
/// Returns naga-ready WGSL targeting `Uniforms` @0 / Q storage @25.
pub fn render_milkdrop_per_frame_wgsl(
    per_frame_src: &str,
    preset_params: &HashMap<String, f32>,
) -> Result<String, String> {
    let mut seed_params: BTreeMap<String, f64> = MILKDROP_DEFAULTS
        .iter()
        .map(|&(name, def)| (name.to_string(), def))
        .collect();
    for (name, value) in preset_params {
        seed_params.insert(name.to_ascii_lowercase(), *value as f64);
    }

    let program = nseel2::parse(&rewrite_buffer_expressions(per_frame_src))
        .map_err(|e| format!("nseel2 parse per_frame: {e}"))?;
    if program.0.is_empty() {
        return Ok(String::new());
    }
    let wgsl = render_per_frame_contract_wgsl(&program, &seed_params)
        .map_err(|e| format!("per-frame WGSL emission failed: {e}"))?;

    // Validate before handing the module to a host: a broken preset must
    // surface as an Err here (hosts log-and-skip), not as a GPU panic later.
    let module = naga::front::wgsl::parse_str(&wgsl)
        .map_err(|e| format!("per-frame WGSL parse failed: {e:?}"))?;
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    validator
        .validate(&module)
        .map_err(|e| format!("per-frame WGSL validation failed: {e:?}"))?;

    Ok(wgsl)
}

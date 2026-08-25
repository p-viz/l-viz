//! P1 MilkDrop per-frame compute module composition.
//!
//! Glues the pieces together for hosts: resolved standard-parameter seeding
//! ([`milkdrop_engine::defaults`] + preset overrides) plus NS-EEL2 parsing of
//! the per-frame equation block, feeding
//! [`nseel2_to_wgsl::render_per_frame_contract_wgsl`].

use std::collections::{BTreeMap, HashMap};

use milkdrop_engine::defaults::MILKDROP_DEFAULTS;
use milkdrop_engine::math_expr::rewrite_buffer_expressions;
use nseel2_to_wgsl::{
    render_geometry_contract_wgsl, render_per_frame_contract_wgsl, GeometryModuleInfo, ShapeGpuSpec,
};

/// Defaults for `shapecode_N_<field>` when the preset omits the key
/// (matches t-viz's evaluate_shapes read-time defaults).
fn shape_field_default(field: &str) -> f64 {
    match field {
        "x" | "y" => 0.5,
        "rad" => 0.1,
        "r" | "g" | "b" | "a" | "r2" | "g2" | "b2" | "a2" => 1.0,
        "border_r" | "border_g" | "border_b" => 1.0,
        "border_a" | "textured" | "tex_ang" | "thickoutline" | "additive" => 0.0,
        "tex_zoom" => 1.0,
        "sides" => 4.0,
        "num_inst" => 1.0,
        _ => 0.0,
    }
}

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

/// P3: compose the geometry compute module for a preset's custom shapes.
///
/// * `shape_programs` — per-slot (index = slot 0..4) raw EEL source of the
///   shape's `per_frame` block; empty/None slots are skipped.
/// * `preset_params` — preset numeric parameters, from which each enabled
///   shape's `shapecode_N_*` seed fields are baked.
/// * `state_var_overrides` — optional explicit state-variable lists per
///   slot; when absent, state vars are derived as (program referenced
///   idents) minus (seed names), sorted for stable layout.
///
/// Returns the WGSL plus the required `shape_state` buffer size in f32
/// slots (`GeometryModuleInfo::state_slots`). The whole geometry path is
/// flag-gated at runtime exactly like the per-frame compute pass.
pub fn render_milkdrop_geometry_wgsl(
    shape_programs: &[Option<String>; 4],
    preset_params: &HashMap<String, f32>,
) -> Result<GeometryModuleInfo, String> {
    let mut specs: Vec<ShapeGpuSpec<'_>> = Vec::new();
    // Keep programs alive while specs borrow them.
    let mut parsed: Vec<Option<nseel2::Program>> = vec![None; 4];
    let mut seeds_store: Vec<Vec<(String, f64)>> = vec![Vec::new(); 4];
    let mut state_store: Vec<Vec<String>> = vec![Vec::new(); 4];

    for slot in 0..4usize {
        let Some(src) = &shape_programs[slot] else {
            continue;
        };
        if src.trim().is_empty() {
            continue;
        }
        let prog = nseel2::parse(&rewrite_buffer_expressions(src))
            .map_err(|e| format!("nseel2 parse shape {slot}: {e}"))?;
        parsed[slot] = Some(prog);

        let pfx = format!("shapecode_{slot}_");
        let mut seeds: Vec<(String, f64)> = Vec::new();
        for field in [
            "x",
            "y",
            "rad",
            "ang",
            "r",
            "g",
            "b",
            "a",
            "r2",
            "g2",
            "b2",
            "a2",
            "border_r",
            "border_g",
            "border_b",
            "border_a",
            "sides",
            "textured",
            "tex_ang",
            "tex_zoom",
            "thickoutline",
            "additive",
            "num_inst",
        ] {
            let key = format!("{pfx}{field}");
            let v = preset_params
                .get(&key)
                .copied()
                .unwrap_or(shape_field_default(field) as f32);
            seeds.push((field.to_string(), v as f64));
        }
        // EEL fallback chain: r2/g2/b2/a2 default to the primary color.
        for (secondary, base) in [("r2", "r"), ("g2", "g"), ("b2", "b"), ("a2", "a")] {
            if preset_params.get(&format!("{pfx}{secondary}")).is_none() {
                let bv = seeds.iter().find(|(n, _)| n == base).map(|(_, v)| *v);
                if let Some(bv) = bv {
                    if let Some(s) = seeds.iter_mut().find(|(n, _)| n == secondary) {
                        s.1 = bv;
                    }
                }
            }
        }
        // Program-visible identifiers minus seeds / readonly chain → state.
        let prog_ref = parsed[slot].as_ref().unwrap();
        let mut referenced = nseel2_to_wgsl::codegen::referenced_variables(prog_ref);
        referenced.retain(|name| {
            let is_qvar = name.starts_with('q')
                && name[1..]
                    .parse::<u32>()
                    .map(|n| (1..=32).contains(&n))
                    .unwrap_or(false);
            !seeds.iter().any(|(s, _)| s == name)
                && !is_qvar
                && !matches!(
                    name.as_str(),
                    "sample"
                        | "instance"
                        | "num_inst"
                        | "time"
                        | "fps"
                        | "frame"
                        | "bass"
                        | "mid"
                        | "treble"
                        | "treb"
                        | "bass_att"
                        | "mid_att"
                        | "treble_att"
                        | "treb_att"
                        | "aspectx"
                        | "aspecty"
                        | "pixelsx"
                        | "pixelsy"
                        | "resolution_w"
                        | "resolution_h"
                        | "meshx"
                        | "meshy"
                        | "t1"
                        | "t2"
                        | "t3"
                        | "t4"
                        | "t5"
                        | "t6"
                        | "t7"
                        | "t8"
                )
        });
        state_store[slot] = referenced.into_iter().collect();
        seeds_store[slot] = seeds;
    }

    // Build specs after all stores are final (they borrow the stores).
    for slot in 0..4usize {
        let Some(prog) = parsed[slot].as_ref() else {
            continue;
        };
        if prog.0.is_empty() || seeds_store[slot].is_empty() {
            continue;
        }
        specs.push(ShapeGpuSpec {
            slot: slot as u32,
            program: prog,
            seeds: &seeds_store[slot],
            state_vars: &state_store[slot],
        });
    }

    if specs.is_empty() {
        return Ok(GeometryModuleInfo {
            wgsl: String::new(),
            state_slots: 0,
            max_instances_per_shape: 0,
        });
    }

    let info = render_geometry_contract_wgsl(&specs, &[])
        .map_err(|e| format!("geometry WGSL emission failed: {e}"))?;

    // Validate before handing to a host.
    let module = naga::front::wgsl::parse_str(&info.wgsl).map_err(|e| {
        if std::env::var("L_VIZ_DUMP_WGSL").is_ok() {
            let _ = std::fs::write("D:/code/github/t-viz/geo_fail.wgsl", &info.wgsl);
        }
        format!("geometry WGSL parse failed: {e:?}")
    })?;
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    validator
        .validate(&module)
        .map_err(|e| format!("geometry WGSL validation failed: {e:?}"))?;

    Ok(info)
}

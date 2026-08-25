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
    render_geometry_contract_wgsl, render_per_frame_contract_wgsl, GeometryModuleInfo,
    ShapeGpuSpec, WaveGpuSpec,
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

/// Raw EEL sources for one custom wave slot (either block may be empty).
#[derive(Debug, Clone, Default)]
pub struct WavePrograms {
    pub per_frame: String,
    pub per_point: String,
}

/// Identifiers every exec function receives from the environment rather than
/// persisted state (readonly chain + baked seeds handled elsewhere).
const READONLY_IDENTS: &[&str] = &[
    "sample",
    "value1",
    "value2",
    "instance",
    "num_inst",
    "time",
    "fps",
    "frame",
    "bass",
    "mid",
    "treble",
    "treb",
    "bass_att",
    "mid_att",
    "treble_att",
    "treb_att",
    "aspectx",
    "aspecty",
    "pixelsx",
    "pixelsy",
    "resolution_w",
    "resolution_h",
    "meshx",
    "meshy",
    "t1",
    "t2",
    "t3",
    "t4",
    "t5",
    "t6",
    "t7",
    "t8",
];

fn is_qvar(name: &str) -> bool {
    name.starts_with('q')
        && name[1..]
            .parse::<u32>()
            .map(|n| (1..=32).contains(&n))
            .unwrap_or(false)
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

/// P3: compose the geometry compute module for a preset's custom shapes and
/// custom waves.
///
/// * `shape_programs` — per-slot (index = slot 0..4) raw EEL source of the
///   shape's `per_frame` block; empty/None slots are skipped.
/// * `wave_programs` — per-slot raw EEL sources of the wave's `per_frame` and
///   `per_point` blocks; a slot is included when either block is non-empty.
/// * `preset_params` — preset numeric parameters, from which each enabled
///   generator's `shapecode_N_*` / `wavecode_N_*` seed fields are baked.
///
/// State variables are derived per generator as (program referenced idents)
/// minus (seed names), sorted for stable layout. Returns the WGSL plus the
/// required `shape_state` / `wave_state` buffer sizes in f32 slots
/// (`GeometryModuleInfo`). The whole geometry path is flag-gated at runtime
/// exactly like the per-frame compute pass.
pub fn render_milkdrop_geometry_wgsl(
    shape_programs: &[Option<String>; 4],
    wave_programs: &[Option<WavePrograms>; 4],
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
            !seeds.iter().any(|(s, _)| s == name)
                && !is_qvar(name)
                && !READONLY_IDENTS.contains(&name.as_str())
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

    // ── waves ──
    let mut wave_specs: Vec<WaveGpuSpec<'_>> = Vec::new();
    let mut wave_parsed_pf: [Option<nseel2::Program>; 4] = [None, None, None, None];
    let mut wave_parsed_pp: [Option<nseel2::Program>; 4] = [None, None, None, None];
    let mut wave_seeds_store: Vec<Vec<(String, f64)>> = vec![Vec::new(); 4];
    let mut wave_state_store: Vec<Vec<String>> = vec![Vec::new(); 4];

    /// Seed fields every wave exec function expects (the sampling/smoothing/
    /// normalization math reads them as plain variables; see `WaveGpuSpec`).
    const WAVE_SEED_FIELDS: &[&str] = &[
        "r",
        "g",
        "b",
        "a",
        "x",
        "y",
        "samples",
        "sep",
        "scaling",
        "smoothing",
    ];
    fn wave_field_default(field: &str) -> f64 {
        match field {
            "r" | "g" | "b" | "a" => 1.0,
            "x" | "y" => 0.5,
            "samples" => 512.0,
            "sep" => 1.0,
            "scaling" => 1.0,
            "smoothing" => 0.0,
            _ => 0.0,
        }
    }

    for slot in 0..4usize {
        let Some(prog_pair) = &wave_programs[slot] else {
            continue;
        };
        if prog_pair.per_frame.trim().is_empty() && prog_pair.per_point.trim().is_empty() {
            continue;
        }
        let pf_prog = nseel2::parse(&rewrite_buffer_expressions(&prog_pair.per_frame))
            .map_err(|e| format!("nseel2 parse wave {slot} per_frame: {e}"))?;
        let pp_prog = nseel2::parse(&rewrite_buffer_expressions(&prog_pair.per_point))
            .map_err(|e| format!("nseel2 parse wave {slot} per_point: {e}"))?;
        wave_parsed_pf[slot] = Some(pf_prog);
        wave_parsed_pp[slot] = Some(pp_prog);

        let pfx = format!("wavecode_{slot}_");
        let param = |field: &str| -> f32 {
            preset_params
                .get(&format!("{pfx}{field}"))
                .copied()
                .unwrap_or(wave_field_default(field) as f32)
        };
        let seeds: Vec<(String, f64)> = WAVE_SEED_FIELDS
            .iter()
            .map(|&f| (f.to_string(), param(f) as f64))
            .collect();

        // Persistent state = idents referenced by either program minus seeds
        // / readonly inputs / q-vars (t-vars are re-seeded from consts each
        // frame on both paths).
        let mut referenced =
            nseel2_to_wgsl::codegen::referenced_variables(wave_parsed_pf[slot].as_ref().unwrap());
        referenced.extend(nseel2_to_wgsl::codegen::referenced_variables(
            wave_parsed_pp[slot].as_ref().unwrap(),
        ));
        referenced.retain(|name| {
            !seeds.iter().any(|(s, _)| s == name)
                && !is_qvar(name)
                && !matches!(name.as_str(), "bspectrum" | "busedots" | "fwavescale")
                && !READONLY_IDENTS.contains(&name.as_str())
        });
        wave_state_store[slot] = referenced.into_iter().collect();
        wave_seeds_store[slot] = seeds;
    }

    // Build wave specs after all stores are final (they borrow the stores).
    for slot in 0..4usize {
        let Some(pf) = wave_parsed_pf[slot].as_ref() else {
            continue;
        };
        let Some(pp) = wave_parsed_pp[slot].as_ref() else {
            continue;
        };
        if wave_seeds_store[slot].is_empty() {
            continue;
        }
        // Sampling-mode flags are baked: bspectrum straight from params;
        // dots fold the CPU rule that wave mode 0 forces point rendering.
        let pfx = format!("wavecode_{slot}_");
        let param = |field: &str| -> f32 {
            preset_params
                .get(&format!("{pfx}{field}"))
                .copied()
                .unwrap_or(0.0)
        };
        let bspectrum = param("bspectrum") != 0.0;
        let busedots = param("mode") as i32 == 0 || param("busedots") != 0.0;
        wave_specs.push(WaveGpuSpec {
            slot: slot as u32,
            per_frame: pf,
            per_point: pp,
            seeds: &wave_seeds_store[slot],
            state_vars: &wave_state_store[slot],
            bspectrum,
            busedots,
        });
    }

    if specs.is_empty() && wave_specs.is_empty() {
        return Ok(GeometryModuleInfo {
            wgsl: String::new(),
            state_slots: 0,
            max_instances_per_shape: 0,
        });
    }

    let info = render_geometry_contract_wgsl(&specs, &wave_specs)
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

#[cfg(test)]
mod tests {
    use super::*;

    fn params(pairs: &[(&str, f32)]) -> HashMap<String, f32> {
        pairs.iter().map(|(k, v)| (k.to_string(), *v)).collect()
    }

    #[test]
    fn wave_only_preset_composes_and_validates() {
        let mut waves: [Option<WavePrograms>; 4] = Default::default();
        waves[0] = Some(WavePrograms {
            per_frame: "sw = sw + 0.05;".into(),
            per_point: "x = value1; y = value2 + sw;".into(),
        });
        let p = params(&[
            ("wavecode_0_enabled", 1.0),
            ("wavecode_0_samples", 32.0),
            ("wavecode_0_scaling", 1.5),
            ("wavecode_0_smoothing", 0.5),
        ]);
        let info = render_milkdrop_geometry_wgsl(&[None, None, None, None], &waves, &p)
            .expect("wave-only module composes");
        assert!(!info.wgsl.is_empty());
        // One persistent state var (`sw`), one slot (shared state buffer).
        assert_eq!(info.state_slots, 1);
        assert!(info.wgsl.contains("fn wave_exec_0("));
        assert!(!info.wgsl.contains("fn shape_exec_"));
        // Wave audio binding declared; wave state rides binding 32.
        assert!(info.wgsl.contains("@binding(33)"));
        assert!(!info.wgsl.contains("@binding(34)"));
        // Baked flags folded into the exec body.
        assert!(info.wgsl.contains("var bspectrum = false;"));
        // CPU-parity smoothing/normalization literals present.
        assert!(info.wgsl.contains("pow(smoothing * 0.98, 0.5)"));
        assert!(info.wgsl.contains("select(0.512, 0.15, bspectrum)"));
    }

    #[test]
    fn shape_only_module_keeps_previous_bindings() {
        let shapes: [Option<String>; 4] = [Some("rad = rad + 0.01;".into()), None, None, None];
        let info = render_milkdrop_geometry_wgsl(&shapes, &[None, None, None, None], &params(&[]))
            .expect("shape-only module composes");
        assert!(!info.wgsl.is_empty());
        assert!(!info.wgsl.contains("@binding(33)"));
        assert!(!info.wgsl.contains("@binding(34)"));
        assert_eq!(info.state_slots, 0);
    }

    #[test]
    fn mode_zero_wave_folds_into_dots() {
        let mut waves: [Option<WavePrograms>; 4] = Default::default();
        waves[2] = Some(WavePrograms {
            per_frame: String::new(),
            per_point: "x = sample;".into(),
        });
        let p = params(&[("wavecode_2_enabled", 1.0), ("wavecode_2_mode", 0.0)]);
        let info = render_milkdrop_geometry_wgsl(&[None, None, None, None], &waves, &p).unwrap();
        assert!(info.wgsl.contains("fn wave_exec_2("));
        assert!(info.wgsl.contains("var busedots = true;"));
    }

    #[test]
    fn spectrum_flag_selects_bins_region() {
        let mut waves: [Option<WavePrograms>; 4] = Default::default();
        waves[0] = Some(WavePrograms {
            per_frame: String::new(),
            per_point: "x = value1;".into(),
        });
        let p = params(&[("wavecode_0_enabled", 1.0), ("wavecode_0_bspectrum", 1.0)]);
        let info = render_milkdrop_geometry_wgsl(&[None, None, None, None], &waves, &p).unwrap();
        assert!(info.wgsl.contains("var bspectrum = true;"));
        assert!(info
            .wgsl
            .contains("let base_l = select(1024u, 0u, bspectrum);"));
    }

    #[test]
    fn empty_inputs_return_empty_module() {
        let info = render_milkdrop_geometry_wgsl(
            &[None, None, None, None],
            &[None, None, None, None],
            &params(&[]),
        )
        .unwrap();
        assert!(info.wgsl.is_empty());
        assert_eq!(info.state_slots, 0);
        assert_eq!(info.state_slots, 0);
    }
}

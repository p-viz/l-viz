//! P1 MilkDrop per-frame compute module composition.
//!
//! Glues the pieces together for hosts: resolved standard-parameter seeding
//! ([`milkdrop_engine::defaults`] + preset overrides) plus NS-EEL2 parsing of
//! the per-frame equation block, feeding
//! [`nseel2_to_wgsl::render_per_frame_contract_wgsl`].

use std::collections::{BTreeMap, HashMap};

use milkdrop_engine::defaults::MILKDROP_DEFAULTS;
use milkdrop_engine::math_expr::rewrite_buffer_expressions;
use nseel2::Interpreter;
use nseel2_to_wgsl::{
    GeometryModuleInfo, ShapeGpuSpec, WaveGpuSpec, codegen::assigned_variables,
    derive_frame_state_vars, render_geometry_contract_wgsl,
    render_per_frame_and_vertex_contract_wgsl,
};

/// Defaults for `shapecode_N_<field>` when the preset omits the key —
/// MilkDrop2's baked CState values (center red, edge green, faint border).
fn shape_field_default(field: &str) -> f64 {
    match field {
        "x" | "y" => 0.5,
        "rad" => 0.1,
        "r" => 1.0,
        "g" | "b" => 0.0,
        "a" => 1.0,
        "r2" | "b2" => 0.0,
        "g2" => 1.0,
        "a2" => 0.0,
        "border_r" | "border_g" | "border_b" => 1.0,
        "border_a" => 0.1,
        "textured" | "tex_ang" | "thickoutline" | "additive" => 0.0,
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

/// Whether the program source assigns to any of `names` (plain identifier
/// targets, including `assign(target, ...)` forms). Unparseable sources
/// conservatively report `true`.
///
/// Hosts use this to gate GPU-authoritative flips on programs that write
/// generator-gating parameters the host cannot observe post-dispatch —
/// e.g. a per-frame write to `fshader` gates the builtin wave via
/// `geom_consts[39]`, which flip mode (CPU evaluation skipped) cannot
/// upload; such presets must stay on the dual path.
pub fn program_assigns_any(src: &str, names: &[&str]) -> bool {
    // Tolerant parse matches the module composition: statements that fail to
    // parse are dropped there, so only surviving assignments count. (The old
    // strict-parse failure path returned `true` — conservative — which
    // unnecessarily forced the dual path.)
    let (program, _warnings) = nseel2::parse_block_tolerant(src);
    assigned_variables(&program)
        .iter()
        .any(|name| names.iter().any(|n| n == name))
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
    "progress",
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
/// * `per_vertex_src` — optional raw EEL source of the `per_vertex_*`
///   block. When present, its center-vertex evaluation is folded into the
///   same dispatch after the per-frame results are stored, and its writes
///   to the nine warp params overwrite Q slots 32..40 — letting hosts skip
///   the CPU engine's per-vertex evaluation entirely.
///
/// Q vars reset to ZERO each dispatch in this variant; prefer
/// [`render_milkdrop_per_frame_wgsl_with_init`] so the MilkDrop every-frame
/// Q reset starts from the real `per_frame_init` results.
///
/// Returns naga-ready WGSL targeting `Uniforms` @0 / Q storage @25.
pub fn render_milkdrop_per_frame_wgsl(
    per_frame_src: &str,
    preset_params: &HashMap<String, f32>,
    per_vertex_src: Option<&str>,
) -> Result<String, String> {
    render_milkdrop_per_frame_wgsl_with_init(per_frame_src, None, preset_params, per_vertex_src)
}

/// Like [`render_milkdrop_per_frame_wgsl`], but runs `per_frame_init_src`
/// once here and bakes the resulting q1..q32 into the module as the
/// every-frame reset values (MilkDrop2's `q_values_after_init_code`
/// semantics). Pass the preset's raw `per_frame_init_*` block.
#[allow(clippy::too_many_arguments)]
pub fn render_milkdrop_per_frame_wgsl_with_init(
    per_frame_src: &str,
    per_frame_init_src: Option<&str>,
    preset_params: &HashMap<String, f32>,
    per_vertex_src: Option<&str>,
) -> Result<String, String> {
    compose_milkdrop_per_frame_module(
        per_frame_src,
        per_frame_init_src,
        preset_params,
        per_vertex_src,
    )
    .map(|m| m.wgsl)
}

/// A composed P1 module: naga-valid WGSL plus its persistent user-state
/// layout (binding 34) so hosts can size and initialize the buffer.
#[derive(Debug, Clone)]
pub struct PerFrameModule {
    pub wgsl: String,
    /// Persistent user-state variable names (sanitized, sorted) — the
    /// kernel loads/stores these across frames. Empty when the preset
    /// keeps no cross-frame user variables.
    pub state_vars: Vec<String>,
    /// Initial buffer contents matching `state_vars` order (baked
    /// default/preset values; hosts upload these at pipeline creation).
    pub state_init: Vec<f32>,
}

/// Full-fidelity composition of [`render_milkdrop_per_frame_wgsl_with_init`],
/// additionally deriving the persistent per-frame user-state region
/// (binding 34) so non-standard user variables carry across frames exactly
/// like the CPU engine's context scope.
pub fn compose_milkdrop_per_frame_module(
    per_frame_src: &str,
    per_frame_init_src: Option<&str>,
    preset_params: &HashMap<String, f32>,
    per_vertex_src: Option<&str>,
) -> Result<PerFrameModule, String> {
    let mut seed_params: BTreeMap<String, f64> = MILKDROP_DEFAULTS
        .iter()
        .map(|&(name, def)| (name.to_string(), def))
        .collect();
    for (name, value) in preset_params {
        seed_params.insert(name.to_ascii_lowercase(), *value as f64);
    }

    // Run the init program against a defaults+params scope and capture the
    // Q pool it leaves behind; those values re-seed q1..q32 every dispatch.
    // MilkDrop2 runs init ONCE and its whole namespace persists, so every
    // OTHER init-assigned user variable must also seed the module: the
    // emitter bakes non-state names as literals and state names into
    // state_init, both from seed_params. Names the CPU re-seeds every
    // dispatch are excluded (q1..q32 via the Q path below; the nine warp
    // params, MILKDROP_DEFAULTS keys and live predefined inputs, which the
    // emitter/host refresh from params/uniforms each frame).
    if let Some(init_src) = per_frame_init_src
        && !init_src.trim().is_empty()
    {
        let mut scope = nseel2::Scope::new();
        for (k, v) in &seed_params {
            scope.set(k, *v);
        }
        for i in 1..=32 {
            let name = format!("q{i}");
            if scope.get_opt(&name).is_none() {
                scope.set(&name, 0.0);
            }
        }
        let (program, _warnings) =
            nseel2::parse_block_tolerant(&rewrite_buffer_expressions(init_src));
        Interpreter::new().eval_program_tolerant(&program, &mut scope);
        for i in 1..=32 {
            let name = format!("q{i}");
            seed_params.insert(name.clone(), scope.get(&name));
        }
        for name in nseel2_to_wgsl::codegen::assigned_variables(&program) {
            let lower = name.to_ascii_lowercase();
            if (1..=32).any(|i| lower == format!("q{i}")) || nseel2::reg_index(&lower).is_some() {
                continue;
            }
            if MILKDROP_DEFAULTS
                .iter()
                .any(|(def, _)| *def == lower.as_str())
            {
                continue;
            }
            if nseel2_to_wgsl::codegen::PER_FRAME_PREDEF.contains(&lower.as_str())
                || nseel2_to_wgsl::codegen::PER_VERTEX_PREDEF.contains(&lower.as_str())
            {
                continue;
            }
            seed_params.insert(lower.clone(), scope.get(&lower));
        }
    }

    let (program, _warnings) =
        nseel2::parse_block_tolerant(&rewrite_buffer_expressions(per_frame_src));
    // Per-vertex: parse when present; an empty block degrades to None.
    let pv_program = match per_vertex_src {
        Some(src) if !src.trim().is_empty() => {
            let (pv, _warnings) = nseel2::parse_block_tolerant(&rewrite_buffer_expressions(src));
            if pv.0.is_empty() { None } else { Some(pv) }
        }
        _ => None,
    };
    if program.0.is_empty() && pv_program.is_none() {
        return Ok(PerFrameModule {
            wgsl: String::new(),
            state_vars: Vec::new(),
            state_init: Vec::new(),
        });
    }
    // Persistent user-state derivation (binding 34).
    let derived_state = derive_frame_state_vars(&program, pv_program.as_ref(), &seed_params);
    let state_vars: Vec<String> = derived_state.iter().map(|(n, _)| n.clone()).collect();
    let state_init: Vec<f32> = derived_state.iter().map(|(_, v)| *v as f32).collect();

    let wgsl = match pv_program.as_ref() {
        Some(pv) => {
            render_per_frame_and_vertex_contract_wgsl(&program, &seed_params, Some(pv), &state_vars)
        }
        None => {
            render_per_frame_and_vertex_contract_wgsl(&program, &seed_params, None, &state_vars)
        }
    }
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

    Ok(PerFrameModule {
        wgsl,
        state_vars,
        state_init,
    })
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
        let (prog, _warnings) = nseel2::parse_block_tolerant(&rewrite_buffer_expressions(src));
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
        // Program-visible identifiers minus seeds / readonly chain → state.
        let prog_ref = parsed[slot].as_ref().unwrap();
        let mut referenced = nseel2_to_wgsl::codegen::referenced_variables(prog_ref);
        referenced.retain(|name| {
            !seeds.iter().any(|(s, _)| s == name)
                && !is_qvar(name)
                && nseel2::reg_index(name).is_none()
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
            textured: seeds_store[slot]
                .iter()
                .any(|(n, v)| n == "textured" && *v != 0.0),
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
            // MilkDrop2 CState defaults.
            "sep" => 0.0,
            "scaling" => 1.0,
            "smoothing" => 0.5,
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
        let (pf_prog, _w) =
            nseel2::parse_block_tolerant(&rewrite_buffer_expressions(&prog_pair.per_frame));
        let (pp_prog, _w) =
            nseel2::parse_block_tolerant(&rewrite_buffer_expressions(&prog_pair.per_point));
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
                && nseel2::reg_index(name).is_none()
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
        // NOTE: an ABSENT mode key means 1 (non-dots) — matching the CPU
        // engine's read-time default, NOT the numeric 0 of `param()`.
        let pfx = format!("wavecode_{slot}_");
        let mode = preset_params
            .get(&format!("{pfx}mode"))
            .copied()
            .unwrap_or(1.0);
        let busedots = mode == 0.0
            || preset_params
                .get(&format!("{pfx}busedots"))
                .copied()
                .unwrap_or(0.0)
                != 0.0;
        let bspectrum = preset_params
            .get(&format!("{pfx}bspectrum"))
            .copied()
            .unwrap_or(0.0)
            != 0.0;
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

    // Builtin wave: always emitted (gated at runtime by `wave_a > 0`; MilkDrop
    // `fShader` controls MilkDrop 1.x hue-shader tinting, not wave visibility).
    // Motion vectors: always emitted (cheap; gated per frame by mv_a).
    let builtin_wave = true;

    // The CPU geometry path can be skipped entirely (fallback-only flip)
    // when no shape/wave program assigns to a structure-bearing parameter:
    // shape `sides`/`border_a`/`thickoutline` decide fill/border/thick
    // emission inside the exec function, and wave `samples` decides the
    // vertex count. Everything structural otherwise comes from context
    // params that are read pre-program (static across frames).
    let mut structure_static = true;
    for slot in 0..4usize {
        if let Some(prog) = parsed[slot].as_ref() {
            let assigned = assigned_variables(prog);
            // `textured` selects the fill pipeline (and UV emission), so a
            // program assigning it at runtime destabilizes the flip.
            if assigned.iter().any(|n| {
                matches!(
                    n.as_str(),
                    "sides" | "border_a" | "thickoutline" | "textured"
                )
            }) {
                structure_static = false;
            }
        }
        if let Some(pf) = wave_parsed_pf[slot].as_ref() {
            let assigned = assigned_variables(pf);
            if assigned.iter().any(|n| n == "samples") {
                structure_static = false;
            }
        }
    }

    // Coverage: an enabled slot without a composed program can only be
    // drawn by the CPU engine (defaults still render), so the flip is off.
    let mut custom_generators_covered = true;
    for slot in 0..4usize {
        let shape_enabled = preset_params
            .get(&format!("shapecode_{slot}_enabled"))
            .copied()
            .unwrap_or(0.0)
            != 0.0;
        if shape_enabled && parsed[slot].is_none() {
            custom_generators_covered = false;
        }
        let wave_enabled = preset_params
            .get(&format!("wavecode_{slot}_enabled"))
            .copied()
            .unwrap_or(0.0)
            != 0.0;
        if wave_enabled && wave_parsed_pf[slot].is_none() {
            custom_generators_covered = false;
        }
    }

    let info = render_geometry_contract_wgsl(&specs, &wave_specs, builtin_wave, true)
        .map_err(|e| format!("geometry WGSL emission failed: {e}"))?;
    let mut info = info;
    info.structure_static = structure_static;
    info.custom_generators_covered = custom_generators_covered;

    // Validate before handing to a host.
    let module = naga::front::wgsl::parse_str(&info.wgsl).map_err(|e| {
        if std::env::var("L_VIZ_DUMP_WGSL").is_ok() {
            let dump = std::env::temp_dir().join("l_viz_geo_fail.wgsl");
            let _ = std::fs::write(&dump, &info.wgsl);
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
    fn fshader_does_not_disable_builtin_wave() {
        let shapes: [Option<String>; 4] = [Some("rad = rad + 0.01;".into()), None, None, None];
        let p = params(&[("fshader", 1.5)]);
        let info = render_milkdrop_geometry_wgsl(&shapes, &[None, None, None, None], &p)
            .expect("shape-only module composes");
        assert!(!info.wgsl.is_empty());
        // fShader is composite hue-shader blend, NOT a wave kill switch.
        assert!(info.wgsl.contains("@binding(33)"));
        assert!(info.wgsl.contains("fn builtin_wave_exec("));
        assert!(info.wgsl.contains("fn motion_vectors_exec("));
        assert_eq!(info.state_slots, 0);
    }

    #[test]
    fn structure_static_detects_structural_assignments() {
        let shapes_ok: [Option<String>; 4] =
            [Some("rad = rad + 0.01; x = 0.4;".into()), None, None, None];
        let info =
            render_milkdrop_geometry_wgsl(&shapes_ok, &[None, None, None, None], &params(&[]))
                .unwrap();
        assert!(info.structure_static);

        let shapes_mut: [Option<String>; 4] = [Some("sides = sides + 1;".into()), None, None, None];
        let info =
            render_milkdrop_geometry_wgsl(&shapes_mut, &[None, None, None, None], &params(&[]))
                .unwrap();
        assert!(!info.structure_static);

        let mut waves: [Option<WavePrograms>; 4] = Default::default();
        waves[0] = Some(WavePrograms {
            per_frame: "samples = 64;".into(),
            per_point: String::new(),
        });
        let info = render_milkdrop_geometry_wgsl(
            &[None, None, None, None],
            &waves,
            &params(&[("wavecode_0_enabled", 1.0)]),
        )
        .unwrap();
        assert!(!info.structure_static);

        // A mere READ of `samples` does not destabilize structure.
        waves[0] = Some(WavePrograms {
            per_frame: "sep = samples;".into(),
            per_point: String::new(),
        });
        let info = render_milkdrop_geometry_wgsl(
            &[None, None, None, None],
            &waves,
            &params(&[("wavecode_0_enabled", 1.0)]),
        )
        .unwrap();
        assert!(info.structure_static);
    }

    #[test]
    fn program_assigns_any_scans_identifier_targets() {
        assert!(program_assigns_any("fshader = q1 * 2;", &["fshader"]));
        // `assign(target, value)` form counts too.
        assert!(program_assigns_any(
            "t = 0; t = assign(fshader, 0.5);",
            &["fshader"]
        ));
        // Reads don't count.
        assert!(!program_assigns_any("x = fshader + q1;", &["fshader"]));
        // Unrelated writes don't either.
        assert!(!program_assigns_any("zoom = 1.1;", &["fshader"]));
        // Malformed equations are DROPPED by the tolerant parse (parity with
        // the CPU engine's per-equation tolerance) — they never reach the
        // composed module, so they cannot write fshader and the fallback-only
        // flip stays enabled.
        assert!(!program_assigns_any("fshader = ", &["fshader"]));
    }

    #[test]
    fn persistent_user_state_derives_binding_34() {
        // `acc` is assigned by per-frame and read by per-vertex — one shared
        // slot; `sw` is a plain per-frame accumulator.
        let m = compose_milkdrop_per_frame_module(
            "sw = sw + 0.5; acc = acc + sw;",
            None,
            &params(&[]),
            Some("warp = warp + acc * 0.001;"),
        )
        .expect("state module composes");
        assert!(
            m.state_vars.contains(&"acc".to_string()),
            "{:?}",
            m.state_vars
        );
        assert!(m.state_vars.contains(&"sw".to_string()));
        assert_eq!(m.state_vars.len(), m.state_init.len());
        assert!(m.wgsl.contains("@binding(34)"));
        assert!(m.wgsl.contains("var acc = frame_state["));
        assert!(m.wgsl.contains("frame_state[0u] = "));
        // Standard params and q-vars never become state.
        assert!(!m.state_vars.iter().any(|n| n == "zoom" || n == "q1"));

        // No cross-frame user vars → no binding 34 at all (previous interface).
        let plain =
            compose_milkdrop_per_frame_module("zoom = zoom + 0.001;", None, &params(&[]), None)
                .unwrap();
        assert!(plain.state_vars.is_empty());
        assert!(!plain.wgsl.contains("@binding(34)"));
    }

    #[test]
    fn loop_and_while_modules_naga_validate() {
        let m = compose_milkdrop_per_frame_module(
            "acc2 = 0; loop(5, acc2 = acc2 + 1;); q9 = acc2;\n\
             j = 0; while(j < 3, j = j + 1;); q10 = j;",
            None,
            &params(&[]),
            None,
        )
        .expect("loop module composes");
        assert!(m.wgsl.contains("loop {"));
        assert!(m.wgsl.contains(">= 500000u) { break; }"));
    }

    #[test]
    fn empty_inputs_still_emit_fixed_generators() {
        let info = render_milkdrop_geometry_wgsl(
            &[None, None, None, None],
            &[None, None, None, None],
            &params(&[]),
        )
        .unwrap();
        assert!(!info.wgsl.is_empty());
        assert!(info.wgsl.contains("fn builtin_wave_exec("));
        assert!(info.wgsl.contains("fn motion_vectors_exec("));
        assert!(!info.wgsl.contains("fn wave_exec_"));
        assert!(!info.wgsl.contains("fn shape_exec_"));
        assert_eq!(info.state_slots, 0);
        assert!(info.structure_static);
    }

    #[test]
    fn per_vertex_folds_into_per_frame_module() {
        let wgsl = render_milkdrop_per_frame_wgsl(
            "q1 = q1 + 0.01;",
            &params(&[("zoom", 1.002)]),
            Some("warp = warp + rad * 0.005;"),
        )
        .expect("per-frame+vertex WGSL");
        assert!(wgsl.contains("fn _per_vertex_run("));
        assert!(wgsl.contains("_per_vertex_run(0.5, 0.5);"));
        // Center-vertex seeds and post-per-frame Q seeding.
        assert!(wgsl.contains("_per_vertex_run(fxn, fy);"));
        assert!(wgsl.contains("var warp = q_vars[38];"));
    }

    #[test]
    fn init_aware_module_resets_q_to_init_values() {
        let wgsl = render_milkdrop_per_frame_wgsl_with_init(
            "q1 = q1 + 1.0; q2 = q1 * 2.0;",
            Some("q1 = 7.0; base = 100.0;"),
            &params(&[]),
            None,
        )
        .expect("init-aware WGSL");
        // The every-frame reset literals come from the init program.
        assert!(wgsl.contains("var q1 = 7.0;"));
        assert!(wgsl.contains("var q2 = 0.0;"));
    }

    #[test]
    fn plain_module_defaults_q_reset_to_zero() {
        let wgsl = render_milkdrop_per_frame_wgsl("q1 = q1 + 1.0;", &params(&[]), None).unwrap();
        assert!(wgsl.contains("var q1 = 0.0;"));
    }

    #[test]
    fn empty_per_vertex_degrades_to_plain_module() {
        let with_none = render_milkdrop_per_frame_wgsl("q1 = 1.0;", &params(&[]), None).unwrap();
        let with_empty =
            render_milkdrop_per_frame_wgsl("q1 = 1.0;", &params(&[]), Some("   ")).unwrap();
        assert!(!with_none.contains("_per_vertex_run"));
        assert_eq!(with_none, with_empty);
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
        assert!(
            info.wgsl
                .contains("let _lv_base_l = select(1024u, 0u, bspectrum);")
        );
    }
}

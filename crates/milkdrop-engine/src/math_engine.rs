use std::collections::HashMap;

use nseel2::{Interpreter, Program, Scope};

use crate::builtin_waves;
use crate::custom_shapes;
use crate::custom_waves;
use crate::motion_vectors;
use crate::nseel2_bridge::{parse_program_block, scope_get_or};
use crate::warp_mesh;

pub use crate::vertex_types::{DynamicDrawCall, GeometryVertex, WarpVertex};

/// Identifies which generator produced each draw call appended by the
/// geometry evaluators (used for GPU plan building).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GeomDrawSource {
    Shape(usize),
    Wave(usize),
    BuiltinWave,
    MotionVectors,
}

pub struct MathEngine {
    per_frame_prog: Program,
    per_vertex_prog: Program,
    custom_wave_per_frame_prog: [Program; 4],
    custom_wave_per_point_prog: [Program; 4],
    custom_shape_per_frame_prog: [Program; 4],
    custom_wave_t_vars: [[f64; 8]; 4],
    context: Scope,
    interpreter: Interpreter,
    params: HashMap<String, f32>,
    bass_att: f64,
    mid_att: f64,
    treble_att: f64,
    frame_count: f64,
    /// Preset-timeline progress in 0..1 (MilkDrop's `progress` per-frame
    /// variable). Hosts set it via [`Self::set_progress`]; it is seeded into
    /// the context alongside `frame` each `run_per_frame`.
    timeline_progress: f64,
    /// Last warp displacement field built by
    /// [`Self::evaluate_custom_geometry_with_sources`] (empty when the
    /// preset has no per_vertex program). Hosts upload it into the geometry
    /// consts buffer so the GPU kernel bilinearly samples the SAME field.
    warp_field: Vec<f32>,
    /// q1..q32 as they stood after `per_frame_init` — MilkDrop re-seeds the
    /// Q pool from these values at the START of every frame
    /// (`LoadPerFrameEvallibVars`: `var_pf_q[i] = q_values_after_init_code[i]`).
    q_values_after_init: [f64; 32],
    custom_wave_states: [Scope; 4],
    /// Immutable post-`custom_wave_init` snapshot per wave slot, taken at
    /// construction (before any frame runs). `custom_wave_states` doubles as
    /// runtime state and is mutated every frame, so hosts seeding GPU state
    /// buffers must read init values here, not there.
    custom_wave_init_states: [Scope; 4],
    custom_shape_init_states: Vec<Scope>,
    custom_shape_states: Vec<Vec<Scope>>,
}

/// Holds the per-equation groups a preset supplies. Used by both
/// `MathEngine::new` (initial construction) and `MathEngine::reinit`
/// (hot-reload of an existing engine) so a live engine can be re-pointed at a
/// new preset without dropping the shared megabuf / global state.
pub struct Equations<'a> {
    pub per_frame_init: &'a [String],
    pub per_frame: &'a [String],
    pub per_vertex: &'a [String],
    pub custom_wave_init: &'a [Vec<String>; 4],
    pub custom_wave_per_frame: &'a [Vec<String>; 4],
    pub custom_wave_per_point: &'a [Vec<String>; 4],
    pub custom_shape_init: &'a [Vec<String>; 4],
    pub custom_shape_per_frame: &'a [Vec<String>; 4],
}

impl MathEngine {
    #[allow(clippy::type_complexity)]
    fn build_programs(
        eq: &Equations<'_>,
        initial_params: &HashMap<String, f32>,
        interpreter: &mut Interpreter,
    ) -> (
        Program,
        Program,
        [Program; 4],
        [Program; 4],
        [Program; 4],
        Scope,
        [[f64; 8]; 4],
        [Scope; 4],
        Vec<Scope>,
        [f64; 32],
    ) {
        let per_frame_prog = parse_program_block(eq.per_frame);
        let per_vertex_prog = parse_program_block(eq.per_vertex);

        let custom_wave_per_frame_prog = [
            parse_program_block(&eq.custom_wave_per_frame[0]),
            parse_program_block(&eq.custom_wave_per_frame[1]),
            parse_program_block(&eq.custom_wave_per_frame[2]),
            parse_program_block(&eq.custom_wave_per_frame[3]),
        ];

        let custom_wave_per_point_prog = [
            parse_program_block(&eq.custom_wave_per_point[0]),
            parse_program_block(&eq.custom_wave_per_point[1]),
            parse_program_block(&eq.custom_wave_per_point[2]),
            parse_program_block(&eq.custom_wave_per_point[3]),
        ];

        let custom_shape_per_frame_prog = [
            parse_program_block(&eq.custom_shape_per_frame[0]),
            parse_program_block(&eq.custom_shape_per_frame[1]),
            parse_program_block(&eq.custom_shape_per_frame[2]),
            parse_program_block(&eq.custom_shape_per_frame[3]),
        ];

        let mut context = Scope::new();

        // Seed preset parameters + q-vars. Reads of anything else default to
        // zero (nseel2 Scope semantics), replacing the old found-vars scan.
        for (k, v) in initial_params {
            context.set(&k.to_lowercase(), *v as f64);
        }

        if !initial_params.contains_key("wave_a") {
            let wave_a_val = initial_params.get("fwavealpha").copied().unwrap_or(1.0) as f64;
            context.set("wave_a", wave_a_val);
        }

        for i in 1..=32 {
            let name = format!("q{}", i);
            if context.get_opt(&name).is_none() {
                context.set(&name, 0.0);
            }
        }

        let per_frame_init_prog = parse_program_block(eq.per_frame_init);
        let init_errors = interpreter.eval_program_tolerant(&per_frame_init_prog, &mut context);
        for e in &init_errors {
            tracing::warn!("per_frame_init statement error: {e}");
        }

        // Capture the Q pool as the init code left it: this snapshot re-seeds
        // q1..q32 at the start of every frame (MilkDrop2 semantics).
        let q_values_after_init =
            std::array::from_fn(|i| context.get_opt(&format!("q{}", i + 1)).unwrap_or(0.0));

        let mut custom_wave_t_vars = [[0.0; 8]; 4];
        let mut custom_wave_states = [Scope::new(), Scope::new(), Scope::new(), Scope::new()];
        let mut custom_shape_init_states = vec![Scope::new(); 4];

        for w_idx in 0..4 {
            let wave_init_prog = parse_program_block(&eq.custom_wave_init[w_idx]);
            let errs = interpreter.eval_program_chained_tolerant(
                &wave_init_prog,
                &mut custom_wave_states[w_idx],
                &context,
            );
            for e in &errs {
                tracing::warn!("custom wave {w_idx} init statement error: {e}");
            }
            for i in 1..=8 {
                let t_name = format!("t{}", i);
                custom_wave_t_vars[w_idx][i - 1] = custom_wave_states[w_idx].get(&t_name);
            }
        }

        for (s_idx, state) in custom_shape_init_states.iter_mut().enumerate().take(4) {
            let shape_init_prog = parse_program_block(&eq.custom_shape_init[s_idx]);
            let errs = interpreter.eval_program_chained_tolerant(&shape_init_prog, state, &context);
            for e in &errs {
                tracing::warn!("custom shape {s_idx} init statement error: {e}");
            }
        }

        (
            per_frame_prog,
            per_vertex_prog,
            custom_wave_per_frame_prog,
            custom_wave_per_point_prog,
            custom_shape_per_frame_prog,
            context,
            custom_wave_t_vars,
            custom_wave_states,
            custom_shape_init_states,
            q_values_after_init,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new(
        per_frame_init_eqs: &[String],
        per_frame_eqs: &[String],
        per_vertex_eqs: &[String],
        custom_wave_init_eqs: &[Vec<String>; 4],
        custom_wave_per_frame_eqs: &[Vec<String>; 4],
        custom_wave_per_point_eqs: &[Vec<String>; 4],
        custom_shape_init_eqs: &[Vec<String>; 4],
        custom_shape_per_frame_eqs: &[Vec<String>; 4],
        initial_params: HashMap<String, f32>,
    ) -> Self {
        Self::new_inner(
            per_frame_init_eqs,
            per_frame_eqs,
            per_vertex_eqs,
            custom_wave_init_eqs,
            custom_wave_per_frame_eqs,
            custom_wave_per_point_eqs,
            custom_shape_init_eqs,
            custom_shape_per_frame_eqs,
            initial_params,
            None,
        )
    }

    /// Like [`Self::new`], but `rand(x)` in per-frame equations draws from a
    /// fixed-seed PRNG so two independently-constructed engines produce
    /// identical sequences. The seed packs the GPU's per-frame random words:
    /// high 32 bits = bit pattern of `Uniforms.rand_frame.x`, low 32 bits =
    /// `.y`. Used by the golden-diff harness.
    #[allow(clippy::too_many_arguments)]
    pub fn with_rand_seed(
        per_frame_init_eqs: &[String],
        per_frame_eqs: &[String],
        per_vertex_eqs: &[String],
        custom_wave_init_eqs: &[Vec<String>; 4],
        custom_wave_per_frame_eqs: &[Vec<String>; 4],
        custom_wave_per_point_eqs: &[Vec<String>; 4],
        custom_shape_init_eqs: &[Vec<String>; 4],
        custom_shape_per_frame_eqs: &[Vec<String>; 4],
        initial_params: HashMap<String, f32>,
        seed: u64,
    ) -> Self {
        Self::new_inner(
            per_frame_init_eqs,
            per_frame_eqs,
            per_vertex_eqs,
            custom_wave_init_eqs,
            custom_wave_per_frame_eqs,
            custom_wave_per_point_eqs,
            custom_shape_init_eqs,
            custom_shape_per_frame_eqs,
            initial_params,
            Some(seed),
        )
    }

    /// Re-seed `rand()` mid-stream without dropping any other state. Hosts
    /// running the GPU compute modules call this with the same packed
    /// `rand_frame` value (see [`Self::with_rand_seed`]) before each
    /// evaluation stage — per-frame, and again before custom geometry —
    /// mirroring the modules' per-dispatch reseeding so CPU and GPU
    /// sequences are identical frame-by-frame.
    pub fn reseed_rand(&mut self, seed: u64) {
        self.interpreter.reseed(seed);
    }

    /// Set the preset-timeline progress (0..1) exposed as the per-frame
    /// `progress` variable. Hosts derive it from the preset's start time and
    /// duration — the same value they upload in `Uniforms.progress` for the
    /// GPU compute modules, keeping both paths identical.
    pub fn set_progress(&mut self, progress: f32) {
        self.timeline_progress = progress as f64;
    }

    #[allow(clippy::too_many_arguments)]
    fn new_inner(
        per_frame_init_eqs: &[String],
        per_frame_eqs: &[String],
        per_vertex_eqs: &[String],
        custom_wave_init_eqs: &[Vec<String>; 4],
        custom_wave_per_frame_eqs: &[Vec<String>; 4],
        custom_wave_per_point_eqs: &[Vec<String>; 4],
        custom_shape_init_eqs: &[Vec<String>; 4],
        custom_shape_per_frame_eqs: &[Vec<String>; 4],
        initial_params: HashMap<String, f32>,
        rand_seed: Option<u64>,
    ) -> Self {
        let eqs = Equations {
            per_frame_init: per_frame_init_eqs,
            per_frame: per_frame_eqs,
            per_vertex: per_vertex_eqs,
            custom_wave_init: custom_wave_init_eqs,
            custom_wave_per_frame: custom_wave_per_frame_eqs,
            custom_wave_per_point: custom_wave_per_point_eqs,
            custom_shape_init: custom_shape_init_eqs,
            custom_shape_per_frame: custom_shape_per_frame_eqs,
        };
        let mut interpreter = match rand_seed {
            Some(seed) => Interpreter::with_seed(seed),
            None => Interpreter::new(),
        };
        let (
            per_frame_prog,
            per_vertex_prog,
            custom_wave_per_frame_prog,
            custom_wave_per_point_prog,
            custom_shape_per_frame_prog,
            context,
            custom_wave_t_vars,
            custom_wave_states,
            custom_shape_init_states,
            q_values_after_init,
        ) = Self::build_programs(&eqs, &initial_params, &mut interpreter);
        // Re-seed after init so frame 0 starts at the caller's exact seed.
        if let Some(seed) = rand_seed {
            interpreter.reseed(seed);
        }
        let custom_shape_states = vec![Vec::new(); 4];
        let custom_wave_init_states = custom_wave_states.clone();

        Self {
            per_frame_prog,
            per_vertex_prog,
            custom_wave_per_frame_prog,
            custom_wave_per_point_prog,
            custom_shape_per_frame_prog,
            custom_wave_t_vars,
            context,
            interpreter,
            params: initial_params,
            bass_att: 0.0,
            mid_att: 0.0,
            treble_att: 0.0,
            frame_count: 0.0,
            timeline_progress: 0.0,
            warp_field: Vec::new(),
            q_values_after_init,
            custom_wave_states,
            custom_wave_init_states,
            custom_shape_init_states,
            custom_shape_states,
        }
    }

    /// Re-point the engine at a new set of equations without dropping shared
    /// state. The megabuf and global megabuf are unaffected; only the parsed
    /// ASTs, default-value context, init-time variables, and shape init
    /// snapshots are rebuilt. Per-frame audio smoothing (bass_att / mid_att /
    /// treble_att) and the per-shape vertex state are also reset so the new
    /// preset starts from a clean baseline.
    #[allow(clippy::too_many_arguments)]
    pub fn reinit(
        &mut self,
        per_frame_init_eqs: &[String],
        per_frame_eqs: &[String],
        per_vertex_eqs: &[String],
        custom_wave_init_eqs: &[Vec<String>; 4],
        custom_wave_per_frame_eqs: &[Vec<String>; 4],
        custom_wave_per_point_eqs: &[Vec<String>; 4],
        custom_shape_init_eqs: &[Vec<String>; 4],
        custom_shape_per_frame_eqs: &[Vec<String>; 4],
        initial_params: HashMap<String, f32>,
    ) {
        let eqs = Equations {
            per_frame_init: per_frame_init_eqs,
            per_frame: per_frame_eqs,
            per_vertex: per_vertex_eqs,
            custom_wave_init: custom_wave_init_eqs,
            custom_wave_per_frame: custom_wave_per_frame_eqs,
            custom_wave_per_point: custom_wave_per_point_eqs,
            custom_shape_init: custom_shape_init_eqs,
            custom_shape_per_frame: custom_shape_per_frame_eqs,
        };
        // Preserve megabuf/gmegabuf across reinit, resetting only reg00..reg99
        // so the new preset starts with fresh registers before its init eqs run.
        for r in 0..nseel2::REG_SLOTS {
            self.interpreter
                .gmegabuf()
                .write(nseel2::MEGABUF_SLOTS + r, 0.0);
        }
        let (
            per_frame_prog,
            per_vertex_prog,
            custom_wave_per_frame_prog,
            custom_wave_per_point_prog,
            custom_shape_per_frame_prog,
            context,
            custom_wave_t_vars,
            custom_wave_states,
            custom_shape_init_states,
            q_values_after_init,
        ) = Self::build_programs(&eqs, &initial_params, &mut self.interpreter);

        self.per_frame_prog = per_frame_prog;
        self.per_vertex_prog = per_vertex_prog;
        self.custom_wave_per_frame_prog = custom_wave_per_frame_prog;
        self.custom_wave_per_point_prog = custom_wave_per_point_prog;
        self.custom_shape_per_frame_prog = custom_shape_per_frame_prog;
        self.context = context;
        self.custom_wave_t_vars = custom_wave_t_vars;
        self.custom_wave_states = custom_wave_states;
        self.custom_wave_init_states = self.custom_wave_states.clone();
        self.custom_shape_init_states = custom_shape_init_states;
        self.q_values_after_init = q_values_after_init;
        self.custom_shape_states = vec![Vec::new(); 4];
        self.params = initial_params;
        self.bass_att = 0.0;
        self.mid_att = 0.0;
        self.treble_att = 0.0;
        self.frame_count = 0.0;
        self.timeline_progress = 0.0;
    }

    pub fn has_per_vertex(&self) -> bool {
        !self.per_vertex_prog.0.is_empty()
    }

    pub fn run_per_frame(
        &mut self,
        features: &crate::EngineAudio,
        time: f32,
        dt: f32,
        resolution: (u32, u32),
    ) {
        self.frame_count += 1.0;

        // Set bands for bass_att, mid_att, treble_att directly from pre-computed temporal averages
        self.bass_att = features.bass_att as f64;
        self.mid_att = features.mid_att as f64;
        self.treble_att = features.treble_att as f64;

        // Set inputs
        self.context.set("time", time as f64);
        self.context
            .set("fps", if dt > 0.0 { 1.0 / dt as f64 } else { 60.0 });
        self.context.set("frame", self.frame_count);
        self.context.set("progress", self.timeline_progress);
        self.context.set("bass", features.bass_rel as f64);
        self.context.set("mid", features.mid_rel as f64);
        self.context.set("treble", features.treble_rel as f64);
        self.context.set("treb", features.treble_rel as f64);
        self.context.set("bass_att", self.bass_att);
        self.context.set("mid_att", self.mid_att);
        self.context.set("treble_att", self.treble_att);
        self.context.set("treb_att", self.treble_att);

        // Set resolution/aspect ratio values
        let w = resolution.0 as f64;
        let h = resolution.1 as f64;
        let aspectx = if w > 0.0 && h > 0.0 {
            (h / w).min(1.0)
        } else {
            1.0
        };
        let aspecty = if w > 0.0 && h > 0.0 {
            (w / h).min(1.0)
        } else {
            1.0
        };
        self.context.set("aspectx", aspectx);
        self.context.set("aspecty", aspecty);
        let scale = if h > 0.0 { 1080.0 / h } else { 1.0 };
        self.context.set("pixelsx", w * scale);
        self.context.set("pixelsy", h * scale);
        self.context.set("resolution_w", w);
        self.context.set("resolution_h", h);

        // Reset standard parameters to default / preset initial values.
        // Aliases mirror MilkDrop's preset-key ↔ per-frame-variable pairs:
        // `wave_a`↔`fWaveAlpha`, `fdecay`↔`decay`, `fwavenwaveparam`↔
        // `fWaveParam`, `bwaveusedots`↔`bWaveDots`.
        for &(name, def) in crate::defaults::MILKDROP_DEFAULTS {
            let val = if name == "wave_a" {
                self.params
                    .get("wave_a")
                    .or_else(|| self.params.get("fwavealpha"))
                    .copied()
                    .unwrap_or(def as f32) as f64
            } else if name == "fdecay" {
                self.params
                    .get("decay")
                    .or_else(|| self.params.get("fdecay"))
                    .copied()
                    .unwrap_or(def as f32) as f64
            } else if name == "fwavenwaveparam" {
                self.params
                    .get("fwaveparam")
                    .or_else(|| self.params.get("fwavenwaveparam"))
                    .copied()
                    .unwrap_or(def as f32) as f64
            } else if name == "bwaveusedots" {
                self.params
                    .get("bwavedots")
                    .or_else(|| self.params.get("bwaveusedots"))
                    .copied()
                    .unwrap_or(def as f32) as f64
            } else {
                self.params.get(name).copied().unwrap_or(def as f32) as f64
            };
            self.context.set(name, val);
            if name == "fdecay" {
                self.context.set("decay", val);
            }
            if name == "wave_a" {
                self.context.set("fwavealpha", val);
            }
            if name == "fwavenwaveparam" {
                // Per-frame equations read/write `wave_mystery`; seed it from
                // the preset value so per-frame writes win naturally.
                self.context.set("wave_mystery", val);
            }
            if name == "bwaveusedots" {
                self.context.set("bwavedots", val);
                self.context.set("wave_usedots", val);
            }
        }

        // MilkDrop2 resets q1..q32 to their init-code values at the START of
        // every frame (LoadPerFrameEvallibVars), so per-frame accumulators
        // restart each frame while user variables persist.
        for (i, qv) in self.q_values_after_init.iter().enumerate() {
            self.context.set(&format!("q{}", i + 1), *qv);
        }

        // meshx/meshy for per-vertex context
        self.context.set("meshx", 32.0);
        self.context.set("meshy", 24.0);

        // Run per_frame equations on the nseel2 substrate (real loop/while,
        // megabuf storage, full builtin set). Tolerant: a statement that
        // fails at eval time is logged and skipped instead of aborting the
        // whole block — matching the WGSL backend's per-expression behavior.
        let errors = self
            .interpreter
            .eval_program_tolerant(&self.per_frame_prog, &mut self.context);
        for e in &errors {
            tracing::warn!("per_frame statement error: {e}");
        }
    }
    pub fn get_param_float(&self, name: &str, default: f64) -> f64 {
        let name_lower = name.to_lowercase();
        let lookup_names = match name_lower.as_str() {
            "fdecay" => vec!["decay", "fdecay"],
            "decay" => vec!["decay", "fdecay"],
            "fwavealpha" => vec!["wave_a", "fwavealpha"],
            "wave_a" => vec!["wave_a", "fwavealpha"],
            other => vec![other],
        };
        for ln in lookup_names {
            if let Some(f) = self.context.get_opt(ln) {
                return f;
            }
        }
        self.params.get(name).copied().unwrap_or(default as f32) as f64
    }

    pub fn get_q_values(&self) -> [f32; 32] {
        let mut q_vals = [0.0f32; 32];
        for i in 1..=32 {
            let name = format!("q{}", i);
            q_vals[i - 1] = scope_get_or(&self.context, &name, 0.0) as f32;
        }
        q_vals
    }

    /// D-02: get the full MilkDropUniforms struct (q1..q32 + dx/dy/cx/cy/sx/sy/warp/zoom/rot)
    /// for upload to the q_vars storage buffer. The total size is 41 floats = 164 bytes
    /// (matches the WGSL struct layout in milkdrop_template.wgsl.in and the GLSL
    /// `buffer MilkDropUniforms` block in the preamble).
    pub fn get_milkdrop_uniforms(&self) -> [f32; 44] {
        let mut vals = [0.0f32; 44];
        for (i, val) in vals.iter_mut().take(32).enumerate() {
            let name = format!("q{}", i + 1);
            *val = scope_get_or(&self.context, &name, 0.0) as f32;
        }
        // Per-pixel system variables (offset 32..40) — read from the same
        // HashMapContext where per_frame / per_vertex equations wrote to
        // them. Defaults match project-m semantics.
        vals[32] = scope_get_or(
            &self.context,
            "dx",
            crate::defaults::get_milkdrop_default("dx"),
        ) as f32;
        vals[33] = scope_get_or(
            &self.context,
            "dy",
            crate::defaults::get_milkdrop_default("dy"),
        ) as f32;
        vals[34] = scope_get_or(
            &self.context,
            "cx",
            crate::defaults::get_milkdrop_default("cx"),
        ) as f32;
        vals[35] = scope_get_or(
            &self.context,
            "cy",
            crate::defaults::get_milkdrop_default("cy"),
        ) as f32;
        vals[36] = scope_get_or(
            &self.context,
            "sx",
            crate::defaults::get_milkdrop_default("sx"),
        ) as f32;
        vals[37] = scope_get_or(
            &self.context,
            "sy",
            crate::defaults::get_milkdrop_default("sy"),
        ) as f32;
        vals[38] = scope_get_or(
            &self.context,
            "warp",
            crate::defaults::get_milkdrop_default("warp"),
        ) as f32;
        vals[39] = scope_get_or(
            &self.context,
            "zoom",
            crate::defaults::get_milkdrop_default("zoom"),
        ) as f32;
        vals[40] = scope_get_or(
            &self.context,
            "rot",
            crate::defaults::get_milkdrop_default("rot"),
        ) as f32;

        // Video echo variables
        vals[41] = scope_get_or(
            &self.context,
            "fvideoechozoom",
            crate::defaults::get_milkdrop_default("fvideoechozoom"),
        ) as f32;
        vals[42] = scope_get_or(
            &self.context,
            "fvideoechoalpha",
            crate::defaults::get_milkdrop_default("fvideoechoalpha"),
        ) as f32;
        vals[43] = scope_get_or(
            &self.context,
            "nvideoechoorientation",
            scope_get_or(
                &self.context,
                "nvideoorientation",
                crate::defaults::get_milkdrop_default("nvideoorientation"),
            ),
        ) as f32;
        vals
    }

    /// Introspection (tests/diagnostics): read a slot from the engine's
    /// per-instance megabuffer.
    #[doc(hidden)]
    pub fn read_megabuf_slot(&self, idx: usize) -> f64 {
        self.interpreter.megabuf().read(idx)
    }

    /// Introspection (tests/diagnostics): read a slot from the global
    /// megabuffer.
    #[doc(hidden)]
    pub fn read_gmegabuf_slot(&self, idx: usize) -> f64 {
        self.interpreter.gmegabuf().read(idx)
    }

    /// Snapshot of MilkDrop2's 100 global registers (`reg00`..`reg99`) as left
    /// by `per_frame_init` / `*_init` (hosts upload this once into the tail of
    /// the GPU `gmegabuf` buffer at offset `MEGABUF_SLOTS * 4`).
    pub fn reg_init_values(&self) -> [f32; nseel2::REG_SLOTS] {
        std::array::from_fn(|i| self.interpreter.gmegabuf().read(nseel2::MEGABUF_SLOTS + i) as f32)
    }

    /// Read-only introspection of the main scope (tests / diagnostics).
    #[doc(hidden)]
    pub fn context_scope(&self) -> &Scope {
        &self.context
    }

    /// Init-time value of a custom-shape user variable: the post
    /// `shape_N_init` snapshot for `slot`, or `None` when init never
    /// assigned it (callers fall back to the main context, then zero —
    /// mirroring the engine's chained-read rule). Hosts seed GPU geometry
    /// state buffers from this so kernels start where the CPU starts.
    pub fn shape_init_value(&self, slot: usize, name: &str) -> Option<f64> {
        self.custom_shape_init_states.get(slot)?.get_opt(name)
    }

    /// Init-time value of a custom-wave user variable: the post
    /// `wave_N_init` snapshot for `slot` (immutable — unlike
    /// `custom_wave_states`, which is runtime-mutated every frame).
    pub fn wave_init_value(&self, slot: usize, name: &str) -> Option<f64> {
        self.custom_wave_init_states.get(slot)?.get_opt(name)
    }

    pub fn generate_warp_mesh(&mut self, grid_w: u32, grid_h: u32) -> Vec<WarpVertex> {
        warp_mesh::generate_warp_mesh(&self.per_vertex_prog, &mut self.context, grid_w, grid_h)
    }

    pub fn evaluate_custom_geometry_with_sources(
        &mut self,
        features: &crate::EngineAudio,
        out_vertices: &mut Vec<GeometryVertex>,
        out_draw_calls: &mut Vec<DynamicDrawCall>,
        sources: &mut Vec<GeomDrawSource>,
    ) {
        let aspectx = scope_get_or(&self.context, "aspectx", 1.0);
        let aspecty = scope_get_or(&self.context, "aspecty", 1.0);

        // 1. Evaluate custom shapes
        custom_shapes::evaluate_shapes(
            &self.context,
            &mut self.interpreter,
            &self.custom_shape_per_frame_prog,
            &self.custom_shape_init_states,
            &mut self.custom_shape_states,
            out_vertices,
            out_draw_calls,
            sources,
        );

        // 2. Evaluate custom waves
        custom_waves::evaluate_waves(
            &self.context,
            features,
            &mut self.interpreter,
            &self.custom_wave_per_frame_prog,
            &self.custom_wave_per_point_prog,
            &mut self.custom_wave_states,
            &mut self.custom_wave_t_vars,
            out_vertices,
            out_draw_calls,
            sources,
        );

        // 3. Evaluate built-in wave
        builtin_waves::evaluate_builtin_wave(
            &self.context,
            features,
            aspectx,
            aspecty,
            out_vertices,
            out_draw_calls,
            sources,
        );

        // 4. Evaluate motion vectors. When a per_vertex program exists, a
        // real warp displacement field is built first (per_vertex evolved at
        // every grid node) and the trails bilinearly interpolate it —
        // MilkDrop2's mesh propagation instead of the pointwise analytic
        // flow. The field is retained for host upload (binding 35 alias of
        // the geometry consts buffer).
        self.warp_field.clear();
        if !self.per_vertex_prog.0.is_empty() {
            warp_mesh::generate_warp_field(
                &self.per_vertex_prog,
                &self.context,
                &mut self.warp_field,
            );
        }
        let has_field = !self.warp_field.is_empty();
        let field = std::mem::take(&mut self.warp_field);
        motion_vectors::evaluate_motion_vectors(
            &self.context,
            aspectx,
            aspecty,
            if has_field { Some(&field) } else { None },
            out_vertices,
            out_draw_calls,
            sources,
        );
        self.warp_field = field;
    }

    /// Take the last-built warp displacement field (empty when the preset
    /// has no per_vertex program). Hosts upload this into the geometry
    /// consts buffer's field region in dual mode.
    pub fn take_warp_field(&mut self) -> Vec<f32> {
        std::mem::take(&mut self.warp_field)
    }

    /// Back-compat wrapper without source tracking.
    pub fn evaluate_custom_geometry(
        &mut self,
        features: &crate::EngineAudio,
        out_vertices: &mut Vec<GeometryVertex>,
        out_draw_calls: &mut Vec<DynamicDrawCall>,
    ) {
        let mut sources = Vec::new();
        self.evaluate_custom_geometry_with_sources(
            features,
            out_vertices,
            out_draw_calls,
            &mut sources,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_math_engine_basic() {
        let per_frame = vec![
            "q1 = 5.0".to_string(),
            "q2 = q1 * 2.0".to_string(),
            "rot = 0.05 * sin(time)".to_string(),
        ];
        let mut initial = HashMap::new();
        initial.insert("zoom".to_string(), 1.05);

        let empty_arr = [vec![], vec![], vec![], vec![]];
        let mut engine = MathEngine::new(
            &[],
            &per_frame,
            &[],
            &empty_arr,
            &empty_arr,
            &empty_arr,
            &empty_arr,
            &empty_arr,
            initial,
        );
        let features = crate::EngineAudio::default();
        engine.run_per_frame(&features, 2.0, 0.016, (800, 600));

        let q_vals = engine.get_q_values();
        assert_eq!(q_vals[0], 5.0);
        assert_eq!(q_vals[1], 10.0);

        let zoom_val = engine.context.get_opt("zoom").unwrap();
        assert!((zoom_val - 1.05).abs() < 1e-6);
    }

    #[test]
    fn test_math_engine_aspect_scaling() {
        let per_vertex = vec!["zoom = rad * 2.0".to_string()];
        let mut initial = HashMap::new();
        initial.insert("zoom".to_string(), 1.0);

        let empty_arr = [vec![], vec![], vec![], vec![]];
        let mut engine = MathEngine::new(
            &[],
            &[],
            &per_vertex,
            &empty_arr,
            &empty_arr,
            &empty_arr,
            &empty_arr,
            &empty_arr,
            initial,
        );
        let features = crate::EngineAudio::default();
        // With a resolution of 800x600, aspectx should be 0.75, aspecty 1.0.
        engine.run_per_frame(&features, 2.0, 0.016, (800, 600));

        let aspectx = engine.context.get_opt("aspectx").unwrap();
        let aspecty = engine.context.get_opt("aspecty").unwrap();
        assert!((aspectx - 0.75).abs() < 1e-6);
        assert!((aspecty - 1.0).abs() < 1e-6);

        let pixelsx = engine.context.get_opt("pixelsx").unwrap();
        let pixelsy = engine.context.get_opt("pixelsy").unwrap();
        assert!((pixelsx - 1440.0).abs() < 1e-6);
        assert!((pixelsy - 1080.0).abs() < 1e-6);

        let mesh = engine.generate_warp_mesh(4, 4);
        assert!(!mesh.is_empty());
    }

    #[test]
    fn test_custom_wave_scaling() {
        let mut initial = HashMap::new();
        initial.insert("wavecode_0_enabled".to_string(), 1.0);
        initial.insert("wavecode_0_scaling".to_string(), 0.5);
        initial.insert("wavecode_0_r".to_string(), 0.1);
        initial.insert("wavecode_0_g".to_string(), 0.2);
        initial.insert("wavecode_0_b".to_string(), 0.3);
        initial.insert("wavecode_0_a".to_string(), 0.4);

        let custom_wave_init = [vec![], vec![], vec![], vec![]];
        let custom_wave_per_frame = [vec![], vec![], vec![], vec![]];
        let custom_wave_per_point = [vec!["x = x + value1".to_string()], vec![], vec![], vec![]];

        let mut engine = MathEngine::new(
            &[],
            &[],
            &[],
            &custom_wave_init,
            &custom_wave_per_frame,
            &custom_wave_per_point,
            &[vec![], vec![], vec![], vec![]],
            &[vec![], vec![], vec![], vec![]],
            initial,
        );

        let features = crate::EngineAudio {
            waveform: [0.8f32; 512],
            waveform_l: [0.8f32; 512],
            waveform_r: [0.8f32; 512],
            ..Default::default()
        };

        let mut vertices = Vec::new();
        let mut draw_calls = Vec::new();
        engine.evaluate_custom_geometry(&features, &mut vertices, &mut draw_calls);

        assert!(!vertices.is_empty());
        let first_x = vertices[0].position[0];
        // x is initialized to 0.5 + value1 (projectM semantics), where
        // value1 = waveform_l[0] * scaling * 0.004 * 128.0 = 0.8 * 0.5 * 0.004 * 128.0 = 0.2048.
        // x_init = 0.5 + 0.2048 = 0.7048.
        // Then per_point: x = x + value1 = 0.7048 + 0.2048 = 0.9096.
        // position[0] = px * 2.0 - 1.0 = 0.9096 * 2.0 - 1.0 = 0.8192.
        assert!((first_x - 0.8192).abs() < 1e-6);

        assert!((vertices[0].color[0] - 0.1).abs() < 1e-6);
        assert!((vertices[0].color[1] - 0.2).abs() < 1e-6);
        assert!((vertices[0].color[2] - 0.3).abs() < 1e-6);
        assert!((vertices[0].color[3] - 0.4).abs() < 1e-6);
    }

    #[test]
    fn test_custom_wave_ignores_fwavescale() {
        // MilkDrop2 DrawCustomWaves scales custom-wave audio only by
        // `wavecode_N_scaling`, never by global `fWaveScale` (presets like
        // PieturP - stripes set fWaveScale=0.01 + wavecode_0_scaling=100).
        let mut initial = HashMap::new();
        initial.insert("fwavescale".to_string(), 0.01);
        initial.insert("wavecode_0_enabled".to_string(), 1.0);
        initial.insert("wavecode_0_scaling".to_string(), 100.0);

        let custom_wave_per_point = [
            vec!["x = 0; y = sample; r = value1 * 0.03;".to_string()],
            vec![],
            vec![],
            vec![],
        ];
        let mut engine = MathEngine::new(
            &[],
            &[],
            &[],
            &[vec![], vec![], vec![], vec![]],
            &[vec![], vec![], vec![], vec![]],
            &custom_wave_per_point,
            &[vec![], vec![], vec![], vec![]],
            &[vec![], vec![], vec![], vec![]],
            initial,
        );
        let features = crate::EngineAudio {
            waveform_l: [0.5f32; 512],
            waveform_r: [0.5f32; 512],
            ..Default::default()
        };
        let mut vertices = Vec::new();
        let mut draw_calls = Vec::new();
        engine.evaluate_custom_geometry(&features, &mut vertices, &mut draw_calls);
        assert!(!vertices.is_empty());
        // value1 = 0.5 * 100.0 * 0.512 = 25.6 -> r = 0.768 (not 0.00768).
        assert!(
            (vertices[0].color[0] - 0.768).abs() < 1e-4,
            "expected r≈0.768 independent of fWaveScale=0.01, got {}",
            vertices[0].color[0]
        );
    }

    #[test]
    fn test_custom_wave_resets_rgba_per_point() {
        // MilkDrop2 resets r/g/b/a to post-per-frame values before every point
        // so `a = a * sample` at sample=0 does not leave a=0 for all other points.
        let mut initial = HashMap::new();
        initial.insert("wavecode_0_enabled".to_string(), 1.0);
        initial.insert("wavecode_0_samples".to_string(), 8.0);
        initial.insert("wavecode_0_busedots".to_string(), 1.0);
        initial.insert("wavecode_0_a".to_string(), 1.0);

        let custom_wave_per_point = [vec!["a = a * sample;".to_string()], vec![], vec![], vec![]];
        let mut engine = MathEngine::new(
            &[],
            &[],
            &[],
            &[vec![], vec![], vec![], vec![]],
            &[vec![], vec![], vec![], vec![]],
            &custom_wave_per_point,
            &[vec![], vec![], vec![], vec![]],
            &[vec![], vec![], vec![], vec![]],
            initial,
        );
        let features = crate::EngineAudio::default();
        let mut vertices = Vec::new();
        let mut draw_calls = Vec::new();
        engine.evaluate_custom_geometry(&features, &mut vertices, &mut draw_calls);
        assert_eq!(draw_calls[0].vertex_count, 8);
        assert_eq!(vertices[0].color[3], 0.0);
        assert!(
            (vertices[7].color[3] - 1.0).abs() < 1e-5,
            "last point (sample=1.0) must have a=1.0, got {}",
            vertices[7].color[3]
        );
    }

    #[test]
    fn test_case_insensitive_and_buffers_and_persistence() {
        // 1. Test case-insensitivity: equation has uppercase characters
        let per_frame = vec![
            "Q1 = 42.0".to_string(),
            "megabuf(5) = Q1 * 2.0".to_string(),
            "gmegabuf(10) = 99.9".to_string(),
        ];

        let empty_arr = [vec![], vec![], vec![], vec![]];
        let mut engine = MathEngine::new(
            &[],
            &per_frame,
            &[],
            &empty_arr,
            &empty_arr,
            &empty_arr,
            &empty_arr,
            &empty_arr,
            HashMap::new(),
        );
        let features = crate::EngineAudio::default();
        engine.run_per_frame(&features, 1.0, 0.016, (800, 600));

        // Q1 (as lowercase q1) should be 42.0
        let q1_val = engine.get_q_values()[0];
        assert_eq!(q1_val, 42.0);

        // Test buffer read (megabuf builtins are interpreter-native now)
        assert_eq!(engine.read_megabuf_slot(5), 84.0);
        assert_eq!(engine.read_gmegabuf_slot(10), 99.9);

        // 2. Test persistent state in custom waves and shapes
        // We'll define a custom wave with state modification
        let mut initial = HashMap::new();
        initial.insert("wavecode_0_enabled".to_string(), 1.0);
        initial.insert("shapecode_0_enabled".to_string(), 1.0);

        let custom_wave_init = [vec!["my_state = 10.0".to_string()], vec![], vec![], vec![]];
        let custom_wave_per_frame = [
            vec![
                "my_state = my_state + 5.0".to_string(),
                "t1 = my_state".to_string(),
            ],
            vec![],
            vec![],
            vec![],
        ];

        let custom_shape_init = [
            vec!["my_shape_state = 100.0".to_string()],
            vec![],
            vec![],
            vec![],
        ];
        let custom_shape_per_frame = [
            vec!["my_shape_state = my_shape_state + 20.0; x = my_shape_state / 1000.0".to_string()],
            vec![],
            vec![],
            vec![],
        ];

        let mut engine_pers = MathEngine::new(
            &[],
            &[],
            &[],
            &custom_wave_init,
            &custom_wave_per_frame,
            &[vec![], vec![], vec![], vec![]], // per point
            &custom_shape_init,
            &custom_shape_per_frame,
            initial,
        );

        // First frame
        let mut vertices = Vec::new();
        let mut draw_calls = Vec::new();
        engine_pers.run_per_frame(&features, 1.0, 0.016, (800, 600));
        engine_pers.evaluate_custom_geometry(&features, &mut vertices, &mut draw_calls);

        // Wave state: init(10.0) + 5.0 = 15.0. t1 = 15.0
        assert_eq!(engine_pers.custom_wave_t_vars[0][0], 15.0);

        // Shape state: init(100.0) + 20.0 = 120.0. x = 0.12
        assert_eq!(
            engine_pers.custom_shape_states[0][0].get("my_shape_state"),
            120.0
        );

        // Second frame
        vertices.clear();
        draw_calls.clear();
        engine_pers.run_per_frame(&features, 2.0, 0.016, (800, 600));
        engine_pers.evaluate_custom_geometry(&features, &mut vertices, &mut draw_calls);

        // Wave state: 15.0 + 5.0 = 20.0. t1 = 20.0
        assert_eq!(engine_pers.custom_wave_t_vars[0][0], 20.0);

        // Shape state: 120.0 + 20.0 = 140.0. x = 0.14
        assert_eq!(
            engine_pers.custom_shape_states[0][0].get("my_shape_state"),
            140.0
        );
    }

    #[test]
    fn test_wave_a_fallback() {
        let mut initial = HashMap::new();
        initial.insert("fwavealpha".to_string(), 0.001);

        let empty_arr = [vec![], vec![], vec![], vec![]];
        let mut engine = MathEngine::new(
            &[],
            &[],
            &[],
            &empty_arr,
            &empty_arr,
            &empty_arr,
            &empty_arr,
            &empty_arr,
            initial,
        );

        let features = crate::EngineAudio::default();
        engine.run_per_frame(&features, 1.0, 0.016, (800, 600));

        let wave_a = engine.context.get_opt("wave_a").unwrap();
        assert!((wave_a - 0.001).abs() < 1e-6);

        let fwavealpha = engine.context.get_opt("fwavealpha").unwrap();
        assert!((fwavealpha - 0.001).abs() < 1e-6);
    }

    #[test]
    fn test_math_context_mod() {
        let empty_arr = [vec![], vec![], vec![], vec![]];
        let initial = HashMap::new();
        let per_frame = vec![
            "q1 = mod(9.4, 2.1)".to_string(), // mod(9, 2) = 1
            "q2 = mod(8, 0)".to_string(),     // mod(8, 0) = 0
            "q3 = mod(-5.2, 3)".to_string(),  // mod(-5, 3) = -2
        ];
        let mut engine = MathEngine::new(
            &[],
            &per_frame,
            &[],
            &empty_arr,
            &empty_arr,
            &empty_arr,
            &empty_arr,
            &empty_arr,
            initial,
        );
        let features = crate::EngineAudio::default();
        engine.run_per_frame(&features, 1.0, 0.016, (800, 600));

        let q_vals = engine.get_q_values();
        assert_eq!(q_vals[0], 1.0);
        assert_eq!(q_vals[1], 0.0);
        assert_eq!(q_vals[2], -2.0);
    }

    #[test]
    fn test_custom_wave_point_persistence() {
        let mut initial = HashMap::new();
        initial.insert("wavecode_0_enabled".to_string(), 1.0);
        initial.insert("wavecode_0_samples".to_string(), 4.0);
        initial.insert("wave_a".to_string(), 0.0);

        let custom_wave_init = [vec![], vec![], vec![], vec![]];
        let custom_wave_per_frame = [vec![], vec![], vec![], vec![]];
        let custom_wave_per_point = [
            vec![
                "zs = if(below(zs, 1), 9.0, zs)".to_string(),
                "x = zs".to_string(),
                "zs = zs + 1.0".to_string(),
            ],
            vec![],
            vec![],
            vec![],
        ];

        let mut engine = MathEngine::new(
            &[],
            &[],
            &[],
            &custom_wave_init,
            &custom_wave_per_frame,
            &custom_wave_per_point,
            &[vec![], vec![], vec![], vec![]],
            &[vec![], vec![], vec![], vec![]],
            initial,
        );

        let features = crate::EngineAudio {
            waveform: [0.0f32; 512],
            waveform_l: [0.0f32; 512],
            waveform_r: [0.0f32; 512],
            ..Default::default()
        };

        // Frame 1 — lines are tessellated to 2n-1 = 7 points; original
        // samples sit at even indices.
        engine.run_per_frame(&features, 1.0, 0.016, (800, 600));
        let mut vertices = Vec::new();
        let mut draw_calls = Vec::new();
        engine.evaluate_custom_geometry(&features, &mut vertices, &mut draw_calls);

        assert_eq!(vertices.len(), 7);
        assert!((vertices[0].position[0] - 17.0).abs() < 1e-6);
        assert!((vertices[6].position[0] - 23.0).abs() < 1e-6);
        // Midpoints carry the left sample's position value through the mix;
        // spot-check that sample 1 lands at index 2.
        assert!((vertices[2].position[0] - 19.0).abs() < 1e-6);

        // Frame 2
        vertices.clear();
        draw_calls.clear();
        engine.run_per_frame(&features, 2.0, 0.016, (800, 600));
        engine.evaluate_custom_geometry(&features, &mut vertices, &mut draw_calls);

        assert_eq!(vertices.len(), 7);
        assert!((vertices[0].position[0] - 25.0).abs() < 1e-6);
        assert!((vertices[6].position[0] - 31.0).abs() < 1e-6);
    }

    #[test]
    fn q_vars_reset_to_init_values_every_frame() {
        let init = vec!["q1 = 7.0".to_string(), "base = 100.0".to_string()];
        let per_frame = vec![
            "q1 = q1 + 1.0;".to_string(),
            "base = base + 1.0;".to_string(),
        ];
        let mut engine = MathEngine::new(
            &init,
            &per_frame,
            &empty_strings(),
            &empty_vecs(),
            &empty_vecs(),
            &empty_vecs(),
            &empty_vecs(),
            &empty_vecs(),
            HashMap::new(),
        );
        let features = crate::EngineAudio::default();
        for frame in 1..=3 {
            engine.run_per_frame(&features, frame as f32, 0.016, (800, 600));
            // Q restarts from the init value every frame...
            assert_eq!(engine.get_q_values()[0], 8.0, "frame {frame}");
            // ...while plain user variables persist across frames.
            let base = engine.context_scope().get("base");
            assert_eq!(base, 100.0 + frame as f64, "frame {frame}");
        }
    }

    #[test]
    fn preset_wave_param_and_dots_aliases_resolve() {
        let mut initial = HashMap::new();
        initial.insert("fwaveparam".to_string(), 0.5);
        initial.insert("bwavedots".to_string(), 1.0);
        let mut engine = MathEngine::new(
            &empty_strings(),
            &empty_strings(),
            &empty_strings(),
            &empty_vecs(),
            &empty_vecs(),
            &empty_vecs(),
            &empty_vecs(),
            &empty_vecs(),
            initial,
        );
        let features = crate::EngineAudio::default();
        engine.run_per_frame(&features, 1.0, 0.016, (800, 600));
        let ctx = engine.context_scope();
        // fWaveParam reaches the builtin wave under both spellings.
        assert_eq!(ctx.get_opt("fwavenwaveparam"), Some(0.5));
        assert_eq!(ctx.get_opt("wave_mystery"), Some(0.5));
        // bWaveDots reaches the flag the builtin wave reads.
        assert_eq!(ctx.get_opt("bwaveusedots"), Some(1.0));
        assert_eq!(ctx.get_opt("wave_usedots"), Some(1.0));
    }

    #[test]
    fn per_frame_write_to_wave_mystery_wins_over_preset() {
        let mut initial = HashMap::new();
        initial.insert("fwaveparam".to_string(), 0.5);
        let pf = vec!["wave_mystery = wave_mystery * -2.0;".to_string()];
        let mut engine = MathEngine::new(
            &empty_strings(),
            &pf,
            &empty_strings(),
            &empty_vecs(),
            &empty_vecs(),
            &empty_vecs(),
            &empty_vecs(),
            &empty_vecs(),
            initial,
        );
        let features = crate::EngineAudio::default();
        engine.run_per_frame(&features, 1.0, 0.016, (800, 600));
        assert_eq!(engine.context_scope().get_opt("wave_mystery"), Some(-1.0));
    }

    fn empty_vecs() -> [Vec<String>; 4] {
        [Vec::new(), Vec::new(), Vec::new(), Vec::new()]
    }

    fn empty_strings() -> Vec<String> {
        Vec::new()
    }

    #[test]
    fn test_reinit_replaces_per_frame_equations() {
        // First preset: per_frame sets q1 to 7
        let per_frame_a = vec!["q1 = 7.0".to_string()];
        let mut engine = MathEngine::new(
            &empty_strings(),
            &per_frame_a,
            &empty_strings(),
            &empty_vecs(),
            &empty_vecs(),
            &empty_vecs(),
            &empty_vecs(),
            &empty_vecs(),
            HashMap::new(),
        );
        let features = crate::EngineAudio::default();
        engine.run_per_frame(&features, 0.0, 0.016, (800, 600));
        assert_eq!(engine.get_q_values()[0], 7.0);

        // Reinit with a different per_frame — q1 should now be 13
        let per_frame_b = vec!["q1 = 13.0".to_string()];
        engine.reinit(
            &empty_strings(),
            &per_frame_b,
            &empty_strings(),
            &empty_vecs(),
            &empty_vecs(),
            &empty_vecs(),
            &empty_vecs(),
            &empty_vecs(),
            HashMap::new(),
        );
        engine.run_per_frame(&features, 0.0, 0.016, (800, 600));
        assert_eq!(engine.get_q_values()[0], 13.0);
    }

    #[test]
    fn test_reinit_resets_frame_count_and_audio_att() {
        let per_frame = vec!["q1 = q1 + 1.0".to_string()];
        let mut engine = MathEngine::new(
            &empty_strings(),
            &per_frame,
            &empty_strings(),
            &empty_vecs(),
            &empty_vecs(),
            &empty_vecs(),
            &empty_vecs(),
            &empty_vecs(),
            HashMap::new(),
        );
        let features = crate::EngineAudio {
            bass: 0.5,
            mid: 0.5,
            treble: 0.5,
            bass_att: 0.5,
            mid_att: 0.5,
            treble_att: 0.5,
            ..Default::default()
        };
        for _ in 0..5 {
            engine.run_per_frame(&features, 0.0, 0.016, (800, 600));
        }
        // MilkDrop2 resets q1..q32 to their init values every frame, so the
        // accumulator restarts: q1 is 1 after EVERY frame (not 5).
        assert_eq!(engine.get_q_values()[0], 1.0);
        assert!(engine.bass_att > 0.0);

        // Reinit — q1 should reset to 0 + 1 = 1 (q1 starts at default 0),
        // and audio_att values are zeroed before run_per_frame recomputes them
        engine.reinit(
            &empty_strings(),
            &per_frame,
            &empty_strings(),
            &empty_vecs(),
            &empty_vecs(),
            &empty_vecs(),
            &empty_vecs(),
            &empty_vecs(),
            HashMap::new(),
        );
        // Just after reinit (before any run), audio_att should be 0
        assert_eq!(engine.bass_att, 0.0);
        engine.run_per_frame(&features, 0.0, 0.016, (800, 600));
        assert_eq!(engine.get_q_values()[0], 1.0);
        // After the first run_per_frame, bass_att is the same as features.bass_att
        assert!((engine.bass_att - 0.5).abs() < 1e-9);
    }

    #[test]
    fn test_reinit_runs_new_per_frame_init_eqs() {
        // Initial preset: per_frame_init sets `base = 100`
        let per_frame_init_a = vec!["base = 100.0".to_string()];
        let per_frame = vec!["q1 = base".to_string()];
        let mut engine = MathEngine::new(
            &per_frame_init_a,
            &per_frame,
            &empty_strings(),
            &empty_vecs(),
            &empty_vecs(),
            &empty_vecs(),
            &empty_vecs(),
            &empty_vecs(),
            HashMap::new(),
        );
        let features = crate::EngineAudio::default();
        engine.run_per_frame(&features, 0.0, 0.016, (800, 600));
        assert_eq!(engine.get_q_values()[0], 100.0);

        // Reinit: per_frame_init now sets `base = 200` and per_frame still
        // copies base to q1. After reinit, the init eqs should re-run.
        let per_frame_init_b = vec!["base = 200.0".to_string()];
        engine.reinit(
            &per_frame_init_b,
            &per_frame,
            &empty_strings(),
            &empty_vecs(),
            &empty_vecs(),
            &empty_vecs(),
            &empty_vecs(),
            &empty_vecs(),
            HashMap::new(),
        );
        engine.run_per_frame(&features, 0.0, 0.016, (800, 600));
        assert_eq!(engine.get_q_values()[0], 200.0);
    }

    #[test]
    fn test_reinit_preserves_megabuf() {
        // Assign to gmegabuf slot 0 across an engine lifetime
        let per_frame_a = vec!["assign_gmegabuf(0, 42.0)".to_string()];
        let mut engine = MathEngine::new(
            &empty_strings(),
            &per_frame_a,
            &empty_strings(),
            &empty_vecs(),
            &empty_vecs(),
            &empty_vecs(),
            &empty_vecs(),
            &empty_vecs(),
            HashMap::new(),
        );
        let features = crate::EngineAudio::default();
        engine.run_per_frame(&features, 0.0, 0.016, (800, 600));
        assert_eq!(engine.get_q_values()[0], 0.0); // unrelated

        // Read the gmegabuf via per_frame — should be 42
        let per_frame_read = vec!["q1 = read_gmegabuf(0)".to_string()];
        engine.reinit(
            &empty_strings(),
            &per_frame_read,
            &empty_strings(),
            &empty_vecs(),
            &empty_vecs(),
            &empty_vecs(),
            &empty_vecs(),
            &empty_vecs(),
            HashMap::new(),
        );
        engine.run_per_frame(&features, 0.0, 0.016, (800, 600));
        assert_eq!(engine.get_q_values()[0], 42.0);
    }

    #[test]
    fn test_shape_wave_t_vars_propagation_across_frames() {
        let per_frame = vec![
            "t1 = time;".to_string(),
            "t2 = bass;".to_string(),
            "q1 = time * 2.0;".to_string(),
            "q2 = bass * 3.0;".to_string(),
        ];
        let custom_shape_per_frame = [
            vec![
                "x = t1;".to_string(),
                "y = t2;".to_string(),
                "r = q1;".to_string(),
                "g = q2;".to_string(),
            ],
            vec![],
            vec![],
            vec![],
        ];
        let custom_wave_per_frame = [
            vec![
                "r = t1;".to_string(),
                "g = t2;".to_string(),
                "b = q1;".to_string(),
                "a = q2;".to_string(),
            ],
            vec![],
            vec![],
            vec![],
        ];

        let mut initial = HashMap::new();
        initial.insert("shapecode_0_enabled".to_string(), 1.0);
        initial.insert("wavecode_0_enabled".to_string(), 1.0);

        let mut engine = MathEngine::new(
            &[],
            &per_frame,
            &[],
            &empty_vecs(),
            &custom_wave_per_frame,
            &empty_vecs(),
            &empty_vecs(),
            &custom_shape_per_frame,
            initial,
        );

        // Frame 1: time = 1.0, bass = 1.5
        let mut features = crate::EngineAudio {
            bass_rel: 1.5,
            ..Default::default()
        };

        engine.run_per_frame(&features, 1.0, 0.016, (800, 600));

        let mut vertices = Vec::new();
        let mut draw_calls = Vec::new();
        engine.evaluate_custom_geometry(&features, &mut vertices, &mut draw_calls);

        // Assert shape variables in state
        let shape0_vars = &engine.custom_shape_states[0][0];
        assert_eq!(shape0_vars.get("x"), 1.0);
        assert_eq!(shape0_vars.get("y"), 1.5);
        assert_eq!(shape0_vars.get("r"), 2.0);
        assert_eq!(shape0_vars.get("g"), 4.5);

        // Assert wave variables in t_vars and state
        assert_eq!(engine.custom_wave_t_vars[0][0], 1.0); // t1
        assert_eq!(engine.custom_wave_t_vars[0][1], 1.5); // t2
        let wave0_vars = &engine.custom_wave_states[0];
        assert_eq!(wave0_vars.get("r"), 1.0);
        assert_eq!(wave0_vars.get("g"), 1.5);
        assert_eq!(wave0_vars.get("b"), 2.0);
        assert_eq!(wave0_vars.get("a"), 4.5);

        // Frame 2: time = 2.0, bass = 0.5
        features.bass_rel = 0.5;
        engine.run_per_frame(&features, 2.0, 0.016, (800, 600));

        vertices.clear();
        draw_calls.clear();
        engine.evaluate_custom_geometry(&features, &mut vertices, &mut draw_calls);

        // Assert shape variables update correctly on frame 2 (not frozen/shadowed)
        let shape0_vars_f2 = &engine.custom_shape_states[0][0];
        assert_eq!(shape0_vars_f2.get("x"), 2.0);
        assert_eq!(shape0_vars_f2.get("y"), 0.5);
        assert_eq!(shape0_vars_f2.get("r"), 4.0);
        assert_eq!(shape0_vars_f2.get("g"), 1.5);

        // Assert wave variables update correctly on frame 2 (not frozen/shadowed)
        assert_eq!(engine.custom_wave_t_vars[0][0], 2.0); // t1
        assert_eq!(engine.custom_wave_t_vars[0][1], 0.5); // t2
        let wave0_vars_f2 = &engine.custom_wave_states[0];
        assert_eq!(wave0_vars_f2.get("r"), 2.0);
        assert_eq!(wave0_vars_f2.get("g"), 0.5);
        assert_eq!(wave0_vars_f2.get("b"), 4.0);
        assert_eq!(wave0_vars_f2.get("a"), 1.5);
    }

    #[test]
    fn reg_globals_persist_and_share_across_stages() {
        let per_frame_init = vec!["reg01 = 16; reg30 = 0.25;".to_string()];
        let per_frame = vec!["reg30 = reg30 + 0.5; q1 = reg01 + reg30;".to_string()];
        let custom_shape_per_frame = [
            vec!["x = reg30; y = reg01 / 32;".to_string()],
            vec![],
            vec![],
            vec![],
        ];
        let mut initial = HashMap::new();
        initial.insert("shapecode_0_enabled".to_string(), 1.0);

        let mut engine = MathEngine::new(
            &per_frame_init,
            &per_frame,
            &[],
            &empty_vecs(),
            &empty_vecs(),
            &empty_vecs(),
            &empty_vecs(),
            &custom_shape_per_frame,
            initial,
        );
        let init_regs = engine.reg_init_values();
        assert_eq!(init_regs[1], 16.0);
        assert_eq!(init_regs[30], 0.25);

        let features = crate::EngineAudio::default();
        engine.run_per_frame(&features, 1.0, 0.016, (800, 600));
        assert!((engine.get_milkdrop_uniforms()[0] - 16.75).abs() < 1e-6);

        let mut vertices = Vec::new();
        let mut draw_calls = Vec::new();
        engine.evaluate_custom_geometry(&features, &mut vertices, &mut draw_calls);
        let shape0_vars = &engine.custom_shape_states[0][0];
        assert!((shape0_vars.get("x") - 0.75).abs() < 1e-6);
        assert!((shape0_vars.get("y") - 0.5).abs() < 1e-6);
    }
}

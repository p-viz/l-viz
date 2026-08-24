use evalexpr::*;
use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex};

use crate::builtin_waves;
use crate::custom_shapes;
use crate::custom_waves;
use crate::math_context::{
    create_math_context, create_math_context_with_seed, eval_node_with_fallback, get_args,
    get_context_f64, val_to_f64,
};
use crate::math_expr::{get_gmegabuf, parse_equations, rewrite_buffer_expressions};
use crate::motion_vectors;
use crate::vertex_context::VertexContext;
use crate::warp_mesh;

pub use crate::vertex_types::{DynamicDrawCall, GeometryVertex, WarpVertex};

// ── Static regex (compiled once per process lifetime) ──

static RE_VAR: LazyLock<regex::Regex> = LazyLock::new(|| {
    regex::Regex::new(r"\b[a-zA-Z_][a-zA-Z0-9_]*\b").expect("RE_VAR: valid variable name pattern")
});

pub struct MathEngine {
    per_frame_ast: Vec<Node>,
    per_vertex_ast: Vec<Node>,
    custom_wave_per_frame_ast: [Vec<Node>; 4],
    custom_wave_per_point_ast: [Vec<Node>; 4],
    custom_shape_per_frame_ast: [Vec<Node>; 4],
    custom_wave_t_vars: [[f64; 8]; 4],
    pub context: HashMapContext,
    params: HashMap<String, f32>,
    bass_att: f64,
    mid_att: f64,
    treble_att: f64,
    frame_count: f64,
    custom_wave_states: [HashMap<String, Value>; 4],
    custom_shape_init_states: Vec<HashMap<String, Value>>,
    custom_shape_states: Vec<Vec<HashMap<String, Value>>>,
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
    fn build_asts(
        eq: &Equations<'_>,
        initial_params: &HashMap<String, f32>,
        rand_seed: Option<u64>,
    ) -> (
        Vec<Node>,
        Vec<Node>,
        [Vec<Node>; 4],
        [Vec<Node>; 4],
        [Vec<Node>; 4],
        HashMapContext,
        [[f64; 8]; 4],
        [HashMap<String, Value>; 4],
        Vec<HashMap<String, Value>>,
    ) {
        let per_frame_ast = parse_equations(eq.per_frame);
        let per_vertex_ast = parse_equations(eq.per_vertex);

        let custom_wave_per_frame_ast = [
            parse_equations(&eq.custom_wave_per_frame[0]),
            parse_equations(&eq.custom_wave_per_frame[1]),
            parse_equations(&eq.custom_wave_per_frame[2]),
            parse_equations(&eq.custom_wave_per_frame[3]),
        ];

        let custom_wave_per_point_ast = [
            parse_equations(&eq.custom_wave_per_point[0]),
            parse_equations(&eq.custom_wave_per_point[1]),
            parse_equations(&eq.custom_wave_per_point[2]),
            parse_equations(&eq.custom_wave_per_point[3]),
        ];

        let custom_shape_per_frame_ast = [
            parse_equations(&eq.custom_shape_per_frame[0]),
            parse_equations(&eq.custom_shape_per_frame[1]),
            parse_equations(&eq.custom_shape_per_frame[2]),
            parse_equations(&eq.custom_shape_per_frame[3]),
        ];

        let mut context = match rand_seed {
            Some(seed) => create_math_context_with_seed(seed),
            None => create_math_context(),
        };

        let megabuf = Arc::new(Mutex::new(HashMap::new()));
        wire_megabuf_functions(&mut context, &megabuf);

        for (k, v) in initial_params {
            let _ = context.set_value(k.to_lowercase(), Value::Float(*v as f64));
        }

        if !initial_params.contains_key("wave_a") {
            let wave_a_val = initial_params.get("fwavealpha").copied().unwrap_or(1.0) as f64;
            let _ = context.set_value("wave_a".to_string(), Value::Float(wave_a_val));
        }

        for i in 1..=32 {
            let name = format!("q{}", i);
            if context.get_value(&name).is_none() {
                let _ = context.set_value(name, Value::Float(0.0));
            }
        }

        let mut found_vars = std::collections::HashSet::new();

        let all_eqs = eq
            .per_frame_init
            .iter()
            .chain(eq.per_frame.iter())
            .chain(eq.per_vertex.iter())
            .chain(eq.custom_wave_init.iter().flatten())
            .chain(eq.custom_wave_per_frame.iter().flatten())
            .chain(eq.custom_wave_per_point.iter().flatten())
            .chain(eq.custom_shape_init.iter().flatten())
            .chain(eq.custom_shape_per_frame.iter().flatten());

        for eq_str in all_eqs {
            let eq_rewritten = rewrite_buffer_expressions(eq_str);
            for cap in RE_VAR.captures_iter(&eq_rewritten) {
                let var_name = cap[0].to_lowercase();
                let is_fn = matches!(
                    var_name.as_str(),
                    "sin"
                        | "cos"
                        | "tan"
                        | "asin"
                        | "acos"
                        | "atan"
                        | "atan2"
                        | "sqr"
                        | "sqrt"
                        | "pow"
                        | "exp"
                        | "log"
                        | "log10"
                        | "abs"
                        | "sign"
                        | "min"
                        | "max"
                        | "int"
                        | "rand"
                        | "equal"
                        | "above"
                        | "below"
                        | "sigmoid"
                        | "mod"
                        | "if"
                        | "loop"
                        | "while"
                        | "true"
                        | "false"
                        | "bnot"
                        | "bor"
                        | "band"
                        | "shr"
                        | "shl"
                        | "b2n"
                        | "inv"
                        | "read_megabuf"
                        | "assign_megabuf"
                        | "read_gmegabuf"
                        | "assign_gmegabuf"
                );
                if !is_fn {
                    found_vars.insert(var_name);
                }
            }
        }
        for var in found_vars {
            if context.get_value(&var).is_none() {
                let _ = context.set_value(var, Value::Float(0.0));
            }
        }

        let per_frame_init_ast = parse_equations(eq.per_frame_init);
        for node in &per_frame_init_ast {
            // D-04: use the AST walker so per_frame_init can include
            // loop()/while() with the 32-iteration cap. The walker is
            // transparent for non-loop/while statements (falls through to
            // the standard eval).
            let _ = eval_node_with_fallback(node, &mut context);
        }

        let mut custom_wave_t_vars = [[0.0; 8]; 4];
        let mut custom_wave_states = [
            HashMap::new(),
            HashMap::new(),
            HashMap::new(),
            HashMap::new(),
        ];
        let mut custom_shape_init_states = vec![HashMap::new(); 4];

        for w_idx in 0..4 {
            let mut wave_ctx = VertexContext {
                local_vars: &mut custom_wave_states[w_idx],
                parent: &context,
            };
            let wave_init_ast = parse_equations(&eq.custom_wave_init[w_idx]);
            for node in &wave_init_ast {
                // D-04: AST walker handles loop()/while() inside custom_wave
                // init expressions; transparent otherwise.
                let _ = eval_node_with_fallback(node, &mut wave_ctx);
            }
            for i in 1..=8 {
                let t_name = format!("t{}", i);
                let t_val = wave_ctx
                    .get_value(&t_name)
                    .and_then(|v| val_to_f64(v).ok())
                    .unwrap_or(0.0);
                custom_wave_t_vars[w_idx][i - 1] = t_val;
            }
        }

        for (s_idx, state) in custom_shape_init_states.iter_mut().enumerate().take(4) {
            let mut shape_ctx = VertexContext {
                local_vars: state,
                parent: &context,
            };
            let shape_init_ast = parse_equations(&eq.custom_shape_init[s_idx]);
            for node in &shape_init_ast {
                // D-04: AST walker handles loop()/while() inside custom_shape
                // init expressions; transparent otherwise.
                let _ = eval_node_with_fallback(node, &mut shape_ctx);
            }
        }

        (
            per_frame_ast,
            per_vertex_ast,
            custom_wave_per_frame_ast,
            custom_wave_per_point_ast,
            custom_shape_per_frame_ast,
            context,
            custom_wave_t_vars,
            custom_wave_states,
            custom_shape_init_states,
        )
    }

    #[allow(clippy::too_many_arguments)]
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
    /// identical sequences. Used by the golden-diff harness.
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
        let (
            per_frame_ast,
            per_vertex_ast,
            custom_wave_per_frame_ast,
            custom_wave_per_point_ast,
            custom_shape_per_frame_ast,
            context,
            custom_wave_t_vars,
            custom_wave_states,
            custom_shape_init_states,
        ) = Self::build_asts(&eqs, &initial_params, rand_seed);

        let custom_shape_states = vec![Vec::new(); 4];

        Self {
            per_frame_ast,
            per_vertex_ast,
            custom_wave_per_frame_ast,
            custom_wave_per_point_ast,
            custom_shape_per_frame_ast,
            custom_wave_t_vars,
            context,
            params: initial_params,
            bass_att: 0.0,
            mid_att: 0.0,
            treble_att: 0.0,
            frame_count: 0.0,
            custom_wave_states,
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
        let (
            per_frame_ast,
            per_vertex_ast,
            custom_wave_per_frame_ast,
            custom_wave_per_point_ast,
            custom_shape_per_frame_ast,
            context,
            custom_wave_t_vars,
            custom_wave_states,
            custom_shape_init_states,
        ) = Self::build_asts(&eqs, &initial_params, None);

        self.per_frame_ast = per_frame_ast;
        self.per_vertex_ast = per_vertex_ast;
        self.custom_wave_per_frame_ast = custom_wave_per_frame_ast;
        self.custom_wave_per_point_ast = custom_wave_per_point_ast;
        self.custom_shape_per_frame_ast = custom_shape_per_frame_ast;
        self.context = context;
        self.custom_wave_t_vars = custom_wave_t_vars;
        self.custom_wave_states = custom_wave_states;
        self.custom_shape_init_states = custom_shape_init_states;
        self.custom_shape_states = vec![Vec::new(); 4];
        self.params = initial_params;
        self.bass_att = 0.0;
        self.mid_att = 0.0;
        self.treble_att = 0.0;
        self.frame_count = 0.0;
    }

    pub fn has_per_vertex(&self) -> bool {
        !self.per_vertex_ast.is_empty()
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
        let _ = self
            .context
            .set_value("time".into(), Value::Float(time as f64));
        let _ = self.context.set_value(
            "fps".into(),
            Value::Float(if dt > 0.0 { 1.0 / dt as f64 } else { 60.0 }),
        );
        let _ = self
            .context
            .set_value("frame".into(), Value::Float(self.frame_count));
        let _ = self
            .context
            .set_value("bass".into(), Value::Float(features.bass_rel as f64));
        let _ = self
            .context
            .set_value("mid".into(), Value::Float(features.mid_rel as f64));
        let _ = self
            .context
            .set_value("treble".into(), Value::Float(features.treble_rel as f64));
        let _ = self
            .context
            .set_value("treb".into(), Value::Float(features.treble_rel as f64));
        let _ = self
            .context
            .set_value("bass_att".into(), Value::Float(self.bass_att));
        let _ = self
            .context
            .set_value("mid_att".into(), Value::Float(self.mid_att));
        let _ = self
            .context
            .set_value("treble_att".into(), Value::Float(self.treble_att));
        let _ = self
            .context
            .set_value("treb_att".into(), Value::Float(self.treble_att));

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
        let _ = self
            .context
            .set_value("aspectx".into(), Value::Float(aspectx));
        let _ = self
            .context
            .set_value("aspecty".into(), Value::Float(aspecty));
        let scale = if h > 0.0 { 1080.0 / h } else { 1.0 };
        let _ = self
            .context
            .set_value("pixelsx".into(), Value::Float(w * scale));
        let _ = self
            .context
            .set_value("pixelsy".into(), Value::Float(h * scale));
        let _ = self
            .context
            .set_value("resolution_w".into(), Value::Float(w));
        let _ = self
            .context
            .set_value("resolution_h".into(), Value::Float(h));

        // Reset standard parameters to default / preset initial values
        // Reset standard parameters to default / preset initial values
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
            } else {
                self.params.get(name).copied().unwrap_or(def as f32) as f64
            };
            let _ = self.context.set_value(name.to_string(), Value::Float(val));
            if name == "fdecay" {
                let _ = self
                    .context
                    .set_value("decay".to_string(), Value::Float(val));
            }
            if name == "wave_a" {
                let _ = self
                    .context
                    .set_value("fwavealpha".to_string(), Value::Float(val));
            }
        }

        // meshx/meshy for per-vertex context
        let _ = self.context.set_value("meshx".into(), Value::Float(32.0));
        let _ = self.context.set_value("meshy".into(), Value::Float(24.0));

        // Run per_frame equations
        for node in &self.per_frame_ast {
            // D-04: AST walker re-enters loop()/while() bodies against the
            // shared mutable context. Cap is enforced inside the walker.
            let _ = eval_node_with_fallback(node, &mut self.context);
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
            if let Some(val) = self.context.get_value(ln)
                && let Ok(f) = val_to_f64(val)
            {
                return f;
            }
        }
        self.params.get(name).copied().unwrap_or(default as f32) as f64
    }

    pub fn get_q_values(&self) -> [f32; 32] {
        let mut q_vals = [0.0f32; 32];
        for i in 1..=32 {
            let name = format!("q{}", i);
            q_vals[i - 1] = get_context_f64(&self.context, &name, 0.0) as f32;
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
            *val = get_context_f64(&self.context, &name, 0.0) as f32;
        }
        // Per-pixel system variables (offset 32..40) — read from the same
        // HashMapContext where per_frame / per_vertex equations wrote to
        // them. Defaults match project-m semantics.
        vals[32] = get_context_f64(
            &self.context,
            "dx",
            crate::defaults::get_milkdrop_default("dx"),
        ) as f32;
        vals[33] = get_context_f64(
            &self.context,
            "dy",
            crate::defaults::get_milkdrop_default("dy"),
        ) as f32;
        vals[34] = get_context_f64(
            &self.context,
            "cx",
            crate::defaults::get_milkdrop_default("cx"),
        ) as f32;
        vals[35] = get_context_f64(
            &self.context,
            "cy",
            crate::defaults::get_milkdrop_default("cy"),
        ) as f32;
        vals[36] = get_context_f64(
            &self.context,
            "sx",
            crate::defaults::get_milkdrop_default("sx"),
        ) as f32;
        vals[37] = get_context_f64(
            &self.context,
            "sy",
            crate::defaults::get_milkdrop_default("sy"),
        ) as f32;
        vals[38] = get_context_f64(
            &self.context,
            "warp",
            crate::defaults::get_milkdrop_default("warp"),
        ) as f32;
        vals[39] = get_context_f64(
            &self.context,
            "zoom",
            crate::defaults::get_milkdrop_default("zoom"),
        ) as f32;
        vals[40] = get_context_f64(
            &self.context,
            "rot",
            crate::defaults::get_milkdrop_default("rot"),
        ) as f32;

        // Video echo variables
        vals[41] = get_context_f64(
            &self.context,
            "fvideoechozoom",
            crate::defaults::get_milkdrop_default("fvideoechozoom"),
        ) as f32;
        vals[42] = get_context_f64(
            &self.context,
            "fvideoechoalpha",
            crate::defaults::get_milkdrop_default("fvideoechoalpha"),
        ) as f32;
        vals[43] = get_context_f64(
            &self.context,
            "nvideoechoorientation",
            get_context_f64(
                &self.context,
                "nvideoorientation",
                crate::defaults::get_milkdrop_default("nvideoorientation"),
            ),
        ) as f32;
        vals
    }

    pub fn generate_warp_mesh(&mut self, grid_w: u32, grid_h: u32) -> Vec<WarpVertex> {
        warp_mesh::generate_warp_mesh(&self.per_vertex_ast, &mut self.context, grid_w, grid_h)
    }

    pub fn evaluate_custom_geometry(
        &mut self,
        features: &crate::EngineAudio,
        out_vertices: &mut Vec<GeometryVertex>,
        out_draw_calls: &mut Vec<DynamicDrawCall>,
    ) {
        let aspectx = get_context_f64(&self.context, "aspectx", 1.0);
        let aspecty = get_context_f64(&self.context, "aspecty", 1.0);

        // 1. Evaluate custom shapes
        custom_shapes::evaluate_shapes(
            &self.context,
            &self.custom_shape_per_frame_ast,
            &self.custom_shape_init_states,
            &mut self.custom_shape_states,
            out_vertices,
            out_draw_calls,
        );

        // 2. Evaluate custom waves
        custom_waves::evaluate_waves(
            &self.context,
            features,
            &self.custom_wave_per_frame_ast,
            &self.custom_wave_per_point_ast,
            &mut self.custom_wave_states,
            &mut self.custom_wave_t_vars,
            out_vertices,
            out_draw_calls,
        );

        // 3. Evaluate built-in wave
        builtin_waves::evaluate_builtin_wave(
            &self.context,
            features,
            aspectx,
            aspecty,
            out_vertices,
            out_draw_calls,
        );

        // 4. Evaluate motion vectors
        motion_vectors::evaluate_motion_vectors(
            &self.context,
            aspectx,
            aspecty,
            out_vertices,
            out_draw_calls,
        );
    }
}

/// Register the megabuffer read/write builtins (`read_megabuf`,
/// `assign_megabuf`, `read_gmegabuf`, `assign_gmegabuf`, plus the call-form
/// read aliases `megabuf` / `gmegabuf`) against an evalexpr context.
///
/// `local` is the per-instance buffer; the global buffer is the
/// process-shared [`get_gmegabuf`] store. Public so hosts and the parity
/// suite can build fully-wired contexts without constructing a MathEngine.
pub fn wire_megabuf_functions(
    context: &mut evalexpr::HashMapContext,
    local: &Arc<Mutex<HashMap<usize, f64>>>,
) {
    use evalexpr::Function;

    let c1 = local.clone();
    let read_local = Function::new(move |arg| {
        let args = get_args(arg);
        if args.len() != 1 {
            return Err(EvalexprError::CustomMessage(
                "Expected 1 argument for read_megabuf".to_string(),
            ));
        }
        let idx = val_to_f64(&args[0])?.round() as usize;
        let val = c1
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&idx)
            .copied()
            .unwrap_or(0.0);
        Ok(Value::Float(val))
    });
    let _ = context.set_function("read_megabuf".into(), read_local.clone());
    // Call-form read alias (`megabuf(idx)`) so nseel2-style sources and the
    // bracket rewriter both resolve against the same storage.
    let _ = context.set_function("megabuf".into(), read_local);

    let c2 = local.clone();
    let assign_local = Function::new(move |arg| {
        let args = get_args(arg);
        if args.len() != 2 {
            return Err(EvalexprError::CustomMessage(
                "Expected 2 arguments for assign_megabuf".to_string(),
            ));
        }
        let idx = val_to_f64(&args[0])?.round() as usize;
        let val = val_to_f64(&args[1])?;
        c2.lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(idx, val);
        Ok(Value::Float(val))
    });
    let _ = context.set_function("assign_megabuf".into(), assign_local);

    let read_global = Function::new(|arg| {
        let args = get_args(arg);
        if args.len() != 1 {
            return Err(EvalexprError::CustomMessage(
                "Expected 1 argument for read_gmegabuf".to_string(),
            ));
        }
        let idx = val_to_f64(&args[0])?.round() as usize;
        let val = get_gmegabuf()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&idx)
            .copied()
            .unwrap_or(0.0);
        Ok(Value::Float(val))
    });
    let _ = context.set_function("read_gmegabuf".into(), read_global.clone());
    let _ = context.set_function("gmegabuf".into(), read_global);

    let assign_global = Function::new(|arg| {
        let args = get_args(arg);
        if args.len() != 2 {
            return Err(EvalexprError::CustomMessage(
                "Expected 2 arguments for assign_gmegabuf".to_string(),
            ));
        }
        let idx = val_to_f64(&args[0])?.round() as usize;
        let val = val_to_f64(&args[1])?;
        get_gmegabuf()
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(idx, val);
        Ok(Value::Float(val))
    });
    let _ = context.set_function("assign_gmegabuf".into(), assign_global);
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

        let zoom_val = engine
            .context
            .get_value("zoom")
            .unwrap()
            .as_float()
            .unwrap();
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

        let aspectx = engine
            .context
            .get_value("aspectx")
            .unwrap()
            .as_float()
            .unwrap();
        let aspecty = engine
            .context
            .get_value("aspecty")
            .unwrap()
            .as_float()
            .unwrap();
        assert!((aspectx - 0.75).abs() < 1e-6);
        assert!((aspecty - 1.0).abs() < 1e-6);

        let pixelsx = engine
            .context
            .get_value("pixelsx")
            .unwrap()
            .as_float()
            .unwrap();
        let pixelsy = engine
            .context
            .get_value("pixelsy")
            .unwrap()
            .as_float()
            .unwrap();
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

        // Test buffer read using context
        let val_megabuf = engine
            .context
            .call_function("read_megabuf", &Value::Float(5.0))
            .unwrap();
        assert_eq!(val_megabuf.as_float().unwrap(), 84.0);

        let val_gmegabuf = engine
            .context
            .call_function("read_gmegabuf", &Value::Float(10.0))
            .unwrap();
        assert_eq!(val_gmegabuf.as_float().unwrap(), 99.9);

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
            engine_pers.custom_shape_states[0][0]
                .get("my_shape_state")
                .unwrap()
                .as_float()
                .unwrap(),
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
            engine_pers.custom_shape_states[0][0]
                .get("my_shape_state")
                .unwrap()
                .as_float()
                .unwrap(),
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

        let wave_a = engine
            .context
            .get_value("wave_a")
            .unwrap()
            .as_float()
            .unwrap();
        assert!((wave_a - 0.001).abs() < 1e-6);

        let fwavealpha = engine
            .context
            .get_value("fwavealpha")
            .unwrap()
            .as_float()
            .unwrap();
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

        // Frame 1
        engine.run_per_frame(&features, 1.0, 0.016, (800, 600));
        let mut vertices = Vec::new();
        let mut draw_calls = Vec::new();
        engine.evaluate_custom_geometry(&features, &mut vertices, &mut draw_calls);

        assert_eq!(vertices.len(), 4);
        assert!((vertices[0].position[0] - 17.0).abs() < 1e-6);
        assert!((vertices[3].position[0] - 23.0).abs() < 1e-6);

        // Frame 2
        vertices.clear();
        draw_calls.clear();
        engine.run_per_frame(&features, 2.0, 0.016, (800, 600));
        engine.evaluate_custom_geometry(&features, &mut vertices, &mut draw_calls);

        assert_eq!(vertices.len(), 4);
        assert!((vertices[0].position[0] - 25.0).abs() < 1e-6);
        assert!((vertices[3].position[0] - 31.0).abs() < 1e-6);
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
        // After running, q1 should be 5 and bass_att should be > 0
        assert_eq!(engine.get_q_values()[0], 5.0);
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
        assert_eq!(shape0_vars.get("x").unwrap().as_float().unwrap(), 1.0);
        assert_eq!(shape0_vars.get("y").unwrap().as_float().unwrap(), 1.5);
        assert_eq!(shape0_vars.get("r").unwrap().as_float().unwrap(), 2.0);
        assert_eq!(shape0_vars.get("g").unwrap().as_float().unwrap(), 4.5);

        // Assert wave variables in t_vars and state
        assert_eq!(engine.custom_wave_t_vars[0][0], 1.0); // t1
        assert_eq!(engine.custom_wave_t_vars[0][1], 1.5); // t2
        let wave0_vars = &engine.custom_wave_states[0];
        assert_eq!(wave0_vars.get("r").unwrap().as_float().unwrap(), 1.0);
        assert_eq!(wave0_vars.get("g").unwrap().as_float().unwrap(), 1.5);
        assert_eq!(wave0_vars.get("b").unwrap().as_float().unwrap(), 2.0);
        assert_eq!(wave0_vars.get("a").unwrap().as_float().unwrap(), 4.5);

        // Frame 2: time = 2.0, bass = 0.5
        features.bass_rel = 0.5;
        engine.run_per_frame(&features, 2.0, 0.016, (800, 600));

        vertices.clear();
        draw_calls.clear();
        engine.evaluate_custom_geometry(&features, &mut vertices, &mut draw_calls);

        // Assert shape variables update correctly on frame 2 (not frozen/shadowed)
        let shape0_vars_f2 = &engine.custom_shape_states[0][0];
        assert_eq!(shape0_vars_f2.get("x").unwrap().as_float().unwrap(), 2.0);
        assert_eq!(shape0_vars_f2.get("y").unwrap().as_float().unwrap(), 0.5);
        assert_eq!(shape0_vars_f2.get("r").unwrap().as_float().unwrap(), 4.0);
        assert_eq!(shape0_vars_f2.get("g").unwrap().as_float().unwrap(), 1.5);

        // Assert wave variables update correctly on frame 2 (not frozen/shadowed)
        assert_eq!(engine.custom_wave_t_vars[0][0], 2.0); // t1
        assert_eq!(engine.custom_wave_t_vars[0][1], 0.5); // t2
        let wave0_vars_f2 = &engine.custom_wave_states[0];
        assert_eq!(wave0_vars_f2.get("r").unwrap().as_float().unwrap(), 2.0);
        assert_eq!(wave0_vars_f2.get("g").unwrap().as_float().unwrap(), 0.5);
        assert_eq!(wave0_vars_f2.get("b").unwrap().as_float().unwrap(), 4.0);
        assert_eq!(wave0_vars_f2.get("a").unwrap().as_float().unwrap(), 1.5);
    }
}

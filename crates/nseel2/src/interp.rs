//! Reference interpreter for the NS-EEL2 AST.
//!
//! Semantics are aligned with the production MilkDrop equation engine
//! (`milkdrop-engine`'s evalexpr walker) so both evaluators can be
//! golden-diffed against each other and against the WGSL codegen:
//!
//! * `loop(count, body)` / `while(cond, body)` really iterate, capped at
//!   [`MAX_LOOP_ITERATIONS`]; a non-finite/negative count runs the body once.
//! * `megabuf` / `gmegabuf` (and the `read_*` / `assign_*` spellings produced
//!   by bracket-syntax rewriters) hit real shared buffers.
//! * Truthiness for `if` is `> 0` (matching the engine), booleans from
//!   comparisons are 0/1, and the builtin set mirrors the engine's
//!   (including `band/shr/shl/b2n/inv/mod` and bitwise `bor`).

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use crate::ast::{BinOp, Expr, Program, Stmt, UnOp};

/// Hard cap on `loop()` / `while()` iterations per evaluation site (parity
/// with the production engine's guard against runaway presets).
pub const MAX_LOOP_ITERATIONS: usize = 500_000;

/// Number of megabuf/gmegabuf slots exposed to equations. This matches the
/// GPU contract buffers (`array<f32, MEGABUF_SLOTS>` at bindings 27/28) so
/// both evaluation paths index identically; indices clamp into range on both
/// sides instead of the CPU silently supporting a larger space.
///
/// Capacity rationale: MilkDrop2 exposes 16M slots, and corpus presets index
/// well past 16k — the 2077-series beat detectors alone base their state at
/// `gmegabuf(100000+)` (bd_dat0), which silently aliased into the tail slots
/// at 16384 and broke their q-var outputs. 1M slots (4 MiB/buffer) covers
/// every indexing pattern observed in the 9,802-preset corpus with wide
/// headroom while keeping VRAM bounded (~8 MiB per active effect, both
/// buffers). Raise together with the GPU buffer sizing (hosts size from this
/// constant) if a preset ever demands more.
pub const MEGABUF_SLOTS: usize = 1_048_576;

/// MilkDrop2's 100 global persistent registers (`reg00`..`reg99`), shared
/// across `per_frame_init`, `per_frame`, `per_vertex`, custom shapes, and
/// custom waves. Packed directly after `MEGABUF_SLOTS` in the global megabuf
/// storage buffer so GPU kernels share them with zero new bindings.
pub const REG_SLOTS: usize = 100;

/// Total f32 slots allocated for the global megabuf buffer (`gmegabuf` +
/// `reg00..reg99`). User `gmegabuf(i)` indices still clamp to
/// `0..MEGABUF_SLOTS` so they can never alias `reg00..reg99`.
pub const GMEGABUF_TOTAL_SLOTS: usize = MEGABUF_SLOTS + REG_SLOTS;

/// If `name` is one of MilkDrop2's 100 global registers (`reg00`..`reg99`,
/// case-insensitive), returns its 0..100 index.
pub fn reg_index(name: &str) -> Option<usize> {
    let b = name.as_bytes();
    if b.len() == 5
        && b[0..3].eq_ignore_ascii_case(b"reg")
        && b[3].is_ascii_digit()
        && b[4].is_ascii_digit()
    {
        Some(((b[3] - b'0') * 10 + (b[4] - b'0')) as usize)
    } else {
        None
    }
}

/// A shared megabuffer: sparse index -> value storage behind a mutex so
/// clones of a [`SharedBuf`] observe each other's writes (the global buffer
/// is shared across engines; the per-instance one survives preset reinit).
#[derive(Debug, Clone, Default)]
pub struct SharedBuf(Arc<Mutex<HashMap<usize, f64>>>);

impl SharedBuf {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn read(&self, idx: usize) -> f64 {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&idx)
            .copied()
            .unwrap_or(0.0)
    }

    pub fn write(&self, idx: usize, value: f64) {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(idx, value);
    }

    /// Number of populated slots (test/diagnostics helper).
    pub fn len(&self) -> usize {
        self.0.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// EEL-style index coercion used by the engine: round-half-away-from-zero,
/// negatives saturate to 0 (Rust's `as usize` float cast saturates), and the
/// index clamps to the shared GPU-visible slot count so CPU and GPU megabuf
/// accesses stay bit-identical.
fn mb_index(v: f64) -> usize {
    (v.round() as i64).clamp(0, (MEGABUF_SLOTS - 1) as i64) as usize
}

/// A runtime error during evaluation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EvalError {
    /// A function outside the known builtin set was invoked.
    UnknownFunction(String),
    /// A known function was called with the wrong number of arguments.
    Arity {
        name: String,
        expected: String,
        actual: usize,
    },
}

impl std::fmt::Display for EvalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EvalError::UnknownFunction(name) => write!(f, "unknown function `{name}`"),
            EvalError::Arity {
                name,
                expected,
                actual,
            } => write!(
                f,
                "function `{name}` expects {expected} arguments, got {actual}"
            ),
        }
    }
}

impl std::error::Error for EvalError {}

/// The mutable variable environment for a NS-EEL2 program.
///
/// Reading an undefined variable yields `0.0` (NS-EEL2 initializes every
/// variable to zero). Assigning creates the variable.
#[derive(Debug, Clone, Default)]
pub struct Scope {
    vars: HashMap<String, f64>,
}

impl Scope {
    pub fn new() -> Self {
        Self::default()
    }

    /// Read a variable, defaulting to `0.0` when absent.
    pub fn get(&self, name: &str) -> f64 {
        self.vars.get(name).copied().unwrap_or(0.0)
    }

    /// Read a variable, returning `None` when absent (as opposed to [`Self::get`],
    /// which collapses absent and zero together). Lets hosts implement
    /// default-value semantics exactly like the previous map-based context.
    pub fn get_opt(&self, name: &str) -> Option<f64> {
        self.vars.get(name).copied()
    }

    /// Retain only the variables matching `pred` (host-side scrubbing of
    /// shadowing keys out of persistent child scopes).
    pub fn retain(&mut self, pred: impl Fn(&str, f64) -> bool) {
        self.vars.retain(|k, v| pred(k, *v));
    }

    /// Write a variable (creating it if necessary).
    pub fn set(&mut self, name: &str, value: f64) {
        self.vars.insert(name.to_string(), value);
    }

    /// Seed a variable upfront (used for per-frame inputs like `time`).
    pub fn bind(&mut self, name: &str, value: f64) {
        self.vars.insert(name.to_string(), value);
    }

    /// Remove a variable, returning its previous value. Used by hosts that
    /// scrub shadowing keys out of persistent child scopes.
    pub fn remove(&mut self, name: &str) -> Option<f64> {
        self.vars.remove(name)
    }

    /// Iterate the stored variables.
    pub fn iter(&self) -> impl Iterator<Item = (&String, &f64)> {
        self.vars.iter()
    }

    /// Number of stored variables.
    pub fn len(&self) -> usize {
        self.vars.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.vars.is_empty()
    }
}

impl From<HashMap<String, f64>> for Scope {
    fn from(vars: HashMap<String, f64>) -> Self {
        Self { vars }
    }
}

/// The deterministic PRNG behind `rand(x)` — one implementation shared by
/// the interpreter, the legacy evalexpr parity context, and (as emitted
/// WGSL in `nseel2-to-wgsl` module preludes) every GPU compute module, so
/// all three produce identical sequences from identical seeds.
///
/// Algorithm: one LCG step (`x = x·747796405 + 2891336453`) followed by an
/// xor-shift-high hash, unit = `(w & 0xffffff) / 2^24`.
#[derive(Debug, Clone)]
pub struct PcgRand {
    state: u32,
}

impl Default for PcgRand {
    fn default() -> Self {
        Self::from_seed(0x9E37_79B9_7F4A_7C15)
    }
}

impl PcgRand {
    /// Seed exactly like the GPU modules seed their per-dispatch RNG: the
    /// two 32-bit words of `seed` carry the bit patterns of
    /// `Uniforms.rand_frame.x` (high) / `.y` (low); they are XOR-folded and
    /// then advanced one LCG step so an all-zero seed still produces a
    /// nonzero stream.
    pub fn from_seed(seed: u64) -> Self {
        Self::folded(((seed >> 32) as u32) ^ (seed as u32))
    }

    /// Re-point at a new seed mid-stream (per-frame host reseeding).
    pub fn reseed(&mut self, seed: u64) {
        *self = Self::from_seed(seed);
    }

    /// Direct state constructor including the warm-up step.
    fn folded(state: u32) -> Self {
        let mut rng = Self { state };
        rng.state = rng.state.wrapping_mul(747796405).wrapping_add(2891336453);
        rng
    }

    /// One uniform unit in `[0,1)` — bit-identical to `_rand_next()` in
    /// every emitted WGSL prelude.
    pub fn next_unit(&mut self) -> f64 {
        self.state = self.state.wrapping_mul(747796405).wrapping_add(2891336453);
        let w = (self.state >> ((self.state >> 28) + 4)) ^ self.state;
        (w & 0xffffff) as f64 / 16777216.0
    }
}

/// The NS-EEL2 program evaluator: scope-based variable evaluation with
/// megabuffers, real loop iteration, and a deterministic [`PcgRand`]
/// backing `rand()` that matches the WGSL codegen bit-for-bit.
#[derive(Debug, Clone)]
pub struct Interpreter {
    /// PCG-style LCG + xor-shift hash matching the emitted WGSL `_rand_next`.
    rng: PcgRand,
    /// Per-instance megabuffer (`megabuf[...]`).
    megabuf: SharedBuf,
    /// Global megabuffer (`gmem[...]` / `gmegabuf(...)`) — shared across
    /// engines by the host passing the same handle.
    gmegabuf: SharedBuf,
}

impl Default for Interpreter {
    fn default() -> Self {
        Self::with_seed(0x9E3779B97F4A7C15)
    }
}

impl Interpreter {
    pub fn new() -> Self {
        Self::default()
    }

    /// Seed the internal RNG for `rand()` reproducibility. See
    /// [`PcgRand::from_seed`] for the packing convention (high word =
    /// `rand_frame.x` bits, low word = `rand_frame.y` bits) that keeps CPU
    /// and GPU sequences identical.
    pub fn with_seed(seed: u64) -> Self {
        Self {
            rng: PcgRand::from_seed(seed),
            megabuf: SharedBuf::new(),
            gmegabuf: SharedBuf::new(),
        }
    }

    /// Re-seed `rand()` mid-stream without touching buffers — hosts call
    /// this once per frame (per evaluation stage) with the same packed
    /// `rand_frame` value the GPU modules seed from.
    pub fn reseed(&mut self, seed: u64) {
        self.rng.reseed(seed);
    }

    /// Construct an interpreter bound to specific megabuffer handles (the
    /// global one typically shared process-wide, the local one per engine).
    pub fn with_buffers(seed: u64, megabuf: SharedBuf, gmegabuf: SharedBuf) -> Self {
        Self {
            rng: PcgRand::from_seed(seed),
            megabuf,
            gmegabuf,
        }
    }

    /// Read-only view of the per-instance buffer (test/diagnostics).
    pub fn megabuf(&self) -> &SharedBuf {
        &self.megabuf
    }

    /// Read-only view of the global buffer (test/diagnostics).
    pub fn gmegabuf(&self) -> &SharedBuf {
        &self.gmegabuf
    }

    /// One uniform unit in `[0,1)` — delegates to the shared [`PcgRand`]
    /// whose output is bit-identical to the emitted WGSL `_rand_next()`.
    fn next_rand(&mut self) -> f64 {
        self.rng.next_unit()
    }

    /// Evaluate a whole program against a scope, mutating it in place.
    ///
    /// Returns the value of the final statement, or `0.0` for an empty program.
    /// Standard EEL constants (`pi/$pi`, `e/$e`, `phi/$phi`) are seeded when
    /// not already present, mirroring the production context factory.
    pub fn eval_program(&mut self, program: &Program, scope: &mut Scope) -> Result<f64, EvalError> {
        self.eval_program_inner(program, scope, None)
    }

    /// Like [`Self::eval_program`], but variable READS fall back to
    /// `fallback` when absent from `scope`; WRITES always land in `scope`.
    ///
    /// This is the child-scope chaining the MilkDrop engine needs for custom
    /// waves/shapes: per-instance state lives in `scope`, shared inputs
    /// (q-vars, audio, time) are read through `fallback`, and the parent is
    /// never mutated.
    pub fn eval_program_chained(
        &mut self,
        program: &Program,
        scope: &mut Scope,
        fallback: &Scope,
    ) -> Result<f64, EvalError> {
        self.eval_program_inner(program, scope, Some(fallback))
    }

    /// Tolerant variant of [`Self::eval_program`]: an error while evaluating
    /// one top-level statement is reported and evaluation CONTINUES with the
    /// next statement (matching the WGSL backend's per-expression resilience).
    /// Returns every error encountered in statement order; an empty vector
    /// means the whole program evaluated cleanly.
    pub fn eval_program_tolerant(
        &mut self,
        program: &Program,
        scope: &mut Scope,
    ) -> Vec<EvalError> {
        self.eval_program_inner_tolerant(program, scope, None).0
    }

    /// Chained counterpart of [`Self::eval_program_tolerant`].
    pub fn eval_program_chained_tolerant(
        &mut self,
        program: &Program,
        scope: &mut Scope,
        fallback: &Scope,
    ) -> Vec<EvalError> {
        self.eval_program_inner_tolerant(program, scope, Some(fallback))
            .0
    }

    fn seed_constants(&self, scope: &mut Scope) {
        const PI: f64 = std::f64::consts::PI;
        #[allow(clippy::approx_constant)]
        for &(name, value) in [
            ("pi", PI),
            ("$pi", PI),
            ("e", std::f64::consts::E),
            ("$e", std::f64::consts::E),
            ("phi", 1.618_033_988_749_895),
            ("$phi", 1.618_033_988_749_895),
        ]
        .iter()
        {
            scope.vars.entry(name.to_string()).or_insert(value);
        }
    }

    fn eval_program_inner(
        &mut self,
        program: &Program,
        scope: &mut Scope,
        fb: Option<&Scope>,
    ) -> Result<f64, EvalError> {
        self.seed_constants(scope);
        let mut last = 0.0;
        for stmt in &program.0 {
            last = self.eval_stmt(stmt, scope, fb)?;
        }
        Ok(last)
    }

    /// Returns (collected errors, value of last successfully evaluated stmt).
    fn eval_program_inner_tolerant(
        &mut self,
        program: &Program,
        scope: &mut Scope,
        fb: Option<&Scope>,
    ) -> (Vec<EvalError>, f64) {
        self.seed_constants(scope);
        let mut errors = Vec::new();
        let mut last = 0.0;
        for stmt in &program.0 {
            match self.eval_stmt(stmt, scope, fb) {
                Ok(v) => last = v,
                Err(e) => errors.push(e),
            }
        }
        (errors, last)
    }

    fn eval_stmt(
        &mut self,
        stmt: &Stmt,
        scope: &mut Scope,
        fb: Option<&Scope>,
    ) -> Result<f64, EvalError> {
        match stmt {
            Stmt::Expr(e) => self.eval(e, scope, fb),
            Stmt::Loop { count, body } => {
                // loop(count, stmt; ...) — real iteration with a cap. A
                // non-finite or negative count degrades to a single pass
                // (production-engine parity).
                let count_f = self.eval(count, scope, fb)?;
                let iterations = if !count_f.is_finite() || count_f < 0.0 {
                    1
                } else {
                    (count_f as usize).min(MAX_LOOP_ITERATIONS)
                };
                let mut last = 0.0;
                for _ in 0..iterations {
                    for s in body {
                        last = self.eval_stmt(s, scope, fb)?;
                    }
                }
                Ok(last)
            }
        }
    }

    fn eval(
        &mut self,
        expr: &Expr,
        scope: &mut Scope,
        fb: Option<&Scope>,
    ) -> Result<f64, EvalError> {
        match expr {
            Expr::Num(n) => Ok(*n),
            Expr::Var(name) => {
                if let Some(r) = reg_index(name) {
                    return Ok(self.gmegabuf.read(MEGABUF_SLOTS + r));
                }
                Ok(match scope.vars.get(name) {
                    Some(v) => *v,
                    None => fb.and_then(|f| f.vars.get(name)).copied().unwrap_or(0.0),
                })
            }
            Expr::Block(items) => {
                // `;` sequencing: evaluate each item, yield the last value.
                let mut last = 0.0;
                for item in items {
                    last = self.eval(item, scope, fb)?;
                }
                Ok(last)
            }
            Expr::Assign(name, value) => {
                let v = self.eval(value, scope, fb)?;
                if let Some(r) = reg_index(name) {
                    self.gmegabuf.write(MEGABUF_SLOTS + r, v);
                } else {
                    scope.set(name, v);
                }
                Ok(v)
            }
            Expr::MegabufWrite {
                buffer,
                index,
                value,
            } => {
                let idx = mb_index(self.eval(index, scope, fb)?);
                let v = self.eval(value, scope, fb)?;
                // Accept the `read_*` spellings too: the rewriter used to
                // emit `read_gmegabuf(i) += v`, which must land in the global
                // buffer, not the per-instance one.
                if buffer.eq_ignore_ascii_case("gmegabuf")
                    || buffer.eq_ignore_ascii_case("gmem")
                    || buffer.eq_ignore_ascii_case("read_gmegabuf")
                {
                    self.gmegabuf.write(idx, v);
                } else {
                    self.megabuf.write(idx, v);
                }
                Ok(v)
            }
            Expr::Unary(op, inner) => {
                let v = self.eval(inner, scope, fb)?;
                Ok(match op {
                    UnOp::Neg => -v,
                    UnOp::Not => {
                        if v == 0.0 {
                            1.0
                        } else {
                            0.0
                        }
                    }
                    UnOp::BitNot => ((v as i64) ^ -1) as f64,
                })
            }
            Expr::Binary(op, lhs, rhs) => self.eval_binary(*op, lhs, rhs, scope, fb),
            Expr::Call(name, args) => self.eval_call(name, args, scope, fb),
        }
    }

    fn eval_binary(
        &mut self,
        op: BinOp,
        lhs: &Expr,
        rhs: &Expr,
        scope: &mut Scope,
        fb: Option<&Scope>,
    ) -> Result<f64, EvalError> {
        // Short-circuit boolean operators: `&&` / `||`.
        if op == BinOp::BoolAnd {
            let l = self.eval(lhs, scope, fb)?;
            if l == 0.0 {
                return Ok(0.0);
            }
            let r = self.eval(rhs, scope, fb)?;
            return Ok(if r == 0.0 { 0.0 } else { 1.0 });
        }
        if op == BinOp::BoolOr {
            let l = self.eval(lhs, scope, fb)?;
            if l != 0.0 {
                return Ok(1.0);
            }
            let r = self.eval(rhs, scope, fb)?;
            return Ok(if r != 0.0 { 1.0 } else { 0.0 });
        }
        if op == BinOp::BitAnd {
            let l = self.eval(lhs, scope, fb)?;
            let r = self.eval(rhs, scope, fb)?;
            return Ok((l as i64 & r as i64) as f64);
        }
        if op == BinOp::BitOr {
            let l = self.eval(lhs, scope, fb)?;
            let r = self.eval(rhs, scope, fb)?;
            return Ok((l as i64 | r as i64) as f64);
        }
        if op == BinOp::BitXor {
            let l = self.eval(lhs, scope, fb)?;
            let r = self.eval(rhs, scope, fb)?;
            return Ok((l as i64 ^ r as i64) as f64);
        }

        let l = self.eval(lhs, scope, fb)?;
        let r = self.eval(rhs, scope, fb)?;
        Ok(match op {
            BinOp::Add => l + r,
            BinOp::Sub => l - r,
            BinOp::Mul => l * r,
            // MilkDrop2 / projectM (`projectm-eval`) guard division and modulo
            // by zero to 0.0 so frame-0 uninitialized denominators (e.g. `0.2/cal`,
            // `sin(i*s)/i` at `i=0`, or `/dist` at spawn) never permanently poison
            // persistent state variables with Inf/NaN.
            BinOp::Div => {
                if r.abs() < 1e-30 {
                    0.0
                } else {
                    l / r
                }
            }
            BinOp::Mod => {
                if r.abs() < 1e-30 {
                    0.0
                } else {
                    l % r
                }
            }
            BinOp::Eq => (l == r) as u8 as f64,
            BinOp::Ne => (l != r) as u8 as f64,
            BinOp::Lt => (l < r) as u8 as f64,
            BinOp::LtEq => (l <= r) as u8 as f64,
            BinOp::Gt => (l > r) as u8 as f64,
            BinOp::GtEq => (l >= r) as u8 as f64,
            BinOp::BitXor => (l as i64 ^ r as i64) as f64,
            BinOp::BoolAnd | BinOp::BoolOr | BinOp::BitAnd | BinOp::BitOr => {
                unreachable!("handled above")
            }
        })
    }

    fn eval_call(
        &mut self,
        name: &str,
        args: &[Expr],
        scope: &mut Scope,
        fb: Option<&Scope>,
    ) -> Result<f64, EvalError> {
        // Lazy control-flow forms: `if(cond, t [, f])`, `loop(count, body)`,
        // `while(cond, body)` evaluate only the arguments their semantics
        // require (production-engine parity).
        match name.to_ascii_lowercase().as_str() {
            "if" => {
                if args.len() != 2 && args.len() != 3 {
                    return Err(EvalError::Arity {
                        name: name.to_string(),
                        expected: "2 or 3".into(),
                        actual: args.len(),
                    });
                }
                let cond = self.eval(&args[0], scope, fb)?;
                if cond > 0.0 {
                    return self.eval(&args[1], scope, fb);
                }
                if args.len() == 3 {
                    return self.eval(&args[2], scope, fb);
                }
                return Ok(0.0);
            }
            "loop" => {
                if args.len() != 2 {
                    return Err(EvalError::Arity {
                        name: name.to_string(),
                        expected: "2".into(),
                        actual: args.len(),
                    });
                }
                let count_f = self.eval(&args[0], scope, fb)?;
                let iterations = if !count_f.is_finite() || count_f < 0.0 {
                    1
                } else {
                    (count_f as usize).min(MAX_LOOP_ITERATIONS)
                };
                let mut last = 0.0;
                for _ in 0..iterations {
                    last = self.eval(&args[1], scope, fb)?;
                }
                return Ok(last);
            }
            "while" => {
                if args.len() == 1 {
                    // NS-EEL2 1-arg `while(body)` (commonly `while(exec2(stmts, cond))`):
                    // repeatedly evaluates `body` while its result is `> 0.0`.
                    let mut last = 0.0;
                    for _ in 0..MAX_LOOP_ITERATIONS {
                        let v = self.eval(&args[0], scope, fb)?;
                        last = v;
                        if v <= 0.0 || v.is_nan() {
                            break;
                        }
                    }
                    return Ok(last);
                }
                if args.len() != 2 {
                    return Err(EvalError::Arity {
                        name: name.to_string(),
                        expected: "1 or 2".into(),
                        actual: args.len(),
                    });
                }
                let mut last = 0.0;
                for _ in 0..MAX_LOOP_ITERATIONS {
                    let cond = self.eval(&args[0], scope, fb)?;
                    if cond <= 0.0 || cond.is_nan() {
                        break;
                    }
                    last = self.eval(&args[1], scope, fb)?;
                }
                return Ok(last);
            }
            "exec2" | "exec3" | "exec4" | "exec5" => {
                let mut last = 0.0;
                for arg in args {
                    last = self.eval(arg, scope, fb)?;
                }
                return Ok(last);
            }
            _ => {}
        }

        // `assign(target, value)`: stores `value` into a variable or megabuf
        // slot and yields the value (EEL idiom used inside expressions).
        if name.eq_ignore_ascii_case("assign") {
            if args.len() != 2 {
                return Err(EvalError::Arity {
                    name: name.to_string(),
                    expected: "2".into(),
                    actual: args.len(),
                });
            }
            let value = self.eval(&args[1], scope, fb)?;
            match &args[0] {
                Expr::Var(var_name) => {
                    if let Some(r) = reg_index(var_name) {
                        self.gmegabuf.write(MEGABUF_SLOTS + r, value);
                    } else {
                        scope.set(var_name, value);
                    }
                    return Ok(value);
                }
                Expr::Call(fname, fargs)
                    if fargs.len() == 1
                        && matches!(
                            fname.to_ascii_lowercase().as_str(),
                            "megabuf" | "read_megabuf" | "gmegabuf" | "read_gmegabuf"
                        ) =>
                {
                    let idx = mb_index(self.eval(&fargs[0], scope, fb)?);
                    let global = matches!(
                        fname.to_ascii_lowercase().as_str(),
                        "gmegabuf" | "read_gmegabuf"
                    );
                    if global {
                        self.gmegabuf.write(idx, value);
                    } else {
                        self.megabuf.write(idx, value);
                    }
                    return Ok(value);
                }
                _ => {
                    return Err(EvalError::Arity {
                        name: "assign".to_string(),
                        expected: "variable or megabuf slot target".into(),
                        actual: args.len(),
                    });
                }
            }
        }

        macro_rules! arg {
            ($i:literal) => {
                self.eval(&args[$i], scope, fb)?
            };
        }
        macro_rules! arity {
            ($expected:expr) => {{
                if args.len() != $expected {
                    return Err(EvalError::Arity {
                        name: name.to_string(),
                        expected: $expected.to_string(),
                        actual: args.len(),
                    });
                }
            }};
        }

        let v = match name {
            // ---- ns-eel2 core ----
            "abs" => {
                arity!(1);
                arg!(0).abs()
            }
            "sin" => {
                arity!(1);
                arg!(0).sin()
            }
            "cos" => {
                arity!(1);
                arg!(0).cos()
            }
            "tan" => {
                arity!(1);
                arg!(0).tan()
            }
            "asin" => {
                arity!(1);
                arg!(0).asin()
            }
            "acos" => {
                arity!(1);
                arg!(0).acos()
            }
            "atan" => {
                arity!(1);
                arg!(0).atan()
            }
            "atan2" => {
                arity!(2);
                arg!(0).atan2(arg!(1))
            }
            "sqr" => {
                arity!(1);
                let x = arg!(0);
                x * x
            }
            "sqrt" => {
                arity!(1);
                // NS-EEL2 / projectm-eval defines sqrt(x) as sqrt(fabs(x)).
                arg!(0).abs().sqrt()
            }
            "pow" => {
                arity!(2);
                arg!(0).powf(arg!(1))
            }
            "log" => {
                arity!(1);
                arg!(0).ln()
            }
            "log10" => {
                arity!(1);
                arg!(0).log10()
            }
            "exp" => {
                arity!(1);
                arg!(0).exp()
            }
            "floor" => {
                arity!(1);
                arg!(0).floor()
            }
            "int" => {
                arity!(1);
                arg!(0).trunc()
            }
            "sign" => {
                arity!(1);
                let x = arg!(0);
                if x > 0.0 {
                    1.0
                } else if x < 0.0 {
                    -1.0
                } else {
                    0.0
                }
            }
            "min" => {
                arity!(2);
                arg!(0).min(arg!(1))
            }
            "max" => {
                arity!(2);
                arg!(0).max(arg!(1))
            }
            "sigmoid" => {
                arity!(2);
                // 1 / (1 + e^(-x*y)); production-engine parity (the earlier
                // x/(y+|x|) form was a projectm-eval detail, not MilkDrop's).
                let x = arg!(0);
                let y = arg!(1);
                1.0 / (1.0 + (-x * y).exp())
            }
            "bor" => {
                arity!(2);
                let a = arg!(0);
                let b = arg!(1);
                ((a.round() as i64) | (b.round() as i64)) as f64
            }
            "band" => {
                arity!(2);
                let a = arg!(0);
                let b = arg!(1);
                ((a.round() as i64) & (b.round() as i64)) as f64
            }
            "bxor" => {
                arity!(2);
                let a = arg!(0);
                let b = arg!(1);
                ((a.round() as i64) ^ (b.round() as i64)) as f64
            }
            "shr" => {
                arity!(2);
                let x = arg!(0);
                let n = arg!(1);
                // Clamp the shift count into 0..=63: Rust panics on overflow
                // in debug builds and EEL hosts mask counts anyway.
                let n = (n.round() as i64).clamp(0, 63);
                ((x.round() as i64) >> n) as f64
            }
            "shl" => {
                arity!(2);
                let x = arg!(0);
                let n = arg!(1);
                let n = (n.round() as i64).clamp(0, 63);
                ((x.round() as i64) << n) as f64
            }
            "bnot" => {
                arity!(1);
                let a = arg!(0);
                // LOGICAL not: presets universally use it that way despite
                // the historical `b` prefix (production-engine parity).
                (a == 0.0) as u8 as f64
            }
            "b2n" => {
                arity!(1);
                let a = arg!(0);
                (a > 0.0) as u8 as f64
            }
            "inv" => {
                arity!(1);
                let a = arg!(0);
                if a.abs() < 1e-12 { 0.0 } else { 1.0 / a }
            }
            "mod" => {
                arity!(2);
                // Integer-rounded modulo with zero-guard (production parity).
                let a = arg!(0);
                let b = arg!(1);
                let b_int = b.round() as i64;
                if b_int == 0 {
                    0.0
                } else {
                    (a.round() as i64 % b_int) as f64
                }
            }
            "equal" => {
                arity!(2);
                let a = arg!(0);
                let b = arg!(1);
                ((a - b).abs() < 1e-9) as u8 as f64
            }
            "above" => {
                arity!(2);
                let a = arg!(0);
                let b = arg!(1);
                (a > b) as u8 as f64
            }
            "below" => {
                arity!(2);
                let a = arg!(0);
                let b = arg!(1);
                (a < b) as u8 as f64
            }
            // Conditional `if` is handled lazily above.
            // `rand(x)` -> random INTEGER in [0, x) (EEL "random integer
            // modulo x" semantics); deterministic hosts seed the PCG RNG
            // via [`Interpreter::with_seed`]/[`Interpreter::reseed`].
            "rand" => {
                arity!(1);
                let n = arg!(0);
                if n <= 0.0 {
                    0.0
                } else {
                    (self.next_rand() * n).floor()
                }
            }
            // ---- megabuffers: call-form reads + rewriter spellings ----
            "megabuf" | "read_megabuf" => {
                arity!(1);
                let idx = arg!(0);
                self.megabuf.read(mb_index(idx))
            }
            "gmegabuf" | "read_gmegabuf" => {
                arity!(1);
                let idx = arg!(0);
                self.gmegabuf.read(mb_index(idx))
            }
            "assign_megabuf" => {
                arity!(2);
                let idx = mb_index(arg!(0));
                let v = arg!(1);
                self.megabuf.write(idx, v);
                v
            }
            "assign_gmegabuf" => {
                arity!(2);
                let idx = mb_index(arg!(0));
                let v = arg!(1);
                self.gmegabuf.write(idx, v);
                v
            }
            _ => {
                return Err(EvalError::UnknownFunction(name.to_string()));
            }
        };
        Ok(v)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::parse;

    fn run(src: &str) -> Scope {
        let program = parse(src).unwrap();
        let mut scope = Scope::new();
        Interpreter::new()
            .eval_program(&program, &mut scope)
            .unwrap();
        scope
    }

    fn assert_var(src: &str, name: &str, expected: f64) {
        let scope = run(src);
        assert!(
            (scope.get(name) - expected).abs() < 1e-9,
            "variable {name}: got {}, expected {}",
            scope.get(name),
            expected
        );
    }

    #[test]
    fn assignment_and_arithmetic() {
        assert_var("x=1+2*3;", "x", 7.0);
        assert_var("x=(1+2)*3;", "x", 9.0);
        assert_var("x=2;x=x+1;", "x", 3.0);
    }

    #[test]
    fn right_assoc_assignment() {
        assert_var("a=b=5; a=a+b;", "a", 10.0);
    }

    #[test]
    fn comparison_and_logic() {
        assert_var("x=if(1<2,10,20);", "x", 10.0);
        assert_var("x=if(2<1,10,20);", "x", 20.0);
        assert_var("x=above(5,3);", "x", 1.0);
        assert_var("x=equal(5,3);", "x", 0.0);
        assert_var("x=below(5,3);", "x", 0.0);
    }

    #[test]
    fn sin_is_reproducible() {
        let scope = run("ib_r=0.7+0.4*sin(3*time); s=3*time; sinVal=sin(s); v=sinVal;");
        // time is unset -> 0; sin(0)=0 -> ib_r = 0.7
        assert!((scope.get("ib_r") - 0.7).abs() < 1e-12);
    }

    #[test]
    fn if_is_lazy() {
        // The unchosen branch must not be evaluated (would error on unknown fn
        // or trigger 1/0). We just check selection works and div-by-zero is avoided.
        assert_var("x=if(1, 1/1, 1/0);", "x", 1.0);
    }

    #[test]
    fn div_mod_guard_zero_to_zero() {
        // MilkDrop2 / projectM parity: division and modulo by zero return 0.0
        // on both CPU and GPU (`_eel_div` / `_eel_mod`), preventing frame-0
        // uninitialized denominators from permanently poisoning state with NaN.
        let scope = run("a=1/0; b=0/0; c=5%0; d=-1/0; e=1/2;");
        assert_eq!(scope.get("a"), 0.0);
        assert_eq!(scope.get("b"), 0.0);
        assert_eq!(scope.get("c"), 0.0);
        assert_eq!(scope.get("d"), 0.0);
        assert_eq!(scope.get("e"), 0.5);
    }

    #[test]
    fn while_one_arg_with_exec2() {
        let scope = run("n=5; sum=0; while(exec2(sum=sum+n; n=n-1;, n>0));");
        assert_eq!(scope.get("sum"), 15.0);
        assert_eq!(scope.get("n"), 0.0);
    }

    #[test]
    fn unknown_function_errors() {
        let mut scope = Scope::new();
        let p = parse("x=foobar(1);").unwrap();
        let err = Interpreter::new().eval_program(&p, &mut scope).unwrap_err();
        assert_eq!(err, EvalError::UnknownFunction("foobar".into()));
    }

    #[test]
    fn undef_variable_reads_zero() {
        assert_var("x=missing*sqrt(4);", "x", 0.0);
    }

    #[test]
    fn modulus_and_negation() {
        assert_var("x=-5.5;", "x", -5.5);
        assert_var("x=7%3;", "x", 1.0);
    }

    // ---- consolidation parity behaviors ----

    #[test]
    fn loop_iterates_and_caps() {
        assert_var("n=0; loop(5, n=n+1;);", "n", 5.0);
        assert_var("acc=0; loop(3, acc=acc+2;); x=acc;", "x", 6.0);
        // Negative / non-finite count -> single body pass.
        assert_var("n=0; loop(-2, n=n+1;);", "n", 1.0);
    }

    #[test]
    fn while_call_iterates_until_cond_falsy() {
        assert_var("i=0; while(i<4, i=i+1;);", "i", 4.0);
    }

    // ---- `;`-block arguments (multi-statement if arms) ----

    #[test]
    fn if_multi_statement_arms_sequence_and_select() {
        // Both arms run several statements; only the chosen branch executes.
        assert_var(
            "n=0; m=0; r=if(above(1,2), n=n+1; n*10, m=m+5; m*100);",
            "m",
            5.0,
        );
        let sc = run("n=0; m=0; r=if(above(1,2), n=n+1; n*10, m=m+5; m*100);");
        assert_eq!(sc.get("n"), 0.0, "untaken branch must stay lazy");
        let sc = run("n=0; r=if(below(1,2), 7, n=n+9; n);");
        assert_eq!(sc.get("r"), 7.0);
        assert_eq!(sc.get("n"), 0.0);
    }

    #[test]
    fn if_block_value_is_last_statement() {
        assert_var("r=if(1, 2; 3; 4, 99);", "r", 4.0);
        assert_var("r=if(0, 2; 3, 50; 60);", "r", 60.0);
    }

    #[test]
    fn trailing_semicolon_in_block_tolerated() {
        assert_var("r=if(1, 5; , 9);", "r", 5.0);
    }

    // ---- tolerant evaluation ----

    #[test]
    fn tolerant_eval_skips_bad_statements() {
        let program = parse("a=1; b=foobar(a); c=a+1;").unwrap();
        let mut scope = Scope::new();
        let errors = Interpreter::new().eval_program_tolerant(&program, &mut scope);
        assert_eq!(errors.len(), 1, "only the unknown call fails");
        assert!(matches!(errors[0], EvalError::UnknownFunction(_)));
        assert_eq!(scope.get("a"), 1.0);
        assert_eq!(scope.get("c"), 2.0, "statements after the error still run");
    }

    // ---- assign(target, value) idiom ----

    #[test]
    fn rand_is_integer_modulo() {
        let program =
            parse("a = rand(5); b = rand(5); c = rand(5); d = rand(5); e = rand(5);").unwrap();
        let mut scope = Scope::new();
        Interpreter::with_seed(7)
            .eval_program(&program, &mut scope)
            .unwrap();
        for name in ["a", "b", "c", "d", "e"] {
            let v = scope.get(name);
            assert!(
                (0.0..5.0).contains(&v) && v.fract() == 0.0,
                "{name}={v} must be an integer in [0,5)"
            );
        }
        assert_var("x = rand(1);", "x", 0.0);
        assert_var("x = rand(0);", "x", 0.0);
    }

    #[test]
    fn rand_sequence_matches_wgsl_pcg() {
        // The interpreter must emit exactly the sequence the emitted WGSL
        // produces: per-dispatch seeding folds `rand_frame.x ^ .y` bit
        // patterns and takes one warm-up LCG step, then every `_rand_next()`
        // is an LCG step + xor-shift-high hash (nseel2-to-wgsl prelude).
        let seed = 0x1234_5678_9abc_def0u64;
        let mut gpu_mirror = (((seed >> 32) as u32) ^ (seed as u32))
            .wrapping_mul(747796405)
            .wrapping_add(2891336453);
        let program = parse("a = rand(1000000); b = rand(1000000); c = rand(1000000);").unwrap();
        let mut scope = Scope::new();
        Interpreter::with_seed(seed)
            .eval_program(&program, &mut scope)
            .unwrap();
        for name in ["a", "b", "c"] {
            gpu_mirror = gpu_mirror.wrapping_mul(747796405).wrapping_add(2891336453);
            let w = (gpu_mirror >> ((gpu_mirror >> 28) + 4)) ^ gpu_mirror;
            let expected = ((w & 0xffffff) as f64 / 16777216.0 * 1_000_000.0).floor();
            assert_eq!(scope.get(name), expected, "{name} diverged from WGSL PCG");
        }
    }

    #[test]
    fn zero_seed_still_advances() {
        let program = parse("a = rand(10); b = rand(10); c = rand(10);").unwrap();
        let mut scope = Scope::new();
        Interpreter::with_seed(0)
            .eval_program(&program, &mut scope)
            .unwrap();
        assert_ne!(
            scope.get("a"),
            0.0,
            "all-zero seed must warm up instead of emitting zeros forever"
        );
    }

    #[test]
    fn reseed_restarts_the_sequence() {
        let program = parse("a = rand(1000000);").unwrap();
        let mut scope = Scope::new();
        let mut interp = Interpreter::with_seed(42);
        interp.eval_program(&program, &mut scope).unwrap();
        let first = scope.get("a");
        interp.reseed(42);
        let mut scope2 = Scope::new();
        interp.eval_program(&program, &mut scope2).unwrap();
        assert_eq!(scope2.get("a"), first, "reseed must restart the sequence");
    }

    #[test]
    fn assign_stores_into_variable_and_yields_value() {
        assert_var("index = 0; index = assign(index, index+1);", "index", 1.0);
        assert_var("r = assign(k, 42);", "k", 42.0);
        assert_var("r = assign(k, 42);", "r", 42.0);
    }

    #[test]
    fn assign_stores_into_megabuf_slots() {
        assert_var(
            "x = assign(gmegabuf(3), 9.5); y = read_gmegabuf(3);",
            "y",
            9.5,
        );
        assert_var("x = assign(gmegabuf(3), 9.5);", "x", 9.5);
        assert_var("assign(megabuf(1), 4); x = read_megabuf(1);", "x", 4.0);
    }

    #[test]
    fn tolerant_chained_eval_reports_errors() {
        let program = parse("q1 = q1 * 2; x = missing_fn(3);").unwrap();
        let mut scope = Scope::new();
        let mut parent = Scope::new();
        parent.set("q1", 4.0);
        let errors =
            Interpreter::new().eval_program_chained_tolerant(&program, &mut scope, &parent);
        assert_eq!(errors.len(), 1);
        assert_eq!(scope.get("q1"), 8.0);
    }

    #[test]
    fn if_truthiness_is_positive() {
        // Production parity: cond must be > 0 (negative is falsy).
        assert_var("x=if(-1, 10, 20);", "x", 20.0);
        assert_var("x=if(0.5, 10, 20);", "x", 10.0);
    }

    #[test]
    fn megabuf_roundtrip_local_and_global() {
        assert_var("megabuf(3) = 7.5; x = megabuf(3);", "x", 7.5);
        assert_var("gmegabuf(9) = 2.25; x = gmegabuf(9);", "x", 2.25);
        assert_var("megabuf[1] = 4; x = read_megabuf(1);", "x", 4.0);
        assert_var("assign_gmegabuf(2, 8); x = read_gmegabuf(2);", "x", 8.0);
        // Unwritten slots read zero.
        assert_var("x = megabuf(1000);", "x", 0.0);
    }

    #[test]
    fn megabuf_compound_assign() {
        assert_var("megabuf(5)=10; megabuf(5)+=5; x=megabuf(5);", "x", 15.0);
    }

    #[test]
    fn global_megabuf_compound_assign_hits_global_buffer() {
        // `gmegabuf(i) += v` must read-modify-write the GLOBAL buffer (not
        // the per-instance one). Uses high slots to avoid sharing state
        // with other tests through the process-global map.
        assert_var(
            "gmegabuf(777001) = 10; gmegabuf(777001) += 5; x = gmegabuf(777001);",
            "x",
            15.0,
        );
        assert_var(
            "gmegabuf(777002) = 10; gmegabuf(777002) -= 4; x = gmegabuf(777002);",
            "x",
            6.0,
        );
    }

    #[test]
    fn builtin_set_matches_engine() {
        assert_var("x=band(6,3);", "x", 2.0);
        assert_var("x=bor(4,1);", "x", 5.0);
        assert_var("x=bxor(6,3);", "x", 5.0);
        assert_var("x=shr(8,2);", "x", 2.0);
        assert_var("x=shl(1,3);", "x", 8.0);
        assert_var("x=bnot(0);", "x", 1.0);
        assert_var("x=bnot(3);", "x", 0.0);
        assert_var("x=b2n(0.5);", "x", 1.0);
        assert_var("x=b2n(-1);", "x", 0.0);
        assert_var("x=inv(4);", "x", 0.25);
        assert_var("x=inv(0);", "x", 0.0);
        assert_var("x=mod(7,3);", "x", 1.0);
        assert_var("x=mod(5,0);", "x", 0.0);
        // sigmoid: 1/(1+e^(-x*y)) — sigmoid(0,y)==0.5 for any y.
        assert_var("x=sigmoid(0, 5);", "x", 0.5);
        // equal uses epsilon.
        assert_var("x=equal(1.0000000001, 1);", "x", 1.0);
        // NS-EEL2 sqrt(x) = sqrt(|x|) so negative inputs never produce NaN.
        assert_var("x=sqrt(-9);", "x", 3.0);
        // constants seeded.
        assert_var("x=pi>3.14 && e>2.71 && phi>1.61;", "x", 1.0);
    }
}

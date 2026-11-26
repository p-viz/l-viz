# Render Contract (Freeze)

Status: **FROZEN** — decisions confirmed; both consumers implement to this.

## 1. Purpose

Single, canonical, format-agnostic contract that **l-viz** (née *webgpu-milk*;
the name appears in older entries below) and future **ISF / Shadertoy
frontends** produce and any **host renderer** (t-viz today) provides at
runtime. Freezing this contract lets:

- a host renderer stay unchanged while the *frontends* move to wgsl-in;
- MilkDrop / ISF / Shadertoy share one uniform struct, one binding layout, one
  pass-graph schema.

The contract has three parts: (A) the **Input Uniforms** struct, (B) the
**binding layout**, and (C) the **effect / pass-graph contract** a transpiled
preset advertises.

## 2. Ownership strategy (the pivotal decision)

We adopt **contract-targeted emission**: frontends (webgpu-milk) emit WGSL that
targets the *fixed* host contract below, instead of emitting bespoke bindings
that the renderer must reverse-engineer. This is the smallest-risk path because
t-viz's renderer, bind groups and multi-pass graph already exist and work.

Per-frame / per-vertex / wave / shape NS-EEL2 math:

- **Now (vertical slice):** keep the CPU MathEngine authoritative — it already
  produces Q-uniforms, the warp mesh, custom geometry and borders. webgpu-milk
  contributes only the **warp and composite fragment shaders**, emitted against
  the fixed contract.
- **Later (codegen-canonical goal):** migrate per-frame/vertex/wave/shape to
  WGSL compute *against the same contract*, retiring the CPU MathEngine
  equation evaluation. MathEngine stays as a fallback path until visual parity.

### 2.1 P1 landed (2026-08-24): per-frame → WGSL compute

The first compute migration step exists end-to-end:

- The CPU equation engine cluster moved out of the t-viz app into the
  host-agnostic [`crates/milkdrop-engine`] crate (re-exported via the `l-viz`
  facade). It is the golden reference for parity checking and remains the
  runtime authority for geometry/waves/shapes.
- `nseel2-to-wgsl::render_per_frame_contract_wgsl` emits a
  `@compute @workgroup_size(1)` module targeting `Uniforms` @0 + Q storage @25;
  the `l-viz::render_milkdrop_per_frame_wgsl` facade composes seeding from
  `milkdrop_engine::defaults` + preset params.
- Semantics matched to the CPU engine: only q-vars carry state across frames —
  the nine warp-relevant standard params (`dx..rot`) are re-seeded to baked
  preset/default values each dispatch (slots 32–40 are outputs consumed by the
  warp fragment pass, never next-frame inputs). `per_frame_init` stays
  host-side; its results bake into the initial Q contents.
- Parity gate: `t-viz/tests/milkdrop_gpu_per_frame.rs` dispatches the GPU
  module frame-by-frame against the CPU engine and asserts the full 44-f32 Q
  block matches (≤1e-4) at intermediate and final snapshots.
- Known deviations (documented in the emitter): `rand()` → 0.0,
  `loop()/while()` bodies evaluate once, megabuf inert, non-standard user
  variables do not persist across frames on the GPU path.
- **Evaluator consolidation landed (2026-08-24):** `nseel2` now matches the
  production engine's semantics — real `loop()`/`while()` iteration with a
  500k cap, megabuf/gmem storage, the full builtin set (`band/bxor/shr/shl/
  b2n/inv/mod`, bitwise `bor`, logical `bnot`, epsilon `equal`,
  `sigmoid = 1/(1+e^(-xy))`), `$pi/$e/$phi` constants, and `>0` truthiness
  for `if`. The cross-evaluator parity suite
  (`crates/milkdrop-engine/tests/eel_parity.rs`) pins both evaluators to
  identical results; parity also surfaced engine fixes (Boolean conditions
  in `if`, `bxor`, call-form `megabuf()/gmegabuf()` reads).
- Megabuffers are live on the GPU per-frame path: bindings 27 (`megabuf`,
  per-instance) and 28 (`gmegabuf`, global), `nseel2::MEGABUF_SLOTS` slots each
  (1,048,576 post 2026-09-04; was 16384 — the 2077-series beat detectors base
  state at `gmegabuf(100000+)`, which silently aliased into the tail slots and
  broke their q-var outputs), indexed with
  the engine's round/clamp rule. `rand()` uses a PCG-style hash seeded from
  `rand_frame` — since the RNG unification this is the SAME algorithm and
  seeding as the CPU (`nseel2::PcgRand`); see the 2026-08-26 quick-win
  entry below.
- Host wiring landed (`t-viz/src/vis/milkdrop_effect.rs`): the loader
  generates the per-frame compute module alongside `transpile_contract`
  output (cached as `ShaderSource::cached_per_frame_wgsl`), and
  `MilkDropEffect` builds a dedicated compute BGL/pipeline/bind group over
  the SAME uniform + Q buffers by default (post 2026-08-27;
  `T_VIZ_GPU_PER_FRAME=0` forces legacy CPU fallback) — the flag is now
  opt-out for tests/diagnostics. Each frame's update() then submits one
  dispatch after the CPU writes — the Q storage ends the frame holding the
  GPU result while the CPU engine remains authoritative for
  geometry/waves/shapes. Gate: `t-viz/tests/milkdrop_p1_gate.rs` (flag
  on → pipeline active + dispatch smoke; `0`/`false`/`off` → inactive
  legacy path).
- **MathEngine→nseel2 swap complete (2026-08-24):** the production engine's
  evaluation internals now run on the nseel2 AST/interpreter — one expression
  substrate feeds the CPU engine, the parity harness, and the WGSL codegen.
  `parse_program_block` preserves per-equation fault tolerance (a bad
  equation is dropped with a warning, never poisoning its block), and
  `eval_program_chained` reproduces the old child-over-parent scoping for
  custom waves/shapes (reads fall through to shared inputs; writes stay
  instance-local). Identifiers are lowercased at lex time (EEL
  case-insensitivity), so mixed-case presets resolve correctly end-to-end.
- Remaining GPU deviations: none — the deep-expression `loop`/`while`
  degradation was closed by the batch below (see 2026-08-27 entry);
  statement-level, assignment-sink, discarded-sub-expression *and* now
  arithmetic-nested forms all lower to real bounded loops.
  *(rand-sequence divergence was removed by the RNG unification;
  cross-frame user-variable divergence was removed by binding 34.)*
- **P2/P3 geometry compute landed (2026-08-24):** `render_geometry_contract_wgsl`
  emits a contract-shaped geometry compute module for custom shapes:
  bindings 29 (vertex stream `array<f32>`, 6 floats/vertex), 30 (draw plan
  authored by the host from the CPU draw list), 31 (dynamic consts:
aspectx/y, t-vars), 32 (persistent per-slot shape state — one block per
slot shared across its instances, MilkDrop2/projectM parity; corrected
2026-09-06, was per-instance). Per-shape
exec functions seed baked `shapecode_*` fields, load/store the slot-shared
state (instances run in plan order and chain state, exactly like the CPU
engine), run the program, and emit the triangle fan + border +
thick-outline
  stream in exact CPU order. The facade
  (`l_viz::render_milkdrop_geometry_wgsl`) derives seeds/state-var sets from
  preset params and program analysis, naga-validates, and returns buffer
  sizing. Host wiring: loader caches `cached_geometry_wgsl` +
  `cached_geometry_state_slots`; `MilkDropEffect` builds pipeline/bind group
  by default (post 2026-08-27; `T_VIZ_GPU_PER_FRAME=0` forces CPU fallback)
  and dispatches after per-frame Q in one submission. Gate:
  `t-viz/tests/milkdrop_geometry_golden.rs` — GPU shape vertex stream vs
  CPU engine over 6 frames with state accumulation, borders, thick outline,
  multiple instances (≤1e-3 tolerance).
- **P2/P3 status (2026-08-24):** shapes are fully on GPU (above). The
  remaining flip — custom-wave audio sampling and the builtin wave — is
  designed and scoped: binding 33 `wave_data: array<f32, 2048>`
  ([bins_l][bins_r][wave_l][wave_r]) uploaded from EngineAudio each frame;
  per-wave exec functions with baked `wavecode_N_*` seeds, sequential
  sample+smooth+per-point loop (single-invocation, exact CPU semantics),
  persistent wave state via a `wave_state` buffer; builtin wave as a
  hand-written WGSL port of all 16 modes (fixed math, no EEL); motion
  vectors as parametric line emission. `GeomDrawSource` plumbing landed in
  the engine so hosts can build plan entries for every generator kind.
  *(Superseded by the 2026-08-25 entries below — wave state shares
  binding 32, and all four generators plus the fallback-only flip have
  since landed.)*
- Next session: implement the four pieces above against the proven pattern,
  then flip the CPU engine to fallback-only (now default post 2026-08-27;
  `T_VIZ_GPU_PER_FRAME=0` forces legacy CPU path).
- **P2/P3 wave compute infrastructure landed (2026-08-24):** `WaveGpuSpec`
  added to the geometry module codegen — custom waves emit `wave_exec_N`
  functions with audio sampling (from `wave_data` @33), forward/backward
  smoothing, per-point program execution, and persistent wave state. Plan
  slots 4-7 select wave entries.
- **P2/P3 facade composition + host audio upload landed (2026-08-25):**
  custom waves are now end-to-end on the GPU geometry pass.
  - Facade (`render_milkdrop_geometry_wgsl`) takes per-slot `WavePrograms`
    (per_frame + per_point sources) and composes `WaveGpuSpec`s from
    `wavecode_N_*` params: baked seeds
    (r/g/b/a/x/y/samples/sep/scaling/smoothing), state vars derived as
    (referenced idents − seeds − readonly), `bspectrum` baked, and the CPU
    rule *mode 0 ⇒ dots* folded into `busedots`.
  - Emitted `wave_exec_N` bodies were corrected to exact CPU semantics:
    bins-vs-waveform regions of `wave_data` selected by `bspectrum`
    ([bins_l][bins_r][wave_l][wave_r]), signed offset clamping
    (`max(0, (512−sc)/2 ∓ sep/2)`), forward/backward smoothing with
    `mix1 = sqrt(smoothing·0.98)` / `mix2 = 1−mix1`, normalization
    `mult = scaling · fwavescale · (spectrum ? 0.15 : 0.004·128)` with
    `fwavescale` read from `geom_consts[2]`, and plan base vertices
    converted to f32 offsets (`×6`). Per-point readonly inputs
    (`sample`/`value1`/`value2`) are declared through the sanitizer
    (`sample` is a WGSL reserved word).
  - **Binding layout note:** wave state shares binding 32 — wave blocks are
    appended after all shape blocks in the same storage buffer — keeping the
    module at 8 storage buffers (the default
    `max_storage_buffers_per_shader_stage`). Binding 33 is declared only
    when waves exist, so shape-only modules keep the previous interface.
  - Host: loader passes wave programs and caches the module;
    `MilkDropEffect` binds 33, uploads `[bins_l][bins_r][wave_l][wave_r]`
    from `EngineAudio` every frame, uploads `fwavescale` post-per-frame, and
    extends the draw plan with slots 4..8 using `GeomDrawSource` attribution
    — which is now 1:1 with draw calls (shape border/thick-outline calls
    previously went untagged, misaligning zip-based consumers).
  - Gate: `t-viz/tests/milkdrop_geometry_golden.rs` now covers the wave
    region too — ramped stereo waveform through smoothing + scaling,
    cross-frame `sw` state accumulation, and a per-point program mixing
    `value1/value2/sample` with persistent state (≤1e-3). Also fixed a
    latent env-var race in `milkdrop_p1_gate.rs` (parallel test threads).
- **Full P3 + CPU fallback-only flip landed (2026-08-25):** every custom
  geometry generator now runs on the GPU by default (post 2026-08-27;
  `T_VIZ_GPU_PER_FRAME=0` forces CPU fallback).
  - Builtin wave: hand-written WGSL port (`BUILTIN_WAVE_WGSL`) of all 16
    modes — fixed math, no EEL: `clip_waveform_edges` clipping,
    Catmull-Rom upsampling (2n−1), scaling + spatial IIR over
    `wave_data`, per-mode bodies including the resolution-dependent
    sample counts and the texsize alpha ladders (modes 2/3/5). Plan slot
    8; one entry per smoothed range (modes 7/10/11 emit two).
  - Motion vectors: hand-written port (`MOTION_VECTORS_WGSL`), plan slot
    9. Warp displacements read dx/dy/cx/cy/zoom/rot directly from Q
    storage slots 32..40 — the same post-per-frame values the CPU context
    holds — so runtime-modified warp params stay exact.
  - Consts (@31) layout extended: `[3]=resolution_w [4]=resolution_h`
    plus a builtin-wave block `[16..40)` and motion-vector block
    `[40..49)` uploaded post-per-frame from live context params
    (fallback chains like wave_brighten→bmaximizewavecolor resolved
    host-side). Also fixes an off-by-one: t1..t8 now read at [8..16) on
    both sides.
  - Binding @29 is now the SAME buffer the render graph draws from
    (VERTEX|STORAGE usage) — GPU output lands in the draw buffer with no
    copy-back pass; in dual mode the CPU upload simply precedes it on the
    queue timeline.
  - CPU fallback-only flip: when (a) no program assigns a structure-
    bearing parameter (shape sides/border_a/thickoutline, wave samples),
    (b) every enabled custom slot has a composed program, and (c) the
    projected stream fits the 65536-vertex capacity, `update()` skips CPU
    geometry evaluation entirely and synthesizes draw calls + plan from
    baked parameters and live context queries. Any other case keeps the
    proven dual path (CPU authoritative, kernel overwrites its ranges).
    Introspection: `geometry_gpu_authoritative()`. Gate coverage: the
    golden-diff now compares the ENTIRE stream — shapes, custom waves,
    builtin wave (mode 0 over the ramped waveform), motion vectors
    (driven by per-frame-updated zoom in Q storage) — ≤1e-3; the P1 gate
    smoke-runs five flipped frames through real update().
- **Per-vertex folded into the per-frame dispatch (2026-08-25):** the last
  MathEngine equation evaluation on the hot path is retired by default
  (post 2026-08-27; `T_VIZ_GPU_PER_FRAME=0` forces CPU fallback). MilkDrop's
  `per_vertex_*` block is evaluated
  inside the per-frame compute module (`render_per_frame_and_vertex_
  contract_wgsl`; the facade takes it as a third argument) — once, at the
  representative center vertex, exactly matching the CPU engine's D-02
  semantics: x/y = 0.5, rad/ang derived from the post-per-frame center
  offset scaled by aspect, q vars + nine warp params seeded from the just-
  stored Q storage, program run, then the nine warp slots stored back.
  Untouched names hold their seeded values, so the unconditional store is
  identical to the CPU's assigned-only propagation into context. The mesh
  itself remains the static fullscreen quad (uploaded once at init), and
  `update()` skips `generate_warp_mesh` entirely whenever the per-frame
  pipeline is active — its context side effects are now GPU-side. If the
  per-vertex block fails to compose, the whole per-frame module degrades to
  the CPU path (log-and-skip), preserving exactness. Gate: the P1
  golden-diff fixture now carries `per_vertex_*` equations; the CPU
  reference runs `run_per_frame` + `generate_warp_mesh` before each
  snapshot, and the full 44-f32 Q block matches ≤1e-4 over 8 frames.
- **Textured custom shapes landed (2026-08-25):** `shapecode_N_textured`
  is now live on both paths (it was previously parsed and discarded).
  - Vertex stream widened to 8 floats/vertex: [x,y,r,g,b,a,u,v]. Untextured
    generators emit uv = [0,0]; textured shape fills emit per-vertex UVs
    computed from the vertex's NDC offset to the shape center, rotated by
    `tex_ang`, scaled by `tex_zoom` and re-centered at 0.5 — identical
    formula in the CPU engine and the GPU kernel (post-per-frame
    `tex_ang`/`tex_zoom` values; a program assigning `textured` itself is
    treated as structure-mutating and disables the fallback-only flip).
  - Render side: two new pipelines (`shape_fill_textured[_additive]`)
    sample the feedback texture (@3 + sampler @24, contract bindings) with
    interpolated UVs and multiply by vertex color. All geometry pipelines
    share one bind group layout so draws interleave without rebinding; the
    group lives behind an Arc<Mutex<>> handle refreshed by
    `recreate_milkdrop_bind_groups` whenever the feedback view changes.
  - Plan slots / draw counts are unchanged (textured affects only pipeline
    selection and UV emission); the flip-mode synthesizer picks the baked
    textured variant. Gate: the golden-diff fixture now sets
    `textured=1 tex_zoom=1.3 tex_ang=0.7` and compares the full 8-float
    stream — positions, colors AND UVs — GPU ≡ CPU ≤1e-3.
- **MilkDrop-fidelity pass landed (2026-08-26):** end-to-end audit against
  MilkDrop2 (`vis_milk2`) + projectM sources fixed a batch of parse/codegen/
  math divergences. Both CPU engine and WGSL kernels changed together, so
  golden-diff parity holds throughout.
  - EEL substrate: `;`-sequenced statements inside call arguments now parse
    into `Expr::Block` (the multi-statement `if(cond, a;b, c)` idiom) instead
    of flattening into extra arguments; `if`/`loop`/`while` accept blocks;
    `assign(target, value)` (variable or megabuf slot) is a real builtin;
    `shl/shr` clamp shift counts (debug panics); evaluation is TOLERANT per
    top-level statement (`eval_program[_chained]_tolerant`) — an eval error
    skips one statement instead of aborting the block, matching codegen.
    Whole-corpus effect: 95 presets that silently lost their entire
    per-frame/per-pixel block now run with ZERO statement-level errors.
  - Statement-level `if` lowers to real WGSL `if/else` (branch assignments
    store, untaken branch lazy) instead of `select()`; `exec2..5` emit their
    earlier arguments as statements so stores survive; `assign(...)` stores.
  - Q semantics matched to MilkDrop2: `per_frame_init` results are captured
    and q1..q32 RE-SEED from them at the start of every frame, both paths
    (`q_values_after_init_code` parity). GPU modules bake the init values as
    literals; hosts compose via the new
    `render_milkdrop_per_frame_wgsl_with_init(per_frame, per_frame_init,
    params, per_vertex)` facade (the old entry point resets Q to zero).
    Presets using q-accumulators now restart each frame, as in MilkDrop2.
  - Builtin-wave parameter aliases fixed: preset `fWaveParam` reaches
    `fwavenwaveparam`/`wave_mystery`, preset `bWaveDots` reaches
    `bwaveusedots`/`wave_useddots`, and the per-frame spellings
    (`wave_mystery/wave_usedots/wave_thick/wave_additive/wave_brighten`)
    override the baked flags (first-present-wins).
  - Custom-shape geometry matches MilkDrop's marked conventions: corners
    rotated by `ang + PI/4`, radius used directly (the erroneous ×2 is gone),
    textured UVs computed per corner as `0.5 ± 0.5·cos/sin(tex_ang + PI/4 +
    t·2π)/tex_zoom` (U scaled by aspectY) instead of position-offset×zoom.
    Identical formulas in CPU `evaluate_shapes` and the shape exec kernels.
  - Builtin wave mode 0 closes its circle (1/(n−1) angle step + duplicated
    vertex 0 → smoothed count 481), and the GPU kernel's mode 5 regained the
    cross-product terms matching the CPU port.
  - Custom waves tessellate like `SmoothWave`: line waves emit 2n−1 vertices
    (Catmull-Rom over positions; midpoints carry the left point's color),
    dots stay unsmoothed — CPU and `wave_exec_N` alike. **Consumer note:**
    draw counts for non-dot custom waves double (samples → 2·samples−1);
    dual-mode plans derive from CPU draw calls automatically, flip-mode
    synthesizers must use the same formula. Builtin circle counts likewise
    become 2n−1+1 after smoothing.
  - Rewriter drops whole-RHS-commented equations (`lhs = //…`) instead of
    emitting malformed `assign_megabuf` calls; per-vertex exec declares its
    program's user variables (fixes naga failures on scratch names).
- **P1 fidelity batch landed (2026-08-26, afternoon):** three more
  reference-parity fixes across CPU engine + WGSL kernels.
  - Builtin-wave alpha matches `DrawWave` exactly now: wave color is clamped
    to [0,1] before processing; mode 1 gets its ×1.25 boost; and
    modulate-alpha-by-volume multiplies by the UNCLAMPED
    `(vol-start)/(end-start)` ratio then clamps — loud passages push alpha
    toward 1 instead of holding stale values, and mode 3 participates like
    every other mode.
  - `rand(x)` returns a random INTEGER in `[0, x)` (EEL "random integer
    modulo x"), both in the interpreter and in emitted WGSL
    (`floor(_rand_next() * x)`); sequences remain deterministic via seeds,
    and still differ between CPU xorshift and GPU PCG by design.
  - Motion vectors rebuilt to `DrawMotionVectors` conventions: inset grid at
    `(i+0.25)/(n+frac+0.25−1)` with fractional mv_x/mv_y folded into the
    denominator (counts clamped 64×48, fractions clamped [0,1]), mv_dx adds
    while mv_dy SUBTRACTS, out-of-range vectors collapse to zero-length
    segments (pair count stays mx·my so GPU plan synthesis stays exact),
    trails point AGAINST the flow (where the pixel came from), sub-texel
    trails stretch to one texel of resolution_w, and positions map straight
    to NDC without aspect correction.
- **P2 robustness + defaults sweep landed (2026-08-26, evening):**
  - `pow()` lowers to an `_eel_pow` helper in every module prelude — C
    `powf` parity for negative bases (odd integer exponents flip sign,
    fractional exponents yield canonical NaN) instead of WGSL's
    undefined-behavior `pow`. The literal `-1` fast path is unchanged.
  - Megabuf capacity is now a shared constant: `nseel2::MEGABUF_SLOTS`
    (= 16384; 1,048,576 post 2026-09-04) and the GPU `_mb_idx` clamp to the SAME range, so indices
    beyond 16k behave identically on both paths instead of the CPU silently
    supporting a larger space. Hosts wanting more slots should raise both
    together.
  - Per-frame / geometry compute entries warm the PCG RNG one step after
    XOR-seeding from `rand_frame`, so an all-zero seed still advances
    instead of emitting zeros forever.
  - Defaults aligned to MilkDrop2's `CState::Default()` across all three
    layers (IR builder, CPU engine read-time fallbacks, facade seed
    composition): `fWaveAlpha` 0.8, `fWaveSmoothing` 0.75, wavecode
    `sep` 0 / `smoothing` 0.5, shapecode center r1/g0/b0/a1, edge
    r0/g1/b0/a0 (independent defaults — secondaries no longer fall back to
    the center color), `border_a` 0.1.
- **t-viz host migration landed (2026-08-26):** the production loader now
  composes per-frame modules via `render_milkdrop_per_frame_wgsl_with_init`
  (init Q-reset literals baked; both golden gates re-baselined), and a new
  shared `generate_milkdrop_compute_modules` helper regenerates the P1/P3
  modules on CACHED-WGSL reloads too — registry/prefetch/hot-reload reuse no
  longer silently drops the compute pipelines. Flip-mode synthesizer formulas
  updated to the new kernel semantics (line waves tessellate to 2n−1, dots
  unchanged; builtin circle raw 241 → smoothed 481; motion vectors clamp
  64×48 and always emit mx·my collapsed-or-real pairs), shape bake fallback
  `border_a` raised to MilkDrop's 0.1, and megabuf bindings @27/@28 sized
  from `milkdrop_engine::nseel2::MEGABUF_SLOTS` instead of a local literal.
  Full t-viz suite + all three GPU gates (per-frame golden-diff, geometry
  golden, P1 flip gate) pass on hardware.
- Remaining beyond P3: none for the equation hot path — per-frame,
  per-vertex, custom waves, custom shapes, builtin wave and motion vectors
  all execute against the contract on the GPU behind the flag, with the
   CPU MathEngine retained as the flag-off authority and parity reference.
   Known remaining fidelity gaps vs MilkDrop2: **none** — every
   equation-level deviation is now closed. **Pixel warping** is
   mesh-equivalent via the `warp_field` when a per_vertex program is
   present (D-02(A) fragment sampling at `uv` through `geom_consts[31]`
   flag `[49]`); the analytic `q_vars` warp when no per_vertex program
   exists is the correct fallback, not a deviation. **Deep-expression
   `loop`/`while`** — the last `call()`-position degradation — is now
   closed by hoisting to real bounded loops (see 2026-08-27 entry);
   statement-level, assignment-sink, discarded-sub-expression, and
   arithmetic-nested forms all iterate for real. *(The motion-vector
   PROPAGATION half of the D-02 coupling was closed by the warp-field
   batch; the pixel-warp half by D-02(A); the texsize-ladder form and
   `fshader` gating gaps by the quick-win batch; the
   `progress`/`frame` approximation by the timeline amendment;
   cross-frame user-var persistence by the persistent-state batch.)*
- **Fidelity quick-win batch landed (2026-08-26, night):** three
  reference-parity fixes across the evaluator stack; full suites + all three
  GPU gates green.
  - RNG unification: `nseel2::PcgRand` is now THE `rand` implementation —
    interpreter, legacy evalexpr parity context, and every emitted WGSL
    prelude draw identical sequences from identical seeds (LCG step
    `x·747796405+2891336453`, xor-shift-high hash, `(w & 0xffffff)/2^24`
    units). Seeds pack the GPU's per-frame random words (`hi` = bit pattern
    of `rand_frame.x`, `lo` = `.y`; XOR-folded plus one warm-up step so an
    all-zero seed still advances). New `MathEngine::reseed_rand` mirrors the
    modules' per-dispatch reseeding; t-viz update() calls it before
    per-frame evaluation and again before custom geometry, so dual mode's
    CPU draws match the kernel overwrites bit-for-bit. The P1 golden-diff
    fixture now EXERCISES rand (a direct draw and a megabuf-accumulated
    one) instead of avoiding it, and `eel_parity` asserts cross-evaluator
    sequence equality.
  - `assigned_variables` now counts `assign(<ident>, …)` call targets as
    writes; new facade helper `program_assigns_any(src, names)` exposes the
    scan to hosts. The t-viz loader disables the fallback-only flip when the
    per-frame program writes `fshader`: flip mode skips CPU evaluation, so
    the computed value never reaches the geom_consts[39] upload — such
    presets stay dual-path, where the builtin-wave kernel already gates on
    that const live. (This also corrects the earlier claim that the GPU
    baked `fshader` at composition time: composition-time emission only
    honors the STATIC preset value.)
  - Builtin-wave texsize alpha multipliers use MilkDrop2's exact-match
    switches on both paths (`texsize ∈ {256,512,1024,2048}`, default
    otherwise), replacing projectM's ≤-ladder form.
- **Timeline contract amendment landed (2026-08-26, late):** `progress` and
  `frame` are now REAL host-written inputs instead of approximations — the
  last item on the fidelity-gap list that had a designed fix.
  - Part A: `progress: f32` @84, `frame: u32` @88 (former padding; total
    size 304 and all frozen offsets unchanged). MilkDrop2 semantics:
    `frame` counts frames since preset start (1-based), `progress` ramps
    0→1 over the preset duration and clamps.
  - Host: t-viz `ShaderUniforms` gained the two fields (`_ichan_pad`
    shrunk to 4 bytes); `MilkDropEffect` owns the timeline state — start
    time captured on first update(), duration defaults to the 15 s
    auto-advance interval (`set_preset_duration` to override) — and feeds
    the same progress to the CPU engine via the new
    `MathEngine::set_progress`, which seeds it into the context next to
    `frame`.
  - Consumers: per-frame module, folded per-vertex exec, the per-pixel
    fragment module, and the geometry kernel's readonly table now read
    `uniforms.progress` / `uniforms.frame` directly (the old
    `fract(time)` / `time·fps` stand-ins are gone); `progress` joined the
    readonly ident sets so wave/shape programs no longer treat it as
    persistent state. Warp/composite HLSL shaders still have no timeline
    source (unchanged behavior; revisit opportunistically).
  - Gate: the P1 golden-diff fixture drives deterministic progress/frame
    values through both paths and adds `q5 = sin(progress·2π)·0.05` +
    `q6 = frame·0.001` equations (≤1e-4 over 8 frames).
- **Real loops + persistent user state landed (2026-08-26, night):** the two
  remaining evaluator deviations are closed; the last documented GPU
  divergence is the deep-expression loop degradation noted above.
  - Bounded real `loop()`/`while()`: statement-level calls, assignment
    sinks (`x = loop(n, …)`), parser-form `loop (n, …; …)`, and nested
    control flow inside loop/branch bodies all lower to REAL WGSL loops
    with `Interpreter` iteration parity — non-finite/negative counts
    degrade to one pass, counts truncate and clamp to
    `MAX_LOOP_ITERATIONS` (500k), `while` re-checks its condition each pass
    with `> 0` truthiness under the same cap. Store builtins in tail
    position (`loop(n, megabuf[i] = megabuf[i] + rand(k);)`) evaluate their
    value exactly ONCE per iteration via a temp — no duplicated draws.
    Only a loop nested inside an arithmetic expression still degrades to a
    single body evaluation.
  - Persistent user variables (binding @34): `derive_frame_state_vars`
    selects user names that per-frame/per-vertex programs ASSIGN (minus
    standard params/q-vars); they load from / store to a `frame_state`
    storage buffer instead of re-seeding every dispatch, mirroring the CPU
    engine's context scope. Shared names use one slot across both blocks.
    The facade's new `compose_milkdrop_per_frame_module` returns
    `{wgsl, state_vars, state_init}` (old entry points delegate); binding
    34 is declared ONLY when state exists so simple presets keep the
    previous interface. Host: loader caches the init values
    (`cached_per_frame_state`), the effect creates the buffer at pipeline
    build and binds it conditionally.
  - Gates: the P1 golden-diff fixture now exercises a parser-form `loop()`
    accumulating four `rand(5)` draws into megabuf, a `while()` with
    per-iteration body, a cross-frame accumulator var (`perst`, catching
    any persistence breakage), and a shared/reset state var — CPU ≡ GPU
    ≤1e-4 over 8 frames on hardware; facade tests naga-validate both the
    loop module and the binding-34 interface; codegen unit tests pin the
    bounded-loop lowering in both renderer families.
- **Warp displacement field + bilinear motion-vector propagation landed
  (2026-08-26, afternoon):** MilkDrop2's mesh propagation replaces the
  pointwise analytic flow for motion vectors — the last coupled artifact
  of the D-02 static-quad decision that had a GPU-exact fix.
  - CPU engine: `warp_mesh::generate_warp_field` is the `GenerateWarpMesh`
    analogue — when a per-vertex program exists the engine runs it at
    every node of a 32×24 grid (`WARP_FIELD_NX/NY`, `WARP_FIELD_FLOATS =
    1536`) with reads chaining to the live `context` and writes staying
    node-local, then stores the first-order warp flow (`flow =
    dx+dxc·(zoom−1)−dyc·rot`, `dy+dyc·(zoom−1)+dxc·rot`) from the EVOLVED
    `dx/dy/cx/cy/zoom/rot` values. `motion_vectors::sample_warp_field`
    bilinearly interpolates that field at `(fx,fy)` in UV space (border
    clamp, `floor`-gated indices, two-lerp). `evaluate_motion_vectors`
    now takes `warp_field: Option<&[f32]>` — `Some(field)` → bilinear
    lookup, `None`/short → analytic fallback — and `MathEngine` retains
    the last field in `warp_field: Vec<f32>` (`take_warp_field()` for
    host upload; empty when no per-vertex program).
  - GPU per-frame module: binding 35 `warp_field: array<f32>` is declared
    ONLY when the preset has a per-vertex program. The old
    `_per_vertex_exec()` is refactored into `_per_vertex_run(x,y)` (same
    center-vertex semantics — `dcx=x−cx`, `dcy=y−cy` — now reusable) plus
    a private `_pv_nine: array<f32,9>` staging the evolved nine, and a
    new `_per_vertex_field_fill()` that loops `j in 0..24, i in 0..32`,
    calls `_per_vertex_run(fx,fy)`, computes the same first-order flow
    into `warp_field[(j*32+i)*2]`/`+1`. `cs_main` now stores the 44 Q
    slots, calls `_per_vertex_run(0.5,0.5)` + restores the nine into
    `q_vars[32..40]`, then calls `_per_vertex_field_fill()` — so the
    single per-frame dispatch produces both the Q block and the field.
  - GPU geometry kernel: `geom_consts` doc now reserves `[49]` as the
    field-validity flag and `[64..1600)` as the field (1536 floats,
    32×24×2). `motion_vectors_exec` reads the same bilinear path as the
    CPU: when `geom_consts[49] >= 0.5` it loads the four surrounding
    nodes, lerps `du/dv` in both axes; otherwise the analytic
    `dx+(fx−cxp)*(zoom−1)…` stands in. Node layout and clamping match
    `sample_warp_field` bit-for-bit.
  - Host wiring: the geometry consts storage buffer grows `64 → 1600`
    floats and is now CREATED once and SHARED — the per-frame module
    aliases its tail as binding 35 at byte offset 256 (= float 64) so
    `warp_field[0]` maps to `consts[64]`. `MilkDropEffect` detects
    `wgsl.contains("@binding(35)")` into `per_frame_writes_warp_field`;
    per-frame BGL/BG add binding 35 at that offset only when present
    (geometry stage stays at the 8-storage-buffer default limit by
    keeping the field out of its layout). Update order: per-frame
    dispatch (fills field) → geometry dispatch (samples it) in one
    submission. Dual mode uploads the CPU-built field + sets `consts[49]=1`
    and `queue.write_buffer(consts, 256, field)`; flip mode keeps the
    GPU-computed field (`consts[49]=1`, region NOT overwritten); no
    per-vertex program → flag 0 and kernel uses the analytic fallback.
  - Gates: both golden fixtures now exercise per-vertex-VARYING fields —
    the P1 per-frame golden carries `warp/zoom/dx` equations that make
    the per-vertex flow diverge from the center value, and the geometry
    golden's motion-vector vertices assert bilinear field sampling; CPU
    ≡ GPU ≤1e-4 / ≤1e-3 on hardware. Full l-viz + t-viz suites green.
- **D-02(A) fragment warp field sampling landed (2026-08-27):** the
  analytic `q_vars` warp in `hlsl-to-wgsl` is now mesh-equivalent when a
  per_vertex program is present. The fragment warp shader declares
  `geom_consts: array<f32>` @31 (same 1600-float buffer bound to the
  fragment warp/composite BGL) and, when `geom_consts[49] >= 0.5`,
  bilinearly samples the 32x24 `warp_field` at `uv` (`31.0/23.0`,
  `floor`-gated, two-lerp) to obtain `flow` and computes
  `uv = uv - flow` plus uniform `warp`/`sx`/`sy` post-steps — the
  inverse of the field's forward flow — otherwise it falls back to the
  analytic `q_vars[34..40]` path. Host: `BINDING_GEOM_CONSTS=31` added
  to `create_base_layout_entries(has_milkdrop)` (`FRAGMENT|COMPUTE`,
  `read_only`) and to both MilkDrop warp/composite BGs
  (  `bind_group::recreate_bind_groups_milkdrop`); `MilkDropEffect` owns
  `geom_consts_buffer: Option<wgpu::Buffer>` (1600 floats, `STORAGE`) and
  shares it with the per-frame alias @35 (offset 256) and the geometry
  compute BGL. `hlsl-to-wgsl/src/contract.rs` exports the new bindings;
  `hlsl-to-wgsl/src/codegen.rs` emits the fragment-stage field sampling.
- **Deep-expression loop/while hoisting landed (2026-08-27):** the last
  `call()`-position degradation is closed — both renderer families
  (`vars.*` and `q_vars` local) now hoist `loop`/`while` nested deep
  inside arithmetic expressions (`x + loop(3, a=a+1)*2`, `y = sin(loop(...))`)
  to a preceding `var _hoist_N: f32 = 0.0;` + real bounded WGSL loop
  (`render_loop_call_*` with sink `_hoist_N`) that stores its final tail
  value, and the original call site is replaced with `_hoist_N`. Helpers
  `hoist_deep_loops_*`/`expr_hoisted_*` walk `Binary`/`Unary`/`Assign`/
  `Block`/`MegabufWrite` trees (skipping `if`/`exec` branches where
  statement-level lowering already applies) and `var_ref` now returns
  `_hoist_N` directly for the hoisted temp (not `vars._hoist_N`). Patches
  `render_assign_stmt*`, `render_branch_body*`, `render_discard_*`,
  `render_stmt_list*`, and store tails so the hoisted loop is emitted
  before the statement that uses it; iteration parity (cap 500k,
  truncation, one-pass degradation for non-finite/negative counts, `while`
  `>0` truthiness, `rand()` single-evaluation via temp) is preserved.
  Deviation notes in `codegen.rs:19` updated; `codegen_unit` now asserts
  deep-arithmetic hoisting (`y = 1 + loop(3, x=x+1)` → `var _hoist_*` +
  `loop { ... }` + `vars.y = (1.0 + _hoist_*)`).
- **GPU path promotion to default (2026-08-27):** the `T_VIZ_GPU_PER_FRAME`
  gate is removed — `MilkDropEffect::gpu_per_frame_enabled()` now returns
  `true` by default and `0`/`false`/`off` is the opt-out for
  diagnostics/tests (`t-viz/tests/milkdrop_p1_gate.rs` updated to
  `set_var("T_VIZ_GPU_PER_FRAME","0")` for the `inactive_when_flag_off`
  case). `g-viz` re-lifted via `patch = { path = "../l-viz/crates/l-viz"
  }` and `cargo check --workspace` clean for `l-viz`/`t-viz`/`g-viz`.
  Host wiring comments in `t-viz/src/vis/milkdrop_effect.rs:135` /
  `src/shaders/loader.rs:641` updated to “default post 2026-08-27”.
  `t-viz/AGENTS.md:96` env-var table updated.

## 3. Part A — Input Uniforms (`Uniforms`)

One `repr(C)` block. Field order and byte offsets are frozen (std140, 16-byte
aligned). Hosts write it; frontends read it. A single block serves
MilkDrop, ISF and Shadertoy — unused fields are simply left zero.

| Offset | Size | WGSL type / name | Origin |
|-------:|-----:|------------------|--------|
| 0      | 4    | `bass: f32`        | FFT |
| 4      | 4    | `mid: f32`         | FFT |
| 8      | 4    | `treble: f32`      | FFT |
| 12     | 4    | `total_energy: f32`| FFT |
| 16     | 4    | `spectral_flux: f32`| FFT |
| 20     | 4    | `beat: u32`        | beat detector |
| 24     | 4    | `time: f32`        | clock |
| 28     | 4    | `delta_time: f32`  | clock |
| 32     | 8    | `resolution: vec2f`| viewport |
| 40     | 4    | `bass_att: f32`    | FFT (attack) |
| 44     | 4    | `mid_att: f32`     | FFT |
| 48     | 4    | `treble_att: f32`  | FFT |
| 52     | 4    | `total_energy_att: f32` | FFT |
| 56     | 4    | `i_audio_level_l: f32` | ISF/Shadertoy |
| 60     | 4    | `i_audio_level_r: f32` | ISF/Shadertoy |
| 64     | 4    | `i_audio: f32`     | MilkDrop `vol` |
| 68     | 4    | `i_date_year: f32` | ISF/Shadertoy |
| 72     | 4    | `i_date_month: f32`| ISF/Shadertoy |
| 76     | 4    | `i_date_day: f32`  | ISF/Shadertoy |
| 80     | 4    | `i_date_seconds: f32` | ISF/Shadertoy |
| 84     | 4    | `progress: f32`   | clock (preset timeline, 0..1) |
| 88     | 4    | `frame: u32`      | clock (frames since preset start) |
| 96     | 160  | `i_channel_resolution: array<vec4f,10>` | host-provided |
| 256    | 16   | `i_mouse: vec4f`   | ISF/Shadertoy |
| 272    | 4    | `i_mouse_button: u32` | ISF/Shadertoy |
| 276    | 4    | `i_sample_rate: f32` | ISF/Shadertoy |
| 288    | 16   | `rand_frame: vec4f` | per-frame RNG seed |
| 304    | —    | total (multiple of 16) | |

> Offsets 92–96 are alignment padding (`_ichan_pad: [u8;4]` in t-viz) so
> `i_channel_resolution` starts at a 16-byte boundary. The 2026-08-26
> **timeline amendment** assigned the former padding at 84–92:
> `progress` (preset-timeline ramp, clamped to 1.0) and `frame` (frames
> since preset start, 1-based). Total size and every other frozen offset
> are unchanged; frontends that don't consume timeline values may keep
> treating 84–96 as padding.

> **Warp-field amendment (2026-08-26, D-02(A)):** binding 35 is an
> OPTIONAL per-frame-stage alias of the geometry consts buffer (binding
> 31, 1600 floats) at byte offset 256 — the per-frame module writes the
> 32x24x2 warp displacement field there when the preset has a per_vertex
> program; the geometry kernel *and* the fragment warp shader both read
> the same region through `geom_consts[64..1600)` with validity flag
> `geom_consts[49]`. The fragment warp bilinearly samples the field at
> `uv` (`31.0/23.0` scale, `floor`-gated, two-lerp) and computes
> `uv -= flow` (plus uniform `warp`/`sx`/`sy` post-steps); when the flag
> is 0 it falls back to the analytic `q_vars` warp. This keeps the
> geometry stage at 8 storage buffers and makes the fragment warp
> mesh-equivalent for per-vertex-varying fields.

Frontends that need implicit scalar/vector inputs MilkDrop exposes beyond these
fields (e.g. per-frame `rot_s*`/`rot_d*`, `texsize_noise_*`) read them from the
declared storage in Part C or compute them from `time`/`resolution` in the
preamble (as t-viz's preamble already does via macros).

## 4. Part B — Binding layout (frozen)

Single bind group for one render target. Indexes are global constants
(canonical form of t-viz `src/renderer/bindings.rs`):

| Binding | Kind | Resource |
|--------:|------|----------|
| 0       | uniform      | `Uniforms` (Part A) |
| 1       | storage (rw) | FFT bins `array<f32,512>` |
| 2       | uniform (opt)| ISF per-effect uniforms |
| 3       | texture_2d   | feedback / main render target |
| 4..23   | channels     | iChannel `n`: texture at `4+2n`, sampler at `5+2n` (10 channels) |
| 24      | sampler      | shared global filtering sampler |
| 25      | storage (rw) | MilkDrop Q: `q1..q32` + `dx,dy,cx,cy,sx,sy,warp,zoom,rot` (D-02/D-03 block) |
| 26      | uniform      | composite hue tint `vec4f` |

> **Amendment (Shadertoy media phase):** channel binding *indices* stay
> frozen, but a channel's **view dimension follows the preset's JSON input
> type**: `"texture"` → `texture_2d<f32>` (default), `"cubemap"` →
> `texture_cube<f32>` (vec3 direction sampling), `"volume"` →
> `texture_3d<f32>` (vec3 position sampling). Hosts derive the per-channel
> dimension from the union of every pass's declarations for that channel;
> conflicting declarations degrade to D2. Frontends emit matching WGSL
> declaration types via `GlslConfig::channel_kinds`.

> **Amendment (GPU compute extensions, §2.1, D-02(A)):** bindings 0–26 stay
> frozen for the fragment stages, with **31 `geom_consts: array<f32,1600>`**
> now also visible to the fragment warp stage for D-02(A) field sampling
> (flag at `[49]`, field at `[64..1600)`); the flag-gated compute path
> extends the same group with **27 `megabuf: array<f32, MEGABUF_SLOTS>`** (per-instance),
> **28 `gmegabuf: array<f32, GMEGABUF_TOTAL_SLOTS>`** (global; `1,048,576`
> `MEGABUF_SLOTS` + `100` `REG_SLOTS` for `reg00..reg99` = `1,048,676` floats,
> sized from `nseel2::GMEGABUF_TOTAL_SLOTS`), **29 vertex stream
> `array<f32>` (8 floats/vertex `[x,y,r,g,b,a,u,v]`, `VERTEX|STORAGE`,
> shared with the draw buffer)**, **30 draw plan `array<u32>`**,
> **31 dynamic consts `array<f32,1600>`** (`[0..2)` aspect, `[2]` fwavescale,
> `[3..5)` resolution, `[5..7)` inv_aspect, `[8..16)` t-vars, `[16..40)` builtin-wave block,
> `[40..49)` motion-vector block, `[49]` warp-field valid flag,
> `[64..1600)` warp displacement field `32×24×2`), **32 `shape_state /
> wave_state`**, **33 `wave_data: array<f32,12288>`** (`[0..2048)` host-uploaded
> audio `[bins_l][bins_r][wave_l][wave_r]`, `[2048..10752)` compute scratch
> space for custom-wave and builtin-wave smoothing arrays — expanded from 2048
> on 2026-11-26 to eliminate per-thread local-memory VRAM blowup on NVIDIA GPUs),
> **34 `frame_state`** (persistent user vars, only
> when needed), and **35 `warp_field` alias** (per-frame stage alias of
> binding 31 at byte offset 256, i.e. `consts[64]`; see warp-field
> amendment above). Geometry-stage modules keep ≤8 storage buffers by
> sharing binding 31/35 and by appending wave state after shape state in
> binding 32. Hosts size megabuf from `MEGABUF_SLOTS` / `GMEGABUF_TOTAL_SLOTS`
> and `wave_data` to `12288 * 4` bytes on both sides.

Channel mapping (MilkDrop, mirrors t-viz preamble):
- `sampler_main` / feedback → binding 3 (+ 24 sampler)
- noise LQ/MQ/HQ → iChannel1/2/3 (bindings 6/7, 8/9, 10/11)
- noise volume atlas → iChannel4 (12/13)
- texpack texture → iChannel9 (22/23)

Channel mapping (ISF/Shadertoy): iChannelN → binding 4+2n, with the audio
texture as `iChannel0` (4/5).

## 5. Part C — Effect / pass-graph contract

For each transpiled preset, the frontend emits a serializable description:

```
Effect {
  passes: [ Pass ]
}
Pass {
  name: String              // stable id, e.g. "warp", "composite", "per_frame"
  stage: Compute | Fragment
  entry: String             // WGSL entry point
  wgsl: String              // naga-valid WGSL targeting the fixed bindings
  target: Option<String>    // render target name; None = final output
  inputs: [ NodeInput ]     // resolved texture/buffer names
}
```

- **Fragment passes** (warp, composite) are fullscreen/grid passes reading the
  bindings in Part B and writing `ret` → target.
- **Compute passes** (future per-frame/per-vertex/wave/shape codegen) read the
  same bindings and write mesh/Q buffers that fragment passes consume.

Host renderer builds pipelines and bind groups directly from this schema — the
renderer does not special-case source format.

## 6. Vertical-slice scope (first integration)

Goal: prove the frozen contract end-to-end in t-viz with the least surface.

- **In:** webgpu-milk as a workspace dependency in t-viz. Transpile a curated
  subset of presets whose every block is `e2e_ok` and which use **only**
  `per_frame + warp + composite` (no custom waves/shapes). webgpu-milk emits
  warp + composite **fragment** WGSL against Part A/B bindings; the existing
  CPU MathEngine keeps supplying Q-uniforms, decay, mesh and geometry.
- **Out (later slices):** custom waves/shapes codegen, per-frame→compute
  migration, ISF/Shadertoy annexation.
- **Success criteria:**
  1. `test_milk_presets_compilation` still green (no regression on existing
     path).
  2. New test: subset presets transpile via webgpu-milk → naga-valid WGSL
     matching bindings 0/1/3/24/25.
  3. A preset runs in t-viz with webgpu-milk warp/composite replacing the
     rewriter path, visually matching the rewriter path on a golden-diff.

## 7. Confirmed decisions

1. **Unification strategy:** contract-targeted emission — frontends (webgpu-milk)
   emit WGSL against the fixed host bindings; the t-viz renderer is unchanged.
   A data-driven renderer rewrite remains a future option, enabled by keeping the
   contract (Part C) serializable.
2. **Binding indices:** adopt t-viz's exact numbers (0 uniform, 1 FFT storage,
   2 ISF, 3 feedback, 4–23 channels, 24 sampler, 25 MilkDrop Q, 26 hue) — zero
   renderer churn.
3. **Vertical-slice merge gate:** compile + run first (naga-valid WGSL, no
   regression on the 1516-preset t-viz gate, runs in t-viz), with visual parity
   vs the rewriter tracked as a fast follow-up.

## 8. CPU MathEngine retirement — outstanding actions (2026-08-27)

GPU path is now default and has **0** equation-level deviations (D-02(A)
pixel-warp via `warp_field`, deep `loop`/`while` hoisting, `READONLY`
`time`/`bass`/`frame` etc. for `wave`/`shape` — see `l-viz`
`7caec92`). Status as of 2026-08-30:

1. **Corpus soak (default-on): DONE.** Full-pack GPU soak in `t-viz`
   (`test_milkdrop_pack_full_validation`): **9,802/9,802 compiled +
   rendered, 0 failures** (post-parse-sweep corpus, 2026-08-30). Golden
   gates (`milkdrop_geometry_golden` + `milkdrop_gpu_per_frame`,
   `milkdrop_p1_gate`, `milkdrop_pack_init_gate`) green on hardware.

2. **Fallback-only flip hardening: DATA COLLECTED, policy decided.**
   Census (`l-viz` example `flip_census`, 2026-08-30) over the 9,802-pack:
   dual-path population **2,181 (22%)** — 1,068 structure-mutating
   (`sides`/`border_a`/`thickoutline`/`textured`/`samples` assigned at
   runtime) + 12 fshader-gated + 1,101 uncovered custom-generator slots;
   94 no-geometry-WGSL; 7,527 flip-capable. Policy: **keep the CPU
   geometry fallback as a runtime path** (warn + CPU, no skip) — the
   population is far too large to surface as errors, and the flip's
   structure-synthesizer would need runtime-structure kernel support
   (dynamic draw-plan emission) to close the gap. The CPU engine stays a
   RUNTIME dependency until that kernel work lands.

3. **Metrics & perf:** `wgpu` `dispatchWorkgroups(1)` per pass is cheap,
   but `warp_field` `32×24` field fill (`_per_vertex_field_fill`) + two
   geometry `8`-float vertex writes add per-frame cost — profile on
   low-end Vulkan/Metal vs CPU `generate_warp_mesh` + `evaluate_shapes`.
   Opportunistic; no soak frame-time signal yet.

4. **Code removal: PARTIAL (2026-08-30).** The `T_VIZ_GPU_PER_FRAME`
   env-var gate is retired entirely — `MilkDropEffect::gpu_per_frame_enabled()`
   deleted, both pipeline-creation sites unconditional, the flag-off P1
   test removed (the env-var mutation class was the flake source fixed in
   t-viz `825ea5dd`), `t-viz/tests/milkdrop_geometry_golden.rs` flag line
   removed, g-viz re-lifted. What remains and WHY: `MathEngine` in
   `MilkDropEffect::update` provides (a) host-side params read on BOTH
   paths (`fdecay`, border `ob_*`/`ib_*`, wave-mode/alpha params,
   fftattack/decay), (b) dual-path geometry for the 2,181-preset census
   bucket, (c) the parity oracle role. `milkdrop-engine` therefore stays a
   runtime dependency until the host-params are GPU-resolvable and the
   structure-mutation kernel work (item 2) shrinks the dual-path bucket.

Decision: keep CPU as `fallback + test oracle` — the §8.4 dev-dependency
extraction is gated on item 2's kernel work, not on soak (done).

## 9. Whole-Corpus Validation Pass & Failure Classification (2026-08-30)

In preparation for migrating presets to an isolated curated pack repository, a comprehensive 9,802-preset validation test was executed across the full corpus in `t-viz` (`tests/milkdrop_fixtures.rs`) with GPU pipeline compilation, uniform update, and multi-pass render validation compared directly against `l-viz` reporting (`l-viz/target/release/milk-report.json`).

### 9.1 Corpus Metrics

```
Total presets scanned:                       9,802
--------------------------------------------------
Compiled & rendered in t-viz:                9,346  (95.35% with UTF-8 fix)
Failed in l-viz report (e2e_ok false):         466  ( 4.75%)
Failed in t-viz (pre-UTF-8 fix):               471  ( 4.81%)
Failed in both l-viz & t-viz:                  408
Failed in l-viz only (CPU fallback pass):       58
Failed in t-viz only (hidden errors):           63  (15 UTF-8 fixed, 48 scope/helper pending)
```

### 9.2 Identified Failure Buckets

1. **CPU MathEngine Graceful Fallback (58 presets):**
   - **Mechanism:** In `l-viz`, `e2e_ok` enforces that 100% of blocks (per-frame compute module, shapes, waves, warp, composite) compile and validate with Naga. In `t-viz`, when per-frame equations fail to lower to compute WGSL, the system logs a fallback warning and routes math evaluation through the CPU `MathEngine`, allowing the Warp and Composite fragment passes to render successfully.
   - **Disposition:** Held in `l-viz/shaders/milkdrop/debugging/` (the full
     514-preset known-failing corpus now lives there) for testing during CPU
     math engine retirement, and excluded from the standalone curated pack.
     Promotions follow `p-viz-preset-pack/validation/README.md`.

2. **Non-UTF-8 Legacy Character Encoding (15 presets) — RESOLVED:**
   - **Mechanism:** Legacy `.milk` presets containing Latin-1 / non-UTF-8 byte sequences (e.g. copyright symbols, accents in preset names `LuxXx`, `geite'`) caused `std::fs::read_to_string` to error. Additionally, multi-byte UTF-8 replacement characters (`\xEF\xBF\xBD`) caused byte-stepping (`i += 1`) in `milkdrop-engine/src/math_expr.rs` to split character boundaries.
   - **Resolution:** Updated file loaders in `t-viz`, `g-viz`, and `l-viz` (`read_shader_source`, `parse_milk_file`, `read_zip_entry`) to use `fs::read` with `String::from_utf8_lossy`, and updated `preprocess_legacy_arrays` in `math_expr.rs` to step by UTF-8 character lengths (`ch.len_utf8()`). All 15 presets verified passing on GPU render passes.

3. **Helper Function Variable Scope in Render Contract (48 presets) — OUTSTANDING:**
   - **Mechanism:** Community presets often author HLSL helper functions before `shader_body` that access dynamic preset variables assigned in the shader body (e.g. `res`, `res2`, `sunpos`, `hordist`, `dist`, `struc`, `ffac`, `change`, `sustain`).
   - **Root Cause:** In `l-viz-cli` standalone compute mode, shader variables are emitted as module-level `var<private>`. However, in contract mode (`transpile_contract`), `shader_body` statements are emitted inside `@fragment fn fs_main(...)` as local `var`s. Because helper functions are emitted ahead of `fs_main`, they cannot see variables scoped locally to `fs_main`, resulting in Naga/WGPU validation errors (`Shader parsing error: no definition in scope for identifier: <var>`).
   - **Disposition:** Moved all 48 affected `.milk` files from `l-viz/shaders/milkdrop/full-shader-suite` into `l-viz/shaders/milkdrop/debugging/` (total 514 non-working presets in debugging, 9,288 clean — the clean set now lives in the curated `p-viz-preset-pack/milkdrop`).
   - **Resolution (2026-08-30, §9.5):** the AST variable-hoisting pass landed
     in `crates/hlsl-to-wgsl/src/codegen.rs` (helper-referenced body
     declarations hoisted to module `var<private>`) together with scope-aware
     declaration emission in `emit_stmt`. Regression gate:
     `crates/hlsl-to-wgsl/tests/helper_scope_regression.rs` (distilled repro +
     the mandelbox fixture). 35 presets promoted to the pack in the first
     promotion wave.

### 9.4 Preset-pack migration (2026-08-30)

The curated corpus now lives in the standalone **`p-viz-preset-pack`**
repository; the sibling repos reference it as a sibling checkout.

- **Pack contents:** `milkdrop/` 9,323 presets (100% `e2e_ok`), `isf/` 322
  zip archives, `shadertoy/` 321 zip archives. `validation/manifest.sha256`
  pins every file; committed `l-viz-cli` baselines cover all three formats
  (`milkdrop-`, `isf-`, `shadertoy-baseline.json` + the debugging baseline;
  schema + promote-from-debugging diff policy in `validation/README.md`).
  The `l-viz-cli` batch commands read the pack's zip archives directly
  (first matching `.fs`/`.json` entry, mirroring the hosts' zip loaders).
- **l-viz:** `shaders/` is reduced to the hermetic regression fixtures —
  `shaders/{milkdrop,isf,shadertoy}/test-shaders` (47/54/24 files) +
  `shaders/milkdrop/debugging/` (514 known-failing presets). The
  `full-shader-suite` corpora are deleted from this repo. The 10 named ISF
  presets of `test_10_shaders.rs` were extracted into
  `shaders/isf/test-shaders/`, restoring workspace test compilation.
- **t-viz:** `presets/` (10,446 files) removed from the repository. The
  corpus tests (`test_milkdrop_pack_full_validation`, `shadertoy_corpus`,
  `isf_render_10`, `isf_transitions`, `test_orientation_and_heartz`) load from
  `../p-viz-preset-pack/` and skip gracefully when the pack is not checked
  out. The corpus test reads the pack's committed baseline instead of
  `../l-viz/target/release/milk-report.json`, so any pack regression shows as
  a hidden error.
- **Promotion loop:** fix lands in l-viz fixture-first → preset passes the
  CLI report → move `debugging/` → pack → shrink the debugging baseline.

### 9.5 Helper-scope hoisting + scope-aware declarations landed (2026-08-30)

Two codegen bugs in `hlsl-to-wgsl` were the root cause of the §9.2.3 bucket
(and, via the scope bug, of standalone-mode failures too):

1. **Helper-referenced body declarations (§9.2.3 mechanism):** community
   presets declare module-level `float`/`static const` state (often seeded
   from q-vars) that the AST folds into the shader body; helpers are emitted
   ahead of `fs_main` and cannot see its locals. Fix: `render_contract_wgsl`
   now intersects `analyse`'s `helper_referenced` set with the body
   declarations (`collect_body_decls`, hoisted to module scope alongside the
   legacy path) and emits each as module `var<private>` with a zero
   initializer; the body's declaration statement becomes an assignment at its
   original position, preserving HLSL execution order.
2. **Scope-flat `declared` tracking:** `emit_stmt` turned a re-declaration of
   an already-declared name into an assignment — wrong when the
   re-declaration lives in a sibling scope (per-block `float3 ret7 = ret;`
   accumulators inside `if`/`else` branches), producing
   `no definition in scope for identifier: ret7` in both contract and
   standalone modes. Fix: every emitted WGSL scope (if/else branches, while /
   for / do-while bodies, braced blocks) now snapshot-restores `declared`, so
   branch-local declarations emit fresh `var`s (WGSL shadowing) instead of
   leaking.

Verification: `helper_scope_regression.rs` (4 tests incl. the mandelbox
fixture `tests/fixtures/mandelbox_helper_scope.milk`); contract sweep over
`shaders/milkdrop/debugging` went 48 → **104** naga-valid presets; full
l-viz workspace suite green; standalone report over the pack still
9,288/9,288; t-viz golden gates (per-frame Q ≤1e-4, geometry ≤1e-3, P1 flip)
green on hardware. First promotion wave: **35** presets (pass CLI report +
contract) moved `debugging/` → `p-viz-preset-pack/milkdrop` (pack now
9,323; debugging 479); baselines + manifest regenerated. The remaining 69
contract-valid presets fail standalone stages (per-frame compute emission or
HLSL parse) and stay in debugging; the 410-parse-error bucket is the next
fidelity work stream.

**Amendment (corpus soak, 2026-08-30):** the §8.1 default-on soak over the
full 9,323-preset pack surfaced a regression in the hoisting pass: a body
declaration named like a q-var (`float zoom`) that a helper references was
hoisted to a SECOND module-scope declaration next to the existing q-var copy
(`redefinition of \`zoom\``), failing effect init in t-viz for 15 pack
presets (flexi/gwadeloag/Zylot/fishbrain families — all hidden errors, i.e.
l-viz standalone green). Fix: the hoister skips names that already have a
module-scope declaration (q-vars, uniforms, computed, fallbacks, rad/ang,
uv/uv_orig) — helpers read the existing module copy (for q-var names that is
the correct per-frame value from `q_vars`), the body's declaration stays a
local that shadows it. Fixture added
(`contract_mode_hoist_does_not_collide_with_qvar_module_decls`); regression
gate on the host side: `t-viz/tests/milkdrop_pack_init_gate.rs` (the 15
named presets compile/init/update/render on hardware). All 15 verified
naga-valid via `l-viz-cli contract` and green through the t-viz init gate;
debugging sweep 72/479 contract-valid (unchanged modulo the promotion wave).


### 9.6 Matrix lowering fixes + second promotion wave (2026-08-30)

Two further codegen bugs in `hlsl-to-wgsl` were swept from the debugging
corpus:

1. **Matrix × scalar mul (the `ofs` family, 60 presets):** HLSL `mat * s` is
   element-wise and keeps the matrix type. `tbinary`'s Mul coerced the scalar
   to a vector, turning `float2x2(...) * 4` into a mat-vec product (-> vec2)
   and breaking module-level matrix declarations
   (`the type of \`ofs\` is expected to be mat2x2<f32>, but got vec2<f32>`).
   Fix: Mul returns the matrix shape when one operand is a matrix and the
   other is a SCALAR (both orders); only a vector operand is a mat-vec
   product.
2. **Matrix-typed contract fallbacks (the `sub-access` family, 9+ presets):**
   `shape_ty`'s catch-all emitted non-contract matrix inputs (`rot_s*` /
   `rot_d*` / …, Shape::M4) as scalar f32, so indexed access (`rot_d1[1].x`)
   failed with `Invalid sub-access into type [0]`. Fix: `shape_ty` gained the
   matrix arms and fallbacks emit `shape_zero` initializers (zero-column
   matrix constructors) instead of `f32(0.0)`.

Fixtures: `matrix_scalar_mul_keeps_matrix_shape` +
`contract_mode_matrix_inputs_emit_typed_fallbacks` in
`helper_scope_regression.rs` (7 tests). Contract sweeps over `debugging/`:
48 → 104 (§9.5) → **141** contract-valid. Promotion waves (standalone
`e2e_ok` + contract naga-valid): 35 (§9.5), then **73** (the ofs fix also
unblocked 59 standalone paths). Pack now **9,396** MilkDrop (9,396/9,396
e2e_ok, 65,031 blocks naga-valid; total 10,039 incl. ISF/Shadertoy),
debugging 406 — by construction every standalone-passing preset is promoted,
so the remaining classes are: 68 contract-valid but standalone-failing
(per-frame compute emission, nseel2-to-wgsl work per §9.2.1), ~338 HLSL
parse errors, and 3 deeper naga validate errors (next sessions). t-viz
golden gates (per-frame Q, geometry, P1, pack init gate) green on hardware
throughout — the Mul shape change feeds the contract path.

### 9.7 Join comment-break, args semi-runs, per-statement tolerance (2026-08-30)

The per-frame-emission bucket (§9.2.1, 55 presets failing standalone
`per_frame`/wave/shape compute emission) traced to two parser-layer bugs plus
one deliberate parity change:

1. **`join_sources` glued fragments onto `//` comment lines
   (`milk-parser`):** the continuation heuristic fires whenever the whole
   accumulated text has open parens — which is ALWAYS true inside an open
   `loop (` — so a fragment following `per_frame_N=...; //lok. MAX` was glued
   onto the comment line and lexed away (`//lok. MAXloop (num_res,` — the
   loop opener vanished, its closer later read as a stray `)`). Fix: a
   trailing `//` comment always ends the logical line; the next fragment
   starts a new line. Fixture: `join_does_not_glue_onto_comment_lines`.
2. **Semi-runs in call arguments (`nseel2`):** `arg()` tolerated one trailing
   `;` but community presets emit runs (`if (cond, stmts;;, 0)`,
   `loop (n, x = x + 1;; y = x * 2;;)`). Fix: `arg()` eats semi-runs exactly
   like `program()`. Fixture: `tolerates_semicolon_runs_in_call_arguments`.
3. **Per-statement fault tolerance in the emitters (`nseel2::parse_block_tolerant`):**
   the CPU engine has always parsed equations independently and dropped
   malformed ones (`parse_program_block`); the WGSL emitter paths parsed the
   joined block STRICTLY, so one malformed community equation
   (`0 = 0.01*rand(100)`, `blank;; * (fastpace)`, `0.99l`) poisoned the whole
   block. All emitter parse sites (pipeline blocks, contract per-pixel,
   per-frame/per-vertex composition, shape/wave program composition, the
   `program_assigns_any` fshader guard) now use `parse_block_tolerant` —
   statements that fail to parse are dropped, the rest of the block emits.
   `program_assigns_any` checks assignments on the SURVIVING program (a
   dropped `fshader = ` cannot write the uniform, so the fallback-only flip
   stays enabled).

Sweeps over `debugging/`: 48 → 104 (§9.5) → 141 (§9.6) → **~209
contract-valid**; promotion waves: 35 + 73 + **71** (this batch — all 55
per-frame-emission presets cleared the standalone gate plus 16 matrix-era
contract-valids). Pack now **9,467** MilkDrop (9,467/9,467 e2e_ok, 65,815
blocks naga-valid; total 10,110), debugging 335 (332 HLSL parse errors + 3
deeper naga validate errors — the parse-error families are the last big
bucket). l-viz workspace (48 suites incl. 3 new nseel2/parser fixtures + 1
milk-parser fixture), fmt, clippy green; pack standalone report unchanged
9,467/9,467; t-viz golden gates + pack init gate green on hardware.

### 9.8 Parse-error sweep complete — full corpus 100% (2026-08-30)

The 332 remaining HLSL parse failures decomposed into seven frontend gaps,
all fixed in `hlsl-frontend` / `hlsl-to-wgsl`:

1. **Trailing-dot float literals** (`0.`, `7.` — the single biggest family,
   ~100 presets): the lexer refused a dot without following digits, so
   `*0.+1.075` lexed as member-access on an integer ("expected field").
   `N.` is now a float literal.
2. **Brace initializer lists** (~60): `float2x2 rot = { cos(q9), sin(q9),
   -sin(q9), cos(q9) };` desugars to the type's constructor call, reusing the
   emitter's established column-major path.
3. **Chained declaration-assignments** (~40): `float2 ruv = uv = expr;` —
   desugared via a parse-level pending-statement queue (`t1 = e; t2 = t1;`
   … — the value evaluates exactly once, `rand()`-safe).
4. **Fixed-size array declarators** (~25): `const float4 samples[4] = { … };`
   and `float3 inp[5];` — the codegen gained an array-element shape registry
   (`env.array_elem`), `array<T, N>` declaration emission with flat-scalar
   grouping into element vectors, and indexed lvalue/rvalue access
   (`samples[i32(i)]`).
5. **Matrix ± scalar and matrix ÷ scalar** (~7): WGSL has no `mat ± s` —
   expanded per column (`mat2x2<f32>((rot)[0] - s, (rot)[1] - s)`); unary
   minus on any matrix lowers to `mat * -1.0`; matrix→scalar coercion
   truncates to `[0][0]` (fxc behaviour, `ret.x -= rot_f3;`).
6. **Over-wide vector constructors** (`vec2f(v2, v2)`): constructor args are
   budget-flattened/truncated to the target width.
7. **Assignment expressions in call arguments / if-conditions**
   (`lerp(a, tmp = b, c)`, `if (l1 = length(uv))`) and **comma-chained
   assignment statements** (`x = uv.x, y = uv.y;`) — hoisted/split at parse
   level; a duplicated `shader_body` marker is skipped.

Result: `l-viz-cli contract` is naga-valid for **335/335** remaining presets
and the standalone report passes for all of them. The entire known corpus is
now compatible: **pack 9,802/9,802 MilkDrop e2e_ok (68,257 blocks
naga-valid; 10,445 presets total with ISF/Shadertoy)**. The
`l-viz/shaders/milkdrop/debugging/` corpus is empty and removed; the
promotion waves totalled 35 + 73 + 71 + 335. The remaining known issues are
GPU-render soak verification of the newly promoted presets (§8.1) and the
CPU MathEngine retirement path (§8.2–8.4).

## 10. Session handoff — visual-parity class & next steps (2026-08-30)

Wrap-up status after the pack migration, parse sweep, and env-var retirement
(§9.4–9.8, §8):

- **CPU-side gates:** pack 9,802/9,802 standalone `e2e_ok`; contract
  naga-valid 335/335 at final wave. `debugging/` corpus empty and removed.
- **GPU soak (8.1):** `t-viz` `test_milkdrop_pack_full_validation` —
  **9,802/9,802 compiled + rendered, 0 failures**. Golden gates (per-frame Q
  ≤1e-4, geometry ≤1e-3, P1 flip, pack init) green on hardware.
- **Env-var gate retired** (t-viz `8c96e3cd`, g-viz `5260f2c`); §8 status
  updated (8.2 policy: CPU geometry fallback stays a runtime path; census
  via the `flip_census` example).

### 10.1 Known open class — visual parity (NOT yet gated)

All current gates verify *structural* correctness: parse → transpile →
naga-validate → pipeline compile → render submits without validation errors.
They do NOT verify that output is visually correct. Historical observations
flagged for review (pre-compute-shader era, believed carried forward from the
CPU MathEngine path):

1. **Presets rendering all-black or all-white** while expecting content.
2. **Static elements that should be animated** (parts of a shader frozen).

These compile and render fine, so they pass every current gate. Hypotheses
to triage (verify, don't assume):

- **Per-pixel megabuf stubs:** the per-pixel fragment module's `_mb_read` /
  `_gm_read` are zero-stubs (no buffer bindings declared in that stage) —
  presets reading megabuf state in per-pixel equations render with zeros.
  (`nseel2-to-wgsl` per-pixel prelude; see the per_pixel dump comments.)
- **Uncovered generator slots** (1,101 presets): enabled shape/wave slots
  with no composed program are CPU-only in dual mode — but any future
  flip-path regression here silently drops geometry.
- **rand() divergence: SUPERSEDED (see §11.1)** — RNG unified 2026-08-26
  (identical sequences CPU/GPU for identical seeds); not a parity class.
  (Original note preserved: CPU xorshift vs GPU PCG differed by design
  pre-unification.)
- **Static-structure flip bucket:** if the flip's synthesized plan
  mismatches the CPU draw list for a borderline preset, elements can
  freeze or vanish.
- **q-var re-seed semantics** (MilkDrop2 per-frame restart) and
  `progress`/`frame` wiring: presets assuming old `fract(time)` stand-ins
  may animate differently.

### 10.2 Next-session plan (priority order)

1. **MilkDrop visual classification gate:** port `t-viz
   tests/shadertoy_corpus.rs`'s `analyze_frame_pixels` / `FrameStats`
   machinery (avg/max brightness, pixel-delta over time, classification:
   black / static / flat-color) into the MilkDrop corpus test — catches the
   black/white/static class across all 9,802 presets on hardware, produces
   a quantified taxonomy in the same shape as §9.1's metrics.
2. **Triage the flagged bucket:** cross-reference classification output
   against the dual-path census (2,181) and the per-pixel megabuf-stub
   population; fixture-first fixes into l-viz.
3. **l-viz publish dry-run** (leaf-first `cargo publish --dry-run`);
   repository URL already fixed (`c1892fb`).
4. **g-viz fixture/test lift + CI** — against the final t-viz suite;
   scheduled GPU job runs the corpus test + the shadertoy
   render-and-classify test (now `#[ignore]`d, belongs in the soak job).
5. **§8.3 perf profile** — opportunistic; only on low-end-backend frame-time
   signal.

## 11. Session handoff — black-screen class diagnosed & fixed (2026-09-04/05)

User-testing flagged a sustained-black-screen class (notably
`MilkDrop2077.0009`) versus reference players (projectM `frontend-sdl-rust`
as the closest a/b match; `g-viz` as the GUI reference), plus white-shape and
missing-animation classes. The terminal-conversion layer was first exonerated
(`t-viz c1367bb7` — convert.rs simplification + length guard). Four real
defects were then found and fixed, in causal order:

1. **Megabuf capacity aliasing** (`l-viz d55a356`): `MEGABUF_SLOTS`
   16384 → **1,048,576**. The 2077-series beat detectors base state at
   `gmegabuf(100000+)` (`bd_dat0 = 100000`, tables to ~102880); under the 16k
   clamp every such index aliased into the tail slots, feeding garbage/NaN
   into q-vars — presets gating visuals on them (0009's donut alpha
   `above(q4, 1000-9000/fps) && above(q3, 1.26)`) never fired. WGSL preludes
   (per-frame AND geometry) now inject the constant for `array<f32, N>` and
   the `_mb_idx` clamp; host buffers already sized from it. Corpus census:
   pack megabuf indices reach ≥100k (larger literals in other presets are
   `decay` values, not bases). CPU/GPU parity holds — both sides share the
   one constant.
2. **Flip-mode draw plan missing its entry-count header**
   (`t-viz 957838a2`, `g-viz 74b48b5`): the fallback-only flip synthesizer
   never pushed the `plan[0] = 0` header, so `plan[0] += 1` mutated the FIRST
   ENTRY'S SLOT. The kernel then read `n_entries = plan[0]` (phantom entries)
   and every entry shifted by one u32 — the real slot's exec never ran and a
   disabled shape's baked junk was written over other generators' ranges.
   **This hit every flip-capable preset (7,527 at census time) except
   single-shape slot-0 fixtures, which align by positional luck — hence
   goldens staying green** (they build their own plans). Binding-30 readback
   post-fix: `[2, slot=3 base=0 count=300, slot=4 base=300 count=1023]`.
3. **Kernel debug leftover** (`l-viz 6ede4c5`): geometry `cs_main` wrote
   `geom_vertices[0..6] = 7.0` on every dispatch — poisoned the stream's
   first vertex whenever the first plan entry's base ≠ 0 (harmless for
   base-0 fixtures, which is why gates missed it).
4. **Fixed-generator consts staleness in flip mode**
   (`t-viz c0368b8d`, `g-viz 74b48b5`): per-frame writes to `wave_r/g/b/a/
   x/y`, the `wave_*` flag spellings, `modwavealpha*`, or any `mv_*` feed
   geom_consts `[16..49)` via the post-per-frame CPU-context upload — which
   flip mode skips (CPU evaluation skipped). Such presets rendered builtin
   waves / motion vectors with baked-default **white** colors and positions.
   The loader's flip-disable heuristic (previously `fshader` only) now covers
   the full set; **4,780/9,802 presets (49%)** have per-frame
   `wave_*`/`mv_*` writes. User-visible: `$$$ Royal Mashup 114-117` shapes/
   lines white → colored (the colored "central dot" was a custom shape,
   whose per-shape program colors always came from the kernel).

**Diagnostic infrastructure** (`t-viz 0dab3b3f`):
`tests/milkdrop_scale_blackframe.rs` drives the REAL `GpuRenderer` path for a
pack preset at t-viz `--scale` sizing (120×80 / 240×160 / 480×320) plus
1280×720, with beat-pulsing synthetic audio and per-frame readback
histograms. Includes: control presets (solid red / one blob / TWO blobs),
forced-donut and forced-q bisect variants, comp-binding probes
(GetPixel/GetBlur1-3 + mid-chain stages, with channel-dominance stats —
brightness-only probes are swap-blind and band-blind), and a stage dump
(final target, graph feedback A/B, blur1-3, binding-30 plan, binding-29
stream, draw-call list) with center-box and channel-dominance stats. Env
gates: `T_VIZ_PROBE`, `T_VIZ_DUMP_VARIANT` (green|greenr|control|two),
`T_VIZ_DUMP_WGSL`, `T_VIZ_FRAMES`. Blur textures gained `COPY_SRC`
(`init_blur`) so diagnostics can read them back.

**Verification:** both goldens (per-frame Q ≤1e-4, geometry ≤1e-3), eel
parity, P1 gate, fixtures, clippy, fmt green; V1b (colors provably inside
the composite's solarize window) renders **899/900 frames** through the full
chain; the unfixed full preset flashes **19/900 frames at 1280×720**.
User-testing confirmed the previously-black `$$$ Royal - Mashup X` family
now renders.

**Also clarified:** `per_frame_init` runs ONCE at engine construction (only
its Q snapshot re-seeds per frame — MilkDrop2-correct), so 0009's
`loop (200000, megabuf/gmegabuf zeroing)` is fine: under the 500k loop cap,
runs once, and genuinely zeroes real slots post-capacity-fix.

### 11.1 Resolution of §10.1 hypotheses

- **Static-structure flip bucket (plan mismatch): CONFIRMED — the dominant
  geometry-loss bug.** Fixed via the plan header (above). The
  1,101-uncovered-slots note stands (CPU-only generators in dual mode).
- **Per-pixel megabuf stubs: STILL OPEN** — the per-pixel fragment module's
  `_mb_read`/`_gm_read` remain zero-stubs (no buffer bindings in that
  stage); presets reading megabuf in per-pixel equations render zeros.
- **rand() divergence: superseded** — RNG unified 2026-08-26 (identical
  sequences CPU/GPU for identical seeds); not a parity class.
- **q-var re-seed / `progress`+`frame` wiring: verified correct** (MilkDrop2
  semantics; timeline amendment).
- **NEW this session: per-frame-assigned fixed-generator params** — resolved
  by the extended flip-disable guard (above).

### 11.2 Preset-behavior notes (0009 case study — not bugs)

- The donut's alpha is flash-gated (`q4` phase window ≈ `9000/fps` wide) and
  its colors are q1-sine driven; the composite solarize
  (`ret*(ret+0.5) − (2.6,2.3,2.8)` then `x(1−x)*4`) only passes a narrow
  band (needs green-dominant `ret.y − 0.57·ret.x` plus specific blues).
  Sustained black between brief flashes is the preset's own design; with
  q-parity restored, flash cadence now depends on q1's fps-coupled drift
  (`30/fps` factors) — real MilkDrop hits the window more often over
  minutes of drift.
- `radi = sqrt(q3)*0.5` with unbounded q3 (volume-ratio spikes) yields discs
  larger than the screen at random positions — "top of a circle poking up
  from the bottom" sightings are consistent with real behavior.

### 11.3 Next-session plan (priority order)

1. **Visual classification gate (§10.2.1, unchanged):** port
   `analyze_frame_pixels` into the MilkDrop corpus test — quantify the
   black/static/flat taxonomy across the 9,802-pack post-fixes; the black
   bucket should collapse dramatically; whatever remains is the true parity
   backlog.
2. **Low-scale black frames:** 0009 flashes 19/900 at 1280×720 but 0 at
   scale-1 sizing (120×80). The solarize band shifts with the
   texel-size-dependent terms (`texsize.zw*4`, blur-mip sizes) at tiny
   targets. Compare against projectM small-window behavior; candidate work:
   MilkDrop2-faithful blur-chain construction/brightness or `texsize`
   semantics review (we emulate a virtual-1080 canvas vs MilkDrop's actual
   texture size).
3. **Blob color fidelity:** t-viz blobs skew blue vs projectM's red/blue+green
   mix — the solarize band's channel windows make blue easiest to hit, and
   our blur cascade (25-tap Gaussian at ½/¼/⅛ res) differs from MilkDrop2's
   blur construction. Needs side-by-side captures from the SDL player;
   fixture-first blur-fidelity work in `l-viz`/host.
4. **0002 moving-blob parity:** blobs static in our hosts vs mobile +
   reproducing in projectM — likely user-var/megabuf accumulator interplay
   with binding-34 state derivation or shape_state; per-preset
   investigation with the §11 diagnostics.
5. **NaN vertex guard:** 0009's custom wave emits NaN vertices (q-divisions;
   observed in the binding-29 readback); mixed NaN/finite triangles can
   rasterize as streaks ("thick line center→left edge" sighting). Evaluate a
   kernel-side is-finite guard on emitted positions after checking
   MilkDrop2/D3D NaN rasterization behavior.
6. **Carried items (§10.2):** l-viz publish dry-run; g-viz fixture/CI lift;
   §8.3 perf profile; per-pixel megabuf stubs (§10.1).

## 12. Session handoff — 11.3 follow-up batch 1 (2026-09-06)

Worked the §11.3 plan in recommended order (classify → uniform drift →
NaN guard → blur/texsize → 0002 → carried). Status:

1. **Visual classification gate: LANDED (sampled).** New ignored soak
   `t-viz/tests/milkdrop_visual_classify.rs` ports the shadertoy
   `analyze_frame_pixels` taxonomy (black / static / flat / animated +
   JSON report to `target/milkdrop-visual-classification.json`): 90 frames
   at 480×320 with beat-pulse audio, samples at 2/3 + final, pixel-diff
   threshold 0.001. Full 300-frame × 9,802 sweep stays in the scheduled GPU
   job. Smoke-verified on hardware (2-preset run classifies).
2. **UNIFORM_FIELDS drift: FIXED.** `hlsl-to-wgsl/src/contract.rs`
   omitted `progress`/`frame`, so emitted warp/composite `Uniforms` structs
   were short (later fields shifted) and `frame`/`progress` in warp/comp
   fell into zero-fallbacks. Added both fields in frozen order + `f32()`
   conversion for u32 fields (`frame`, `beat`, `i_mouse_button`).
   Verified via `l-viz-cli contract` on a progress/frame warp fixture;
   l-viz workspace green. (Doc §timeline amendment already noted
   warp/comp had no timeline source — now they read live values.)
3. **NaN vertex guard: LANDED (vertex-guard scope).** Evaluation found the
   root cause is CPU/GPU divergence, not just rasterization: the CPU
   engine scrubs non-finite assignments/divs to 0.0
   (`math_context.rs:226,244`) while kernels emit raw `l / r`
   (`codegen.rs:515`, literal-zero guard only). Fix: `_finite_or` helper in
   the geometry prelude + sanitize EEL-driven position sources (shape
   x/y/rad/ang post-program, wave `pts_w` store, motion-vector `d_x/d_y`;
   fallback 0.0 mirrors the CPU scrub). `select()` keeps finite values
   bit-identical — both GPU goldens green on hardware (per-frame ≤1e-4,
   geometry ≤1e-3). Full div-parity (guarded div everywhere) deferred.
4. **Harness audio-feed bug: FIXED (found via 0002).** All synthetic-audio
   harnesses set only `bass/mid/treble`, but the MilkDrop path reads
   `bass_rel/mid_rel/treble_rel` (`uniform.rs:101`,
   `shaders/mod.rs:26`) — every audio gate saw zeros. Fixed the mirrors
   in `milkdrop_visual_classify.rs`, `milkdrop_scale_blackframe.rs`
   (pre-existing §11 diag), and the 0002 diag. Prior §11 flash counts
   (19/900 etc.) were measured with zeroed bands and need re-baselining
   under the fixed harness.
5. **Blur/texsize fidelity: PARKED pending Windows captures.** Narrow-window
   projectM test (user): 0009 also degrades at small sizes — the low-scale
   black is at least partly reference-consistent, not purely our bug.
   Capture checklist for the Windows session: 0009 + green-donut V1b at
   matched sizes in both players + aspect recorded (ultrawide 3440×1440
   matters: our virtual-1080 `texsize` vs real texture size).
6. **0002 moving-blob parity: ROOT-CAUSED + FIXED (shape state scope).**
   - Symptom refined: not frozen state — CPU moved (+0.0004/frame) but
     blobs pinned at uv(0.9,0.9) from frame 0 (zero-init + `(.9-mx)` /
     `(.9+mx)` wrap pair forms a permanent attractor; 5,000-frame sim
     pinned 100%), and the preset's own comp (0.79 uv zoom) crops that
     corner → black/static screen. Stream/plan/draws/feedback all verified
     healthy; center-forced variant hits peak=255 immediately.
   - Reference (vendored projectM sources):
     `ShapePerFrameContext` registers only builtins; user vars live in ONE
     per-shape context executed per instance in order (`CustomShape::Draw`
     → per-instance `LoadStateVariables` + `ExecutePerFrameCode`) — i.e.
     shape vars are SLOT-SHARED, and 512 instances stepping a shared `mx`
     roam + smear (the captures: `l-viz/docs/0002-1..5`). Our per-instance
     state kept all instances piled + pinned. (MilkDrop authors use
     `megabuf(instance)` exactly because plain vars are shared.)
   - Fix: CPU `evaluate_shapes` keeps one scope per slot (builtins
     re-seeded per instance); GPU shape state layout collapsed to one
     block per slot (safe: geometry `cs_main` is single-invocation and
     iterates plan entries in order). Waves already shared — unchanged.
     Result: 0002 roams on-screen (peak 255, 39k-px beat diff).
   - Gates: l-viz workspace, t-viz lib (217), fixtures, geometry/per-frame
     goldens, pack init gate green; g-viz `cargo check` clean. Diag kept
     as `t-viz/tests/milkdrop_0002_diag.rs` (ignored).
   - Known follow-ups from this work (NOT fixed here): (a) GPU kernels
     never evaluate shape/wave `*_init` equations (state buffers zeroed;
     the geometry golden passes `&empty` init, masking it) — needs
     init-eval or init-upload design; (b) projectM aspect/y-flip
     conventions differ from ours (wave `x*invAspectX`, shape center
     `y*-2+1`, corner `x*aspectY`) — shape-fidelity backlog with the blur
     item; (c) per-pixel megabuf stubs still open.
7. **Carried: publish dry-run PARTIAL.** Leaf crates verify clean
   (`nseel2`, `hlsl-frontend`, `glsl-frontend`, `milk-parser`); every crate
   with intra-workspace path deps fails manifest verification — path deps
   need `version = "…"` alongside `path` before leaf-first publish.
   Remaining carried: g-viz fixture/CI lift, §8.3 perf, per-pixel megabuf
   stubs, blur/texsize + Windows captures, shape/wave init gap (6a).

### 12.1 User-testing confirmation (2026-09-06)

- **0002 fixed in-app** — roaming blobs confirmed working as expected
  against the projectM captures (`docs/0002-1..5`, frontend-sdl-rust
  reference).
- **0010 blank-is-correct** — 0010 renders blank in our hosts AND in a/b
  reference testing. Consequence for the classification gate (§12.1): the
  black bucket is NOT automatically a bug bucket — every black/static
  classification needs reference cross-checking before it becomes a
  fidelity item. Genuinely-absent content (closed gates, empty generators)
  must stay absent.
- **Corner-trap family moving** — other shaders with the same
  zero-init + wrap attractor symptoms now animate correctly under the
  slot-shared shape state fix.
- Committed as: l-viz uniform fix + geometry fixes (guard, shared scope),
  t-viz classification gate + 0002 diag + harness `_rel` fix, docs.

### 12.3 Shape/wave init gap closed (2026-09-06)

GPU kernels never evaluated shape/wave `*_init` equations (state buffers
zeroed; the geometry golden passed `&empty` init, masking it) — flip-mode
presets with init diverged from frame 0, dual-mode kernels overwrote the
CPU's init-based verts with zero-based ones. 2,442/9,802 pack presets
carry init equations, so this was broad, not corner-case.

Fix (loader-driven init upload, no kernel change): the engine keeps an
immutable post-init snapshot per slot (`custom_wave_init_states` added
alongside `custom_shape_init_states`; `custom_wave_states` is runtime-
mutated so it can't serve), exposed via `shape_init_value` /
`wave_init_value`; the geometry emitter exposes its buffer-indexed state
layout (`GeometryModuleInfo::state_layout: Vec<GeomStateEntry>` —
slot-shared shape blocks then wave blocks); hosts resolve values per
entry (init snapshot → main-context → zero, mirroring chained reads)
from the fresh engine and upload once at buffer creation
(`create_buffer_init`; zeroed path unchanged otherwise). Both hosts
wired (t-viz loader/effect, mirrored into g-viz's re-lifted copy).

Gates: geometry golden now passes REAL init eqs (fixture `pulse = 0.1`
shape init unmasked + new `wave_0_init1: sw = 0.3` wave init) with the
state buffer seeded the production way — a zeroed GPU would miss by
~0.0024 vs 0.0011 tolerance at the final frame. New production-path
regression `t-viz/tests/milkdrop_init_upload.rs` (pack preset "61 hog
rot nothing works", wave `mx=.5`): init vector sizes the buffer exactly
and carries the distinctive value through load → effect → 5 frames.

Known residuals (documented, not fixed): `*_init` megabuf writes have no
kernel equivalent (buffers start zeroed on both paths — matches unless
init writes nonzero slots); shape code reading per-frame-only user vars
sees live values on CPU but the frame-0 snapshot on GPU (needs a live
context feed to the geometry kernel — future work).

### 12.4 Remaining open items (in priority order, updated — init gap closed)

1. **Blur/texsize fidelity — LANDED for blur construction + texsize
   (2026-09-08, §12.6); aspect/y-flip conventions remain open** (shape
   fidelity backlog): projectM conventions found during the 0002 work (wave
   `x*invAspectX`, shape center `y*-2+1`, corner `x*aspectY`) still differ
   from ours.
2. **Full div-parity** — `_finite_or` guards positions only; the CPU's
   scrub-to-zero on every non-finite assignment/div still has no kernel
   equivalent (Q/state can diverge where divisions go non-finite).
3. **Per-pixel megabuf stubs** — `_mb_read`/`_gm_read` still zero-stubs in
   the per-pixel fragment module (no buffer bindings in that stage).
4. **Publish** — add `version` alongside intra-workspace `path` deps,
   then leaf-first `cargo publish --dry-run` → real publish.
5. **g-viz fixture/CI lift + §8.3 perf profile** — unchanged, opportunistic.

### 12.5 Div-parity resolved + per-pixel megabuf live (2026-09-06)

1. **Div-parity: NON-ISSUE (verified, no code change).** Tracing every
   production evaluation path showed all preset math runs through the
   nseel2 `Interpreter` (`eval_program_chained_tolerant`), which does raw
   IEEE-754 div/mod with raw stores — the kernels' plain `l / r` already
   match exactly. The scrub in `math_context`'s legacy walker
   (non-finite assign/div/mod → 0.0) is NOT on any production path (only
   its own unit tests exercise it); adding guarded div would have CREATED
   divergence. Deliverables instead: `nseel2::div_mod_are_raw_ieee` pin
   test (inf/NaN propagation locked), exact-match audit of the guarded
   builtins (`inv` 1e-12 and integer `mod` zero-guard identical on both
   sides, both renderer families), and a LEGACY/NON-PRODUCTION header on
   the walker so no future "unification" reintroduces the scrub.
   Consequence: `_finite_or` is rasterization safety (collapses
   undefined-behavior NaN triangles), a GPU-only deviation, not a parity
   fix — recorded here so §12 item 3 isn't misread.
2. **Per-pixel megabuf: LANDED (reads live).** Only 10/9,802 presets read
   megabuf in per-pixel code, but they rendered with zeros. Fix: the
   per-pixel contract module now declares bindings 27/28 (fragment
   read-only view of the compute passes' buffers, `_mb_idx` clamp sized
   from `MEGABUF_SLOTS`) instead of zero-stubs; hosts bind the existing
   per-effect megabuf buffers into every MilkDrop fragment bind group
   (warp/comp/per-pixel-node/blur — one shared layout, per the single-BG
   contract philosophy). Per-pixel WRITES stay discards (zero writers in
   the pack; fragment invocations race by nature). g-viz re-lifted.
   - Gates: codegen unit test (bindings + live `_mb_read` + clamp +
     naga-validate); differential proof `per_pixel_megabuf_reads_drive_warp`
     — identical presets except `megabuf(100) = 0.75` vs `0.0` diverge on
     38,308/38,400 pixels through per-pixel zoom → warp (bit-identical
     under the old stubs); census preset "martin - polar lights" renders
     (peak 169). New `t-viz/tests/milkdrop_per_pixel_megabuf.rs`.
   - Blast-radius note: extending the shared fragment BGL broke the blur
     bind group first (27 layout entries vs 29) — every BG builder against
     a shared layout must be updated together (warp/comp/node/blur done).
3. **Remaining open items:** blur/texsize (Windows captures), publish
   path-dep versions, g-viz fixture/CI lift, §8.3 perf profile.
   *(Superseded by §12.6 — blur/texsize landed 2026-09-08.)*

### 12.6 Blur/texsize fidelity + 0009 beat-detector parity batch landed (2026-09-08)

§12.4 item 1's blur-construction + texsize work landed. Validating it
against `MilkDrop2077.0009` surfaced a four-defect CPU/GPU parity batch that
explains why its beat detectors had been dead. User testing confirms 0009 and
other shaders improved; side-by-side captures committed 2026-09-07
(`docs/pm-0009-1..3.jpg` projectM reference vs `docs/g-viz-0009-1..3.jpg`
ours).

1. **`texsize` = real render-target size (projectM `_c7` parity)**
   (`hlsl-to-wgsl/src/contract.rs`): the computed `texsize` fallback was the
   virtual-1080 canvas (`resolution.x·(1080/resolution.y), 1080, …`); it is
   now `(max(res.x,1), max(res.y,1), 1/x, 1/y)`, closing §11.3.2's
   texsize-semantics hypothesis — per-pixel math keyed on texel size no
   longer shifts with window size.
2. **Blur chain rebuilt to projectM's `BlurTexture::AllocateTextures`
   ladder** (`t-viz/src/renderer/texture.rs::projectm_blur_sizes`, mirrored
   into g-viz): a 6-pass ladder — halve (min 16) on even passes and passes
   < 2, then round up to 16×4 texel blocks (kept byte-identical to
   projectM's `((w+3)/16)*16` form, NOT div_ceil); user levels blur1/2/3 are
   the odd passes ≈ 1/4, 1/8, 1/16 of main. The old cascade (1/2, 1/4, 1/8,
   unrounded) was 2–4× larger per level, over-sharpening `GetBlur*` samples
   and collapsing small-target output. Blur-dump diagnostics updated
   (`milkdrop_0002_diag.rs`, `milkdrop_scale_blackframe.rs`); new 0009
   bisect variants V1c (a2 forced open) and V1d (q1 hue sweep) added to the
   scale-blackframe harness.
3. **0009 beat-detector parity batch (four defects, all fixture-first):**
   - **GPU `mod()` guard was INVERTED** (`nseel2-to-wgsl/src/codegen.rs`):
     `select(1, i32(round(b)), cond)` — WGSL `select` is
     (false_value, true_value, cond), so the guarded divisor was ALWAYS 1,
     deadening every `mod()`-driven beat detector on the GPU path. Now
     `select(i32(_eel_round(b)), 1, cond)`; pinned by
     `mod_lowering_guards_divisor_in_select_order` in `codegen_unit.rs`.
   - **`_eel_round` half-away-from-zero prelude** (`EEL_POW_FN` →
     `EEL_MATH_PRELUDE` in every module): the interpreter coerces
     `mod()`/bitwise operands with Rust f64 `round` (half-away) while WGSL
     `round()` is half-to-even — exact-.5 inputs desynced accumulators
     between paths within seconds.
   - **CPU `parse_program_block` join-parses** (`milkdrop-engine/src/
     nseel2_bridge.rs`): equations are joined and split at top-level
     statement depth (exactly like the GPU emitter's `parse_block_tolerant`)
     instead of line-by-line — multi-line `loop(`/`if(` headers silently
     dropped their closers while bodies ran once, deadening the same
     beat-detector families on CPU that the GPU ran for real. Per-fragment
     fault tolerance preserved (`join_parse_keeps_multiline_loop_nests`,
     `join_parse_still_drops_bad_equations`).
   - **Compound megabuf assignment** (`math_expr.rs` rewriter + `nseel2`
     interp): `gmegabuf(i) += v` rewrote to `read_gmegabuf(i) += v`, which
     resolved as a write to the per-instance buffer — silently decoupling
     global accumulators (0009's Euler integrator). Compound ops now expand
     to read-modify-write through the correct buffer and the interpreter
     accepts the `read_*` buffer spellings. `find_rhs_end` also stops at
     newlines so a rewritten write's RHS cannot glue onto following lines of
     joined multi-line sources (malformed `assign_megabuf` calls).
4. **Per-frame init seeds user vars** (`l-viz/src/milkdrop_per_frame.rs`):
   every init-assigned user variable now seeds the per-frame module —
   init-only constants bake as literals (0009's `bd_maxbpm` class read zero
   before), per-frame-accumulated names carry the init value into
   `state_init`. `PER_FRAME_PREDEF`/`PER_VERTEX_PREDEF` (now `pub`) are the
   exclusion contract: environment-seeded names are never baked from init
   results. Gate: `t-viz/tests/milkdrop_gpu_per_frame.rs` fixture extended
   (`perst = 1.0; myconst = 3.25;` — literal bake + state_init carry).
5. `MathEngine::read_[g]megabuf_slot` un-`#[cfg(test)]`-ed to
   `#[doc(hidden)]` for cross-crate diagnostics.

**Verification (2026-09-08):** l-viz workspace 48 suites + fmt + clippy
green; t-viz lib 217 + hardware gates green (per-frame Q ≤1e-4, geometry
≤1e-3, P1, pack init, init upload, per-pixel megabuf); g-viz check + tests
green. Full pack soak + visual-classification sweep remain scheduled-GPU-job
items.

### 12.7 projectM aspect/y-flip conventions landed (2026-09-08)

Parity with projectM 4.x (`libprojectM`) aspect ratio scaling and vertical orientation:

1. **Shape center $y$-flip:** In MilkDrop, $y=0$ is top and $y=1$ is bottom. In NDC, $+1$ is top and $-1$ is bottom. The shape center calculation now uses $cy = y \times -2.0 + 1.0$ (previously $y \times 2.0 - 1.0$) in both `crates/milkdrop-engine/src/custom_shapes.rs` and WGSL `shape_exec` in `crates/nseel2-to-wgsl/src/codegen.rs`.
2. **Shape textured UV aspect scaling:** Textured $U$ coordinates scale by $h/w$ (`aspectx` in Rust / `geom_consts[0]` in WGSL, matching projectM's `aspectY`), rather than $1.0$ (`aspecty`).
3. **Custom wave aspect scaling & $y$-flip:** Transformed wave points follow projectM `CustomWaveform.cpp:157-158`:
   - $x = (px \times 2.0 - 1.0) \times \text{invAspectX}$
   - $y = (py \times -2.0 + 1.0) \times \text{invAspectY}$
   Both CPU custom wave vertex generation (`crates/milkdrop-engine/src/custom_waves.rs`) and GPU compute kernel (`crates/nseel2-to-wgsl/src/codegen.rs` `wave_exec`) apply these transforms across direct samples, Catmull-Rom midpoints, and smoothed line endpoints.
4. **Buffer layout for `geom_consts` (Binding 31):** Slots `[5]` and `[6]` are populated with $\text{invAspectX} = (h/w).\text{max}(1.0)$ and $\text{invAspectY} = (w/h).\text{max}(1.0)$ in `t-viz/src/vis/milkdrop_effect.rs`, `g-viz/crates/gviz-viz/src/vis/milkdrop_effect.rs`, and test fixtures.
5. **Verification:**
   - Unit tests added: `test_shape_center_y_flip` and `test_shape_textured_uv_aspect_scaling` in `crates/milkdrop-engine/src/custom_shapes.rs`, `test_custom_wave_aspect_and_y_flip` in `crates/milkdrop-engine/src/custom_waves.rs`, and `shape_exec_uses_center_y_flip` and `wave_exec_uses_inv_aspect_and_y_flip` in `crates/nseel2-to-wgsl/tests/codegen_unit.rs`.
   - Hardware gate `t-viz/tests/milkdrop_geometry_golden.rs` updated with non-neutral center `shapecode_0_y=0.3`, confirming exact GPU ≡ CPU geometry parity passes.
   - Clippy and fmt clean across `l-viz`, `t-viz`, and `g-viz`.

**Remaining open items (supersedes §12.6.4):**
1. Publish — `version` alongside intra-workspace `path` deps, then
   leaf-first `cargo publish --dry-run`.
2. g-viz fixture/CI lift + §8.3 perf profile — opportunistic.
3. Windows captures no longer blocking: committed captures cover the a/b
   reference; re-check residual small-target behaviour after the ladder fix
   opportunistically.

### 12.8 Classification report vs user review + harness v2 (2026-09-09)

The §12.1/§12.4 classification soak (`t-viz/tests/milkdrop_visual_classify.rs`,
90 frames × 9,802 at 480×320) produced
`t-viz/target/milkdrop-visual-classification.json`
(animated 7,644 / black 1,354 / static 322 / flat 482 / errors 0). The user
completed a partial manual review of the black bucket
(`t-viz/target/black-user-reviewed.txt`, 644 entries: 256 Y = genuine
black-screen bug, 385 N = renders content in-app, 3 note-only). Cross-reference
findings:

1. **Recall among reviewed entries: 100%.** All 256 Y-verdicts sit in the
   report's black bucket — the harness missed no genuine black the user
   reviewed.
2. **Precision on reviewed entries: ~13%.** 367 of the 385 N-verdicts are ALSO
   in the black bucket — the classifier cannot distinguish "renders black"
   from "renders only briefly/thinly within the 90-frame window". 5 N-verdicts
   sat in `static`, 1 in `flat`, 12 moved to `animated` between the earlier
   review report and this JSON (the §12.4 `_rel` + §12.6 beat-detector fixes).
3. **False-negative confirmed:** `MilkDrop2077.0001.milk` renders black but
   was in NO bucket (i.e. classified `animated`): its content is q-var/blur
   driven (`fWaveAlpha=0.0036`, `comp = 3*GetBlur3(uv)`), producing dim
   flicker above the single-frame `max_channel <= 1` threshold with enough
   inter-sample delta to read as animated.

**Root causes in the harness/classifier (all fixed in harness v2):**

- **Binding-33 `wave_data` was silence** (same defect family as the §12.4.4
  `_rel` fix): `pulse_features` set only `bins`/`waveform` (mono), but the
  MilkDrop path uploads `EngineAudio::milkdrop_bins_l/r` + `waveform_l/r`
  into `wave_data[0..2048]` — all zeroed. Every spectrum/waveform-driven
  custom wave AND the builtin wave sampled silence under the harness. This
  explains the false-positive families in the user's notes (Mig_ oscilloscopes,
  Geiss Artifact/Cauldron "thin animated waveform line", Fireball, the
  numbered strobes, suksma/flexi/shifter batches).
- **`beat` never set** (uniforms.beat stayed 0) — minor for MilkDrop presets
  (they hand-roll beat detection from att bands) but now mirrors `on_beat`.
- **Audio regime too thin for level-gated presets:** a 3-frame bass pulse per
  45-frame cycle leaves `*_att` EMA peaks ≈ 0.55-0.65 for mid/treble, so
  presets gating on `above(x_att, ~1)` never open. v2 adds a sustained-loud
  phase (frames 20..32 of each cycle at bass 2.2 / mid 1.1 / treble 0.9) so
  attack gates open; plus shaped stereo spectrum + phase-offset stereo
  waveform feeds.
- **Sampling bias:** samples at frames 60/89 are both OFF-beat (60%45=15,
  89%45=44) — beat-driven content was invisible in both snapshots. Superseded:
  v2 tracks EVERY frame.
- **Single-frame black test both over- and under-counts:** v2 classification
  uses all-frames stats — `black` = peak channel ≤ 8 on EVERY frame
  (perceptual black, catches dim flicker like 0001); new `dim` bucket
  (avg brightness < 0.02, or frozen with ≥ 90% dark frames) captures the
  tiny-feature/intermittent/slow-starter population for human review;
  `static` now requires NO consecutive readback pair to differ (not just the
  2 sampled frames).

**Verification:** targeted `T_VIZ_CLASSIFY_FILTER` runs match every user
verdict — genuine blacks stay `black` (peak=0), `MilkDrop2077.0001` now
reported in `dim` (peak=44, avg≈1e-4, active=0, 97% dark frames), wave-driven
N-verdicts leave `black` (`Fireball` dim peak=255 active≈30; Mig oscilloscopes
animated/dim; `MilkDrop2077.0004` animated). A 250-preset sample collapsed the
black bucket ~135 → 15 (dim 44, flat 5, static 1, animated 185) — i.e. the old
1,354-entry black bucket was mostly harness artifacts, and the residual black
list is the true parity backlog. NOTE: the v1 report JSON was overwritten by
verification runs (gitignored path); its headline numbers and the review
cross-tab are recorded here, and the user's review file is the durable record.

Rerun guidance for the next full 9802 sweep: `cargo test --test
milkdrop_visual_classify --release -- --ignored --nocapture` (90 frames ≈ the
previous 4h30m; all-frames tracking adds ~1%). `T_VIZ_CLASSIFY_FRAMES=300`
matches the scheduled GPU-job scope and covers the user-reported slow starters
(300-2000ms) and the 0009-style 6s/14s cycles; `T_VIZ_CLASSIFY_FILTER`
substring-runs individual presets for triage in minutes. The JSON now carries
`animated_names`, per-entry `peak_max`/`avg_brightness`/`active_frames`/
`first_active_frame`/`dark_ratio` for the non-animated buckets, and a
`harness: v2-all-frames` marker. Audio-regime caveat: presets gated on bands
the synthetic feed can't supply (user's note: review in-app freq-band setup /
beat detection; test track `DYN_Hyper-Hyper`) can still classify dark — the
`dim` bucket exists precisely so those are reviewed, not auto-graded.

### 12.9 Full 300-frame sweep, user review, harness v3 (2026-09-12)

The user completed the full 9802 × 300-frame sweep on harness v2
(`target/milkdrop-visual-classification.json`): **animated 7,955 / black 569 /
dim 920 / static 29 / flat 329 / errors 0** — the v1 black bucket collapsed
1,354 → 569 and the new `dim` bucket captured the intermittent/thin
population for human review. (The run had intermittent SIGTERM / "size/shape"
abortions at varying progress on both Linux and Windows across release/debug
attempts; the last debug run completed — see the v3 hardening below.)
User review started (`target/milkdrop-visual-classification-user.json`):
static complete (29), flat partial (134 of 329).

**Review cross-check → two classifier defects, both fixed in harness v3:**

1. **static: 18 of 29 are "fully animated" in-app.** Mechanism: slow smooth
   animation (hue cycling < 1 LSB/frame/channel, sub-texel optical flow) never
   exceeds the `dr+dg+db > 3` per-pixel diff, so zero consecutive pairs
   register. v3 adds an any-change signal (`>= 1%` of pixels changed at all)
   alongside the motion signal; `static` now requires BOTH silent.
2. **flat: ~70 of the 134 reviewed are animated.** Mechanism: the flat test
   examined only the LAST readback frame — frame 299 lands in a sustain-phase
   washout (flat white, avg ≈ 0.96) or a "brief flat black when no audio"
   moment and the preset files under flat despite 299 animated frames. v3
   requires EVERY frame flat AND a single color all run; color-cycling flats
   classify animated.
3. v3 also demoted dark-flat presets (`flat` with avg < 0.02) into `dim`, so
   the flat bucket now holds only genuinely bright uniform screens.

**Classification findings from the reviewed buckets:**

- The 11 remaining true statics are genuine freeze/fidelity candidates
  (amandio c escher family ×4, mindblob kaleidoscope static-green screens,
  Chemlock border, the Tripgnosis/Goo identical-static pair — the latter two
  render the SAME image, suggesting a shared static failure mode).
- The 3 `phasm inksplot` variants show **bit-identical 300 frames**
  (moving=0, shifting=0) while animating in-app: their shape alphas are
  q-var gated (`a = max((q4+q5+q6)*.1, .02)`; all custom waves disabled, the
  rand-dot per-point programs never run). The harness's synthetic audio never
  fires that beat detector, so the shapes sit at the `.02` alpha floor —
  same audio-gated family as 0009's flash gating. In-app a/b needed to
  determine whether the q-accumulators actually advance (fidelity item) or
  the synthetic feed is simply insufficient.
- Bright `flat`-bucket entries with avg ≈ 0.9-1.0 (Pinbi7/Fvese
  "Definitly Not For The Epileptic", Royal Mashups) are sustained-audio
  white-outs at frame 299, not broken presets — v3 resolves them.

**Long-run hardening (v3), addressing the SIGTERM / mid-run errors:**

- **Checkpoint/resume:** every completed preset appends one JSONL record to
  `target/milkdrop-visual-classify-checkpoint.jsonl` (harness version +
  frame-count tagged; mismatched records ignored); a rerun of the same
  command skips completed presets and merges them into the final report —
  an interrupted run costs only its last presets, and the sweep can be run
  in chunks. Delete the checkpoint to force a full re-run.
- **Per-preset panic/error isolation:** `catch_unwind` around each preset;
  failures become `errors` entries and the `GpuRenderer` is rebuilt so one
  bad preset (e.g. a wgpu "size/shape" validation error) cannot cascade or
  kill the run.
- **Preemptive renderer rebuild every 500 presets:** ~10k pipeline/bind-group
  swaps accumulate driver-side resources on 8GB cards mid-soak (user observed
  ≤ 6.5/8GB VRAM); rebuilding bounds it.
- **Filtered/limited runs write
  `target/milkdrop-visual-classification-filtered.json`** — a targeted run
  can no longer clobber a full-sweep report.
- Default frames raised 90 → 300 (matching the scheduled GPU-job scope);
  release mode is recommended (≈ half the runtime) and, with resume, any
  crash costs ~1 preset. The SIGTERM class is consistent with
  systemd-oomd/supervisor kills on memory pressure during hours-long runs —
  resume makes those cheap; `T_VIZ_CLASSIFY_RESUME=0` opts out.
- Note: verification runs during v3 development overwrote the v2 full
  report again; it was RECONSTRUCTED from the user's annotated copy
  (`target/milkdrop-visual-classification-user.json`, bucket counts verified
  569/920/29/329/7,955). The filtered-report path change prevents recurrence.

### 12.10 v3 sweep + user verdict cross-check (2026-09-14, pre-a/b)

Full v3 sweep (9,802 × 300 frames): **animated 8,271 / black 571 / dim 912 /
static 22 / flat 26 / errors 0** — flat collapsed 329 → 26 and static 29 → 22
vs v2, confirming the §12.9 defect fixes. The user reviewed EVERY non-animated
entry in t-viz (`target/milkdrop-visual-classification-user.json`, `user-review`
fields; a/b testing pending):

- **black: 474/571 (83%) confirmed genuinely black** — the true parity
  backlog, dominated by author families (Royal Mashup, va ultramix,
  suksma, fiShbRaiN witchcraft, Flexi, Tripgnosis, TonyMilkdrop,
  shell robot, Phat_Zylot_EoS, Martin Pixies Party). The 96 "Renders"
  verdicts are the infrequent-flash class (audio/beat-gated presets whose
  300-frame window caught only dark periods; the user also notes some
  presets need 10-15s+ before first activity).
- **dim: 803/911 (88%) "Renders"** — the dim classification matches what the
  user sees (thin/flickering/mostly-dark content). The **105 "No visual
  output"** verdicts are the new inverse class: the harness recorded
  localized bright content (peaks up to 255, e.g. "suksma - for all your
  banking needs" mov=298) invisible in-app — candidate causes: features
  cropped outside the terminal aspect, tiny/corner content, or audio-gated
  content the synthetic feed opens but real music keeps closed. a/b queue.
- **static (12 confirmed / 9 animated) + flat (20 confirmed / 6 non-flat):**
  the animated/non-flat verdicts are all bit-identical-in-harness presets
  (mov=0 shf=0) whose in-app content strobes/rotates/cycles — the
  audio/q-var-gated freeze class under synthetic audio (phasm family, EoS
  fractal 1, Hexcollie pearl, Jc - Flow with the Go). NOT presumed bugs —
  the synthetic feed simply never fires their gates. The 12 confirmed
  statics ARE genuine freeze candidates, notably:
  - **the diagonal-line trio** (MegalomaGreg sun-burn, Tripgnosis Unstable
    Nuclei, Various artists Goo — three DIFFERENT presets rendering the
    same yellow/white/blue gradient + solid white corner-to-corner diagonal
    line, bit-identical): a shared broken-geometry signature worth a
    fixture (candidate: collapsed draw/plan entry or feedback of a
    degenerate shape).
  - **the amandio c escher family** (cubesBW/cubesBWa/pyramid1/curved4:
    vertical black/white splits with angled quadrant edges) and the
    **mindblob kaleidoscope static-green pair** + "various artists -
    1200770545115" full-green.
- **Corner-locked lead:** "shell robot nz+ psiqolojiq" renders its shapes
  locked to the upper-right corner in-app (user message also mentions
  upper-left sightings) — aspect/coordinate handling signature; a/b +
  preset dump to localize (warp vs geometry vs comp).
- **"Equaliser bars" sighting resolved:** no silent builtin fallback exists
  in t-viz (failed presets error out; `effect_registry.rs` builtin paths
  only serve BuiltIn* sources). The urchin-kali-mod pink strobe is most
  likely the preset's own per-point `rand()` dot content, possibly mixed
  with a beat-triggered hard-cut to a real builtin during review (builtins
  + hard-cuts default on in-app; the harness registers no builtins).
  a/b with `--builtins` off to confirm.
- **emergemy-2 transition reveal:** effects briefly visible only while
  cycling presets — crossfade pulling the next preset's first frame;
  expected transition behavior, deprioritized.
- Identical-output clusters (urchin ×7, brain coral ×5, emergencey ×13,
  EVET/ORB trio, suksma trios) all verified to have DISTINCT bodies —
  shared code lineage (mashup variants), not harness contamination
  (metrics differ in low decimals/mov counts).

**a/b priority order (user to complete):** (1) the 105 dim "No visual
output"; (2) the 12 confirmed statics (freeze fidelity); (3) corner-locked +
diagonal-line sets; (4) the 6 non-flat; (5) spot-check the 96 black
"Renders" flash class. After a/b, cross-reference survivors against the
2,181-preset dual-path census (§8.2) and §10.1 open items
(uncovered generator slots, structure-mutating flip bucket) to plan the
next fix wave.

---

## 13. A/B Parity & Visual Classification Recovery (2026-11-20)

Cross-referencing the v3 full-pack classification (`preset-review/milkdrop-visual-classification.json`), user review (`milkdrop-visual-classification-user.json`), and A/B screenshots vs projectM (`preset-review/milkdrop/ab-testing/{flat,static}`) isolated **11 systemic MilkDrop fidelity defects** spanning shader transpilation, sampler/texture bindings, render-graph execution, NS-EEL2 math/control-flow parity, and border rendering.

### 13.1 Systemic Fixes Landed (Waves 1–4 + Borders)

1. **Sampler address modes & `fw_`/`fc_` prefix overrides** (`hlsl-to-wgsl`, `t-viz`, `g-viz`):
   - Added `create_repeat_sampler` (`AddressMode::Repeat`, linear); bound `bTexWrap`-gated main sampler to binding 24 + `geom_tex_bind_group`, `Repeat` to `iChannel1..4` (noise) and `iChannel8..9` (`sampler_rand`, `sampler_texpack`), `ClampToEdge` to `iChannel5..7` (blur1..3).
   - Added `sampler_uv_override` (`fw_`/`pw_`/`bw_` → `fract(uv)`; `fc_`/`pc_`/`bc_` → `clamp(uv, 0, 1)`), honored in contract `tex2D` and `GetPixel`.
2. **Static 4-channel RGBA noise textures, `sampler_rand`, and `tex3D` atlas** (`hlsl-to-wgsl`, `t-viz`, `g-viz`):
   - Replaced grayscale spectrum-scaled noise (re-uploaded every 4 frames) with MilkDrop2-faithful static periodic 4-channel RGBA textures uploaded once (`noise_lq` 256×256, `noise_mq` 32×32 upscaled, `noise_hq` 8×8 upscaled, `noisevol_hq` 32×32×32 atlas).
   - Populated `rand_textures[0..16]` once with colorful tileable multi-octave RGBA (previously all-zero `dummy` / uninitialized black).
   - Replaced broken `tex3D` 2D-atlas formula with `_tex3d_atlas(t, s, p)` wrapping X/Y/Z via `fract()` and interpolating adjacent Z slices without inter-slice bleed.
   - Added `computed_source` entries for non-zero `rand_preset`/`rand_start` (prevents `normalize(rand_preset)` NaN), `fps`, and fallback `texsize_*`.
   - Fixed `TextureRegistry` key/stem normalization (`trim_end_matches('.')`) so `OIchess1..jpg` resolves as `oichess1`.
3. **Removed bogus `fShader >= 1.0` builtin-wave kill switch** (`milkdrop-engine`, `nseel2-to-wgsl`, `l-viz`, `t-viz`, `g-viz`):
   - MilkDrop 1.x `fShader = 1.0` enables composite hue-shifting; it never disables the builtin wave. Also fixed `fwavenwaveparam` → `fwaveparam` typo.
4. **Gated `decay_node` and `echo_node` on `!has_custom_warp`** (`t-viz`, `g-viz`):
   - Custom MilkDrop2 warp shaders manage their own decay; previously `decay_node` applied `fDecay` a second time (breaking presets with `fDecay = 0.5` + custom warp).
5. **Routed `per_pixel_*` into the 32×24 warp field & retired racing fragment pass** (`l-viz`, `milkdrop-engine`, `nseel2-to-wgsl`, `hlsl-to-wgsl`, `t-viz`, `g-viz`):
   - Joined `per_pixel_*` equations into `per_vertex_eqs` so the per-frame compute pass writes the exact nonlinear MilkDrop2 UV warp (`zoom`, `rot`, `sx`, `sy`, `cx`, `cy`, `dx`, `dy`) into `geom_consts[64..1600)` (eliminating the racing fullscreen `Per-Pixel Pass` that overwrote global `q_vars[34..40]`).
6. **MilkDrop 1.x default composite shader** (`l-viz/src/contract.rs`):
   - When `comp_*` is absent, synthesizes `default_composite_hlsl(&ir.params)` implementing `bDarkenCenter`, `fShader` (`hue_shader` blend), `fGammaAdj`, `bBrighten`, `bDarken`, `bSolarize`, and `bInvert`.
7. **Shared `reg00..reg99` global registers across all stages** (`nseel2`, `milkdrop-engine`, `nseel2-to-wgsl`, `l-viz`, `t-viz`, `g-viz`):
   - Packed `REG_SLOTS = 100` immediately after `MEGABUF_SLOTS` in the existing `gmegabuf` binding 28 (`GMEGABUF_TOTAL_SLOTS = MEGABUF_SLOTS + REG_SLOTS`, zero new bindings; user `gmegabuf(i)` still clamps to `0..MEGABUF_SLOTS`). Seeded `reg00..reg99` from `per_frame_init` on CPU and uploaded to `gm_buf` before first dispatch. Also passed `&mut interpreter` into `per_frame_init` so CPU init `megabuf`/`gmegabuf` writes persist.
8. **NS-EEL2 `div`/`mod` zero-guard (`projectm-eval` parity)** (`nseel2`, `nseel2-to-wgsl`):
   - Supersedes §12.5 item 1: `projectm-eval` (`TreeFunctions.c`) guards division by zero to `0.0`. Both CPU `Interpreter` (`BinOp::Div`/`BinOp::Mod` when `|r| < 1e-30`) and WGSL (`_eel_div` / `_eel_mod` in `EEL_MATH_PRELUDE`) now return `0.0` instead of `Inf`/`NaN`, preventing permanent frame-0 state poisoning in presets dividing by uninitialized variables (e.g. `0.2/cal`, `sin(i*s)/i` at `i=0`, `/dist` at particle spawn).
9. **1-arg `while(body)` & nested branch/tail control-flow lowering** (`nseel2`, `nseel2-to-wgsl`):
   - Implemented NS-EEL2 1-arg `while(body)` (`while(exec2(stmts, cond))`, used by 74 corpus presets) on both CPU and GPU.
   - Fixed `render_branch_body*` and `render_expr_discard_local` / `render_discard_global` to lower nested `if`, `loop`, `while`, `exec2..5`, `Block`, and `MegabufWrite` in both mid-body and tail positions (previously silently dropped or degraded to value-only `select()`).
10. **Inner border draw range** (`t-viz`, `g-viz` `MilkDropBorderDraw`):
    - Fixed `pass.draw(0..24, 0..1)` → `pass.draw(0..48, 0..1)` so vertices `24..48` (the inner border `ib_*`) are actually rendered alongside outer border `ob_*`.

### 13.2 Systemic Fixes Landed (Waves 5–6, Post-Sweep Triage)

Full 9,802-preset × 300-frame sweep triage isolated **8 additional systemic defects**:

11. **Clear stale `border_vertex_buffer` when borders turn off** (`t-viz`, `g-viz` `milkdrop_effect.rs`):
    - Tracked `border_active: bool`; when `ob_a <= 0.001 && ib_a <= 0.001 && border_active`, uploads `[0.0f32; 288]` so one-frame black fullscreen borders (e.g. `Flexi - wolfram's rule 90/110`) do not stay stuck across frames 2..N.
12. **Mutable `x`/`y` locals in `_per_vertex_run`** (`nseel2-to-wgsl`):
    - Changed `fn _per_vertex_run(_pv_x: f32, _pv_y: f32)` to bind `var x = _pv_x; var y = _pv_y;` so `per_pixel_*` programs assigning `x` or `y` pass Naga validation.
13. **Missing HLSL builtins, MilkDrop2 `M_PI_2`, and D3D9-safe `pow`/`div`** (`hlsl-to-wgsl`):
    - Lowered `smoothstep` (arbitrary edge order including `e0 >= e1` via `_md_smoothstep1..4`), `fmod`/`mod`, `distance`, `reflect`, `refract`, `all`, and `any`.
    - Fixed MilkDrop2 `M_PI_2 = 2π` and `M_INV_PI_2 = 1/(2π)` (`milkdropfs.cpp` parity).
    - Added contract-mode `_md_nz1..4` (divisor zero-guard) and `_md_pow1..4` (`pow(0, <=0)` guard without lifting `pow(0, +pos)`) to eliminate D3D9-incompatible `Inf * 0.0` / `sin(Inf)` NaN poisoning.
14. **Custom-wave full-viewport NDC mapping** (`milkdrop-engine`, `t-viz`, `g-viz`):
    - Supersedes §12.7 item 4: pass-through geometry vertex shader has no aspect projection, so `inv_aspect_x`/`inv_aspect_y` (`geom_consts[5..7]`) are `1.0` (matching `custom_shapes` and MilkDrop2 `DrawCustomWaves`) instead of clipping edge-seeded waves (`y < 0.17` / `y > 0.83`).
15. **NS-EEL2 `sqrt(abs(x))` parity** (`nseel2`, `nseel2-to-wgsl`):
    - Matched `projectm-eval` `sqrt(fabs(x))` on both CPU and GPU so negative radicands do not poison wave/shape alpha with `NaN`.
16. **Persist wave `state_vars` after the per-point loop** (`nseel2-to-wgsl`):
    - Emitted `shape_state` writeback after the per-point loop in `wave_exec_N`, matching CPU `custom_wave_states[w_idx] = point_vars` so per-point accumulators (`ma`, `mx`, `my`) persist across frames.
17. **Peak-normalized MilkDrop2 `hue_shader`** (`t-viz`, `g-viz` `milkdrop_effect.rs`):
    - Replaced raw `[-1, 1]` trig `hue_buffer` uploads with positive channels normalized to `max(r, g, b) == 1.0`, preventing negative tinting on `fShader = 1.0` presets and black crush on `pow(hue_shader, 8)` shaders.
18. **Decouple GPU geometry dispatch from `per_frame_bind_group`** (`t-viz`, `g-viz` `milkdrop_effect.rs`):
    - Presets with custom waves/shapes and no `per_frame_*` equations previously had `flipped = true` (skipping CPU geometry) while `per_frame_bind_group == None` skipped the entire GPU compute encoder — dispatching neither path. The compute encoder now opens whenever either per-frame or geometry compute is active.

### 13.3 Full-Pack Visual Classification Results (9,802 Presets × 300 Frames, 480×320, Harness v3)

Baseline: `preset-review/milkdrop-visual-classification.json` (v3); final report: `preset-review/milkdrop-visual-classification-v4.json`.

| Stage | `animated` | `black` | `dim` | `static` | `flat` | `errors` |
|---|---:|---:|---:|---:|---:|---:|
| v3 baseline | 8,271 (84.38%) | 571 (5.83%) | 912 (9.30%) | 22 | 26 | 0 |
| Waves 1–4 + borders | 9,062 (92.45%) | 213 (2.17%) | 515 (5.25%) | 4 | 8 | 0 |
| + Wave 5 | 9,144 (93.29%) | 155 (1.58%) | 491 (5.01%) | 4 | 8 | 0 |
| **+ Wave 6 (final)** | **9,234 (94.21%)** | **102 (1.04%)** | **456 (4.65%)** | **3** | **7** | **0** |

- **Net recovery vs v3 baseline:** **+963 `animated`**, **-469 `black` (-82.1%)**, **-456 `dim` (-50.0%)**, **-19 `static` (-86.4%)**, **-19 `flat` (-73.1%)**, **0 errors**.
- **Regressions (v3 `animated` → final non-animated):** `0` → `static`, `0` → `flat`, `2` → `black` (both `shifter - dark tides` variants whose `wave_3` length gates on `int(vav * 5) > 0`, below the synthetic harness mean energy once frame-0 `1/0` NaN is eliminated).
- **Hardware parity & workspace gates:** `l-viz` (`cargo test --workspace`, `clippy -D warnings`, `fmt`), `t-viz` (217 lib tests, `milkdrop_init_upload`, `milkdrop_p1_gate`, `milkdrop_per_pixel_megabuf`, `milkdrop_gpu_per_frame`, `milkdrop_geometry_golden`, `clippy -D warnings`, `fmt`), and `g-viz` (240 workspace tests, `clippy -D warnings`, `fmt`) all pass.

### 13.4 Post-Review Wave 7 & Compute Local-Memory VRAM Fix (2026-11-26)

19. **Custom wave `fWaveScale` parity & per-point `r/g/b/a` reset** (`l-viz` `34b1a62`):
    - Applied `fWaveScale` consistently to custom wave audio samples and reset per-point `r/g/b/a` to wave per-frame values at the start of each sample iteration, matching CPU/projectM parity.
    - Following user visual review across all remaining `black`/`dim`/`flat`/`static` presets, the verified working corpus in `p-viz-preset-pack/milkdrop` reached **9,721 / 9,802 (99.2%)** presets (81 remaining outliers cataloged under `shaders/milkdrop/debugging/`).
20. **Eliminated 5.75 GB NVIDIA per-thread local-memory (`lmem`) VRAM reservation** (`l-viz` `907050e`):
    - Moved all 10 large function-local wave/smoothing scratch arrays (`raw_l/r`, `pts_w`, `cols_w`, `pcm_l/r`, `w1/w2`, `sm1/sm2`) out of `@compute @workgroup_size(1)` stack memory into storage binding 33 `wave_data[2048..10752)` (`array<f32, 12288>` = 48 KB).
    - Live RTX 3070 peak VRAM across 25 MilkDrop presets dropped from **+5,748 MiB to +194 MiB (-96.6%)** with bit-identical GPU/CPU geometry parity (`milkdrop_geometry_golden`).

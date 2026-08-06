## Project Mission

Build **webgpu-milk**: a Rust workspace that transpiles MilkDrop-format `.milk` audio-reactive preset shaders into WebGPU-native `.wgsl` shaders, preserving as much of the original visual behavior as possible — including the NS-EEL2 math engine, per-frame/per-vertex/per-pixel equations, custom waves, custom shapes, and warp/composite pixel shaders.

The end state is two deliverables:

1. **`webgpu-milk` (library crate)** — a reusable engine that parses `.milk` presets, evaluates/transpiles their NS-EEL2 expressions and HLSL shader bodies, and emits validated WGSL + a structured "render contract" (uniforms, buffers, textures, compute/render pass layout) that a host application (e.g. a future browser- or wgpu-based MilkDrop/projectM-style visualizer) can consume.
2. **`webgpu-milk-cli` (binary crate)** — a command-line transpiler for single-file and batch conversion, with built-in `naga`-based WGSL validation and a regression/report mode for running across the shader corpus.

This is explicitly a **red/green TDD project**: every unit of new functionality (a parser rule, an NS-EEL2 builtin, an HLSL intrinsic mapping, a wave mode, a shape feature) should start with a failing test derived from a real `.milk` file or a minimal synthetic fixture, then be made to pass, then be protected by regression tests going forward. Each phase completed should be clippy and fmt clean without impacting functionaility, utilising lint only when explicitly required to enable functionality.

## Background & Prior Art (read these first)

Before writing code, research and internalize the following. Use `WebFetch`/browsing where available; otherwise reason from the descriptions here and confirm details against source when implementing:

- **projectM** (`https://github.com/projectM-visualizer/projectm`) — the canonical open-source, cross-platform, Milkdrop-compatible visualizer (LGPL-2.1, C++). Its preset parser, renderer (`Renderer/`), and expression-evaluator integration are the best available reference for correct `.milk` semantics — treat its behavior as the ground truth when the MilkDrop docs are ambiguous. Study how it structures per-frame vs. per-pixel/per-vertex evaluation, wave/shape rendering, and how it wires HLSL shader bodies into its OpenGL pipeline.
- **projectM's `hlslparser`** (`vendor/hlslparser` inside the projectM repo, forked from `unknownworlds/hlslparser`, `https://github.com/unknownworlds/hlslparser`) — a C++ HLSL parser/AST originally built for Natural Selection 2, adapted by projectM to parse MilkDrop's `shader_body` HLSL and cross-compile it to GLSL. This is the closest existing analogue to the HLSL→WGSL transpiler this project needs to build (in Rust). Study its AST design, intrinsic table, and GLSL codegen backend as a model for a WGSL backend — do not port it wholesale, but mine it for the HLSL grammar subset MilkDrop actually uses (it is *not* full HLSL — no classes, no complex resource binding models, a small fixed intrinsic set).
- **`projectm-eval`** (`https://github.com/projectM-visualizer/projectm-eval`, MIT) — projectM's standalone, portable C reimplementation of Milkdrop's original **NS-EEL2** expression parser/JIT (built with a Bison/Flex-generated grammar). This is the primary reference for exact NS-EEL2 grammar, operator precedence, function set, and runtime semantics (e.g. integer-overflow behavior on numeric conversion, which projectm-eval deliberately replicates from ns-eel2). Use its grammar files and function table as the spec for the Rust NS-EEL2 parser/evaluator in this project, rather than reverse-engineering from scratch.
- **MilkDrop3** (`https://github.com/milkdrop2077/MilkDrop3`) — a modern continuation of MilkDrop2 (adds DirectX 11, higher preset limits, etc). Useful for spotting where the format has been extended beyond the classic MilkDrop2 spec captured in `MILKDROP-PRESET-SYNTAX.md`; treat MilkDrop2 semantics as the baseline target and note (but don't block on) MilkDrop3-only extensions.
- **`MILKDROP-PRESET-SYNTAX.md`** (attached in this repo/context) — the authoritative reference for per-frame/per-vertex/per-pixel variable pools, Q/T variable bridging, custom wave/shape variable semantics, wave modes, HLSL shader intrinsics available to MilkDrop shaders (`tex2D`, `tex3D`, `GetBlur1-3`, `sin`/`cos`/`atan2` cost notes, etc.), texture samplers (`sampler_main` family, noise textures, disk textures), per-frame shader inputs (`rand_preset`, `rand_frame`, `q1..q32`/`_qa.._qh`, rotation matrix families `rot_s*`/`rot_d*`/`rot_f*`/`rot_vf*`/`rot_uf*`/`rot_rand*`), and the NS-EEL2 function reference for preset-editor equations (distinct from, but overlapping with, the shader HLSL functions). **Treat this file as the primary functional spec.**
- **`naga`** (`https://github.com/gfx-rs/naga`, now developed inside `gfx-rs/wgpu`) — the Rust shader translator/validator used by `wgpu`. Use it as a library dependency (`naga::front::wgsl::parse_str` + `naga::valid::Validator`) to programmatically validate every generated `.wgsl` file as part of both the test suite and the CLI. **Pin to a `naga`/`wgpu` release providing `naga` v29** (as of writing, `wgpu`/`naga` 29.0.1 — verify current version against `crates.io` before pinning, since this ecosystem moves fast). Note that `naga` moved into the `gfx-rs/wgpu` monorepo, so depend on the `naga` crate directly from crates.io rather than the archived standalone `gfx-rs/naga` repo.

## Repository & Test Assets

The repo already contains (or will contain) test fixtures under:

- `shaders/test-shaders/` — a **curated 37-file regression suite**, cataloged in `TEST-SHADERS.md`, covering (in increasing complexity order): empty/minimal presets, per-frame equations (single, multiple, multi-statement-per-line, multi-line, init code), per-pixel/per-vertex equations, all 16 wave modes plus 6 wave-smoothing variants, wavecode blocks (including spectrum modes), composite pixel shaders using 2D/3D noise textures, and beat-detection (bass/mid/treble) usage in wave equations. **This 37-file suite is the initial TDD target and CI gate — treat every row in `TEST-SHADERS.md` as a distinct acceptance test, and keep that file's "Status" column updated as tests go from red to green.**
- `shaders/full-shader-suite/` — the full **9,802-preset corpus**, used for large-scale regression/statistical validation only *after* the 37-file baseline passes. This is not for TDD unit tests; it's for the batch-mode CLI report (parse success %, transpile success %, naga-validation success %) with a **≥95% end-to-end success target** (parse → NS-EEL2 evaluate/transpile → HLSL→WGSL transpile → naga validate, with no fatal errors). Failures here should be triaged into new minimal regression fixtures added back into `shaders/test-shaders/`, not fixed ad hoc.

## Scope: What "full pipeline execution" means

For every `.milk` preset, the pipeline must:

1. **Parse** the MilkDrop preset text format (INI-like key/value preset params; `per_frame_*`, `per_vertex_*`/`per_pixel`, `per_frame_init_*`, wave/shape `wavecode_N_*`/`shapecode_N_*` blocks; `warp_*`/`comp_*` HLSL `shader_body` blocks; texture sampler declarations) into a structured AST/IR — independent of NS-EEL2 or HLSL parsing.
2. **Parse & represent NS-EEL2 expressions** (per-frame, per-vertex/per-pixel, per-frame-init, wave/shape init and per-point code) as an AST capable of either (a) direct interpretation, for use cases needing CPU-side evaluation (e.g. computing static/init values, or values that must be resolved before shader compile time), and (b) **code-generation into WGSL**, so that time-varying, audio-reactive, per-vertex/per-pixel equations become part of the compute/vertex/fragment shader logic rather than being pre-baked.
3. **Parse the HLSL subset** used in MilkDrop `shader_body` blocks (see the intrinsic/data-type/sampler reference in `MILKDROP-PRESET-SYNTAX.md`) into an AST, and **transpile it to WGSL**, correctly mapping: data types (`float`/`float2..4`, `half*` → `f32`/`vecN<f32>`), swizzles, intrinsics (`saturate`, `lerp`, `frac`, `lum`, `mul`, `tex2D`/`tex3D` → WGSL `textureSample`, `GetBlur1-3` → engine-provided blur textures/passes), the built-in per-frame/per-vertex shader inputs (`uv`, `uv_orig`, `rad`, `ang`, `rand_preset`, `rand_frame`, `q1..q32`, rotation-matrix families, `texsize*`, audio uniforms) as WGSL uniform/storage bindings, and the two shader stages (**warp** → feeds back into next frame's state; **composite** → display-only) as distinct WGSL entry points/pipelines.
4. **Define the render contract**: for each transpiled preset, emit a structured, serializable description of what a host renderer must supply — audio inputs (`bass`/`mid`/`treb` + attenuated variants, waveform sample buffers for custom waves), per-frame uniform buffer layout (time, fps, frame, progress, mesh size, aspect, q/t variable arrays, rotation matrices), required textures (main/blur chain, noise textures by name+resolution, disk-loaded custom textures with declared samplers), and the mesh/vertex-buffer requirements driven by per-vertex (per-pixel) equations. This contract is what makes the library reusable "in future projects similar to Project-M" — it should not assume any particular windowing/audio backend.
5. **Validate** every emitted `.wgsl` module with `naga`'s WGSL front-end parser and `Validator`, both in tests and in the CLI, and report structured pass/fail/diagnostic output.

## Suggested Architecture (propose, then confirm with the user before large refactors)

A Cargo workspace along these lines is a reasonable starting point — adjust as you learn more, but keep concerns separated so each stage is independently testable (this is essential for red/green TDD):

```
webgpu-milk/
├── Cargo.toml                # workspace
├── crates/
│   ├── milk-parser/          # .milk preset file format -> preset IR (no math/HLSL semantics)
│   ├── nseel2/                # NS-EEL2 lexer/parser/AST + reference interpreter
│   ├── nseel2-to-wgsl/        # NS-EEL2 AST -> WGSL expression/statement codegen
│   ├── hlsl-frontend/         # MilkDrop-subset HLSL lexer/parser/AST (informed by hlslparser)
│   ├── hlsl-to-wgsl/          # HLSL AST -> WGSL codegen (types, intrinsics, samplers, entry points)
│   ├── milk-ir/               # unified preset IR: params + equations + shaders + render contract
│   ├── webgpu-milk/           # top-level library crate tying the pipeline together; public API
│   └── webgpu-milk-cli/       # binary: single-file & batch transpile, naga validation, reports
├── shaders/
│   ├── test-shaders/          # 37-file curated regression corpus (already present)
│   └── full-shader-suite/     # 9,802-file full corpus (already present)
└── tests/
    └── regression/            # integration tests iterating shaders/test-shaders/*, asserting
                                # parse OK, NS-EEL2 eval/codegen OK, WGSL emitted, naga-valid
```

Key crate choices to research/confirm with `cargo search` / crates.io before depending on:
- `naga` (WGSL validation, pin to the v29-providing release — verify exact version at implementation time)
- A parser-combinator or hand-written recursive-descent approach for `milk-parser`/`nseel2`/`hlsl-frontend` (evaluate `nom`, `pest`, `chumsky`, or hand-rolled — NS-EEL2 and the MilkDrop HLSL subset are both small, quirky grammars where a hand-written parser may give better error messages and easier WGSL-targeted codegen than a generic grammar tool)
- `serde` for the render-contract IR (so it can be serialized to JSON for consumption by non-Rust host apps, e.g. a future web/WASM front end)
- `clap` for the CLI
- `insta` or similar for snapshot-testing generated WGSL output per fixture

## TDD Workflow to Follow

1. Start with `shaders/test-shaders/000-empty.milk` and `001-line.milk`: write a failing test that parses the file into `milk-parser`'s IR, get it green, commit.
2. Work through `TEST-SHADERS.md` roughly top-to-bottom (empty → per-frame → per-vertex → wave definitions → wavecode → composite shaders → beat detection), since later categories build on earlier parser/IR capabilities. For each file:
   - Add a fixture-driven test (parse → NS-EEL2/HLSL codegen → WGSL emission → naga validation) before implementing the feature it needs.
   - Implement the minimum to go green.
   - Update the `Status` column in `TEST-SHADERS.md`.
3. Once all 37 are green and naga-validated, treat them as a permanent regression gate (run on every change).
4. Build the batch-mode CLI report against `shaders/full-shader-suite/`, track the ≥95% success metric, and mine failures for new minimal fixtures added to `shaders/test-shaders/` rather than one-off fixes.
5. Keep NS-EEL2 semantics and HLSL-subset semantics decoupled from WGSL codegen concerns wherever practical, so correctness of "what does this preset mean" can be tested independently from "is the WGSL we emit valid/efficient."

## Non-Goals / Open Questions to Flag Back to the User

- Whether per-vertex/per-pixel equations should compile to a WGSL **compute shader** (writing a mesh/vertex buffer consumed by the vertex stage) or be inlined into the **vertex shader** directly — this affects mesh-size handling (`meshx`/`meshy`) and interpolation behavior described in the spec. Propose an approach early and confirm.
- How much of NS-EEL2's runtime semantics (e.g. `rand(x)`, integer-overflow-on-conversion quirks per `projectm-eval`) should be replicated exactly vs. approximated — flag any deliberate deviations.
- Custom shape instancing (up to 1024 instances/frame) likely wants WGSL instanced-draw or compute-driven approach — confirm before implementing.
- Licensing: projectM and its `hlslparser` vendor code are LGPL-2.1 / BSD-ish; do not copy code verbatim into this project without checking license compatibility with the intended license for `webgpu-milk` — port *ideas and grammar knowledge*, not source text.

## First Task

1. Set up the Cargo workspace skeleton above (empty crates, workspace `Cargo.toml`).
2. Read `000-empty.milk` and `001-line.milk` from `shaders/test-shaders/` (locate/inspect them in the repo; if not present, note that they need to be added) and write the first failing parser test in `milk-parser`.
3. Report back the proposed workspace layout and crate dependency choices for confirmation before proceeding further.

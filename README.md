# `l-viz` (lib-viz)

[![Crates.io](https://img.shields.io/badge/crates.io-v0.9.0--beta.1-orange)](https://crates.io/crates/l-viz)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-2024%20%2F%201.98%2B-purple)](Cargo.toml)
[![Naga](https://img.shields.io/badge/naga-v30%20valid-success)](crates/hlsl-to-wgsl)

**`l-viz`** is a modular shader transpilation, AST compilation, and audio-reactive visualization library written in Rust. It serves as the unified shader ingestion and execution core for the **`p-viz`** (project-viz) ecosystem, translating MilkDrop (`.milk` / HLSL / NS-EEL2), Shadertoy (GLSL / JSON), and ISF 2.x (GLSL + JSON metadata) directly to Naga-validated WGSL targeting a frozen WebGPU render contract.

```
                  ┌──────────────────────────────────────────────┐
                  │                 p-viz ecosystem              │
                  └──────────────────────┬───────────────────────┘
                                         │
                 ┌───────────────────────┴───────────────────────┐
                 │                                               │
                 ▼                                               ▼
     ┌───────────────────────┐                       ┌───────────────────────┐
     │         t-viz         │                       │         g-viz         │
     │     (Terminal TUI)    │                       │   (Desktop GUI/wgpu)  │
     └───────────┬───────────┘                       └───────────┬───────────┘
                 │                                               │
                 └───────────────────────┬───────────────────────┘
                                         │
                                         ▼
                             ┌───────────────────────┐
                             │         l-viz         │
                             │  (lib-viz Core Engine)│
                             └───────────┬───────────┘
                                         │
          ┌──────────────────────────────┼──────────────────────────────┐
          ▼                              ▼                              ▼
 ┌─────────────────┐            ┌─────────────────┐            ┌─────────────────┐
 │    MilkDrop     │            │    Shadertoy    │            │    ISF 2.x      │
 │ (.milk / HLSL / │            │ (GLSL / JSON)   │            │ (Interactive    │
 │  NS-EEL2 Math)  │            │ (Multipass/iCh) │            │  Shader Format) │
 └─────────────────┘            └─────────────────┘            └─────────────────┘
```

---

## Workspace Crates

Downstream applications only need to depend on [`l-viz`](crates/l-viz); all internal crates are namespaced under `l-viz-*` on crates.io.

| Package | Path | Description |
|---|---|---|
| `l-viz` | [`crates/l-viz`](crates/l-viz) | Top-level facade unifying MilkDrop, ISF, and Shadertoy contract transpilation and engine re-exports. |
| `l-viz-milk-parser` | [`crates/milk-parser`](crates/milk-parser) | Line/block-level parser for `.milk` preset configuration, shaders, and equations. |
| `l-viz-milk-ir` | [`crates/milk-ir`](crates/milk-ir) | Intermediate representation for MilkDrop presets, shapes, waves, and render contract schema. |
| `l-viz-milkdrop-engine` | [`crates/milkdrop-engine`](crates/milkdrop-engine) | MilkDrop CPU equation & geometry evaluation engine (fallback + parity reference). |
| `l-viz-nseel2` | [`crates/nseel2`](crates/nseel2) | Tokenizer, AST parser, and reference interpreter for Winamp NS-EEL2 math. |
| `l-viz-nseel2-to-wgsl` | [`crates/nseel2-to-wgsl`](crates/nseel2-to-wgsl) | Compiler lowering NS-EEL2 per-frame, per-vertex, custom-wave, and custom-shape programs to WGSL compute modules. |
| `l-viz-hlsl-frontend` | [`crates/hlsl-frontend`](crates/hlsl-frontend) | Lexer, preprocessor, AST, and parser for the MilkDrop subset of HLSL. |
| `l-viz-hlsl-to-wgsl` | [`crates/hlsl-to-wgsl`](crates/hlsl-to-wgsl) | Direct AST-level lowering from MilkDrop HLSL to Naga-validated WGSL (zero GLSL intermediary). |
| `l-viz-glsl-frontend` | [`crates/glsl-frontend`](crates/glsl-frontend) | Shared GLSL lexer, preprocessor, parser, and AST for fragment shaders. |
| `l-viz-glsl-to-wgsl` | [`crates/glsl-to-wgsl`](crates/glsl-to-wgsl) | Shared GLSL AST to Naga-validated WGSL lowerer targeting the frozen render contract. |
| `l-viz-isf-frontend` | [`crates/isf-frontend`](crates/isf-frontend) | ISF 2.x JSON metadata header parser (including `PASSES` declarations) and GLSL frontend integration. |
| `l-viz-isf-to-wgsl` | [`crates/isf-to-wgsl`](crates/isf-to-wgsl) | ISF 2.x single- and multi-pass metadata mapping, `sampler2D` parameter resolution, and contract-bound WGSL code generation. |
| `l-viz-shadertoy-frontend` | [`crates/shadertoy-frontend`](crates/shadertoy-frontend) | Shadertoy JSON/GLSL frontend supporting `Common`, `Buffer A..D`, and `Image` passes. |
| `l-viz-shadertoy-to-wgsl` | [`crates/shadertoy-to-wgsl`](crates/shadertoy-to-wgsl) | Shadertoy multipass lowering and `sampler2D` parameter resolution to contract WGSL. |
| `l-viz-cli` *(unpublished)* | [`crates/l-viz-cli`](crates/l-viz-cli) | Workspace CLI for single-file transpilation, Naga validation, and corpus-wide batch reports. |

---

## The Frozen Render Contract

`l-viz` compiles shaders against a **deterministic, frozen WebGPU render contract** (full specification in [`docs/RENDER-CONTRACT.md`](docs/RENDER-CONTRACT.md)). Any rendering host (`t-viz`, `g-viz`, or custom `wgpu` engines) implementing this contract executes `l-viz` output without per-format special casing. For preset authors, see [`docs/COMPATIBILITY.md`](docs/COMPATIBILITY.md) (format support & constraints) and [`docs/SHADER-DEVELOPMENT.md`](docs/SHADER-DEVELOPMENT.md) (authoring native WGSL, ISF, Shadertoy, and MilkDrop presets).

### 1. MilkDrop Render Graph Pipeline

```
Audio Snapshot (FFT + Waveform)
             │
             ▼
  [Per-Frame + Per-Vertex Compute] ──► q_vars (@25), megabuf/gmegabuf (@27/28), warp_field (@35 → @31)
             │
             ▼
     [Geometry Compute Pass] ────────► geom_vertices (@29) via geom_plan (@30), wave_data (@33)
             │
             ▼
       [1. Warp Pass] ───────────────► feedback texture (samples previous feedback + warp field)
             │
             ▼
      [2. Decay Pass] ───────────────► feedback texture (default warp only; custom warps manage own decay)
             │
             ▼
     [3. Geometry Pass] ─────────────► feedback texture (custom shapes/waves, builtin wave, motion vectors)
             │
             ▼
      [4. Border Pass] ──────────────► feedback texture (outer ob_* and inner ib_* borders)
             │
             ▼
   [5. Cascading Blur Passes] ───────► blur1 (1/4), blur2 (1/8), blur3 (1/16) — projectM size ladder
             │
             ▼
     [6. Composite Pass] ────────────► final target (custom comp_* or synthesized MilkDrop 1.x defaults)
             │
             ▼
    [7. Video Echo Pass] ────────────► final target (default warp only, display-only blend)
```

### 2. Group 0 Resource Bindings (`@group(0)`)

| Binding | Resource Type | Role |
|:---:|---|---|
| `@binding(0)` | `var<uniform>` | Frozen 304-byte `Uniforms` block (Part A). |
| `@binding(1)` | `var<storage, read_write>` | 512-band FFT spectrum buffer (`array<f32, 512>`). |
| `@binding(2)` | `var<uniform>` *(optional)* | ISF per-effect `IsfUniforms` buffer. |
| `@binding(3)` | `texture_2d<f32>` | Previous-frame feedback / `sampler_main` texture. |
| `@binding(4..23)` | `texture_*` / `sampler` | `iChannel0..9`: texture at `4 + 2n`, sampler at `5 + 2n`. MilkDrop maps `noise_lq/mq/hq` (1..3), `noisevol_hq` (4), `blur1..3` (5..7), `rand00..15` (8), `texpack` (9). Shadertoy/ISF map audio at `iChannel0` and support `2D`, `Cube`, and `3D` channel views. |
| `@binding(24)` | `sampler` | Global filtering sampler for feedback / `sampler_main`. |
| `@binding(25)` | `var<storage, read_write>` | `MilkDropUniforms`: `q1..q32` + warp/echo scalars (`dx..rot`, `echo_zoom/alpha/orient`). |
| `@binding(26)` | `var<uniform>` | Composite `hue_color: vec4<f32>` tint (peak-normalized). |
| `@binding(27)` | `var<storage, read_write>` | `megabuf: array<f32, 1048576>` (per-preset persistent storage). |
| `@binding(28)` | `var<storage, read_write>` | `gmegabuf: array<f32, 1048676>` (`1,048,576` global slots + `100` `reg00..reg99` slots). |
| `@binding(29)` | `var<storage, read_write>` | `geom_vertices: array<f32>` (`VERTEX \| STORAGE`, 8 floats/vertex `[x,y,r,g,b,a,u,v]`). |
| `@binding(30)` | `var<storage, read_write>` | `geom_plan: array<u32>` (draw plan header + `[slot, inst, base, count]` quads). |
| `@binding(31)` | `var<storage, read_write>` | `geom_consts: array<f32, 1600>` (`[0..64)` frame/wave/MV constants + `[49]` valid flag + `[64..1600)` 32×24×2 warp field). |
| `@binding(32)` | `var<storage, read_write>` | `shape_state: array<f32>` (persistent custom shape + custom wave state). |
| `@binding(33)` | `var<storage, read_write>` | `wave_data: array<f32, 12288>` (`[0..2048)` host audio `[bins_l, bins_r, wave_l, wave_r]` + `[2048..10752)` GPU compute scratch space). |
| `@binding(34)` | `var<storage, read_write>` | `frame_state: array<f32>` *(optional)* — persistent per-frame user variables. |
| `@binding(35)` | `var<storage, read_write>` | `warp_field` *(optional, per-frame stage)* — alias of binding 31 at byte offset 256 (`geom_consts[64..]`). |

### 3. Frozen `Uniforms` Layout (`@binding(0)`, 304 bytes, std140)

```wgsl
struct Uniforms {
    bass: f32,                                // offset 0
    mid: f32,                                 // offset 4
    treble: f32,                              // offset 8
    total_energy: f32,                        // offset 12
    spectral_flux: f32,                       // offset 16
    beat: u32,                                // offset 20
    time: f32,                                // offset 24
    delta_time: f32,                          // offset 28
    resolution: vec2<f32>,                    // offset 32
    bass_att: f32,                            // offset 40
    mid_att: f32,                             // offset 44
    treble_att: f32,                          // offset 48
    total_energy_att: f32,                    // offset 52
    i_audio_level_l: f32,                     // offset 56
    i_audio_level_r: f32,                     // offset 60
    i_audio: f32,                             // offset 64
    i_date_year: f32,                         // offset 68
    i_date_month: f32,                        // offset 72
    i_date_day: f32,                          // offset 76
    i_date_seconds: f32,                      // offset 80
    progress: f32,                            // offset 84
    frame: u32,                               // offset 88
    // 4 bytes implicit alignment padding (92..96)
    i_channel_resolution: array<vec4<f32>, 10>, // offset 96 (160 bytes)
    i_mouse: vec4<f32>,                       // offset 256
    i_mouse_button: u32,                      // offset 272
    i_sample_rate: f32,                       // offset 276
    // 8 bytes implicit alignment padding (280..288)
    rand_frame: vec4<f32>,                    // offset 288
};                                            // total: 304 bytes
```

### 4. MilkDrop Sampler Prefixes & Canonical Resolution

MilkDrop HLSL sampler prefixes encode filtering and addressing modes; `l-viz` canonicalizes them onto shared slots and applies UV wrap/clamp overrides (`fract` vs `clamp`):

| Prefix | Filter Mode | Address Mode | Example | Resolved Binding |
|---|---|---|---|---|
| `fw_` | Linear | Repeat (Wrap) | `sampler_fw_clouds` | `@binding(22)` / `@binding(23)` |
| `fc_` | Linear | Clamp | `sampler_fc_main` | `@binding(3)` / `@binding(24)` |
| `pw_` | Point | Repeat (Wrap) | `sampler_pw_noise_lq` | `@binding(6)` / `@binding(7)` |
| `pc_` | Point | Clamp | `sampler_pc_main` | `@binding(3)` / `@binding(24)` |
| `bw_` | Bilinear | Repeat (Wrap) | `sampler_bw_lichen` | `@binding(22)` / `@binding(23)` |
| `bc_` | Bilinear | Clamp | `sampler_bc_main` | `@binding(3)` / `@binding(24)` |

---

## Quick Start & Usage

Add `l-viz` to your `Cargo.toml`:

```toml
[dependencies]
l-viz = "0.9.0-beta.1"
```

### Transpiling a MilkDrop (`.milk`) Preset

```rust
use l_viz::transpile_contract;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let preset_source = std::fs::read_to_string("presets/example.milk")?;
    let contract = transpile_contract(&preset_source)?;

    if let Some(warp_wgsl) = contract.warp {
        println!("// Warp Shader WGSL:\n{warp_wgsl}");
    }
    if let Some(comp_wgsl) = contract.composite {
        println!("// Composite Shader WGSL:\n{comp_wgsl}");
    }
    Ok(())
}
```

### Transpiling an ISF 2.x (`.fs`) Shader

```rust
use l_viz::{isf_inputs, transpile_isf};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let isf_source = std::fs::read_to_string("presets/isf/example.fs")?;
    let outcome = transpile_isf(&isf_source)?;
    assert!(outcome.validated, "validation error: {:?}", outcome.error);

    let inputs = isf_inputs(&isf_source)?;
    println!("{} ISF inputs, {} pass(es)", inputs.len(), outcome.passes.len().max(1));
    println!("{}", outcome.wgsl);
    Ok(())
}
```

### Transpiling a Shadertoy (`.json` / GLSL) Shader

```rust
use l_viz::transpile_shadertoy;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let st_source = std::fs::read_to_string("presets/shadertoy/example.json")?;
    let outcome = transpile_shadertoy(&st_source)?;
    assert!(outcome.validated, "validation error: {:?}", outcome.error);

    println!("Transpiled {} pass(es)", outcome.passes.len());
    println!("{}", outcome.wgsl);
    Ok(())
}
```

### Workspace CLI Tool

```bash
# Transpile a single .milk preset with Naga validation
cargo run -p l-viz-cli -- transpile shaders/milkdrop/test-shaders/101-per_frame.milk

# Batch reports across curated regression suites (supports nested folders and .zip archives)
cargo run -p l-viz-cli -- report shaders/milkdrop/test-shaders
cargo run -p l-viz-cli -- isf-report shaders/isf/test-shaders
cargo run -p l-viz-cli -- shadertoy-report shaders/shadertoy/test-shaders
```

---

## Verification & Status

- **MilkDrop:** **9,713 / 9,713 (100%)** curated presets in `p-viz-preset-pack/milkdrop` and **47/47 (100%)** CI regression fixtures (`70/70` blocks) parse and pass Naga validation (see [`docs/MILKDROP-TEST-SHADERS.md`](docs/MILKDROP-TEST-SHADERS.md)). Direct HLSL/NS-EEL2 AST → WGSL compilation with GPU compute per-frame, per-vertex warp field, custom waves, custom shapes, builtin waves, and motion vectors.
- **ISF 2.x:** **395 / 395 (100%)** curated presets in `p-viz-preset-pack/isf` and **54/54 (100%)** CI regression fixtures parse and pass Naga validation, including full multi-pass ISF 2.0 (`PASSES`, `PASSINDEX`, `FLOAT` buffers, custom `WIDTH`/`HEIGHT`, persistent ping-pong targets, and `sampler2D` helper specialization; see [`docs/ISF-TEST-SHADERS.md`](docs/ISF-TEST-SHADERS.md)).
- **Shadertoy:** **351 / 351 (100%)** curated presets in `p-viz-preset-pack/shadertoy` and **24/24 (100%)** CI regression fixtures parse and pass Naga validation, including linear float multipass buffers (`Buffer A..D`), `Common`, cubemaps, volume textures, `iFrame` / `FRAMEINDEX` contract binding, and `sampler2D` helper parameters (see [`docs/SHADERTOY-TEST-SHADERS.md`](docs/SHADERTOY-TEST-SHADERS.md)).
- **Total Verified Pack:** **10,459 / 10,459 (100%)** across [p-viz-preset-pack](https://github.com/p-viz/p-viz-preset-pack).
- **Zero GLSL Intermediary:** Direct AST → WGSL lowering validated via Naga `v30`.

---

## Acknowledgments & References

Development of `l-viz` referenced the following open-source projects for MilkDrop, NS-EEL2, and HLSL semantics and visual parity:

- [**projectM**](https://github.com/projectM-visualizer/projectm) — MilkDrop rendering semantics, blur/aspect conventions, and test fixtures.
- [**projectm-eval**](https://github.com/projectM-visualizer/projectm-eval) — NS-EEL2 math evaluation and control-flow parity reference.
- [**Unknown Worlds `hlslparser`**](https://github.com/unknownworlds/hlslparser) (and [projectM's vendored fork](https://github.com/projectM-visualizer/projectm/tree/master/vendor/hlslparser)) — HLSL shader grammar and MilkDrop intrinsic reference.
- [**MilkDrop3**](https://github.com/milkdrop2077/MilkDrop3) — Preset behavior and visual parity reference.

---

## Support

If you enjoy the **p-viz** ecosystem and would like to support ongoing development:

[![ko-fi](https://ko-fi.com/img/githubbutton_sm.svg)](https://ko-fi.com/W8X72CBCCI)

---

## License

This project is licensed under the [MIT License](LICENSE).

**Third-party test fixtures and presets (repository only, excluded from published crates):**
- MilkDrop regression fixtures `000`–`261` and `300` in [`shaders/milkdrop/test-shaders/`](shaders/milkdrop/test-shaders) are adapted from [projectM](https://github.com/projectM-visualizer/projectm)'s test suite (LGPL-2.1) and are used solely as repository regression fixtures; they are not included in published `crates.io` packages. All remaining fixtures in `shaders/milkdrop/test-shaders/` and all fixtures in `shaders/isf/test-shaders/` and `shaders/shadertoy/test-shaders/` are original to this project.
- Temporary triage presets placed under `shaders/*/debugging/` during development remain unmodified from their original authors and are excluded from published crates.

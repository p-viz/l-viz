# `l-viz` (lib-viz)

[![Crates.io](https://img.shields.io/badge/crates.io-v0.1.0-orange)](https://crates.io)
[![License](https://img.shields.io/badge/license-MIT%2FApache--2.0-blue)](LICENSE)
[![Rust](https://img.shields.io/badge/rust-2024%20%2F%201.96%2B-purple)](Cargo.toml)
[![Naga](https://img.shields.io/badge/naga-v30%20valid-success)](crates/hlsl-to-wgsl)

**`l-viz`** is a high-performance, modular shader transpilation, AST compilation, and audio-reactive visualization library written in Rust. It serves as the unified shader ingestion and execution core for the **`p-viz`** (project-viz) ecosystem.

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
     │     (Terminal TUI)    │                       │   (Desktop GUI/Vulkan)│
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
 │    MilkDrop     │            │    ShaderToy    │            │    ISF 2.0      │
 │ (.milk / HLSL / │            │ (GLSL / JSON)   │            │ (Interactive    │
 │  NSEEL2 Math)   │            │ (Multipass/iCh) │            │  Shader Format) │
 └─────────────────┘            └─────────────────┘            └─────────────────┘
```

---

## Workspace Crates

| Crate | Path | Description |
|---|---|---|
| [`l-viz`](crates/l-viz) | `crates/l-viz` | Top-level facade providing unified pipeline and contract transpilation. |
| [`l-viz-cli`](crates/l-viz-cli) | `crates/l-viz-cli` | CLI for single-file conversions, Naga validation, and corpus-wide batch reports. |
| [`milk-parser`](crates/milk-parser) | `crates/milk-parser` | Line/block-level parser for `.milk` preset configuration and equations. |
| [`milk-ir`](crates/milk-ir) | `crates/milk-ir` | Intermediate representation for MilkDrop presets, shapes, and waves. |
| [`hlsl-frontend`](crates/hlsl-frontend) | `crates/hlsl-frontend` | Lexer, preprocessor, AST, and parser for HLSL shader code. |
| [`hlsl-to-wgsl`](crates/hlsl-to-wgsl) | `crates/hlsl-to-wgsl` | AST-level lowering from HLSL to idiomatic, Naga-validated WGSL. |
| [`isf-frontend`](crates/isf-frontend) | `crates/isf-frontend` | Lexer, preprocessor, AST, parser and JSON metadata header for ISF 2.x GLSL shaders. |
| [`isf-to-wgsl`](crates/isf-to-wgsl) | `crates/isf-to-wgsl` | AST-level lowering from ISF GLSL to Naga-validated WGSL fragment modules (contract binding). |
| [`nseel2`](crates/nseel2) | `crates/nseel2` | Tokenizer, AST parser, and fast interpreter for Winamp EEL2 math. |
| [`nseel2-to-wgsl`](crates/nseel2-to-wgsl) | `crates/nseel2-to-wgsl` | Compiler lowering NSEEL2 per-frame/per-vertex/per-pixel equations to WGSL compute & fragment code. |

---

## The Frozen Render Contract

`l-viz` compiles shaders against a **deterministic, frozen WebGPU render contract** (Part A & Part B). Any rendering frontend (`t-viz`, `g-viz`, or custom engines) implementing this contract can execute `l-viz` output without modification.

### 1. Render Graph Pipeline

A full visualization frame executes the following node graph:

```
Audio Snapshot (FFT + Waveform)
             │
             ▼
   [Math Engine / EEL2] ───(Per-Frame & Q-Variables)───┐
             │                                          │
             ▼                                          ▼
     [1. Decay Pass] ───────────────────────► [Uniform & Storage Buffers]
             │                                          │
             ▼                                          │
    [2. Geometry Pass] (Custom Shapes & Waves)          │
             │                                          │
             ▼                                          │
      [3. Warp Pass] ◄──────────────────────────────────┤
             │                                          │
             ▼                                          │
   [4. Composite Pass] ◄────────────────────────────────┘
             │
             ▼
      Final Output (Target View / Screen)
```

1. **Decay Pass:** Applies exponential decay / darkens feedback textures (`render_target.rgba *= decay`).
2. **Geometry Pass:** Evaluates custom waves (1024-point dynamic line strips) and custom shapes (instanced polygons/sprites).
3. **Warp Pass:** Fragment shader computing non-linear spatial UV feedback displacement, zooming, warping, and motion vectors.
4. **Composite Pass:** Post-processing fragment shader computing final color grading, inversions, solarization, edge detection, and tone mapping.

---

### 2. Group 0 Resource Bindings Table

All shaders expect uniform buffers, storage buffers, textures, and samplers bound under **`@group(0)`**:

| Binding | Resource Type | Identifier / Name | Description |
|:---:|---|---|---|
| `@binding(0)` | `var<uniform>` | `uniforms: Uniforms` | Global render & audio uniform struct (112+ bytes aligned). |
| `@binding(1)` | `var<storage, read>` | `fft_bins: array<f32, 512>` | 512-band logarithmic FFT spectrum buffer. |
| `@binding(3)` | `var tex_main` | `texture_2d<f32>` | Previous frame feedback texture (RGBA8 / RGBA16F). |
| `@binding(4)` | `var tex_audio` | `texture_2d<f32>` | 2D audio history texture (row 0: FFT bins, row 1: waveform). |
| `@binding(5)` | `var samp_audio` | `sampler` | Linear clamp sampler for audio texture. |
| `@binding(6)` | `var tex_noise_lq` | `texture_2d<f32>` | 256×256 Low-frequency linear noise texture. |
| `@binding(7)` | `var samp_noise_lq`| `sampler` | Linear repeat/wrap sampler for noise LQ. |
| `@binding(8)` | `var tex_noise_mq` | `texture_2d<f32>` | 256×256 Mid-frequency linear noise texture. |
| `@binding(9)` | `var samp_noise_mq`| `sampler` | Linear repeat/wrap sampler for noise MQ. |
| `@binding(10)`| `var tex_noise_hq` | `texture_2d<f32>` | 256×256 High-frequency noise texture. |
| `@binding(11)`| `var samp_noise_hq`| `sampler` | Linear repeat/wrap sampler for noise HQ. |
| `@binding(12)`| `var tex_noisevol_hq`| `texture_2d<f32>` | 32×32×32 (1024×32 atlas) 3D volume noise. |
| `@binding(13)`| `var samp_noisevol_hq`| `sampler` | Linear repeat/wrap sampler for volume noise. |
| `@binding(14)`| `var tex_blur1` | `texture_2d<f32>` | 1/2-resolution cascading Gaussian blur texture. |
| `@binding(15)`| `var samp_blur1`| `sampler` | Linear clamp sampler for blur 1. |
| `@binding(16)`| `var tex_blur2` | `texture_2d<f32>` | 1/4-resolution cascading Gaussian blur texture. |
| `@binding(17)`| `var samp_blur2`| `sampler` | Linear clamp sampler for blur 2. |
| `@binding(18)`| `var tex_blur3` | `texture_2d<f32>` | 1/8-resolution cascading Gaussian blur texture. |
| `@binding(19)`| `var samp_blur3`| `sampler` | Linear clamp sampler for blur 3. |
| `@binding(20)`| `var tex_rand` | `texture_2d<f32>` | 16-tile randomized noise atlas (`rand00`..`rand15`). |
| `@binding(21)`| `var samp_rand` | `sampler` | Linear repeat/wrap sampler for rand atlas. |
| `@binding(22)`| `var tex_texpack` | `texture_2d<f32>` | Active MilkDrop texture-pack asset (e.g. `clouds`, `lichen`, `rose`). |
| `@binding(23)`| `var samp_texpack`| `sampler` | Texture-pack sampler (supports wrap/clamp). |
| `@binding(24)`| `var samp_main` | `sampler` | Linear/bilinear wrap sampler for feedback texture. |
| `@binding(25)`| `var<storage, read>` | `q_vars: array<f32, 44>` | Dynamic Q-variables evaluated by CPU/GPU math engine (`q1`..`q32`). |
| `@binding(26)`| `var tex_hue` | `texture_2d<f32>` | Hue color cycle lookup map. |

---

### 3. Uniform Buffer Layout (`Uniforms`)

```rust
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct ShaderUniforms {
    pub resolution: [f32; 2],       // vec2f: (width, height) in pixels
    pub time: f32,                  // f32: elapsed time in seconds
    pub delta_time: f32,            // f32: frame delta time (~0.0166 at 60 FPS)
    pub bass: f32,                  // f32: instant bass band energy (20-320 Hz)
    pub mid: f32,                   // f32: instant mid band energy (320-2800 Hz)
    pub treble: f32,                // f32: instant treble band energy (2800-16000 Hz)
    pub bass_rel: f32,              // f32: relative bass energy (normalized to mean)
    pub mid_rel: f32,               // f32: relative mid energy
    pub treble_rel: f32,            // f32: relative treble energy
    pub total_energy: f32,          // f32: integrated audio spectral sum
    pub spectral_flux: f32,         // f32: spectral difference onset metric
    pub beat: f32,                  // f32: 1.0 on beat trigger, decayed to 0.0
    pub i_audio_level: [f32; 2],    // vec2f: (left_rms, right_rms)
    pub i_date: [f32; 4],           // vec4f: (year, month, day, seconds_in_day)
    pub mouse: [f32; 4],            // vec4f: (x, y, click_x, click_y)
    pub rand_frame: [f32; 4],       // vec4f: 4 random floats regenerated each frame
    pub rand_preset: [f32; 4],      // vec4f: 4 random floats fixed per preset
    pub decay: f32,                 // f32: preset feedback decay factor (e.g. 0.98)
    pub aspect: f32,                // f32: aspect ratio (width / height)
    pub _pad: [f32; 2],             // 8 bytes padding for 16-byte alignment
}
```

In WGSL:
```wgsl
struct Uniforms {
    resolution: vec2f,
    time: f32,
    delta_time: f32,
    bass: f32,
    mid: f32,
    treble: f32,
    bass_rel: f32,
    mid_rel: f32,
    treble_rel: f32,
    total_energy: f32,
    spectral_flux: f32,
    beat: f32,
    i_audio_level: vec2f,
    i_date: vec4f,
    mouse: vec4f,
    rand_frame: vec4f,
    rand_preset: vec4f,
    decay: f32,
    aspect: f32,
};
@group(0) @binding(0) var<uniform> uniforms: Uniforms;
```

---

### 4. Sampler Prefixes & Canonical Resolution

MilkDrop HLSL shaders use sampler naming conventions to specify filtering and addressing modes. `l-viz` canonicalizes all variations to their shared binding slots:

| Prefix | Filter Mode | Address Mode | Example Identifier | Resolved Binding |
|---|---|---|---|---|
| `fw_` | Linear (Filter) | Repeat (Wrap) | `sampler_fw_clouds` | `@binding(22)` / `@binding(23)` |
| `fc_` | Linear (Filter) | Clamp | `sampler_fc_main` | `@binding(3)` / `@binding(24)` |
| `pw_` | Point (Nearest) | Repeat (Wrap) | `sampler_pw_noise_lq` | `@binding(6)` / `@binding(7)` |
| `pc_` | Point (Nearest) | Clamp | `sampler_pc_main` | `@binding(3)` / `@binding(24)` |
| `bw_` | Bilinear | Repeat (Wrap) | `sampler_bw_lichen` | `@binding(22)` / `@binding(23)` |
| `bc_` | Bilinear | Clamp | `sampler_bc_main` | `@binding(3)` / `@binding(24)` |

---

### 5. Fragment Shader Interface

Every compiled fragment shader exports a standard `@fragment fn fs_main`:

```wgsl
struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
    @location(1) uv_orig: vec2f,
    @location(2) rad_ang: vec2f, // (rad, ang) where rad = length(uv - 0.5)*sqrt(2)
};

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    // Custom transpiled shader body...
    return vec4f(ret, 1.0);
}
```

---

## Quick Start & Usage

Add `l-viz` to your `Cargo.toml`:

```toml
[dependencies]
l-viz = { path = "path/to/l-viz/crates/l-viz" }
```

### Transpiling a `.milk` Preset

```rust
use l_viz::transpile_contract;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let preset_source = std::fs::read_to_string("presets/Geiss - Chrome.milk")?;
    
    // Transpile directly against the Frozen Render Contract
    let contract = transpile_contract(&preset_source)?;
    
    if let Some(warp_wgsl) = contract.warp {
        println!("// Warp Shader WGSL:\n{warp_wgsl}");
    }
    
    if let Some(comp_wgsl) = contract.composite {
        println!("// Composite Shader WGSL:\n{comp_wgsl}");
    }
    
    if let Some(pp_wgsl) = contract.per_pixel {
        println!("// Per-Pixel Math WGSL:\n{pp_wgsl}");
    }

    Ok(())
}
```

### Transpiling an ISF (`Interactive Shader Format 2.x`) Shader

```rust
use l_viz::transpile_isf;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let isf_source = std::fs::read_to_string("presets/isf/Rainbow.fs")?;

    // Parse the GLSL body + JSON metadata header into an AST, lower it to a
    // naga-valid WGSL fragment module targeting the frozen render contract.
    let outcome = transpile_isf(&isf_source)?;
    assert!(outcome.validated);

    // Declared input uniforms (for bind-group construction) are also exposed.
    let inputs = l_viz::isf_inputs(&isf_source)?;
    println!("{} inputs: {:?}", inputs.len(), inputs);

    println!("// Fragment shader WGSL:\n{}", outcome.wgsl);
    Ok(())
}
```

ISF support builds on the same tokenizer → parser → AST → codegen pipeline as
the MilkDrop path: `isf-frontend` (lexer/preprocessor/parser + ISF metadata
header) and `isf-to-wgsl` (typed AST lowering to contract-bound fragment WGSL,
no GLSL text intermediary). The regression corpus lives in
`shaders/isf/test-shaders/` and is cataloged in `docs/ISF-TEST-SHADERS.md`.

### Using the CLI Tool

```bash
# Transpile single preset with Naga validation
cargo run -p l-viz-cli -- transpile presets/test.milk --out /tmp/wgsl_out

# Transpile an ISF 2.x shader with Naga validation
cargo run -p l-viz-cli -- isf-transpile presets/isf/shader.fs --out /tmp/shader.fs.wgsl

# Batch report across a tree of ISF shaders
cargo run -p l-viz-cli -- isf-report shaders/isf/test-shaders --json report.json

# Run batch report across curated MilkDrop regression corpus
cargo run -p l-viz-cli -- report shaders/milkdrop/test-shaders/ --json report.json
```

---

## Verification & Status

- **MilkDrop Transpilation:** 100% parse and Naga validation rate across debugging suite (1516/1516).
- **Per-Pixel & Math Engine:** WebGPU compute + fragment math equation lowering complete.
- **Corpus Coverage:** >93% valid on 9,800+ full community preset archive.
- **Zero GLSL Intermediary:** Direct HLSL AST → WGSL translation.
- **ISF (WGSL-IN) Migration:** `isf-frontend` + `isf-to-wgsl` ship a tokenizer/
  parser/AST/codegen pipeline for ISF 2.x GLSL (no regex rewriting, no GLSL
  intermediary). The 20-fixture `shaders/isf/test-shaders/` regression corpus is
  100% parse + naga-valid (see `docs/ISF-TEST-SHADERS.md`); the full 157-preset
  corpus baseline is tracked per-phase there.

---

## License

This project is licensed under the [MIT License](LICENSE).

Third-party shader presets included in this repository are provided by their original authors and remain unmodified. These presets may be subject to their own license terms (typically Creative Commons). See individual preset files for attribution and license details.

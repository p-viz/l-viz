# MilkDrop Test Shader Suite & Validation Plan — l-viz

Every `.milk` file below is enforced by the **permanent CI regression gate**
(`crates/l-viz/tests/regression.rs`): each preset must parse, and every
NS-EEL2 code block and HLSL shader body it contains must transpile to WGSL that
passes naga validation. The batch CLI mirrors this over the curated corpus:

```
cargo run -p l-viz-cli -- report shaders/milkdrop/test-shaders --json report.json
```

### Category 1: Empty/Basic Presets
| File | What It Tests | Status |
|------|---------------|--------|
| `000-empty.milk` | Minimal preset (single preset param, no equations or shaders) | parse PASS |
| `001-line.milk` | Basic preset with `fDecay=0`, `nWaveMode=6`, multiple preset params | parse PASS | 

### Category 2: Per-Frame Equations
| File | What It Tests | Status |
|------|---------------|--------|
| `100-square.milk` | Preset params only with `per_frame_1000/1001` comment markers | WGSL emit + naga PASS
| `101-per_frame.milk` | Single `per_frame` equation (`ib_r` oscillating with `sin(time)`) | WGSL emit + naga PASS
| `102-per_frame3.milk` | Multiple `per_frame` equations (RGB oscillating at different rates) | WGSL emit + naga PASS
| `103-multiple-eqn.milk` | Multiple equations on a single line (semicolon-separated) | WGSL emit + naga PASS
| `104-continued-eqn.milk` | Equation spanning two lines | WGSL emit + naga PASS
| `105-per_frame_init.milk` | `per_frame_init` code (`SPEED` custom variable initialization) | WGSL emit + naga PASS

### Category 3: Per-Vertex Equations
| File | What It Tests | Status |
|------|---------------|--------|
| `110-per_pixel.milk` | `per_pixel` equation (`zoom` varies with `rad` for perspective effect) | WGSL emit + naga PASS

### Category 4: Wave Definitions (per-point)
| File | What It Tests | Status |
|------|---------------|--------|
| `200-wave.milk` through `215-wave.milk` (16 files) | Various wave modes (0-15), different wave parameters | `WAVE IR PASS` (modes) |
| `240-wave-smooth-00.milk` through `245-wave-smooth-100.milk` (6 files) | Smoothing parameter variations (0, 1, 80, 90, 99, 100) | `WAVE IR PASS` (smoothing) |

### Category 5: Wavecode Blocks
| File | What It Tests | Status |
|------|---------------|--------|
| `250-wavecode.milk` | Standard `wavecode_0_enabled` block with `per_point` equations | `WGSL emit + naga PASS` |
| `251-wavecode-spectrum.milk` | Wavecode with spectrum mode (`value1`/`value2` audio samples) | `WGSL emit + naga PASS` |
| `252-wavecode-spectrum2.milk` | Multi-wave spectrum with RGB channels at different positions | `WGSL emit + naga PASS` | 

### Category 6: Composite Shaders (pixel shader bodies)
| File | What It Tests | Status |
|------|---------------|--------|
| `260-compshader-noise_lq.milk` | 2D noise texture sampling via `tex2D(sampler_fw_noise_lq, uv)` | `WGSL emit + naga PASS` |
| `261-compshader-noisevol_lq.milk` | 3D noise volume texture via `tex3D` with time-based slicing | `WGSL emit + naga PASS` | 

### Category 7: Custom Shapes
| File | What It Tests | Status |
|------|---------------|--------|
| `270-shape-simple.milk` | Basic enabled shape with `shapecode_0_*` params | `SHAPE IR PASS` |
| `271-shape-per-frame.milk` | Per-frame shape code modifying ang/x/y | `SHAPE IR PASS` + `WGSL emit + naga PASS` |
| `272-shape-init-frame.milk` | Shape init + per-frame code (q1, audio vars) | `SHAPE IR PASS` + `WGSL emit + naga PASS` |
| `273-shape-per-point.milk` | Shape per-point code | `SHAPE IR PASS` + `WGSL emit + naga PASS` |
| `274-shape-multi.milk` | Two shapes (indices 0 and 1) | `SHAPE IR PASS` + `WGSL emit + naga PASS` |
| `275-shape-full-params.milk` | Full shapecode params (sides/edge/border/texture/instancing) | `SHAPE IR PASS` + `WGSL emit + naga PASS` |

### Category 8: Beat Detection
| File | What It Tests | Status |
|------|---------------|--------|
| `300-beatdetect-bassmidtreb.milk` | Bass/mid/treble beat detection in `per_point` wave equations | `WGSL emit + naga PASS` |

### Category 9: Corpus-mined Regressions (full-shader-suite triage)
| File | What It Tests | Status |
|------|---------------|--------|
| `320-rand-case-insensitive.milk` | `rand()` codegen stub; case-insensitive NS-EEL2 builtins (`If`/`Above`/`Int`); `band`; nested assignment | `WGSL emit + naga PASS` |
| `321-warp-ifdef-float1.milk` | Warp body with `#if/#endif`, pre-`shader_body` `sampler`/`float4` preamble, `float1` type, `GetPixel` | `WGSL emit + naga PASS` |
| `322-composite-getpixel-preproc.milk` | Composite body with `#if defined(...)/#else`, `GetPixel` + `tex2D` sampling | `WGSL emit + naga PASS` |
| `323-nseel-loop-megabuf.milk` | NS-EEL2 `loop (count, ...)` statement and `megabuf`/`gmegabuf` read+write (stubbed) | `WGSL emit + naga PASS` |

These mine the largest failure classes found across the full MilkDrop preset corpus: `rand()` in equations, HLSL `#if/#else/#endif` preprocessing, and the pre-`shader_body` declaration preamble.

### Attribution

Fixtures `000`–`261` and `300` are adapted from the [projectM](https://github.com/projectM-visualizer/projectm) test preset suite (LGPL-2.1) and are used strictly as repository regression fixtures (excluded from published `crates.io` crates). Fixtures `270`–`275` and `320`–`323` are original to `l-viz`.

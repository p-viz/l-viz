# Preset Compatibility Guide — p-viz / l-viz

Both **`t-viz`** (terminal visualizer) and **`g-viz`** (desktop GUI visualizer) share **`l-viz`** as their unified shader transpilation core. Every external preset is either executed directly as native WGSL or transpiled from AST straight to Naga-validated WGSL (zero GLSL intermediary) targeting the frozen WebGPU render contract ([`RENDER-CONTRACT.md`](RENDER-CONTRACT.md)).

---

## Supported Preset Formats & File Discovery

Preset directories are scanned recursively (skipping hidden dot-directories). Only recognized preset extensions and valid shader payloads are registered:

| Format | Extensions | Pipeline | Notes |
|---|---|---|---|
| **Native WGSL** | `.wgsl` | Direct WebGPU | No transpilation; binds directly to the frozen `@group(0)` contract. |
| **MilkDrop** | `.milk` | `l-viz` AST → WGSL | INI/block parser + NS-EEL2 GPU compute (per-frame/per-vertex/geometry) + direct HLSL → WGSL warp & composite passes. |
| **ISF 2.0** | `.fs`, `.zip` | `l-viz` AST → WGSL | `/*{ ... }*/` JSON header (`INPUTS`, `PASSES`, `PERSISTENT`, `FLOAT`) + direct GLSL → WGSL. `.zip` archives bundle `.fs` plus assets. |
| **Shadertoy** | `.json`, `.zip` | `l-viz` AST → WGSL | Shadertoy JSON exports (`Common`, `Buffer A..D`, `Image`). Non-Shadertoy `.json` files (e.g. configs, pack manifests) are ignored automatically. |

> **Note:** Bare `.glsl` and `.frag` files are not discovered by `t-viz` or `g-viz`. Package Shadertoy shaders as `.json` / `.zip`, or ISF shaders as `.fs` / `.zip` (a `.fs` file defining `mainImage` without an ISF JSON header is also routed as single-pass Shadertoy GLSL).

---

## Native WGSL (`.wgsl`)

Native WGSL presets target the frozen `@group(0)` base layout directly with zero transpilation overhead:

- **Entry point:** `@fragment fn fs_main(in: VertexOutput) -> @location(0) vec4<f32>` with:
  ```wgsl
  struct VertexOutput {
      @builtin(position) position: vec4<f32>,
      @location(0) uv: vec2<f32>,
  };
  ```
- **Bindings available in native `.wgsl`:**
  - `@group(0) @binding(0)` — `var<uniform>` frozen 304-byte std140 `Uniforms` block (`bass`, `mid`, `treble`, `total_energy`, `spectral_flux`, `beat`, `time`, `delta_time`, `resolution`, attenuated bands `*_att`, stereo levels, date/time, `progress`, `frame`, `i_channel_resolution`, `i_mouse`, `i_sample_rate`, `rand_frame`). You may declare a prefix subset matching the leading fields (see [`SHADER-DEVELOPMENT.md`](SHADER-DEVELOPMENT.md)).
  - `@group(0) @binding(1)` — `var<storage, read_write>` 512-band logarithmic FFT spectrum (`array<f32, 512>`, 20 Hz–16 kHz).
  - `@group(0) @binding(3)` + `@binding(24)` — previous-frame feedback texture (`texture_2d<f32>`) and linear sampler.
  - `@group(0) @binding(4..23)` — `iChannel0..9` (`4 + 2n` texture, `5 + 2n` sampler), with live 512×2 audio FFT/waveform texture on `iChannel0`.

See [`RENDER-CONTRACT.md`](RENDER-CONTRACT.md) for the complete byte-exact struct and binding table.

---

## MilkDrop (`.milk`)

`l-viz` implements the MilkDrop 2 specification directly in Rust (`milk-parser`, `nseel2`, `nseel2-to-wgsl`, `hlsl-frontend`, `hlsl-to-wgsl`, `milkdrop-engine`):

- **Equations (NS-EEL2):** `per_frame_init`, `per_frame`, `per_vertex`/`per_pixel`, custom waves (`wavecode_0..3` init/per-frame/per-point), and custom shapes (`shapecode_0..3` init/per-frame). Compiled to WGSL compute shaders with CPU dual-path fallback for structure-mutating presets. Supports `q1..q32`, `t1..t8`, `megabuf`, `gmegabuf`, and `reg00..reg99`.
- **Shaders (HLSL):** Direct AST → WGSL lowering for `warp_*` and `comp_*` `shader_body` blocks, including `#if`/`#ifdef`/`#define` preprocessing, `tex2D`/`tex3D`, `GetPixel`, `GetBlur1`–`GetBlur3`, `lum`, `saturate`, `lerp`, `frac`, `mul`, and MilkDrop sampler prefixes (`fw_`, `fc_`, `pw_`, `pc_`, `bw_`, `bc_`).
- **Full 7-Stage Pipeline:** Warp → Decay (default warp) → Geometry (custom shapes/waves, built-in wave modes 0–15, motion vectors) → Borders (`ob_*`/`ib_*`) → Cascading Blur (`blur1`/`blur2`/`blur3`) → Composite → Video Echo.
- **Textures:** Built-in noise (`noise_lq/mq/hq`, `noisevol_hq`) and curated MilkDrop texture pack embedded in `t-viz`/`g-viz`. Third-party `.milk` packs automatically resolve additional disk textures (`.png`, `.jpg`, `.bmp`, `.tga`, `.gif`) from next to the preset file or nearby `textures/` directories (`./textures`, `../textures`, `../../textures`).
- **Scope:** MilkDrop 2 semantics are the baseline target (see [`MILKDROP-PRESET-SYNTAX.md`](MILKDROP-PRESET-SYNTAX.md)); proprietary MilkDrop3-only extensions are not guaranteed.

---

## ISF 2.0 (`.fs` / `.zip`)

`l-viz` parses the leading `/*{ ... }*/` ISF JSON metadata block and lowers the GLSL body directly to WGSL (`isf-frontend`, `isf-to-wgsl`):

- **Metadata & Inputs:** `float`, `long`, `bool`, `color`, `point2D`, `event`, and `image` inputs bound via `@binding(2)` (`IsfUniforms`) and channel slots.
- **Coordinates & Built-ins:** `RENDERSIZE`, `TIME`, `TIMEDELTA`, `FRAMEINDEX`, `DATE`, `PASSINDEX`, `isf_FragNormCoord`, `vv_FragNormCoord`, `IMG_NORM_PIXEL`, `IMG_PIXEL`, `IMG_THIS_PIXEL`, `IMG_THIS_NORM_PIXEL`, and `IMG_SIZE`.
- **Multi-Pass ISF 2.0:** Full `PASSES` pipeline via the hosts' RenderGraph, including named `TARGET` buffers, `PERSISTENT` ping-pong float targets, `FLOAT` linear buffers, custom `WIDTH`/`HEIGHT` expressions, and `sampler2D` helper-function specialization.
- **Audio Inputs:** Audio-reactive ISF inputs (`audio` / `audioFFT`) receive the live FFT/waveform textures automatically.

---

## Shadertoy (`.json` / `.zip`)

`l-viz` lowers Shadertoy JSON exports directly from GLSL AST to WGSL (`shadertoy-frontend`, `shadertoy-to-wgsl`):

- **Passes:** `Common` (prepended to passes), `Buffer A`–`Buffer D` (linear float targets with automatic dependency ordering and self-feedback ping-pong), and `Image`.
- **Built-in Uniforms:** `iResolution`, `iTime`, `iTimeDelta`, `iFrame`, `iDate`, `iSampleRate`, `iChannelResolution[0..4]`, `iMouse`, plus audio uniforms.
- **Channels (`iChannel0..9`):**
  - `music`, `musicstream`, and `mic` inputs automatically bind the live 512×2 audio texture (row 0 = FFT spectrum, row 1 = waveform).
  - `texture`, `cubemap`, and `volume` inputs referencing Shadertoy's shared `/media/a/<hash>.<ext>` assets resolve offline from the embedded media pack in `t-viz`/`g-viz` (honoring sampler `vflip` for 2D textures, 6-face `texture_cube<f32>` for cubemaps, and `BIN\0` `texture_3d<f32>` for volumes).
  - Unrecognized media hashes, `webcam`, `video`, `keyboard`, and `sound` buffer passes are not live-captured; unrecognized channels fall back to a dummy texture with a logged warning.

---

## Transpilation & WebGPU Constraints

Because `l-viz` compiles directly from AST to Naga-validated WGSL (instead of using Naga's GLSL frontend), most classic GLSL quirks (e.g., `#version` variants, precision qualifiers, `mat2(vec4)`, scalar-vector broadcasts, comma-separated loop bodies, swizzle compound assignments, `sampler2D` helper parameters) are lowered automatically. Remaining WebGPU / WGSL constraints to be aware of:

- **Strict Naga WGSL validation:** Every generated WGSL module must pass `naga v30` validation (types, bindings, address spaces, and WebGPU uniformity rules such as implicit-derivative `textureSample` inside non-uniform control flow — `l-viz` rewrites known cases to `textureSampleLevel`, and native WGSL authors should use `textureSampleLevel` inside divergent branches).
- **No network asset loading:** External HTTP URLs or unbundled Shadertoy media hashes are never fetched at runtime.
- **Unsupported WebGL/GLSL extensions:** Exotic vendor extensions or `#version` geometry/tessellation stages are not supported (fragment + compute only).
- **Graceful failure handling:**
  - On startup, incompatible presets are skipped without crashing (`t-viz` logs details to `shader-errors.log`; `g-viz` logs them to the Debug Log Console).
  - During hot-reload, compile failures keep the last working shader on screen until fixed.
  - On macOS/Linux/Windows/WSLg, runtime pipeline init errors are caught and reverted to the previous preset (or built-in Equaliser Bars).

---

## Corpus Verification

Every preset in [p-viz-preset-pack](https://github.com/p-viz/p-viz-preset-pack) is verified 100% green against `l-viz` + Naga `v30`:

- **MilkDrop:** 9,713 presets (+ 47 CI regression fixtures — [`MILKDROP-TEST-SHADERS.md`](MILKDROP-TEST-SHADERS.md))
- **ISF 2.0:** 395 presets (+ 54 CI regression fixtures — [`ISF-TEST-SHADERS.md`](ISF-TEST-SHADERS.md))
- **Shadertoy:** 351 presets (+ 24 CI regression fixtures — [`SHADERTOY-TEST-SHADERS.md`](SHADERTOY-TEST-SHADERS.md))

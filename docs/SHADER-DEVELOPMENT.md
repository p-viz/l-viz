# Shader & Preset Development Guide — p-viz

This guide covers writing, validating, and live-iterating visual presets for **`t-viz`** and **`g-viz`**, powered by **`l-viz`** and the frozen WebGPU render contract ([`RENDER-CONTRACT.md`](RENDER-CONTRACT.md)).

---

## Choosing a Preset Format

| Goal | Recommended Format | File Extension |
|---|---|---|
| Brand-new preset built specifically for `p-viz` (zero transpilation, direct 512-bin FFT access) | **Native WGSL** | `.wgsl` |
| Portable GLSL shader with typed UI/metadata parameters or custom multi-pass buffers | **ISF 2.0** | `.fs` (or `.zip`) |
| Porting or authoring multi-pass `Buffer A–D` shaders from Shadertoy.com | **Shadertoy JSON** | `.json` (or `.zip`) |
| Classic equation + warp/composite feedback visuals | **MilkDrop** | `.milk` |

For full format capabilities and constraints, see [`COMPATIBILITY.md`](COMPATIBILITY.md).

---

## 1. Authoring Native WGSL (`.wgsl`) — Recommended

Native `.wgsl` files compile directly on `wgpu` with no transpilation step and give you full access to the frozen `@group(0)` bindings.

### Minimal Audio-Reactive Template

Save this as `my_pulse.wgsl` in your preset directory:

```wgsl
// Prefix of the frozen 304-byte Uniforms block (@binding(0)).
struct AudioUniforms {
    bass: f32,
    mid: f32,
    treble: f32,
    total_energy: f32,
    spectral_flux: f32,
    beat: u32,
    time: f32,
    delta_time: f32,
    resolution: vec2<f32>,
    bass_att: f32,
    mid_att: f32,
    treble_att: f32,
    total_energy_att: f32,
};

@group(0) @binding(0) var<uniform> audio: AudioUniforms;
@group(0) @binding(1) var<storage, read_write> bins: array<f32>; // 512 log FFT bins (20 Hz–16 kHz)
@group(0) @binding(3) var feedback_tex: texture_2d<f32>;
@group(0) @binding(24) var feedback_sampler: sampler;

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4<f32> {
    // Aspect-corrected centered coordinates
    let aspect = audio.resolution.x / max(audio.resolution.y, 1.0);
    let p = vec2<f32>((in.uv.x - 0.5) * aspect, in.uv.y - 0.5);
    let r = length(p);

    // Sample the 512-bin FFT buffer by normalized radius
    let bin_idx = clamp(u32(r * 256.0), 0u, 511u);
    let spec = bins[bin_idx];

    // Ring driven by bass + per-bin spectrum
    let ring = exp(-abs(r - (0.18 + audio.bass * 0.15)) * 28.0);
    let beat_boost = select(1.0, 1.35, audio.beat > 0u);
    let fresh = vec3<f32>(0.97, 0.28, 0.82) * (ring + spec * 0.6) * beat_boost;

    // Subtle trail from previous frame via feedback texture
    let prev = textureSample(feedback_tex, feedback_sampler, in.uv).rgb * 0.82;
    let color = max(fresh, prev);

    return vec4<f32>(color, 1.0);
}
```

### WGSL Tips
- **Uniforms:** You can declare the full 304-byte `Uniforms` struct from [`RENDER-CONTRACT.md`](RENDER-CONTRACT.md) (to access `frame`, `progress`, `i_audio_level_l/r`, `i_date_*`, `rand_frame`, etc.) or any leading prefix of it.
- **Divergent branches:** If sampling `feedback_tex` or `iChannel0..9` inside a non-uniform `if`/`for` branch, use `textureSampleLevel(tex, samp, uv, 0.0)` to satisfy WebGPU uniformity validation.
- **No audio / demo mode:** When running in demo mode or silence, audio bands (`bass`, `mid`, `treble`, `bins[]`) are `0.0` while `audio.time` still advances — ensure your shader still draws a clean idle pattern.

---

## 2. Authoring GLSL Presets (ISF 2.0 & Shadertoy)

`l-viz` compiles ISF and Shadertoy GLSL straight from AST to Naga-validated WGSL.

### ISF 2.0 (`.fs`)

Place a `/*{ ... }*/` JSON header at the top of a `.fs` file:

```glsl
/*{
    "DESCRIPTION": "Simple audio-reactive ISF gradient",
    "ISFVSN": "2",
    "INPUTS": [
        { "NAME": "audioFFT", "TYPE": "audioFFT" },
        { "NAME": "speed", "TYPE": "float", "DEFAULT": 1.0, "MIN": 0.1, "MAX": 4.0 }
    ]
}*/

void main() {
    vec2 uv = isf_FragNormCoord;
    float fft = IMG_NORM_PIXEL(audioFFT, vec2(uv.x, 0.25)).r;
    float wave = 0.5 + 0.5 * sin(TIME * speed + uv.x * 6.2831);
    gl_FragColor = vec4(wave * fft, uv.y * 0.5, 0.4 + fft * 0.6, 1.0);
}
```

For multi-pass ISF 2.0 shaders, add a `"PASSES"` array with `"TARGET"`, `"PERSISTENT": true`, `"FLOAT": true`, and branch on `PASSINDEX`.

### Shadertoy (`.json` / `.zip`)

Export a shader's JSON from Shadertoy (or create a `.json` file with a `renderpass` array containing `Image`, and optionally `Common` and `Buffer A`–`D`):

```json
{
  "info": { "name": "Simple Audio Ring" },
  "renderpass": [
    {
      "name": "Image",
      "type": "image",
      "code": "void mainImage(out vec4 fragColor, in vec2 fragCoord) {\n    vec2 uv = fragCoord / iResolution.xy;\n    float fft = texture(iChannel0, vec2(uv.x, 0.25)).r;\n    vec3 col = 0.5 + 0.5 * cos(iTime + uv.xyx + vec3(0.0, 2.0, 4.0));\n    fragColor = vec4(col * (0.25 + fft), 1.0);\n}\n",
      "inputs": [
        { "channel": 0, "type": "music" }
      ]
    }
  ]
}
```

- Setting `"type": "music"`, `"musicstream"`, or `"mic"` binds the live 512×2 audio texture (`y = 0.25` FFT spectrum, `y = 0.75` waveform).
- Zipping the `.json` (or `.fs`) lets you distribute presets as a single `.zip` file.

---

## 3. Authoring MilkDrop (`.milk`) Presets

MilkDrop `.milk` files combine INI parameters, NS-EEL2 equations (`per_frame`, `per_vertex`, custom waves/shapes), and HLSL `warp_*`/`comp_*` shader bodies.

- Full syntax and variable/intrinsic reference: [`MILKDROP-PRESET-SYNTAX.md`](MILKDROP-PRESET-SYNTAX.md)
- Contract pipeline & bindings: [`RENDER-CONTRACT.md`](RENDER-CONTRACT.md)
- Extra textures referenced by third-party `.milk` files are resolved automatically from next to the `.milk` file or a nearby `textures/` folder (`./textures`, `../textures`, `../../textures`).

---

## 4. Testing, Validation & Live Hot-Reload

### Offline Validation with `l-viz-cli` (No GPU Required)

Validate transpilation and Naga WGSL compliance from the `l-viz` repo before opening a visualizer:

```bash
# MilkDrop (.milk)
cargo run -p l-viz-cli -- transpile path/to/preset.milk
cargo run -p l-viz-cli -- report path/to/milkdrop-dir

# ISF (.fs or .zip)
cargo run -p l-viz-cli -- isf-transpile path/to/preset.fs
cargo run -p l-viz-cli -- isf-report path/to/isf-dir

# Shadertoy (.json or .zip)
cargo run -p l-viz-cli -- shadertoy-transpile path/to/preset.json
cargo run -p l-viz-cli -- shadertoy-report path/to/shadertoy-dir
```

### Live Hot-Reload in `t-viz`

```bash
RUST_LOG=info t-viz --media ~/music/track.mp3 --preset ./my-presets --dev-mode on
```

- Save any edited preset file — changes recompile after a ~200 ms debounce.
- Compilation or validation errors appear in the info bar (`[HOT-RELOAD ERROR]`) and are written to `shader-errors.log` next to the binary while the previous working version stays on screen.
- Press `R` to lock the current preset during editing.

### Live Hot-Reload in `g-viz`

```bash
g-viz --media ~/music/track.mp3 --preset ./my-presets
```

- Press `i` until **Settings** is visible, enable **Hot Reload: On**, and check **Debug Log Console** to inspect live compile/transpile logs.
- Use **Advance: Off** (or `R`) in the Media & Presets panel to lock the active preset while iterating.

---

## 5. Pre-Share Checklist

- [ ] Renders cleanly across aspect ratios (window resize in `g-viz`, terminal resize in `t-viz`)
- [ ] Graceful under silence / demo mode (`audio.time` still animates; no `NaN`/divide-by-zero when audio energy is `0`)
- [ ] Passes `l-viz-cli` transpilation + Naga validation (for `.milk`, `.fs`, `.json`, `.zip`) with zero errors
- [ ] No errors in `shader-errors.log` (`t-viz`) or Debug Log Console (`g-viz`)
- [ ] Clean, descriptive filename (avoid special characters; keep names readable in the info bar)

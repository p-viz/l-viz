# Shadertoy Test-Shader Suite & Validation Plan

Every `.json` file below is enforced by the **permanent CI regression gate**
(`crates/l-viz/tests/shadertoy_regression.rs` and the lower-level
`crates/shadertoy-to-wgsl/tests/fixture_regression.rs`): each Shadertoy shader must parse to
an AST (via `shadertoy-frontend`), lower to WGSL (via `shadertoy-to-wgsl`), and the emitted module must pass naga validation. The
suite mirrors the ISF `shaders/isf/test-shaders/` layout and growth
strategy: minimal primitives first, then features built on them, then
corpus-mined regressions (see `docs/ISF-TEST-SHADERS.md` for the ISF
counterpart). The Shadertoy pipeline is the AST/codegen-based successor to
t-viz's naive rewriter (`src/shaders/shadertoy.rs` + `transpile.rs`).

Batch validation across a corpus:

```
cargo run -p l-viz-cli -- shadertoy-report shaders/shadertoy/test-shaders
cargo run -p l-viz-cli -- shadertoy-transpile shaders/shadertoy/test-shaders/090-noise-fbm.json --out /tmp/out.wgsl
cargo run -p l-viz-cli -- shadertoy-report shaders/shadertoy/full-shader-suite --json report.json
```

### Category 1: Basics
| File | What It Tests | Status |
|------|---------------|--------|
| `000-empty.json` | Minimal JSON header + flat black `mainImage` | `WGSL emit + naga PASS` |
| `001-single-color.json` | Constant `vec4` output | `WGSL emit + naga PASS` |

### Category 2: Coordinates & Builtins
| File | What It Tests | Status |
|------|---------------|--------|
| `010-uv-sweep.json` | `fragCoord / iResolution.xy` normalized sweep | `WGSL emit + naga PASS` |
| `011-time.json` | `iTime` driving `cos/sin` color cycle | `WGSL emit + naga PASS` |

### Category 3: Functions & Globals
| File | What It Tests | Status |
|------|---------------|--------|
| `020-helper-functions.json` | Multiple helper functions incl. forward refs via Common, `mix`/`fract` | `WGSL emit + naga PASS` |

### Category 4: Control Flow
| File | What It Tests | Status |
|------|---------------|--------|
| `040-loops.json` | `for` (with `i<8` + `i++`) and `while` loops | `WGSL emit + naga PASS` |

### Category 5: Matrices & Swizzles
| File | What It Tests | Status |
|------|---------------|--------|
| `050-matrix.json` | `mat2` rotation via `cos/sin`, `mat2 * vec2` | `WGSL emit + naga PASS` |
| `014-swizzle-mat.json` | `u *= mat2(d,a,-a,d)` (`frag_coord.xy` swizzle `*=`), `p.zy *= mat2`, `p.xz *= mat2` decomposition | `WGSL emit + naga PASS` |
| `015-mat-ctor.json` | `mat2` ctors `mat2(vec4)`, `mat2(vec2,vec2)`, `mat2(4 scalars)`, `mat2(vec2,float,float)` column-major mixed | `WGSL emit + naga PASS` |

### Category 6: Audio Reactivity & Channels
| File | What It Tests | Status |
|------|---------------|--------|
| `060-audio-reactivity.json` | `texture(iChannel0, vec2)` mic/audio sampling + `smoothstep` | `WGSL emit + naga PASS` |
| `070-ichannel.json` | `texture(iChannel0)` + `texture(iChannel1)` multi-channel mix | `WGSL emit + naga PASS` |

### Category 7: Preprocessor & Metadata
| File | What It Tests | Status |
|------|---------------|--------|
| `080-preprocessor.json` | `#define PI/SCALE` numeric macros | `WGSL emit + naga PASS` |
| `081-common.json` | `Common` pass helper prepended to `Image` (dependency ordering) | `WGSL emit + naga PASS` |

### Category 8: Sampler2D Helpers (Shadertoy-idiomatic texture params)
| File | What It Tests | Status |
|------|---------------|--------|
| `012-sampler2d.json` | `sampler2D tex` helper param → `iChannelN` (single + multi-param `mix(texture(a), texture(b))`), call-site-aware channel dedup | `WGSL emit + naga PASS` |
| `013-sampler2d-forward.json` | Forward-decl `vec4 helper(sampler2D tex, vec2 uv);` stripped, definition resolved to `iChannel0` | `WGSL emit + naga PASS` |

### Category 9: Noise / Corpus-mined
| File | What It Tests | Status |
|------|---------------|--------|
| `090-noise-fbm.json` | Value-noise `hash/noise` helpers | `WGSL emit + naga PASS` |

### Category 10: Multi-Pass
| File | What It Tests | Status |
|------|---------------|--------|
| `100-multipass.json` | `Buffer A` + `Image` (pass graph, `iChannel0` feedback) | `WGSL emit + naga PASS` |

## Render Contract (ST-to-WGSL)

Shadertoy frontends emit WGSL targeting the **frozen render contract** (`docs/RENDER-CONTRACT.md`):

* **ST-FRONTEND** (`shadertoy-frontend`): `JSON → IsfProgram AST` per pass (reuses `isf-frontend` lexer/parser/AST). `Common` code is prepended; `iChannelN` inputs are synthesized as `IsfInput::Channel(n)` (including `iChannelN` discovered post-`sampler2D` rewrite). `iGlobalTime → iTime`, `iChannelTime → iTime`, `texelFetch → texture` aliasing handled in frontend.
* **ST-TO-WGSL** (`shadertoy-to-wgsl`): `IsfProgram AST → WGSL` via `isf-to-wgsl` codegen (contract binding at `@group(0) @binding(0)` `AudioBlock`, `@binding(4+2n)` `iChannelN`). `sampler2D` helper params are resolved call-site-aware (t-viz `resolve_sampler2d_parameters` parity: `vec4 f(sampler2D s, vec2 uv)` → `vec4 f(vec2 uv)` with `s` → `iChannelN` from call). Audio-uniform shadowing (`float audio = texture(...)`) is avoided via `WGSL_RESERVED` (`audio` → `audio_`), and `iFrame → i32(audio.time*60)`, `dFdx/dFdy/fwidth/inverse` intrinsics are lowered to `dpdx/dpdy` + `inverse2/3/4` helpers.

```
Shadertoy JSON  ──►  shadertoy-frontend (parse per-pass GLSL)  ──►  shadertoy-to-wgsl (per-pass WGSL)
                                                                            │
                                                                            ▼
                                                                   Frozen contract WGSL
                                                          (AudioBlock @0, FFT @1, iChannel @4+2n, sampler @24)
```

## Status against the full shadertoy corpus

Run with `l-viz-cli shadertoy-report` over the `full-shader-suite` corpus (157 JSON).
Current status (after array + unsized-array + `.length()` slice, `cargo run -p l-viz-cli -- shadertoy-report shaders/shadertoy/full-shader-suite`):

| Stage | Coverage |
|-------|----------|
| Parse JSON + GLSL body | 157/157 (100.0%) |
| AST → WGSL codegen | 156/157 (99.4%) |
| naga-valid WGSL (Image pass) | 142/157 (90.4%) |

Previously: 89.2% naga → now 90.4% (+1.2). Parse is now 100% (152→157): fixed `vec3[]`/`float[]` unsized array declarations (`vec3[] cols = vec3[](...)`, `const float SEGMENTS[4] = float[](...)`, `segmentsNumVariants[]`), `type[]()` array-constructor `float[]()`/`vec3[]()` stripping, `const in` multi-qualifier params (`const in vec3 x` in `voronoi3d`), and `array.length()`/`length()` member-call handling. `Wct3DB`/`tXSXDw` now naga-valid; `tfcBWf`/`wcySDd`/`wXByDG` now parse/codegen (remaining `naga` fails 15 are `XcBcR3` swizzle-assign, `invalid field accessor`, `mat2(vec4)` and `.length()` placeholder cases tracked for next slices).

The regression gate now covers 17 fixtures (`000`–`100` + `012`–`015`) at `100%` (`cargo run -p l-viz-cli -- shadertoy-report shaders/shadertoy/test-shaders` → `17/17 100%`).

Each triage adds a new minimal fixture above rather than ad hoc fixes. The t-viz naive rewriter path remains the reference until the l-viz AST path reaches parity (narrow scope → AST migration).

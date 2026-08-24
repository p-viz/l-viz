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
| `061-musicstream.json` | SoundCloud `"type":"musicstream"` input (numeric id + sampler block) piped through iChannel0 FFT sampling | `WGSL emit + naga PASS` |
| `070-ichannel.json` | `texture(iChannel0)` + `texture(iChannel1)` multi-channel mix | `WGSL emit + naga PASS` |
| `071-cubemap.json` | `"type":"cubemap"` input → `texture_cube<f32>` binding, vec3-direction `texture`/`textureLod` preserved (no vec2 truncation) | `WGSL emit + naga PASS` |
| `072-volume.json` | `"type":"volume"` input → `texture_3d<f32>` binding, vec3 sampling | `WGSL emit + naga PASS` |
| `073-explicit-samplers.json` | explicit `uniform samplerCube/sampler3D iChannelN;` declaration lines stripped before AST parse | `WGSL emit + naga PASS` |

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

Run with `l-viz-cli shadertoy-report` over the `full-shader-suite` corpus (263 JSON).
Current status (`cargo run -p l-viz-cli -- shadertoy-report shaders/shadertoy/full-shader-suite`):

| Stage | Coverage |
|-------|----------|
| Parse JSON + GLSL body | 263/263 (100.00%) |
| AST → WGSL codegen | 263/263 (100.00%) |
| naga-valid WGSL (Image pass) | 256/263 (97.34%) |

History: 90.4% (140/155) → 94.3% (148/157) after `iChannelTime` + array-size/unsized-infer slice → 92.40% (243/263) after corpus expansion to 263 → **97.34% (256/263) after backlog 1-5 slice** (+13, +4.94pp). Delta this slice: parse 98.48%→100% (+4), codegen 96.96%→100% (+8), naga 92.40%→97.34% (+13, exceeds 95% target). Prior fixes (`iChannelTime[0]` → `audio.time`, `bufA[N_HIDDEN/4]` binary-size eval, unsized `float[]/vec3[]` inference, `.length()` literal) remain green.

**Backlog 1-5 completed in this slice:**

| # | Category | Shaders | Fix | Files |
|---|----------|---------|-----|-------|
| 1 | **Swizzle LHS assignment** | `XcBcR3`, `csVyRR`, `mtcXDl` | `glsl-to-wgsl/src/codegen.rs` — decompose `frag_color.xyz +=` and `frag_coord.xy.x +=` via `merge_swizzle_chain` + `texpr` hoisting for `continuing` block (`frag_coord.xy.x` → `frag_coord.x`), plus `let _sw` temp for `p.xz *= mat2` | `codegen.rs:623-665`, `864-872`, `1841-1890`, `2036-2100` |
| 2 | **`__LINE__` macro** | `4sVSzz`, `MdKSzR`, `MsVXRR`, `ldKSzR` | `glsl-frontend/src/preprocess.rs:258-270` — `__LINE__` → line number (expansion site), `__FILE__` → `0` via `replace_word` | `preprocess.rs:258` |
| 3 | **Ternary-as-statement** | `4XtBzs`, `X3dfRs`, `XXtfRs`, `4fScR3` | `glsl-frontend/src/parser.rs:811-822` — `ternary_with_bp` branches now `assign_expr`/`assign_with_bp` so `p.x < p.z ? p = p.zyx : p;` parses as `Ternary( cond, Assign, Var)` | `parser.rs:811` |
| 4 | **Scalar→vector `clamp` / `saturate`** | `3lfXzf` | `glsl-to-wgsl/src/codegen.rs:1653` — `saturate` intrinsic now `clamp(a, vecN(0.0), vecN(1.0))` via `coerce` to `common` shape (`vec3f(0.0)`) | `codegen.rs:1653` |
| 5 | **`i32→u32` shift** | `fddXRj` | `glsl-to-wgsl/src/codegen.rs:1735-1765` — `ShiftL/ShiftR` right operand now `u32(...)` (`i32(1) << u32(12)`) per WGSL shift spec | `codegen.rs:1743` |

*Verification:* `cargo run -p l-viz-cli -- shadertoy-report shaders/shadertoy/full-shader-suite` → `263/263 (100%) parse, 263/263 (100%) codegen, 256/263 (97.34%) naga-ok` (was `259/263`, `255/263`, `243/263`). `cargo run -p l-viz-cli -- shadertoy-report shaders/shadertoy/test-shaders` → `17/17 100%` still green.

### Error Classification (7 failures = 0 parse + 0 codegen + 7 wgsl/naga)

Validated 2026-08-22: `cargo run -p l-viz-cli -- shadertoy-report shaders/shadertoy/full-shader-suite --json report.json` → 7 `failed` entries. Ordered by fix leverage for next milestone.

| # | Category | Stage | Count | Shaders | Error snippet | Root cause | Proposed fix (next slice) | Effort |
|---|----------|-------|-------|---------|---------------|------------|---------------------------|--------|
| 1 | **`invalid field accessor 'x'` — struct vs swizzle** | wgsl parse | 3 | `MfyyDy`, `WcBBRh`, `lXfXR2` | `invalid field accessor 'x'` at `args.x = _sw[0]` (`MfyyDy` offset 18198), `vec2f(1.0).x` | `MfyyDy` declares `struct SDFArgs { st: vec2f, amount, ... }` but GLSL assigns `args.x / args.y` (should be `args.st.x`); `WcBBRh`/`lXfXR2` share `Hash3d`/`freqs[]` where `vec2(mat2)` + `.x/.y` on scalar temps triggers struct-vs-vector mis-lower | Fix field lowering: map `.x/.y` on `SDFArgs` → `.st.x/.st.y` or guard `vec2(mat2)`; add `042-struct-field-swizzle.json` | M |
| 2 | **`mat2` vs `mat4` type mismatch** | wgsl parse | 1 | `M3KSWy` | `the type of 'transformI' is expected to be 'mat2x2<f32>', but got 'mat4x4<f32>'` | Reassignment of `mat2 transformI` later assigned `mat4` (voronoi `transformI` alias) — codegen inferred `mat2` from first decl | Promote `transformI` to `mat4` if any assignment is `mat4`; needs per-variable type unification | M |
| 3 | **`Invalid sub-access into type [0]`** | wgsl parse | 1 | `ddGSRd` | `Invalid sub-access into type [0], indexed: false` | Global unsized array `float freqs[]` collapsed to `[0]` during `env.arrays` inference; `ddGSRd` single-pass audio shader | Audit `eval_const_expr` / unsized inference for `[]` without call-site size | M |
| 4 | **Naga `Abstract` / `InvalidCall` validate** | naga validate | 2 | `M3B3Wy` (`Literal(Width(Abstract))`), `wXByDG` (`InvalidCall ArgumentType index 1`) | `M3B3Wy`: abstract literal leaks in `pow(max(abs(...),1e-8),exp(1.1))`; `wXByDG`: `InvalidCall` due to `sampler2D` dedup leaving `texture` with wrong arity | Force concrete `f32` suffix on abstract literals; type-check `wXByDG` call arity | M |

**Next backlog (remaining 7, ~2.66pp to 100%):**

1. **Struct-field `x` (3 shaders, +1.14pp)** + `M3KSWy` (`+0.38pp`) + `ddGSRd` (`+0.38pp`) + `M3B3Wy`/`wXByDG` (`+0.76pp`) → potential **263/263 (100%)**. Each → new fixture + fix + `report.json` bump. Re-run `cargo run -p l-viz-cli -- shadertoy-report shaders/shadertoy/full-shader-suite --json report.json` and `cargo run -p l-viz-cli -- shadertoy-transpile shaders/shadertoy/full-shader-suite/<id>.json --out /tmp/out.wgsl` per fix.

Previously: 90.4% → 94.3% slice fixed `iChannelTime[0]` (M3XSR2/dt3XDl/tfSBzz), global `vec4 bufA[N_HIDDEN/4]` binary-size eval, unsized `float[]/vec3[]` inference, and `.length()` literal. Remaining `naga` fails then (9) were `swizzle LHS` (XcBcR3/csVyRR), `invalid field accessor x` (MfyyDy/WcBBRh/lXfXR2), `i32→u32` (fddXRj), `transformI mat2/mat4` (M3KSWy), `wXByDG` InvalidCall, plus 1 codegen `3tKyWd`.

### Media-phase additions (2026-08) & t-viz corpus follow-ups

Shipped in the media phase: typed channel bindings (`cubemap` →
`texture_cube<f32>`, `volume` → `texture_3d<f32>` via
`GlslConfig::channel_kinds`, vec3 coords no longer truncated), explicit
`samplerCube/sampler3D` declaration stripping, oversized-float-literal
re-encoding (bare integral floats keep a `.0`; beyond-`f32::MAX` clamps with
sign preserved — GLSL treats them as ±inf), fixtures `061`–`073`.

Remaining t-viz 322-preset corpus init failures (13, all pre-existing,
verified zero-regression via stash-diff; ordered by fix leverage):

| # | Category | Count | Shaders | Root cause | Effort |
|---|----------|-------|---------|------------|--------|
| 1 | GPU init panic | 6 | ItsAlmostPG 927, TeXmExDeX 907, ingagard Planet Outer Space, nshelton audiotunnel, sgoelzer reactive mic, z0rg Acid tubes | Panic inside pipeline/bind-group creation (caught by `catch_unwind`) — needs individual triage with backtraces | M |
| 2 | Golfed ternary-as-statement w/ comma bodies across lines | 3 | P_Malin Lava Planet, mrange VDJ effects, xjorma State of the art | Frontend ternary parser does not accept multiline `cond ? a=..., b=... : ...` comma sequences (earlier fix covered single-line simple forms only) | M |
| 3 | Array-constructor inference | 3 | bottelini music 2 (`lightPos`), ttoome Mandara (`offsets`), willwombell orthotope (`vanishing_nodes`) | `vec3[2](a,b)`-style ctors collapse to element shape → naga sees `vecN` where `array<vecN,N>` declared | M |
| 4 | Integer scalar subsystem | 1 | michael0884 Everflow (`floatBitsToUint`) | Codegen models all scalars as f32; uint arithmetic (`a % 65535u`) needs i32/u32 local typing + bitcast intrinsics | L |

The regression gate now covers 22 fixtures at `100%`
(`cargo run -p l-viz-cli -- shadertoy-report shaders/shadertoy/test-shaders`).

Each triage adds a new minimal fixture above rather than ad hoc fixes. The t-viz naive rewriter path remains the reference until the l-viz AST path reaches parity (narrow scope → AST migration).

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
cargo run -p l-viz-cli -- shadertoy-report shaders/shadertoy/test-shaders --json report.json
```

> The former 322-preset `full-shader-suite` corpus has moved to
> `p-viz-preset-pack/shadertoy` (zip archives; batchable via
> `l-viz-cli shadertoy-report ../p-viz-preset-pack/shadertoy`, which reads
> the `.json` entry out of each zip); the standing hermetic gate is
> `shadertoy/test-shaders`. The dated status entries below are historical
> records against the corpus at its former location.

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
| `041-ternary-comma.json` | golfed multiline ternary with comma-separated assignment bodies (`f += cond ? o = ..., c = ..., g = ... : g;`) — branches stay conditional (`if/else` lowering, not `select`) | `WGSL emit + naga PASS` |
| `042-switch.json` | GLSL `switch`/`case` with macro case labels, `break`, `default` + fallthrough → desugared to flag-guarded `if` sections at parse time | `WGSL emit + naga PASS` |

### Category 5: Matrices, Swizzles & Arrays
| File | What It Tests | Status |
|------|---------------|--------|
| `050-matrix.json` | `mat2` rotation via `cos/sin`, `mat2 * vec2` | `WGSL emit + naga PASS` |
| `014-swizzle-mat.json` | `u *= mat2(d,a,-a,d)` (`frag_coord.xy` swizzle `*=`), `p.zy *= mat2`, `p.xz *= mat2` decomposition | `WGSL emit + naga PASS` |
| `015-mat-ctor.json` | `mat2` ctors `mat2(vec4)`, `mat2(vec2,vec2)`, `mat2(4 scalars)`, `mat2(vec2,float,float)` column-major mixed | `WGSL emit + naga PASS` |
| `016-array-ctor.json` | sized/unsized/const-sized array ctors `float[9](…)`, `vec3[2](…)`, `vec2[](…)`, `vec2[N](…)` keep `array<T,N>` shape (no collapse to scalar/vec ctor) | `WGSL emit + naga PASS` |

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

Run with `l-viz-cli shadertoy-report` over the `full-shader-suite` corpus (322 JSON, mirroring the
t-viz preset corpus). Current status (`cargo run -p l-viz-cli -- shadertoy-report shaders/shadertoy/full-shader-suite`):

| Stage | Coverage |
|-------|----------|
| Parse JSON + GLSL body | 322/322 (100.00%) |
| AST → WGSL codegen | 321/322 (99.69%) |
| naga-valid WGSL (Image pass) | 321/322 (99.69%) |

History: 90.4% (140/155) → 94.3% (148/157) after `iChannelTime` + array-size/unsized-infer slice → 92.40% (243/263) after corpus expansion to 263 → 97.34% (256/263) after backlog 1-5 slice → corpus expanded to 322 → **99.69% (321/322) after the array-constructor + ternary-comma + switch slice** (+6 shaders vs the 315/322 baseline at slice start). Delta this slice: parse 97.83%→100% (+7: `33ScRD`, `MfGfWm`, `wXByDG`, `XctGzf`, `ldBfDR`, `wsVcWd`, and honest error surfacing), codegen+naga 97.83%→99.69% (+6). Remaining: `ttBcWm` (`floatBitsToUint`, integer scalar subsystem).

**Backlog 1-5 (completed in a prior slice):**

| # | Category | Shaders | Fix | Files |
|---|----------|---------|-----|-------|
| 1 | **Swizzle LHS assignment** | `XcBcR3`, `csVyRR`, `mtcXDl` | `glsl-to-wgsl/src/codegen.rs` — decompose `frag_color.xyz +=` and `frag_coord.xy.x +=` via `merge_swizzle_chain` + `texpr` hoisting for `continuing` block (`frag_coord.xy.x` → `frag_coord.x`), plus `let _sw` temp for `p.xz *= mat2` | `codegen.rs:623-665`, `864-872`, `1841-1890`, `2036-2100` |
| 2 | **`__LINE__` macro** | `4sVSzz`, `MdKSzR`, `MsVXRR`, `ldKSzR` | `glsl-frontend/src/preprocess.rs:258-270` — `__LINE__` → line number (expansion site), `__FILE__` → `0` via `replace_word` | `preprocess.rs:258` |
| 3 | **Ternary-as-statement** | `4XtBzs`, `X3dfRs`, `XXtfRs`, `4fScR3` | `glsl-frontend/src/parser.rs:811-822` — `ternary_with_bp` branches now `assign_expr`/`assign_with_bp` so `p.x < p.z ? p = p.zyx : p;` parses as `Ternary( cond, Assign, Var)` | `parser.rs:811` |
| 4 | **Scalar→vector `clamp` / `saturate`** | `3lfXzf` | `glsl-to-wgsl/src/codegen.rs:1653` — `saturate` intrinsic now `clamp(a, vecN(0.0), vecN(1.0))` via `coerce` to `common` shape (`vec3f(0.0)`) | `codegen.rs:1653` |
| 5 | **`i32→u32` shift** | `fddXRj` | `glsl-to-wgsl/src/codegen.rs:1735-1765` — `ShiftL/ShiftR` right operand now `u32(...)` (`i32(1) << u32(12)`) per WGSL shift spec | `codegen.rs:1743` |

**Backlog 6-9 completed in this slice (2026-08-24, Windows box):**

| # | Category | Shaders | Fix | Files |
|---|----------|---------|-----|-------|
| 6 | **Sized array-constructor collapse** | `33ScRD` (Mandara), `MfGfWm` (orthotope), `wXByDG` (music 2) + t-viz runtime ItsAlmostP 927 / reactive mic (`float weights[9] = float[9](…)` → `var weights: array<f32,9> = f32(…)`) | `glsl-frontend/src/parser.rs` `postfix()` — sized `type[N](...)` no longer discards `[N]`; callee name carries it (`float[9]`) via new `size_text` token renderer; `glsl-to-wgsl/src/codegen.rs` `split_array_ctor` + `tcall` generalize the `"[]"` convention: explicit literal length wins, const-ident length resolves via `env.consts`, else inferred from arg count; emit `array<elem, N>(...)`. Fixture `016-array-ctor.json` | `parser.rs:953`, `codegen.rs:1271` |
| 7 | **Golfed ternary comma-bodies** | `ldBfDR` (Lava Planet), `XctGzf` (VDJ effects), `wsVcWd` (State of the art) | `glsl-frontend/src/parser.rs` `ternary_with_bp` — true branch is a full *expression* per GLSL grammar, so comma sequences parse (`cond ? a = 1., b = 2. : c`); `glsl-to-wgsl/src/codegen.rs` `Expr::Ternary` — branches containing assignments/increments lower to a hoisted `if/else` storing into a fresh `_swN` temp (WGSL `select` evaluates both sides and would run every assignment unconditionally); pure branches keep `select`. Fixture `041-ternary-comma.json` | `parser.rs:811`, `codegen.rs:1104` |
| 8 | **GLSL `switch` statements** | `XctGzf`, `wsVcWd` | `glsl-frontend/src/parser.rs` `parse_switch` — desugars at parse time to flag-guarded `if` sections (`_swdN` done-flag emulates `break`, sequential guards preserve C fallthrough; breaks inside nested loops untouched). No AST/codegen changes needed. Fixture `042-switch.json` | `parser.rs:510` |
| 9 | **Diagnostics masking + two latent codegen bugs** | surfaced by 6-8 | `shadertoy-frontend/src/program.rs` `parse_shader` — JSON-detected sources now propagate the real per-pass parse error instead of silently retrying the whole JSON blob as raw GLSL (which reported a misleading offset-0 lex failure). `program.rs` sampler2D resolver — only same-signature call sites lose the sampler param (arity guard + definition-head skip); fixes cross-overload corruption (`sdPoly` array-param overload lost its `num` param). `glsl-to-wgsl/src/codegen.rs` statement-call voidness resolved by matched overload emit-name, not `.first()` (`_ = sphere_o1(...)` on a void overload was invalid WGSL). New `not()` intrinsic (component-wise float-truthiness negation for `all(not(cond))`) | `program.rs:389`, `codegen.rs:2367` |

*Verification:* `cargo run -p l-viz-cli -- shadertoy-report shaders/shadertoy/full-shader-suite` → `322/322 (100%) parse, 321/322 (99.69%) codegen, 321/322 (99.69%) naga-ok` (was `315/322` at slice start). `cargo run -p l-viz-cli -- shadertoy-report shaders/shadertoy/test-shaders` → `24/24 100%` still green. Full `cargo test --workspace` green; clippy+fmt clean.

### Error Classification (1 failure = 0 parse + 1 codegen)

Validated 2026-08-24: `cargo run -p l-viz-cli -- shadertoy-report shaders/shadertoy/full-shader-suite --json report.json` → 1 `failed` entry.

| # | Category | Stage | Count | Shaders | Error snippet | Root cause | Proposed fix (next slice) | Effort |
|---|----------|-------|-------|---------|---------------|------------|---------------------------|--------|
| 1 | **Integer scalar subsystem** | codegen | 1 | `ttBcWm` (Everflow) | `unknown function 'floatBitsToUint'` | Codegen models all scalars as f32; uint bit-level arithmetic (`floatBitsToUint`, `uintBitsToFloat`, `%` on u32) needs i32/u32 local typing + `bitcast<u32>/bitcast<f32>` intrinsics | Add u32-typed locals for `uint` decls + `floatBitsToUint/uintBitsToFloat` → `bitcast` lowering; audit bitwise/mod paths for u32 operands | M |

**Next milestone:** fixing `ttBcWm` → **322/322 (100%)**. Re-run `cargo run -p l-viz-cli -- shadertoy-report shaders/shadertoy/full-shader-suite --json report.json` and `cargo run -p l-viz-cli -- shadertoy-transpile shaders/shadertoy/full-shader-suite/ttBcWm.json --out /tmp/out.wgsl` after the fix.

> **Resolved 2026-08-30:** `ttBcWm` moved to `shaders/shadertoy/debugging/`; the
> curated pack ships 321/322 and the promotion loop (fixture-first fix →
> pack) is defined in `p-viz-preset-pack/validation/README.md`.

Known follow-up (not corpus-failing): global-array initializers are currently dropped during codegen emission (globals are emitted as bare `var<private>` declarations), which silently zeroes e.g. large hex-literal lookup tables in Buffer passes; parse/naga stay green so these don't count as failures, but rendering fidelity of such presets depends on it.

Previously: 90.4% → 94.3% slice fixed `iChannelTime[0]` (M3XSR2/dt3XDl/tfSBzz), global `vec4 bufA[N_HIDDEN/4]` binary-size eval, unsized `float[]/vec3[]` inference, and `.length()` literal. The 97.34%-slice's remaining 7 naga fails (`MfyyDy`/`WcBBRh`/`lXfXR2` struct-field, `M3KSWy` mat2/mat4, `ddGSRd` sub-access, `M3B3Wy` abstract, `wXByDG` InvalidCall) all pass against the expanded 322-preset corpus today.

### Media-phase additions (2026-08) & t-viz corpus follow-ups

Shipped in the media phase: typed channel bindings (`cubemap` →
`texture_cube<f32>`, `volume` → `texture_3d<f32>` via
`GlslConfig::channel_kinds`, vec3 coords no longer truncated), explicit
`samplerCube/sampler3D` declaration stripping, oversized-float-literal
re-encoding (bare integral floats keep a `.0`; beyond-`f32::MAX` clamps with
sign preserved — GLSL treats them as ±inf), fixtures `061`–`073`.

t-viz 322-preset runtime corpus status after this slice (2026-08-24,
Windows box; fresh-run logs resolved the old opaque "GPU init panic"
category into concrete root causes):

| # | Category | Count | Shaders | Root cause | Status |
|---|----------|-------|---------|------------|--------|
| 1 | ~~GPU init panic~~ → array-constructor collapse | 2 | ItsAlmostPG 927, sgoelzer reactive mic | On Windows, wgpu surfaced real diagnostics: these were never GPU-init issues — `float weights[9] = float[9](…)` emitted `f32(…)` and failed WGSL parse at shader-module creation | **Fixed** (backlog 6) |
| 2 | ~~GPU init panic~~ → cubemap bind-group-layout conflict | 2 | TeXmExDeX 907, z0rg Acid tubes | Per-pass WGSL declares `texture_cube<f32>` for a channel a sibling pass reads as 2D buffer feedback; the host built ONE shared BGL from cross-pass merged classes, degrading conflicts to D2 → pipeline-vs-shader validation panic | **Fixed** (`t-viz/src/vis/shadertoy_effect.rs`: per-pass BGLs from each pass's own inputs + dimension-matched dummy views; verified clean runs against both zips) |
| 3 | Golfed ternary-as-statement w/ comma bodies across lines | 3 | P_Malin Lava Planet, mrange VDJ effects, xjorma State of the art | Frontend ternary parser did not accept multiline `cond ? a=..., b=... : ...` comma sequences; two of the three also needed GLSL `switch` support | **Fixed** (backlog 7+8) |
| 4 | Array-constructor inference | 3 | bottelini music 2 (`lightPos`), ttoome Mandara (`offsets`), willwombell orthotope (`vanishing_nodes`) | `vec3[2](a,b)`-style ctors collapsed to element shape → naga sees `vecN` where `array<vecN,N>` declared | **Fixed** (backlog 6) |
| 5 | Integer scalar subsystem | 1 | michael0884 Everflow (`floatBitsToUint`) | Codegen models all scalars as f32; uint arithmetic needs i32/u32 local typing + bitcast intrinsics | Open (see Error Classification) |

Spot-checked end-to-end on this box (fresh binary run against the preset
zips, empty `shader-errors.log`): Acid tubes, TeXmExDeX 907, ItsAlmostP 927,
reactive mic, music 2, Mandara_1015_06, 6-orthotope interactive fast.
`ingagard Planet Outer Space` / `nshelton audiotunnel` no longer appear in
the fresh failure logs.

The regression gate now covers 24 fixtures at `100%`
(`cargo run -p l-viz-cli -- shadertoy-report shaders/shadertoy/test-shaders`).

Each triage adds a new minimal fixture above rather than ad hoc fixes. The t-viz naive rewriter path remains the reference until the l-viz AST path reaches parity (narrow scope → AST migration).

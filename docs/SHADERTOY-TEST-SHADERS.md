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

### Category 8: Noise / Corpus-mined
| File | What It Tests | Status |
|------|---------------|--------|
| `090-noise-fbm.json` | Value-noise `hash/noise` helpers | `WGSL emit + naga PASS` |

### Category 9: Multi-Pass
| File | What It Tests | Status |
|------|---------------|--------|
| `100-multipass.json` | `Buffer A` + `Image` (pass graph, `iChannel0` feedback) | `WGSL emit + naga PASS` |

## Render Contract (ST-to-WGSL)

Shadertoy frontends emit WGSL targeting the **frozen render contract** (`docs/RENDER-CONTRACT.md`):

* **ST-FRONTEND** (`shadertoy-frontend`): `JSON → IsfProgram AST` per pass (reuses `isf-frontend` lexer/parser/AST). `Common` code is prepended; `iChannelN` inputs are synthesized as `IsfInput::Channel(n)`.
* **ST-TO-WGSL** (`shadertoy-to-wgsl`): `IsfProgram AST → WGSL` via `isf-to-wgsl` codegen (contract binding at `@group(0) @binding(0)` `AudioBlock`, `@binding(4+2n)` `iChannelN`). `iGlobalTime → iTime`, `iChannelTime → iTime` aliasing handled in frontend.

```
Shadertoy JSON  ──►  shadertoy-frontend (parse per-pass GLSL)  ──►  shadertoy-to-wgsl (per-pass WGSL)
                                                                            │
                                                                            ▼
                                                                   Frozen contract WGSL
                                                          (AudioBlock @0, FFT @1, iChannel @4+2n, sampler @24)
```

## Status against the full shadertoy corpus

Run with `l-viz-cli shadertoy-report` over the `full-shader-suite` corpus.
Current status (tracked per-phase, mirrors ISF-TEST-SHADERS.md):

| Stage | Coverage |
|-------|----------|
| Parse JSON + GLSL body | TBD (corpus triaged incrementally) |
| AST → WGSL codegen | TBD |
| naga-valid WGSL (Image pass) | TBD |

Each triage adds a new minimal fixture above rather than ad hoc fixes. The t-viz naive rewriter path remains the reference until the l-viz AST path reaches parity (narrow scope → AST migration).

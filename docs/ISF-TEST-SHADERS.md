# ISF Test-Shader Suite & Validation Plan

Every `.fs` file below is enforced by the **permanent CI regression gate**
(`crates/l-viz/tests/isf_regression.rs` and the lower-level
`crates/isf-to-wgsl/tests/fixture_regression.rs`): each ISF shader must parse to
an AST, lower to WGSL, and the emitted module must pass naga validation. The
suite mirrors the MilkDrop `shaders/milkdrop/test-shaders/` layout and growth
strategy: minimal primitives first, then features built on them, then
corpus-mined regressions (see `docs/MILKDROP-TEST-SHADERS.md` for the MilkDrop
counterpart).

Batch validation across a corpus:

```
cargo run -p l-viz-cli -- isf-report shaders/isf/test-shaders
cargo run -p l-viz-cli -- isf-transpile shaders/isf/test-shaders/090-noise-fbm.fs --out /tmp/out.wgsl
cargo run -p l-viz-cli -- isf-report /path/to/full-corpus --json report.json
```

### Category 1: Basics
| File | What It Tests | Status |
|------|---------------|--------|
| `000-empty.fs` | Minimal header + flat black `main` | `WGSL emit + naga PASS` |
| `001-single-color.fs` | Constant `vec4` output | `WGSL emit + naga PASS` |

### Category 2: Coordinates & Builtins
| File | What It Tests | Status |
|------|---------------|--------|
| `010-uv-sweep.fs` | `gl_FragCoord.xy / RENDERSIZE` normalized sweep | `WGSL emit + naga PASS` |

### Category 3: Metadata Inputs (uniforms)
| File | What It Tests | Status |
|------|---------------|--------|
| `011-float-uniforms.fs` | Multiple `float` inputs read from `IsfUniforms` (binding 2) | `WGSL emit + naga PASS` |
| `012-color-uniform.fs` | `color` (vec4) input with rgb swizzle | `WGSL emit + naga PASS` |
| `013-point2d-uniform.fs` | `point2D` input + `distance` | `WGSL emit + naga PASS` |
| `014-int-bool-inputs.fs` | `integer`/`bool` inputs in `if/else if` chains | `WGSL emit + naga PASS` |

### Category 4: Functions & Globals
| File | What It Tests | Status |
|------|---------------|--------|
| `020-helper-functions.fs` | Multiple helper functions incl. forward references, topo-order emission | `WGSL emit + naga PASS` |
| `021-globals-consts.fs` | Top-level `const mat3`, derived globals, module-private init in entry | `WGSL emit + naga PASS` |
| `022-multideclarator-globals.fs` | Multiple declarators per global line (`float gain, offset;`, `mat2 rot;`, `vec3 base, tint;`) | `WGSL emit + naga PASS` |
| `023-overloaded-functions.fs` | GLSL function overloading (`mod196`/`noise` in float/vec2/vec3/vec4) resolved by argument shape, emitted under unique names | `WGSL emit + naga PASS` |
| `024-function-prototypes.fs` | Top-level function prototypes (forward declarations) `float f(float);` + duplicate decls, definitions later | `WGSL emit + naga PASS` |
| `025-user-structs.fs` | User-defined struct definitions (`struct Ray { vec3 o; vec3 d; };`), constructors, nested structs, field access, helper return | `WGSL emit + naga PASS` |
| `026-adjacent-unary-minus.fs` | Whitespace-separated subtraction followed by unary negation (`- -cos(x)`) lexed as separate `Minus` tokens | `WGSL emit + naga PASS` |
| `027-logical-xor.fs` | GLSL logical XOR operator (`^^`) lowered to boolean inequality comparison | `WGSL emit + naga PASS` |

### Category 5: Entry Points
| File | What It Tests | Status |
|------|---------------|--------|
| `030-mainImage-shadertoy.fs` | Classic ShaderToy `mainImage(out fragColor, in fragCoord)` + `main(void)` wrapper | `WGSL emit + naga PASS` |
| `031-mainImage-renamed-params.fs` | `mainImage(out vec4 outCol, in vec2 uv0)` — renamed ShaderToy params rebound to fragment output/uv | `WGSL emit + naga PASS` |
| `032-helper-fragbuiltins.fs` | `gl_FragCoord` / `RENDERSIZE` used from helper functions (module-scope `frag_coord`), local `vec4 fragColor` declaration remapped | `WGSL emit + naga PASS` |
| `033-void-call-statement.fs` | Statement-level calls to `void` helper functions emitted as bare `f();` (not `_ = f();`) | `WGSL emit + naga PASS` |
| `034-main-early-return.fs` | Bare `return;` inside `void main()` entry point lowered to WGSL `return frag_color;` | `WGSL emit + naga PASS` |

### Category 6: Control Flow
| File | What It Tests | Status |
|------|---------------|--------|
| `040-loops.fs` | `for` (with declared init + `i++`/`+=` step) and `while` loops | `WGSL emit + naga PASS` |
| `042-scoped-shadowing.fs` | Same-named locals declared in sibling `if/else`/loop blocks are block-scoped (no cross-block leakage) | `WGSL emit + naga PASS` |

### Category 7: Swizzles & Matrices
| File | What It Tests | Status |
|------|---------------|--------|
| `041-swizzle.fs` | `rg`/`zy`/`bbb` swizzle reads + multi-component swizzle assignment decomposition | `WGSL emit + naga PASS` |
| `050.matrix.fs` | `mat2` rotation helper, scalar matrix constructors, matrix index + swizzle | `WGSL emit + naga PASS` |
| `051-matrix-swizzle-assign.fs` | Multi-component swizzle assignment with matrix RHS (`p.zy *= mat2`) lowering to `v = v * M` | `WGSL emit + naga PASS` |
| `052-ctor-intrinsic-coerce.fs` | GLSL implicit coercions: scalar `dot`, `vec3(vec4)` ctor truncation, scalar `refract` eta, vector `equal` select | `WGSL emit + naga PASS` |
| `053-matrix-scalar-arith.fs` | Matrix/scalar arithmetic (per-column lowering) and `mat*vec`/`vec*mat` vector-shaped multiply | `WGSL emit + naga PASS` |
| `054-stpq-swizzle.fs` | GLSL `stpq` texture swizzles + `vec4` `iMouse` access (`.z` out-of-bounds guard) | `WGSL emit + naga PASS` |
| `055-arrays.fs` | Fixed-size local + global arrays (`array<T,N>`), const-ident sizes (`[n]`), element read/write | `WGSL emit + naga PASS` |
| `056-assignment-expr.fs` | Side-effecting assignment-expressions: chained `a=b=c`, assignment in declarator init / `if` cond / constructor arg; hoisted to preceding statements | `WGSL emit + naga PASS` |
| `057-vector-ctor-trunc.fs` | Vector constructors with over-long/under-filled component lists (`vec3(s,s,vec2)`, `vec3(vec4)`) truncate/zero-fill; `float(...)` stays f32 | `WGSL emit + naga PASS` |
| `058-comma-seq.fs` | Comma-operator statement sequences (`a += x, b = c, d = e;`) split into a block; `any`/`all` broadcast `!= 0.0` to vector shape | `WGSL emit + naga PASS` |
| `059-comma-expr-return.fs` | Comma expression side-effects in helper return (`return acc += 1.0, expr;`) + comma block before `else` | `WGSL emit + naga PASS` |
| `061-scalar-ctor-trunc.fs` | Scalar vector-truncation constructor `float(vec3)` extracting `.x` component in WGSL | `WGSL emit + naga PASS` |
| `062-scalar-reflect.fs` | 1D scalar `reflect(float, float)` lowered to `I - 2.0 * N * I * N` | `WGSL emit + naga PASS` |

### Category 8: Audio Reactive
| File | What It Tests | Status |
|------|---------------|--------|
| `060-audio-reactivity.fs` | `u_bass`/`u_mid`/`u_treble` spectral reaction + `smoothstep` | `WGSL emit + naga PASS` |

### Category 9: Image / Texture Inputs
| File | What It Tests | Status |
|------|---------------|--------|
| `070-image-input.fs` | `IMG_THIS_PIXEL` and `IMG_NORM_PIXEL` pixel-macro sampling | `WGSL emit + naga PASS` |
| `071-texture-input.fs` | Raw `texture(inputImage, uv)` → `textureSample` | `WGSL emit + naga PASS` |

### Category 10: Preprocessor & Metadata
| File | What It Tests | Status |
|------|---------------|--------|
| `080-preprocessor.fs` | `#version`, `#define` numeric macros, `#if/#else/#endif` | `WGSL emit + naga PASS` |
| `081-macros-fn-object.fs` | Function-like macros (`ROT(a)`, `REP(p,s)`, `SMOOTH(a,b,t)`, `OSC(t)`) and complex object-like macros (`T`, `AMP`, `COLOR1`) with nested expansion | `WGSL emit + naga PASS` |
| `082-metadata-robustness.fs` | Numeric `"ISFVSN": 2.0`, leading `//` comment before the header, body-declared `uniform vec2 mouse;`, `PASSINDEX` builtin | `WGSL emit + naga PASS` |

### Category 11: Noise / Corpus-mined
| File | What It Tests | Status |
|------|---------------|--------|
| `090-noise-fbm.fs` | Value-noise fbm via `hash`/`noise`/`sfbm2` helpers (70tiesMaelstrom family) | `WGSL emit + naga PASS` |
| `300-audio-orbs.fs` | Audio+uniform+`for` accumulation orb shader (Acid-Jelly family) | `WGSL emit + naga PASS` |

### Category 12: Multi-Pass
| File | What It Tests | Status |
|------|---------------|--------|
| `400-multipass.fs` | `PASSES[].TARGET` in metadata; pass-target channels | `WGSL emit + naga PASS` |

## Status against the full 157-preset corpus

Run with `l-viz-cli isf-report` over the curated `shaders/isf/test-shaders`
corpus. The full suites live in `p-viz-preset-pack/isf` as zip archives and
are batched with the same command (`isf-report ../p-viz-preset-pack/isf`;
the CLI reads the `.fs` entry out of each zip).
Current status:

| Stage | Coverage |
|-------|----------|
| Parse GLSL body + header | 100% (157/157) |
| AST → WGSL codegen | 100% (157/157) |
| naga-valid WGSL | 100% (157/157) |

## Status against the 322 full-shader-suite-plus corpus:

Run with `l-viz-cli isf-report ../p-viz-preset-pack/isf` (zip archives;
previously run over `shaders/isf/full-shader-suite-plus` loose files).
Curated CI gate (`shaders/isf/test-shaders`): **54/54 (100%)**.
Current full-pack status:

| Stage | Coverage |
|-------|----------|
| Parse GLSL body + header | 100% (322/322) |
| AST → WGSL codegen | 100% (322/322) |
| naga-valid WGSL | 100% (322/322) |

Each triage adds a new minimal fixture above rather than ad hoc fixes.

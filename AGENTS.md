# AGENTS.md — l-viz

Agentic coding guidelines for **`l-viz`** (lib-viz), the shared shader transpilation and MilkDrop engine core of the **p-viz** ecosystem. Sibling hosts live in `../t-viz` (terminal TUI) and `../g-viz` (desktop GUI), and the curated preset corpus lives in `../p-viz-preset-pack`.

## Toolchain & Alignment

- **Rust 1.98** (`rust-toolchain.toml`), edition 2024, workspace resolver `"3"`.
- **`naga 30`** — must stay version-aligned with `wgpu 30` in `t-viz` and `g-viz`; never bump unilaterally.
- **No GPU required** — all workspace tests and `l-viz-cli` reports run CPU-only (parse → AST → WGSL codegen → `naga::front::wgsl::parse_str` + `naga::valid::Validator`).
- **Workspace lints:** `[workspace.lints.clippy] all = "warn"` (all crates opt in via `[lints] workspace = true`).

## Workspace Architecture

Downstream hosts depend only on the top-level facade crate `crates/l-viz`. Internal crates are published under the `l-viz-*` prefix and follow strict one-way layering:

- **MilkDrop pipeline:**
  - `milk-parser` (`l-viz-milk-parser`): `.milk` INI/block parser — no math or HLSL semantics.
  - `nseel2` (`l-viz-nseel2`): NS-EEL2 lexer, parser, AST, and reference interpreter.
  - `nseel2-to-wgsl` (`l-viz-nseel2-to-wgsl`): NS-EEL2 AST → WGSL compute modules (per-frame + folded per-vertex, geometry kernel for custom shapes/waves/builtin wave/motion vectors).
  - `hlsl-frontend` (`l-viz-hlsl-frontend`): MilkDrop-subset HLSL lexer, preprocessor, parser, AST.
  - `hlsl-to-wgsl` (`l-viz-hlsl-to-wgsl`): direct HLSL AST → Naga-validated WGSL (zero GLSL intermediary).
  - `milk-ir` (`l-viz-milk-ir`): unified preset IR and render contract types.
  - `milkdrop-engine` (`l-viz-milkdrop-engine`): CPU equation & geometry evaluator (dual-path fallback for structure-mutating presets + parity oracle).
- **GLSL / ISF / Shadertoy pipeline:**
  - `glsl-frontend` (`l-viz-glsl-frontend`): shared GLSL lexer, preprocessor, parser, AST.
  - `glsl-to-wgsl` (`l-viz-glsl-to-wgsl`): shared GLSL AST → Naga-validated WGSL lowering against the frozen render contract.
  - `isf-frontend` / `isf-to-wgsl`: ISF 2.x JSON header (`INPUTS`, `PASSES`, `PERSISTENT`, `FLOAT`) + GLSL lowering.
  - `shadertoy-frontend` / `shadertoy-to-wgsl`: Shadertoy JSON/GLSL (`Common`, `Buffer A..D`, `Image`, `iChannel0..9`, cubemaps/volumes) lowering.
- **Top-level facade & CLI:**
  - `crates/l-viz`: public API (`transpile_contract`, `transpile_isf`, `transpile_shadertoy`, `compose_milkdrop_per_frame_module`, `render_milkdrop_geometry_wgsl`, `milkdrop_engine` re-exports).
  - `crates/l-viz-cli` *(unpublished)*: single-file transpilation and batch corpus reports (`transpile`, `report`, `isf-report`, `shadertoy-report`).

## Frozen Render Contract

The binding layout (`@group(0)` bindings `0..35`), 304-byte std140 `Uniforms` struct, sampler prefix canonicalization, and MilkDrop pass order are **frozen** and specified in [`docs/RENDER-CONTRACT.md`](docs/RENDER-CONTRACT.md).

- Never renumber bindings, alter `Uniforms` field order/padding, or break WGSL output compatibility without updating `docs/RENDER-CONTRACT.md` **and** coordinating matching host changes in both `t-viz` and `g-viz`.
- Always preserve direct AST → WGSL lowering (never reintroduce a GLSL intermediary).

## Workflow (Red/Green, Fixture-First TDD)

1. **Fixture first:** Any bug fix or newly supported construct (parser rule, NS-EEL2 builtin, HLSL/GLSL intrinsic, ISF/Shadertoy quirk) must start with a minimal failing test or regression fixture under `shaders/{milkdrop,isf,shadertoy}/test-shaders/` (or a unit test in the owning crate).
2. Confirm red (`cargo test -p <crate>`).
3. Implement the minimal fix in the appropriate layer (keep semantics decoupled from WGSL emission where practical).
4. Confirm green across the workspace and update the corresponding suite index:
   - [`docs/MILKDROP-TEST-SHADERS.md`](docs/MILKDROP-TEST-SHADERS.md) (47 fixtures)
   - [`docs/ISF-TEST-SHADERS.md`](docs/ISF-TEST-SHADERS.md) (54 fixtures)
   - [`docs/SHADERTOY-TEST-SHADERS.md`](docs/SHADERTOY-TEST-SHADERS.md) (24 fixtures)
5. **Pre-commit gates:**
   ```bash
   cargo fmt --all -- --check
   cargo clippy --workspace --all-targets -- -D warnings
   cargo test --workspace
   ```
6. **Corpus verification (when changing transpilation/lowering):** Run `l-viz-cli` against `../p-viz-preset-pack` and verify 0 regressions against `../p-viz-preset-pack/validation/*-baseline.json`:
   ```bash
   cargo run --release -p l-viz-cli -- report ../p-viz-preset-pack/milkdrop
   cargo run --release -p l-viz-cli -- isf-report ../p-viz-preset-pack/isf
   cargo run --release -p l-viz-cli -- shadertoy-report ../p-viz-preset-pack/shadertoy
   ```

## Conventions & Guardrails

- **Error handling:** `thiserror` error enums in library crates; `anyhow` only in `l-viz-cli`.
- **Snapshot testing:** Uses `insta` for WGSL codegen snapshots; review diffs carefully before accepting snapshot updates.
- **No `println!` in library crates.** Keep `l-viz` pure and side-effect-free (no windowing, GPU, or audio dependencies).
- **Licensing / clean-room rule:** Reference `projectM`, `projectm-eval`, `hlslparser`, and `MilkDrop3` for grammar and visual semantics only — never copy LGPL/GPL source code verbatim into `l-viz`. Repository-only fixtures adapted from projectM (`shaders/milkdrop/test-shaders/000..261, 300`) are excluded from published crates.
- **Reference docs:**
  - [`docs/RENDER-CONTRACT.md`](docs/RENDER-CONTRACT.md) — authoritative WebGPU render contract.
  - [`docs/MILKDROP-PRESET-SYNTAX.md`](docs/MILKDROP-PRESET-SYNTAX.md) — MilkDrop 2 / NS-EEL2 / HLSL syntax spec.
  - [`docs/COMPATIBILITY.md`](docs/COMPATIBILITY.md) — supported preset formats, features, and constraints.
  - [`docs/SHADER-DEVELOPMENT.md`](docs/SHADER-DEVELOPMENT.md) — authoring guide for native WGSL, ISF, Shadertoy, and MilkDrop presets.

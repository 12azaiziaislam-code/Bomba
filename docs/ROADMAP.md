# Genesis 2D — 100-agent program roadmap

Protocol: **5 agents per batch**, each on an isolated worktree. After every batch:
verify (`cargo check`, targeted tests), merge, full test, build the release exe,
push. The next batch starts only from a green main.

## GPU mandate (hard requirement)
GPU is the default and primary compute path, not an option:
- Rendering: wgpu/DX12 (already mandatory).
- **Mind inference**: batched MLP/GRU forward/backward on GPU for all agents.
- **Evolution**: mutation/crossover/selection evaluated in GPU buffers.
- **Perception/queries**: neighbour/food/hazard searches on GPU.
- **Lab runner**: populations stepped on GPU; CPU only for I/O, metrics and
  the parity reference.
- CPU fallback exists only for correctness verification and machines without
  an adapter; every GPU kernel needs a parity test and a benchmark.
- Target: 10k–100k agents at accelerated time on an RTX 3070 (8 GB).

## Batches

| # | Theme | Agents |
|---|-------|--------|
| 1 | Foundations | snapshot contract, mind artifact, appearance grammar, atlas manifest, headless lab runner |
| 2 | **GPU compute core** | batched mind inference, GPU evolution/mutation, GPU perception/queries, parity+bench harness, GPU lab integration |
| 3 | Research core I | minimal world, genome, selection, metrics (GPU-first) |
| 4 | **Control panel & UI overhaul** | left rail, right inspector, top bar/menu, systems screens, settings/accessibility/responsive |
| 5 | Learning/evolution | ES/RL, mutation/crossover, ablation harness |
| 6 | Signaling language | channel, referential tasks, mutual information, iterated learning |
| 7 | Culture/tools | transmission, ratchet, tool use, counting/measurement primitives |
| 8 | Open-endedness | MAP-Elites, novelty search, curriculum |
| 9 | Scale/GPU II | 100k agents, multi-GPU batching, distillation |
| 10 | Analysis | probes, traces, replay, dashboards |
| 11 | Mind portability | export/import, cross-environment evaluation |
| 12 | Characters I | 4-frame walk, faces, hair, hats, tools |
| 13 | Characters II | 192 outfits, cultures, wealth, ages, seasonal/climate |
| 14 | Buildings I | 48×48 pipeline, kinds × materials × cultures |
| 15 | Buildings II | construction stages, ruins, interiors, props |
| 16 | Terrain/map | biomes, roads, bridges, coast, high-zoom detail, full map screen |
| 17 | Animals/effects | 14 species animation, fire/water/smoke/weather |
| 18 | Space | solar system, moons, gas giants, colonies, space UI |
| 19 | Persistence/performance | remnants/courtship save, 60 FPS, profiler |
| 20 | Content/modding/tests/release | mod loader, visual regression, CI, installer, docs, audit |

## Batch 2 — GPU compute core (committed scope)

1. **GPU mind inference**: wgpu compute shader for batched MLP (and recurrent
   variant later); storage buffers for weights/observations/actions; dispatch
   batches; readback; CPU parity test.
2. **GPU evolution**: mutation/crossover/clamping in compute; deterministic RNG
   per gene; parity and bounds.
3. **GPU perception/queries**: neighbour, nearest-food, nearest-hazard kernels
   over the agent grid; parity and caps.
4. **Parity + benchmark harness**: every kernel compares CPU vs GPU within
   tolerance; measures ms for 1k/10k/100k agents; reports speedup honestly.
5. **GPU lab integration**: `lab_runner` uses the GPU path by default, CPU
   fallback for parity, CSV metrics unchanged.

## Batch 4 — Control panel & UI overhaul (committed scope)

1. Left rail: Overview / World / Camera / Layers / Performance / Developer
   collapsed; no clipped labels or debug clutter.
2. Right inspector: rich empty state, dossier parity, cards, chronicle, search.
3. Top bar/menu: groups, active states, GPU/CPU status, save status, shortcuts.
4. Systems screens: economy, institutions/law, conflict/diplomacy, health,
   media, espionage, world map — real controls.
5. Settings/accessibility/responsive: UI scale, contrast, color-blind palette,
   1024/768 layouts, no overflow or layout thrash.

## Success criteria per batch
- `cargo check --release` green.
- Targeted tests green; full suite green for merged batches.
- No existing feature removed.
- Release exe rebuilt; `main` pushed.
- GPU kernels: parity within tolerance and a measured speedup.

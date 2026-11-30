# 100k agents on the GPU research path

This note covers the 100k-agent batched-mind and evolution path introduced for
the scale/GPU milestone. It records the actual adapter, measured numbers and
hard limits from a release build; it is not a projection.

## What runs on the GPU

| Path | Module | Work |
| --- | --- | --- |
| Batched mind inference | `src/gpu_mind.rs` | One `mlp-tanh` forward pass per agent, many agents per dispatch |
| Batched evolution | `src/gpu_evolution.rs` | Mutation, uniform/two-point crossover, bounds clamping over flat genomes |
| Lab bridge | `src/lab_gpu.rs` | Routes mind/evolution work, reports adapter, route and fallback reason |
| Scale planner | `src/lab_scale.rs` | 100k population + memory budgets; reports GPU-eligible chunks |

Perception has its own 100k-adjacent limits (`src/gpu_perception.rs`); this note
only makes claims about mind inference and evolution.

## Chunking model

100k agents do **not** fit one storage buffer once per-agent weights are
included. Both kernels split a request into bounded, deterministic chunks.

### Mind inference

- Request cap: `MAX_BATCH_AGENTS = 100_000` agents.
- Per-dispatch chunk: `GpuMindBatch::batch_cap()`, computed from
  `MAX_WEIGHT_BYTES` (64 MiB) and `MAX_OBSERVATION_BYTES` (32 MiB).
- 16x8x4 mind (172 parameters): **97,541 agents per dispatch**, 100k request =
  **2 dispatches**.
- 8x16x5 mind (229 parameters): **73,171 agents per dispatch**, 100k request =
  **2 dispatches** (22.9M genes total).
- Observations and scores are sized for one chunk. Weight chunks are kept
  resident per `(epoch, agent_offset)` so repeated ticks with stable minds skip
  the weight upload; the resident cache is bounded by the request cap (at most
  `100k * params * 4` bytes: 68.8 MiB for 172-parameter minds, 91.6 MiB for
  229-parameter minds).
- The CPU fallback uses the same flat forward pass, so it covers 100k requests
  without building 100k `MindRuntime` objects.

### Evolution

- Call cap: `MAX_GENES = 64M` genes (256 MiB of caller-owned `f32` data).
- Dispatch cap: `MAX_CHUNK_GENES = 8M` genes, always rounded to a whole number
  of genomes; the shader receives a `genome_base` offset so hash keys match an
  unchunked pass bit-for-bit.
- 100k 8x16x5 agents = 22.9M genes = **3 genome-aligned dispatches**.
- Workspace is allocated once per device and reused: two 32 MiB gene buffers,
  one 32 MiB readback buffer, params and a violation counter (~96 MiB total for
  crossover). It does not grow with the population, only with the chunk size.
- `GPU_MIN_GENES` stays 65,536; smaller batches remain on the CPU.

## Measured results

Environment: **NVIDIA GeForce RTX 3070 Laptop GPU**, DX12 backend, Windows,
`cargo test --release`, wgpu 24. CPU is the single-threaded portable Rust
reference in the same binary. Numbers below are from this worktree on
2026-11-30; desktop/laptop clocks and driver versions move them.

### Batched mind inference (`gpu_mind_bench_1k_10k_100k`)

Adapter reported: `NVIDIA GeForce RTX 3070 Laptop GPU`, backend `Dx12`,
`batch_cap=97,541`, `max_batch=100,000`.

| Agents | Chunks | CPU | GPU | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 1,000 | 1 | 0.34-0.40 ms | 1.21-1.23 ms | 0.27-0.33x (GPU slower) |
| 10,000 | 1 | 2.53-3.66 ms | 0.99-2.36 ms | 1.48-2.70x |
| 100,000 | 2 | 25.72-35.87 ms | 11.54-14.38 ms | 2.11-2.58x |

The latest run measured 100k at 29.81 ms CPU vs 11.54 ms GPU (**2.58x**). The
timed call is steady-state: device, pipeline and resident weight chunks are warm.
The first GPU call after upload includes weight upload and is slower.

### Lab bridge, 100k uploaded genomes (`lab_gpu_bench_100k_mind_and_evolution`)

100k agents, 16x8x4 (17.2M genes), 100k distinct uploaded minds.

| Operation | CPU | GPU | Speedup |
| --- | ---: | ---: | ---: |
| Mind inference | 24.60-27.98 ms | 12.03-13.17 ms | 2.00-2.17x |
| Mutation | 105.25-118.36 ms | 53.52-68.96 ms | 1.63-2.12x |

Sample action mismatches were zero in every run. The first GPU evolution call
also initializes the evolution device/pipeline (about 2.3 s in one run); that
cold-start cost is excluded from the timed call and is not claimed as
throughput.

### Evolution, 100k x 229 genes (`bench_100k_agents_evolution`)

22,900,000 genes, 3 chunks. Bit-exact CPU/GPU comparison on the full array.

| Operation | CPU | GPU | Speedup |
| --- | ---: | ---: | ---: |
| Mutation (rate 0.1) | 144.38-184.03 ms | 59.52-82.24 ms | 1.76-2.48x |
| Uniform crossover | 290.94-313.04 ms | 99.66-147.79 ms | 2.07-3.00x |
| Two-point crossover | 215.98-223.90 ms | 99.89-136.89 ms | 1.61-2.21x |

The spread is real laptop clock/thermal variance between runs, not a tuned
cherry-pick; the fastest and slowest observed values are both shown.

### Scale planner (`lab_scale::tests::bench_100k_agents`)

`ScaleConfig { agents: 100_000, batch: 100_000, max_active: 100_000 }`:
100,000 agents, 7,693 active on one pass (default LOD), 2 batches, 92,531,072
tracked bytes (91.6 MiB of 229-gene weights under the 128 MiB weight budget),
4.29 ms CPU inference pass. Construction took 99.9 ms. This path is CPU; it
reports GPU eligibility but does not itself dispatch a kernel.

### Reading the numbers honestly

- The GPU loses below roughly 1k-2k agents because upload + dispatch + readback
  dominate; the lab keeps `DEFAULT_GPU_THRESHOLD = 512` and callers can raise it.
- The 100k mind speedup assumes stable weights across ticks, which is the lab's
  normal case. Changed minds bump the weight epoch and re-upload the chunks.
- Evolution speedups are per operation and include one readback per chunk; they
  are not end-to-end simulation tick times.
- These are laptop RTX 3070 numbers on a shared-memory-integrated platform.
  Integrated GPUs often lose to the CPU; run the ignored benchmarks on the
  target machine instead of copying this table.
- No multi-GPU, persistent observation buffer or async pipeline is implemented.

## Parity and determinism

- Mind: scores are compared against the CPU reference with
  `PARITY_ABS_TOLERANCE = 2e-3` plus `PARITY_REL_TOLERANCE = 2e-3`; tests sample
  the first/last agents and every chunk boundary. Actions must match on the
  sample. Repeated runs are bit-identical, including chunk order and scores.
- Evolution: mutation/crossover are integer-hash driven, so CPU and GPU output
  is **bit-identical**, including across chunk boundaries (`genome_base`).
  Tests compare the full 22.9M-gene array and repeat the GPU run.
- 100k tests cover chunk math, capacity bounds, CPU fallback without a feature or
  adapter, deterministic repeated runs and both evolution strategies.

## Fallback behaviour

- Without the `gpu` feature, without an adapter, or when disabled, the same
  100k request is served by the CPU reference. `GpuMindBatch::fallback_reason`,
  `GpuEvolver::last_fallback_reason` and `LabGpu::status` carry the reason.
- A failed device/pipeline/dispatch does not panic and does not truncate the
  request; it falls back for that call and records why.
- The benchmarks print `gpu=unavailable (...)` and return instead of inventing a
  speedup when no adapter is present.

## How to reproduce

```powershell
$env:CARGO_TARGET_DIR="C:\Users\1\AppData\Local\Temp\opencode\w_gpu_100k_target"
cargo test --release gpu -- --test-threads=1

# 100k mind (1k/10k/100k table)
cargo test --release gpu_mind_bench_1k_10k_100k -- --ignored --nocapture --test-threads=1

# 100k evolution (mutation + both crossover modes)
cargo test --release bench_100k_agents_evolution -- --ignored --nocapture --test-threads=1

# Lab bridge end-to-end: 100k uploaded minds + mutation
cargo test --release lab_gpu_bench_100k_mind_and_evolution -- --ignored --nocapture --test-threads=1
```

`WGPU_BACKEND` can pin DX12/Vulkan; the benchmarks report the adapter and
backend they actually used.

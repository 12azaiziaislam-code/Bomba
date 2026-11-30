# 100k lab memory budget

Measured on 2026-11-30 with the release test binary (Windows x64). This page
covers `src/lab_scale.rs`, the deterministic 100k-agent lab population used for
chunked inference. It does not include renderer, wgpu driver, save-file or game
simulation memory.

## Default budget

| Limit | Bytes | Size |
|---|---:|---:|
| Hard resident ceiling (`DEFAULT_MEMORY_BUDGET`) | 536,870,912 | 512 MiB |
| Genome weights (`DEFAULT_WEIGHT_BUDGET`) | 402,653,184 | 384 MiB |
| Observations (`DEFAULT_OBSERVATION_BUDGET`) | 67,108,864 | 64 MiB |
| Positions (`DEFAULT_POSITION_BUDGET`) | 67,108,864 | 64 MiB |

The effective cap is `min(category budgets, hard ceiling)`. `LabScale::try_new`
rejects a request above the hard ceiling before allocating; `LabScale::new`
shrinks the population until it fits. A `memory_budget_bytes` of `0` disables
the hard ceiling and leaves only the three category budgets.

Every resident array is counted:

```text
weights       = agents * params * 4
observations  = batch * sensors * 4
positions     = agents * 2 * 4
actions       = agents * 2
scratch       = (hidden + actions) * 4
total         = weights + observations + positions + actions + scratch
```

## Measured 100k result

Configuration: seed 7, 100,000 agents, 8 sensors, 16 hidden, 5 actions, batch
4096, max active 8192, world 1024 x 1024. Controller layout is the default
8-16-5 MLP, so one genome is 229 `f32` = 916 bytes.

| Array | Bytes |
|---|---:|
| Genomes / weights (flat) | 91,600,000 |
| Observations (one 4096-agent chunk) | 131,072 |
| Positions | 800,000 |
| Actions (last action per agent, incl. dormant) | 200,000 |
| Inference scratch (hidden + scores) | 84 |
| **Resident total** | **92,731,156** |
| **Cap** | **536,870,912** |
| **Headroom** | **444,139,756** |

Cohorts and chunks: **100,000 agents**, **7,693 active**, **92,307 dormant**,
**2 chunks** per pass, **2** of them above the GPU threshold. Build took
**65.073 ms**; one inference pass over the active cohort took **3.970 ms**.

Allocator audit (real `GlobalAlloc` counters, not `Vec::capacity` estimates):

| Phase | Peak allocated | Allocation events |
|---|---:|---:|
| Build (100k) | 92,731,156 bytes | 6 |
| One pass | 0 additional bytes | 0 |

The six build allocations are the flat weight buffer, positions, observation
batch, hidden scratch, score scratch and actions. There is no per-agent
`Vec<f32>` and no transient second population. A pass only overwrites the
existing observation/scratch buffers, so steady-state inference is
allocation-free.

## Over-cap behaviour

With the default 8-16-5 controller, 100k agents need about 92.7 MB, far below
512 MiB. Lowering the server budget to 64 MiB rejects that request:

```text
ScaleBudgetError {
    requested_agents: 100_000,
    requested_batch: 4_096,
    requested_bytes: 92_731_156,
    cap_bytes: 67_108_864,
}
```

The rejection happens from arithmetic alone before any population array is
allocated. `LabScale::new` with the same config is the graceful fallback: it
returns a smaller population whose tracked total fits the 64 MiB cap.
`hundred_k_memory_over_cap_is_rejected_before_allocating` asserts both paths and
that allocator counts do not move on the rejected attempt.

A wide controller also trips the ceiling: 100k agents with `hidden = 256`
request roughly 1.44 GB of weights and are rejected by the same 512 MiB cap.

## Allocation and state limits

- One flat weight buffer for the whole population; founder weights are written
  into each slice with `LabGenome::write_random_weights`.
- One observation buffer sized for the largest chunk, not for the population.
- Positions are two `f32` per agent; actions are one `u16` per agent.
- No per-tick history, trace or archive is retained by this module. The only
  history is the last action per agent, which is required so dormant agents
  keep their previous decision until their slot rotates in.
- Dormant agents keep their weights, positions and last action because the
  scheduler may activate them on a later tick. Only observation rows are
  active-scoped.
- `MemoryAudit` reports the resident breakdown plus tracked build/pass peaks.
  The allocator instrumented in `main.rs` is compiled only under `cfg(test)`;
  the shipped binary uses the system allocator unchanged.

## Reproduction

```powershell
$env:CARGO_TARGET_DIR='C:\Users\1\AppData\Local\Temp\opencode\w_memory_budget_target'
cargo check --release
cargo test --release memory -- --test-threads=1
cargo test --release bench_100k_memory -- --ignored --nocapture --test-threads=1
```

The benchmark prints the breakdown, peaks, allocation counts, cohort counts,
chunk counts and milliseconds. `bench_100k_memory` is ignored by default so the
regular suite stays fast.

## Test coverage

| Test | Checks |
|---|---|
| `hundred_k_memory_within_server_budget` | 100k resident breakdown, cap, headroom, cohorts, chunks |
| `hundred_k_memory_over_cap_is_rejected_before_allocating` | 64 MiB rejection, no allocation, shrink fallback |
| `hundred_k_memory_is_deterministic` | two 100k builds produce identical actions/checksums/audits |
| `memory_buffers_are_reused_without_allocations` | zero allocations and stable pointers across passes |
| `hundred_k_memory_build_uses_a_handful_of_flat_buffers` | 6 build allocations, peak equals resident total |
| `memory_tiny_budget_never_panics` | degenerate cap collapses to zero agents without panic |
| `bench_100k_memory` (ignored) | measured bytes/peak/allocations/counts/ms |

## Caveats

The numbers above are tracked Rust heap bytes (`Layout::size` summed by the test
allocator), not process working set. Allocator metadata, the test harness,
runtime libraries and any future GPU driver buffers are outside this audit. The
lab scale module does not probe a GPU; `gpu_batches` is a planner count of
chunks large enough for the lab GPU threshold, not a claim that a kernel ran.

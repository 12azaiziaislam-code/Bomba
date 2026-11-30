# GPU acceleration and benchmarks

Genesis 2D is a CPU-first simulation. The GPU compute feature is optional at the Cargo level and
never required to build, test, or play the game. The shipped default feature set includes it, and
the UI enables it at startup when an adapter opens; without an adapter the same code runs on the
CPU. The left rail's **PERFORMANCE > GPU TELEMETRY** section has the runtime toggle.

```text
cargo check --release                          # default build (wgpu + GPU compute)
cargo check --release --no-default-features    # CPU/OpenGL-only build
cargo test --release                           # full suite, no GPU required
cargo test --release gpu_                      # GPU parity tests, skips if no adapter
```

## What the GPU actually accelerates

One thing: the **batched nearest-context distance kernel** in
`src/sim/gpu.rs`. The language-grounding step asks, for every speaking agent,
"which of my known context vectors is nearest?" With `agents` queries and
`entries` lexicon rows (8 axes each), that is `agents x entries x 8` independent
multiply-adds. The compute shader gives one invocation per query; each
invocation walks all entries in a fixed order, keeps the minimum, and writes
`(distance, index)`.

The exact operation order mirrors the CPU reference (`ContextVec::distance`):
scale each axis by `1/1000`, square, sum in axis order, `sqrt`, then a strict
`<` comparison so ties keep the lowest entry index.

Bounded buffers keep the worst case modest (roughly ten MiB at the query and entry caps):

| Limit | Value |
| --- | --- |
| Queries per dispatch | `MAX_GPU_QUERIES` = 65,536 |
| Entries per dispatch | `MAX_GPU_ENTRIES` = 262,144 |
| Workgroup size | 64 invocations |
| Parity tolerance | `PARITY_TOLERANCE` = 1e-3 |

## What it does not accelerate

- **Rust compilation.** Same rustc, same crates; the `gpu` feature only adds
  wgpu as a dependency (and therefore slower cold builds).
- **Simulation logic.** Brains, needs, economy, politics, pathfinding and the
  per-agent update loop stay on the CPU. They are small, branchy and
  latency-bound; dispatch overhead would dominate.
- **Rendering.** Drawing already happens on the GPU through eframe/egui, but
  that is a separate path and is unaffected by this feature.
- **Small batches.** Below roughly a few thousand queries, upload + dispatch +
  readback costs more than the CPU loop. The benchmark shows where the
  crossover actually is on your hardware instead of promising a number.
- **Multi-GPU or persistent buffers.** Every call allocates and maps fresh
  buffers, so per-call overhead is included in the reported timings. A future
  optimization could cache the buffers; that is not implemented.

## Correctness, parity and determinism

- The CPU kernel in `nearest_matches_cpu` is the ground truth.
- Tests require the GPU winning **index to match exactly** and the distance to
  differ by at most `PARITY_TOLERANCE` (1e-3) from the CPU value.
- Neither kernel uses randomness or atomics, so a given input always produces
  the same output. The benchmark uses a fixed RNG seed.
- Game logic may consult GPU results only when the caller enables the
  accelerator; results must remain within parity. No simulation decision keys
  off "is a GPU present", so saves and replays stay reproducible either way.
- The GPU path is never entered during `Simulation::new`; detection is explicit.

## Fallback behavior

`Accelerator::new()` does no GPU work. `enable()` probes adapters (one backend
at a time, 2 s per backend, cached process-wide), then creates the device on a
worker thread with a 6 s bound. Any failure leaves the accelerator disabled and
`nearest_matches` serves the request from `nearest_matches_cpu`.

During execution, oversize batches, device errors, map/readback failures and
timeouts also fall back to the CPU instead of panicking. The reason lands in
`Accelerator::last_fallback_reason` (also surfaced by `info().reason`), and a
failed init is not retried for the lifetime of that accelerator. `reset` =
build a new `Accelerator`.

`probe()` reports capability without creating a device; on a machine with no
GPU it simply returns `available: false` plus a reason.

## Running the benchmark

`benches/gpu_nearest.rs` is a plain `harness = false` Cargo bench. It compiles
the production `gpu.rs` / `proto_language.rs` sources through
`benches/sim/mod.rs`, so it measures the real kernels rather than a copy.

```bash
cargo bench --no-default-features                    # CPU only, GPU column = skip
cargo bench                                          # default: CPU vs GPU
cargo bench -- --quick                               # just 4096 x 96
cargo bench -- --queries 16384 --entries 512
cargo bench -- --repeat 9 --output target/gpu-bench.txt
cargo bench -- --require-gpu                         # exit 2 if no adapter
```

Default cases:

| Case | Queries | Entries | Pairs |
| --- | --- | --- | --- |
| small | 512 | 96 | 49,152 |
| typical | 4,096 | 96 | 393,216 |
| wide-lexicon | 4,096 | 1,024 | 4,194,304 |
| max-entries | 4,096 | 4,096 | 16,777,216 |
| max-queries | 65,536 | 96 | 6,291,456 |

Output columns:

- `cpu ms` / `gpu ms` – median of `--repeat` timed calls.
- `cpu Mpairs/s` / `gpu Mpairs/s` – millions of (query, entry) distance
  evaluations per second; throughput, not latency.
- `speedup` – `cpu / gpu`. Below 1.0 the line says `(GPU slower)`.
- `worst_delta` – worst absolute distance difference against the CPU reference.

The GPU timing is end-to-end for one `nearest_matches` call: packing, buffer
creation, upload, dispatch, `poll(Wait)`, readback and decode. That is what the
game pays. Cold device creation is measured once and printed separately
(usually tens to hundreds of ms) and is excluded from the medians. The CPU
column uses the single-threaded reference kernel; the simulation itself may run
other work in parallel, so treat the CPU number as a stable baseline rather than
the best possible CPU time. Sample counts are small (default 7), so a ±10–20%
swing between runs is normal on a desktop; use `--repeat 15` for quieter numbers.

The benchmark exits 0 on success *and* on a clean "no GPU" skip. It exits 1 on
a parity failure or an unexpected mid-run fallback, and 2 if `--require-gpu`
was passed without a usable adapter.

### Interpreting RTX 3070-class numbers

An RTX 3070 (8 GiB, discrete) has far more FP32 throughput than a CPU core, but
this kernel is bandwidth-bound and pays fixed dispatch + readback cost. Expect:

- `small` and often `typical`: CPU wins or ties; do not enable the GPU for
  these sizes.
- `wide-lexicon` and `max-entries`: the GPU starts to pay off, especially when
  several cases run back-to-back.
- `max-queries` with 96 entries: enough parallelism to cover overhead, but the
  entry loop is short, so gains are modest.

Do not copy these expectations into a claim; run the bench on the actual
machine. Integrated GPUs often lose to the CPU because they share memory
bandwidth. `WGPU_BACKEND` / `WGPU_ADAPTER_NAME` (wgpu environment variables) can
select a specific adapter when a laptop has both.

## CI

Two workflows, intentionally separate from any existing CI file:

- `.github/workflows/fast-ci.yml` – CPU-only, runs on push/PR:
  `cargo check --release`, `cargo check --release --features gpu` (compile
  only), the test suite via `cargo-nextest` when available (falling back to
  `cargo test`), and `cargo bench --no-run` so the benchmark cannot rot. Cargo
  registry/git are cached with `actions/cache`; sccache is installed
  best-effort and enabled through `SCCACHE_GHA_ENABLED=true`. No GPU required.
- `.github/workflows/gpu-nightly.yml` – schedule (03:00 UTC) plus manual
  dispatch only; never on pull requests. Runs on a self-hosted runner with the
  `gpu` label, requires a real adapter (`--require-gpu`), runs the `gpu_` parity
  tests and the benchmark, and uploads the reports as artifacts.

To enable the nightly on a repository:

1. Register a self-hosted runner on the GPU machine and give it the `gpu`
   label (in addition to the automatic `self-hosted` label).
2. Set the repository variable `ENABLE_GPU_NIGHTLY=true` (Settings → Secrets
   and variables → Actions → Variables). Without it, scheduled runs are
   skipped, so a repository with no GPU runner stays green.
3. Optionally trigger it manually from the Actions tab.

If the nightly runs on a Windows runner and the game is built with the
`windows_subsystem` attribute, this does not matter: the benchmark is a console
binary independent of the GUI entry point.

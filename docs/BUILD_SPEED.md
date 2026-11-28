# Build & test speed (and what the GPU can and cannot do)

## The honest bottleneck
Rust compilation (`rustc`) and most simulation tests are **CPU-bound**. A GPU
does not compile Rust faster and does not accelerate deterministic logic tests.
When many agents/builds run at once, the slowdown is **CPU and disk contention**,
not a missing GPU.

## What actually helps immediately
1. **Shared compiler cache — `sccache`**
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\setup-fast.ps1
   ```
   Sets `RUSTC_WRAPPER=sccache`, a shared `SCCACHE_DIR`, a shared
   `CARGO_TARGET_DIR` (outside OneDrive), and a sane `CARGO_BUILD_JOBS`
   (half the cores) so parallel agents stop starving each other.
2. **`cargo-nextest`** — process-per-test runner with retries and test groups.
   `.config/nextest.toml` serializes the wall-clock-heavy simulation tests
   (high-speed, ecosystem, weather, cohorts) so they stop flaking under load,
   while the rest runs in parallel.
   ```powershell
   powershell -ExecutionPolicy Bypass -File scripts\test-fast.ps1
   powershell -ExecutionPolicy Bypass -File scripts\test-fast.ps1 -Filter transport
   ```
3. **Fewer simultaneous builds.** Each worktree should reuse the shared target
   dir + sccache. Do not launch 20 `cargo build` at once; `cargo check` is
   enough for agents until integration.
4. **Staggered integration.** Merge in waves and run the full suite once per
   wave, not per branch.

## Where the GPU genuinely helps
The project has an optional `gpu` feature (wgpu) that accelerates the
agent/cohort math (~8x at 10k agents, parity ~3e-7 in earlier measurements).

- Parity/perf tests are **opt-in**:
  ```powershell
  powershell -ExecutionPolicy Bypass -File scripts\test-gpu.ps1
  powershell -ExecutionPolicy Bypass -File scripts\test-gpu.ps1 -Bench
  ```
- The default build and normal CI stay CPU-only with a CPU fallback, so no GPU
  is required to build, run or test the game.
- GPU-accelerated **long-run balance simulations** are the best next target:
  the hot per-agent loops can run on the GPU while results are compared against
  the CPU for determinism.

## CI
- CPU job is mandatory (`cargo check`, `cargo nextest run`).
- GPU job is optional/nightly on a self-hosted or GPU runner; it runs the
  parity tests and must match the CPU tolerance.

## Rules of thumb
- Never call `cargo build` when `cargo check` proves the change.
- Keep one full test run per integration wave.
- Prefer `nextest` over plain `cargo test` for the suite.
- Treat GPU results as an optimization, never as the source of truth; the CPU
  path with the same seed is authoritative.

# Save/load benchmark (world format v15)

The current v15 checkpoint packs the nine dynamic `f32` planet layers and the
three `u8` road layers. A 2,500-citizen world is 35.5% smaller and loads 12%
faster than the identical v14 state, with every planet bit and every persisted
simulation field reproduced exactly. The v12 measurements below are kept as
the historical baseline for the format that preceded the packing work.

## v15 packed planet layers (2,500 citizens)

The ignored test
`sim::world_save::tests::save_bench_v15_2500_roundtrip_reports_cost` builds a
real 2,500-citizen world through `perf_2500::build_perf_world(1)`, saves the
same live state once with the genuine v14 writer (raw layer layout) and three
times with the v15 writer, then loads each file into `Simulation::load_world`
and compares the full save fingerprint.

Environment: AMD Ryzen 7 5800H, 15.4 GiB RAM, Windows, `rustc 1.95.0`,
`cargo test --release`, target directory `w_save_compact_target`, 2026-11-30.

| format | pop | NEAT | RNN | days | size MB | save ms | load ms |
| :----- | --: | ---: | --: | ---: | ------: | ------: | ------: |
| v14 raw layers | 2500 | 1289 | 1211 | 66.72 | 50.51 | 71.87 | 229.44 |
| v15 packed layers | 2500 | 1289 | 1211 | 66.72 | 32.60 | 96.63 | 201.36 |

Size: **-35.5%**. Load: **-12.2%**. The save-time increase is the one-off cost
of testing the delta and run-length encodings per layer. A second warm-cache
run measured v14 85.91 ms save / 242.19 ms load and v15 101.89 ms / 207.89 ms
(-14.1%), so the load win is stable within normal run-to-run variance.

Section sizes measured with the real writers into a byte sink:

| block | v14 MB | v15 MB |
| :---- | -----: | -----: |
| planet dynamic layers | 30.47 | 12.56 |
| beings (incl. genomes + brains) | 17.12 | 17.12 |
| - genomes | 0.081 | 0.081 |
| - brains (NEAT + RNN state) | 11.19 | 11.19 |
| civilization remainder | 0.01 | 0.01 |

The planet block is exactly 58.8% smaller. Per-citizen data is unchanged; it is
already dominated by the learned RNN arrays and is the next compression target
if a future wave needs a smaller checkpoint rather than a faster load.

Run it with:

```powershell
cargo test --release --bin genesis_sim_gpu save_bench_v15_2500_roundtrip_reports_cost -- --ignored --nocapture --test-threads=1
```

## v12 baseline (historical)

The v12 checkpoint adds the heritable mutation-rate gene (v12) on top of the
v11 recurrent brain state. This page records its measured cost and the
integrity/compatibility checks that guard it.

## What is measured

The ignored test `sim::world_save::tests::save_bench_v12_roundtrip_reports_cost`
does the following for seeds **1, 42 and 2026**:

1. Build a clean fresh world and set `time_scale = 200`.
2. Advance 120 frames at `dt = 0.05 s` (nominal 1,200 simulated days; the
   adaptive CPU budget settles at ~346 days on the test machine).
3. Record population, NEAT/recurrent census, elapsed days, the first citizen's
   mutation-rate gene, and the genome hash of one recurrent citizen.
4. Save to a temporary file, measure the wall-clock save time and file size.
5. Load into a **fresh** `Simulation::new_fresh(seed)` and assert that every
   recorded value matches.
6. Repeat save -> fresh load three times, asserting the same fingerprint every
   round and reporting min/median/max.

Load timing includes rebuilding the deterministic fresh world
(`Simulation::new_fresh`) before reading the checkpoint. Save timing is just the
writer. Both include filesystem I/O.

## Measured result

Environment: AMD Ryzen 7 5800H, 15.4 GiB RAM, Windows, `rustc 1.95.0`,
`cargo test --release`, target directory `w_save_bench_target`, 2026-11-30.

| seed | pop | NEAT | RNN | days | mutation | RNN genome hash | save ms (min/med/max) | load ms (min/med/max) | size MB |
| ---: | --: | ---: | --: | ---: | -------: | :-------------- | :-------------------- | :-------------------- | ------: |
| 1 | 641 | 393 | 248 | 345.90 | 0.2761 | `0xb4bd192153bb8284` | 84.03 / 92.90 / 94.98 | 304.23 / 309.27 / 309.45 | 36.77 |
| 42 | 707 | 394 | 313 | 345.90 | 0.1895 | `0xfc00e39de2074c98` | 73.98 / 74.13 / 94.35 | 260.63 / 261.86 / 280.34 | 37.61 |
| 2026 | 815 | 493 | 322 | 345.90 | 0.0710 | `0xd4161390a6562254` | 94.52 / 98.47 / 104.00 | 355.66 / 363.56 / 375.36 | 38.68 |

Full run: **54.05 s** including the 120-frame world builds. A second, warm-cache
run through `scripts\save_bench.ps1` took 32.32 s and measured save
47.9-108.6 ms, load 184.5-341.4 ms; all fingerprints and byte sizes were
identical, which is the expected run-to-run variance.

Notes:

- Save time was 74-104 ms for 641-815 citizens.
- Load time was 261-375 ms because it also regenerates the static planet,
  world map, solar system and fauna baseline before reading the file.
- Checkpoint size was 36.8-38.7 MB. Roughly 31.8 MB of that is the fixed
  terrain payload: nine full-resolution `f32` planet layers plus the `u8` road,
  road-surface and crossing layers. Live-brain/population state is the 5-7 MB
  remainder. This is expected for the current v12 format, not a regression.
- All three repeated roundtrips produced the identical fingerprint and the
  identical byte size.

Raw output:

```text
save_bench: v12 seeds=[1, 42, 2026] frames=120 dt=0.05s time_scale=200
save_bench: seed=1 pop=641 neat=393 rnn=248 days=345.90 mutation=0.2761 rnn_hash=0xb4bd192153bb8284 advance_ms=12249
save_bench: seed=1 save_ms min=84.03 median=92.90 max=94.98 | load_ms min=304.23 median=309.27 max=309.45 | size_mb=36.77
save_bench: seed=42 pop=707 neat=394 rnn=313 days=345.90 mutation=0.1895 rnn_hash=0xfc00e39de2074c98 advance_ms=14081
save_bench: seed=42 save_ms min=73.98 median=74.13 max=94.35 | load_ms min=260.63 median=261.86 max=280.34 | size_mb=37.61
save_bench: seed=2026 pop=815 neat=493 rnn=322 days=345.90 mutation=0.0710 rnn_hash=0xd4161390a6562254 advance_ms=23552
save_bench: seed=2026 save_ms min=94.52 median=98.47 max=104.00 | load_ms min=355.66 median=363.56 max=375.36 | size_mb=38.68
```

## How to run

Benchmark (ignored; ~1 minute):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\save_bench.ps1
# or directly:
cargo test --release --bin genesis_sim_gpu save_bench_v12_roundtrip_reports_cost -- --ignored --nocapture --test-threads=1
```

Fast integrity checks (part of the normal suite, ~11 s in release):

```powershell
cargo test --release save_ -- --test-threads=1
```

## Integrity tests

All are in `src/sim/world_save.rs` and run in release with the command above:

- `save_roundtrip_identity_preserves_v12_state` - population, NEAT/RNN census,
  elapsed days, first mutation gene, first recurrent genome hash, time scale,
  pause state and every citizen's mutation gene are identical after load.
- `save_preserves_mutation_gene` - extreme-but-valid mutation values
  (`0.041`, `0.313`, `0.598`) survive bit-for-bit.
- `save_preserves_recurrent_genome_and_learned_state` - the full `RnnExport`
  (512 genes, weights, neurons, plasticity, decay, lifetime updates and RNG
  state) survives a roundtrip.
- `save_v10_and_v11_files_load_with_v12_mutation_default` - backward
  compatibility, below.
- `save_corrupt_and_truncated_files_are_rejected_without_panic` - truncations
  at header/mid-file/tail offsets, bad magic and a future version all return
  `io::Error`; no panic.
- `save_file_size_stays_bounded_and_is_stable` - a real checkpoint is >1 KiB and
  <64 MiB, and saving a loaded world produces exactly the same byte size.
- `save_v15_planet_layers_roundtrip_bit_exactly` - all nine `f32` layers and
  the road/road-surface/crossing bytes compare by raw bits after a v15 load.
- `save_v14_plain_planet_and_v15_packed_planet_load_identically` - a genuine
  v14 raw-layer file still loads, and it matches the packed v15 file's planet
  bits and full save fingerprint.
- `save_v15_reload_is_byte_identical` - v15 save -> load -> save produces the
  same file bytes.
- `save_v15_rejects_corrupt_packed_planet_mode_and_length` - an invalid packed
  layer tag and an oversized encoded length both return `io::Error`.

## Backward compatibility

Existing tests already cover v1/v2/v7/v8/v9 migrations. The new v10/v11 test
emits genuine older streams with the internal `write_world(path, sim, version)`
helper:

- **v10** (pre-recurrent): loads with `neat = population`, `rnn = 0`; all
  genomes receive the neutral `mutation_rate = 0.20`; the loaded world advances.
- **v11** (recurrent, pre-mutation-gene): the NEAT/recurrent census and the
  recurrent genome hash are preserved; all genomes receive the neutral
  `mutation_rate = 0.20`; the loaded world advances.
- **v12**: the stored mutation gene is read back bit-for-bit.
- **v14**: the raw planet layer rows (`u32 count + f32/u8 payload`) are still
  read by the same version branch that predates packing; loading a v14 file and
  the equivalent v15 file yields identical planet bits and save fingerprints.
- **v15**: packed planet layers (Paeth bit-delta varints, repeated-word RLE,
  PackBits) reconstruct the exact original `f32` bits and bytes. No other
  section changed layout, so v15 is a strict superset of v14.

No save-format change was required and no correctness bug was found. The
benchmark itself is `#[ignore]` so CI does not pay the one-minute cost.

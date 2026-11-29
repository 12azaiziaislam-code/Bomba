# Vivarium recurrent brain port

Source studied: [Kromtec/Vivarium](https://github.com/Kromtec/Vivarium) (MIT).
Vivarium is C# / .NET 10 / MonoGame; none of its files can be linked into this
Rust binary. What we ported is the **architecture and the genome logic**, not
the C# source text.

## What was ported

`src/sim/rnn_brain.rs` now implements Vivarium's fixed recurrent network:

| Property | Value |
|---|---|
| Neurons | 256, layout `[32 sensors \| 16 actions \| 208 hidden]` |
| Genome | 512 genes, 32 bits each |
| Gene layout | `source:8 \| sink:8 \| signed weight:16` (fixed point, 8192/unit) |
| Weight range | `-4.0 ..= 4.0` |
| Inference | clear actions → decay hidden ×0.5 → write sensors → add every gene → `tanh` actions/hidden |
| Mutation | per gene, flip one random bit with probability `rate` |
| Traits | last 14 genes = 7 pairs, averaged and normalized to `[-1, 1]` |
| Hash | FNV-1a over all 512 genes |
| Source/sink maps | action ids are never sources; sensor ids are never sinks |

This is a faithful port of `Gene.cs`, `Genetics.cs`, `BrainConfig.cs` and the
forward pass of `Brain.cs`. Vivarium's scripted instincts (panic/flee/feed
overrides) were deliberately **not** ported: Genesis agents must learn from
outcomes, not from hard-coded behaviour.

## What was added

* **Lifetime plasticity.** Every forward pass builds eligibility traces over
  the 512 synapses; `apply_reward` performs a reward-modulated Hebbian update
  with the same prediction error and dopamine signal the NEAT brain uses.
  Heredity stays Darwinian: children inherit the genome, not the learned
  weights.
* **Structured founder prior.** `RnnGenome::random_structured` distributes the
  512 genes across sensor→hidden, hidden→hidden, hidden→action and
  sensor→action edges instead of purely uniform random ids. Every weight is
  still random and every edge can mutate; this is a developmental prior, not a
  script. The exact original distribution remains available as
  `RnnGenome::random` / `NeuralBrain::new_recurrent_pure`.
* **Persistence.** World saves are v11 and learning checkpoints are v4. Older
  saves load with NEAT brains only. Recurrent genomes, learned weights, neuron
  state and RNG state round-trip exactly.
* **UI.** The Brain inspector draws the 256-neuron activation matrix (cyan =
  sensors, green = actions) and the statistics rail reports the live
  `NEAT / RNN` census.

## Integration

`NeuralBrain` keeps its public API and gains an optional `recurrent` field.
`new_brain()` splits **founders** 50/50 between architectures; every child
inherits its parent's architecture. This turns the question "which brain is
better?" into a real competition inside the same world instead of a benchmark
we could tune.

The recurrent brain pays `energy_tax() = 1.65` per day versus roughly `0.16`
for a newborn NEAT brain, and its complexity score is normalized to ~22.7 so it
does not receive a free invention bonus.

## First in-world result (seed 42)

600 headless frames at `time_scale = 200` (≈4.5 simulated years after the CPU
pressure valve; 2,163 citizens at the end):

| Architecture | Founders | Year 2.3 | End (year 4.5) |
|---|---:|---:|---:|
| NEAT | 203 | 691 | 317 |
| Recurrent (Vivarium port + plasticity) | 177 | 1,390 | **1,846** |

The recurrent lineage grew to **85.3%** of the 2,163 citizens while paying a
higher metabolic tax. Forward-pass cost is **1.27 µs** versus **0.67 µs** for
NEAT (50,000 iterations, release build), so the extra capacity does not threaten
the frame budget. This is evidence for the port, not a universal claim:
the two architectures share the same bodies, sensors, actions, rewards and
world, but the test is one seed and the traits are coupled by design. A
controlled multi-seed benchmark is the next step before claiming a general
advantage.

## License

Vivarium is MIT-licensed. The port reproduces its data layout and forward pass;
the Rust implementation, plasticity and structured prior are original to
Genesis 2D. Keep this notice with the source.

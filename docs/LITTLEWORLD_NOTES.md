# LittleWorld study notes

Source: [rishabhguptajs/littleworld](https://github.com/rishabhguptajs/littleworld) (MIT).
It is a dependency-free browser artificial-life demo: plain ES modules, Canvas 2D,
typed arrays, a 3200×3200 toroidal world, plants/carcasses, and a fixed
`24 → 10 → 5` feed-forward brain with 305 weights plus 9 phenotype genes.

## Honest comparison

| Dimension | LittleWorld | Genesis 2D |
|---|---|---|
| Brain | fixed feed-forward, 24/10/5 | NEAT dynamic topology (32/16, up to 32 hidden) **and** a 256-neuron recurrent genome (208 hidden, 512 genes) |
| Learning | evolution only | lifetime reward-modulated plasticity + curiosity + evolution |
| Sensors | 5 rays × 3 channels + interoception + smell | 32 semantic inputs (food/prey/predator/kin/water/sound/memory/tech/social/day/season/...) |
| Genome | 314 floats, 9 traits + weights | body traits + brain genome, independent heredity |
| Performance | ~1.5 ms/tick at 800 organisms (JS) | ~9–10 ms at 2,580 citizens (Rust, before the 80–88 FPS render pass) |
| Ecology | plants, carcasses, diet gene | biomass, fauna, disease, hazards, settlements, economy, politics, space |
| Evolvability | **mutation rate is a gene** | fixed mutation probabilities (before this port) |

LittleWorld's brain is **much simpler** than either Genesis brain; replacing ours
with it would be a downgrade. Its strengths are ecological clarity, phenotype
trade-offs, and a very clean structure-of-arrays loop.

## What was ported

* **Heritable mutation rate.** `BeingGenome::mutation_rate` (founder band
  0.10–0.30, hard bounds 0.04–0.60) scales every body-gene mutation and is
  passed to `NeuralBrain::offspring_mutated_scaled`, so NEAT synapses and the
  512 recurrent genes drift together. `mutation_scale()` is the normalized
  multiplier (0.25–3.0). Selection can now tune evolvability itself instead of
  using one global constant.
* **Visible trait.** The citizen inspector reports `Mutation rate` next to
  immunity, and the gene survives world saves (v12).
* **Cost transparency.** The existing speed/vision/immunity/longevity genes
  already carry real metabolic and survival costs; the new gene adds the
  missing evolvability axis without inventing a new resource.

## Deliberately not ported

* The fixed `24 → 10 → 5` brain: smaller than both Genesis architectures.
* No-lifetime-learning: Genesis requires agents to learn from outcomes.
* Asexual-only reproduction: Genesis already models partners, pregnancy and
  family; the brain/body inheritance path is kept compatible with that.

## Possible follow-ups

1. Edible carcasses with decay and a diet gene (LittleWorld's meat niche).
2. Hall-of-fame reseed after extinction instead of a purely random nursery.
3. Trait histograms in the Stats panel.
4. A multi-seed headless benchmark for mutation-rate evolution.

## License

LittleWorld is MIT-licensed. Only the mutation-rate idea and its selection
pressure were reimplemented in Rust; no JavaScript source is copied.

# ADR 0001: Learn from good parts with PatchCore

- **Status:** Accepted
- **Date:** 2026-12-28

## Context

Good parts are plentiful and defects are rare, varied, and unlabelled when a product is new. A
classifier or detector trained on known defects cannot be relied on for a kind it has never seen.
The result must also show an inspector where the problem is.

## Decision

- **PatchCore, trained on good parts only.** Each patch of a photo is described by features from a
  pretrained ResNet-18 and scored by its distance to the nearest patch kept from training.
- **Mid-level features** (the second and third stages) are combined. They describe texture and
  shape without being tied to the classes the network was pretrained on.
- **A bank of 2,000 patches** is selected from 200,000 candidates by greedy k-centre search, which
  keeps rare but valid patches that random sampling would drop.
- **The candidates are sampled per batch,** so memory use does not grow with resolution.
- **The score of a part is its highest patch distance.** The paper's extra re-weighting step is
  left out, which keeps a score directly readable from the heatmap.
- **Implemented directly** in about 120 lines, so every step can be exported and tested.

## Consequences

- There is no gradient training. A model takes about three minutes on a laptop CPU.
- The bank is part of the model file, and its size sets both accuracy and search time.
- Anything unusual scores high, including dust or a changed background.

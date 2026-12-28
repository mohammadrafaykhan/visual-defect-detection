# ADR 0003: Higher resolution and a product crop

- **Status:** Accepted
- **Date:** 2026-12-28

## Context

At PatchCore's usual 224 pixels the model missed more than half of the defects. Half of them cover
less than 0.24% of the photo, and shrinking 1562×960 to 224×224 leaves only a few pixels of each.

## Decision

- **448 pixels** instead of 224.
- **Crop to the board.** It is located as the largest object that differs from the colour of the
  photo's border, and cut out with a window of constant size. The window is learned from the
  training photos, so every board reaches the model at the same scale.

| Setting | Synthetic AUROC (used to choose) | Test AUROC | AUPRO | Missed of 100 | Rejected of 101 |
|---|---|---|---|---|---|
| 224 | 0.855 | 0.916 | 0.831 | 56 | 1 |
| 320 | 0.913 | 0.944 | 0.872 | 39 | 2 |
| 448 | 0.954 | 0.971 | 0.915 | 24 | 2 |
| **448 with crop** | **0.966** | **0.982** | 0.905 | **19** | 2 |

AUPRO with the crop is not comparable with the rows above it: the crop removes easy background, so
the same share of false positives covers fewer pixels.

## Consequences

- No labelled defect pixel in the test set falls outside the crop.
- Boards already span about 80% of the photo's width, so the crop gains mostly in height.
- Four times the pixels means four times the patches to search, which made
  [ADR 0004](0004-export-and-int8.md) worthwhile.
- The crop assumes a plain background. If nothing stands out, the whole photo is used.

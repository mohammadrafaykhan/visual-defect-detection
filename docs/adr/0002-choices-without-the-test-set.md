# ADR 0002: Make every choice without the test set

- **Status:** Accepted
- **Date:** 2026-12-28

## Context

Tuning on the test set, or picking the threshold that looks best on it, gives numbers that do not
hold on new parts. VisA has no validation set, and its training split contains no defects.

## Decision

- **Hold out 20% of the good training photos** (181 of 905) for calibration. The model never learns
  from them.
- **Threshold:** the score that at most 2% of the held-out good parts exceed. No defect is involved.
- **Settings are compared with synthetic defects.** A small patch, 0.05–1% of the photo, is copied
  from elsewhere on the same board, rotated, re-lit, and pasted onto each held-out photo. The
  setting that best separates the damaged copies from the originals wins.
- **Report what a line would feel:** missed defects and rejected good parts at the fixed threshold,
  with 95% intervals, next to threshold-free AUROC.
- **AUPRO for localisation.** Each defect counts equally, whatever its size. Pixel AUROC is
  dominated by the large, easy background.

## Consequences

- The synthetic ranking matched the test ranking for every setting tried
  ([ADR 0003](0003-resolution-and-crop.md)).
- The 2% target held on the test set: 2 of 101 good boards were rejected.
- 100 defects give wide intervals. The gain from the crop, 24 to 19 misses, is within them.

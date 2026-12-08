# Data sample

`phase3_match_35/` is one full match (training split) from the Phase 3 dataset
(`data/raw/simulations/phase3_s3000/match_35/`), copied unchanged:

- `decisions.csv` - one row per decision (747 rows)
- `hands.csv` - one row per hand (120 hands)
- `metadata.json` - match settings and seeds

The full dataset (48 matches, 43,856 decision rows) is git-ignored. It is
deterministic: rebuild it from `data/manifests/phase3_manifest.json` (seed 3000).
This sample was produced by that generator and is the match used for the worked
example in the presentation prep PDF.

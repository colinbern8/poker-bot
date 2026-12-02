# HybridPoker Progress Log

## Phase 0: Project setup (2026-11-11)

### Completed work

- Python 3.12 project with a `src/` layout and the `hybridpoker` package.
- Dependencies declared in `pyproject.toml` (ranges) and pinned in
  `requirements.txt` (exact versions) for reproducibility.
- GitHub Codespaces configuration (`.devcontainer/devcontainer.json`) using the
  official Python 3.12 dev container image.
- GitHub Actions workflow running pytest on Ubuntu and Windows.
- Smoke tests for the environment and PokerKit heads-up No-Limit Hold'em.
- README with setup instructions for Codespaces, Linux/macOS, and Windows.

### Important engineering decisions

| Decision | Reason |
|---|---|
| `src/` layout, editable install | Tests import the installed package, not files that just happen to be in the current folder. |
| `venv` + `pip` (no Poetry/Conda/uv) | Built into Python, so it works the same on Windows, Linux, and Codespaces with nothing extra to learn. |
| Exact pins in `requirements.txt` | Experiments must be reproducible, so library upgrades happen only on purpose. |
| `requires-python = ">=3.12,<3.13"` | The project is standardized on 3.12. Codespaces' default image ships 3.14. |
| PokerKit pinned to `0.7.7` (range `<0.8`) | PokerKit's `create_state` API has changed between minor versions. |
| Platform markers for `watchdog` and `colorama` | `pip freeze` on Linux misses Windows-only and macOS-excluded packages. |

### PokerKit API notes (verified against 0.7.7)

- `NoLimitTexasHoldem.create_state(automations, ante_trimming_status,
  raw_antes, raw_blinds_or_straddles, min_bet, raw_starting_stacks,
  player_count)`. The default `mode` is `Mode.TOURNAMENT`.
- **Heads-up seating:** with blinds `(1, 2)`, player index 0 posts the
  **big blind** and index 1 posts the **small blind** and acts first preflop.
  Later phases must keep this in mind when mapping positions.
- Hole-card and board dealing are not automated in our tests. They are called
  explicitly with `deal_hole()` / `deal_board()`.
- PokerKit shuffles its deck with its own randomness. Seeding it for
  reproducible experiments is future work, not Phase 0.

### Tests executed

Run on 2026-11-11 in a fresh Python 3.12.3 virtual environment (Linux):

```
$ python -m pytest
platform linux -- Python 3.12.3, pytest-9.2.0, pluggy-1.7.0
collected 13 items
tests/test_smoke.py .............                                        [100%]
============================== 13 passed in 1.15s ==============================
```

Windows (GitHub Actions, run 43113218578, `windows-latest`):
`platform win32 -- Python 3.12.10, pytest-9.2.0` with `13 passed in 2.17s`.
Ubuntu (same run): success.

### Experimental results

None. Phase 0 contains no experiments.

### Known problems (resolved)

- Codespaces setup was verified manually by the project owner. The virtual
  environment must be activated in each new terminal
  (`source .venv/bin/activate`); the README now says so.
- Windows compatibility was confirmed by GitHub Actions (above).
- Seeded card dealing is handled in Phase 1 by our own equity simulator.

Merged into `main` through pull request #1.

## Phase 1: Probability engine (2026-11-12)

Branch: `phase-1-equity-engine`.

### Completed work

- `src/hybridpoker/equity.py`:
  - `estimate_equity` is a seeded Monte Carlo equity estimate for
    1 to 9 opponents, with win, tie and loss rates and the standard error.
  - `exact_river_equity` is exact heads-up river equity by enumerating
    all 990 opponent hands.
  - `summarize_pot_shares` and `hero_pot_share` hold the split-pot
    accounting.
  - `parse_cards` provides input parsing and validation.
- `src/hybridpoker/pot_odds.py`:
  - `pot_odds` gives the break-even equity.
  - `call_expected_value` gives the simplified EV of calling compared with
    folding.
- `scripts/benchmark_equity.py` measures speed.
- `docs/probability_engine.md` is a plain-language explanation of the math.

### Important engineering decisions

| Decision | Reason |
|---|---|
| Own Monte Carlo loop instead of PokerKit's `calculate_equities` | PokerKit's function has no seed parameter, so results could not be reproduced. PokerKit is still used for all hand evaluation (`StandardHighHand`). |
| `seed` is a required keyword argument | Forces every experiment to record its seed (CLAUDE.md rule 8). |
| Split pots count as 1/n of the pot | Correct equity for ties. A royal-flush board gives 1/(players). |
| Standard error from fractional pot shares | A binary win/loss indicator misstates uncertainty when splits are common. |
| `pot_size` includes the opponent's bet and excludes the hero's call; `call_amount > pot_size` is rejected | One consistent convention across the project. The check catches the most common mistake, leaving the bet out of the pot. It is listed as assumption 7 of the simplified heads-up API in `docs/probability_engine.md`. |
| Exact enumeration limited to heads-up river | 990 combinations take about 0.3 s. Two opponents would need about 450,000, which takes minutes. |
| No decision rule (call/fold) in Phase 1 | CLAUDE.md rule 7 says to separate math from decision rules. Rules come in Phase 2. |
| No new dependencies | Only the standard library and PokerKit are used. |

### Tests executed

Local run (Linux, Python 3.12.3), `python -m pytest`: `82 passed in 12.83s`.

GitHub Actions run 43276364776 on commit `398dabe`:

- `windows-latest`: `platform win32 -- Python 3.12.10`, `82 passed in 20.70s`
- `ubuntu-latest`: Python 3.12.16, `82 passed in 21.72s`

This includes `test_seeded_results_are_identical_across_platforms`, so the
same seed gives the same equity on Windows as on Linux.

After adding the hand-counted river tests (8 more tests), the local run gave
`90 passed in 16.38s`. CI results for the final commit are shown on the
Phase 1 pull request.

- `tests/test_equity.py` (51 tests):
  - hand-counted river examples, with exact answers derived on paper and
    checked against both exact enumeration and Monte Carlo
  - validation
  - split pots for 1, 2, 3, 5 and 9 opponents
  - the standard-error formula
  - exact river enumeration
  - Monte Carlo within 4 SE of exact in 4 river spots
  - reproducibility, including fixed regression values checked on Windows
    in CI
  - preflop sanity orderings
- `tests/test_pot_odds.py` (26 tests):
  - worked examples
  - EV equals 0 exactly at pot odds
  - EV extremes
  - validation
- `tests/test_smoke.py` (13 tests): unchanged from Phase 0.

### Benchmark measurements

`python scripts/benchmark_equity.py` on the cloud development container
(Linux, 4 vCPU Intel Xeon, Python 3.12.3), with 5,000 samples per spot:

| Spot | Samples per second | Equity ± SE |
|---|---|---|
| AsKh preflop, 1 opponent | 3,257 | 0.665 ± 0.007 |
| AsKh on Td9d2c, 1 opponent | 3,096 | 0.500 ± 0.007 |
| AsKh on Td9d2c4s7h, 1 opponent | 3,435 | 0.345 ± 0.007 |
| AsKh preflop, 5 opponents | 1,608 | 0.278 ± 0.006 |
| Exact river (990 hands) | 0.288 s total | |

These are timings on one machine, not accuracy results.

### Monte Carlo vs exact river equity (from development checks)

3,000 to 4,000 samples, single seeds. All estimates were within 2 SE of the
exact value:

| Hand | Board | Exact equity | Exact tie rate |
|---|---|---|---|
| AsKd | Ah7c2d9sJh | 0.8889 | 0.0061 |
| Td9d | 8d7c2s3hKh | 0.1258 | 0.0091 |
| 2c3d | AhKhQhJh5s | 0.0081 | 0.0162 |
| 5c5d | AhAdAsKcKd | 0.4773 | 0.9545 |

### Mathematical limitations

- Opponent hands are assumed uniformly random. This ignores what their
  betting reveals. The ML opponent model is meant to address this.
- Call EV assumes no future betting, full equity realization, a heads-up
  final pot, no rake, and `call_amount <= pot_size`. These are the
  simplified heads-up API assumptions in `docs/probability_engine.md`.
- Independent verification covers hand-counted river spots only. Preflop,
  flop and turn equities are checked for consistency (ordering, multiway
  trends, agreement with the same engine), not against published values.
- The standard error uses a normal approximation. It is unreliable for very
  small `sample_count` and is NaN for a single sample.
- Exact enumeration is heads-up river only.

### Known problems

- Speed: about 3,000 samples per second heads-up. A decision with 1,000
  samples costs about 0.3 s, so a 10,000-hand experiment with several
  decisions per hand could take hours. Options for Phase 2 and 4 are
  fewer samples, caching preflop equities, or exact river calculation.

### Next milestone

Phase 2: heads-up simulator, a probability-based agent, simple opponent
bots, and hand logging. It needs a plan approved before work starts.

Phase 1 was merged into `main` through pull request #2.

## Phase 2: Heads-up simulator, agents and hand logs (2026-11-12)

Branch: `phase-2-simulator`.

### Completed work

- `game.py`: heads-up NLHE settings (blinds 1/2, 100 BB stacks reset each
  hand, no antes or rake, PokerKit cash-game mode).
- `actions.py`:
  - five abstract categories with legal-action masking
  - pot-size raise amounts clamped to PokerKit's legal range
  - actual chip amounts (`bet_to`, `chips_added`, all-in flag)
- `observation.py`: the acting player's view. It includes own cards only,
  never the opponent's.
- `simulator.py`:
  - seeded deck handed card-by-card to PokerKit
  - full hand loop including all-in run-outs
  - state recorded before each decision
  - chip-conservation check
- `agents/`:
  - `RandomAgent`
  - `StyleAgent` with presets calling_station, maniac, nit and solid
  - `ProbabilityAgent` (baseline), with a logged reason for every decision
  - a cached preflop equity per hand class
- `match.py`:
  - seat-swapped (duplicate) matches with paired deal seeds
  - one master seed per match
  - opaque `match_id`
- `metrics.py`: bb/100 with a 95% CI using the deal pair as the
  independent unit.
- `hand_log.py`:
  - `decisions.csv`, `hands.csv` and `metadata.json`
  - prefixed column groups
  - the `feature_columns()` selector
  - atomic writes: a run is complete only if `metadata.json` exists
- Scripts: `run_match.py` and `benchmark_simulator.py`.
- Docs: `docs/simulator.md`.

### Important engineering decisions

| Decision | Reason |
|---|---|
| Own seeded deck, cards handed to PokerKit | PokerKit's own dealing cannot be seeded; this makes every hand replayable. |
| `fold` masked when checking is free | Folding for free is never better. PokerKit also warns about it. |
| Category and actual amounts logged separately | Clamping can turn a pot raise into an all-in. The category is the intent; the amounts are what happened. |
| Seat-swapped deals with paired seeds | Both agents play both sides of every deal, which cancels much of the card luck. |
| CI over deal pairs, not hands | The two hands of a pair share cards and are correlated. A test shows identical strategies give exactly 0 per pair. |
| Column prefixes (`id_`, `obs_`, `act_`, `hidden_`, `label_`, `out_`) and `feature_columns()` | Model inputs can only come from public, pre-decision information. |
| Bot parameters only in `metadata.json` | Private bot settings never appear in per-decision rows. |
| Opaque `match_id` from full agent configs, seed and deal count | Combined logs can be grouped and split by independent match. |
| Atomic log writes, flushed output | An interrupted run cannot leave files that look complete. This was found when the long matches were stopped (see below). |

### Tests executed

Local run (Linux, Python 3.12.3), `python -m pytest`: 183 tests passed.

| File | Tests | Covers |
|---|---|---|
| `test_actions.py` | 14 | legal masks, raise sizes, clamping, all-in, chip movements, observations |
| `test_simulator.py` | 17 | showdown, split and fold payouts, uncalled raises, all-in run-outs, legality and payout consistency over 400 random hands, no opponent-card leakage, reproducibility |
| `test_agents.py` | 29 | random legality, style differences, calling station never folds or raises, probability decisions on river spots with known exact equities |
| `test_match.py` | 7 | seat swapping, paired cards, identical strategies give 0 per pair, reproducibility, match ids |
| `test_metrics.py` | 9 | bb/100 and CI on hand-computed examples |
| `test_hand_log.py` | 17 | column groups, public-information replay, pre-action state, feature selector exclusions, ids, amounts, byte-identical logs, atomic writes |

The GitHub Actions results for the final commit are shown on the Phase 2
pull request.

### Simulator speed (clean benchmark)

`python scripts/benchmark_simulator.py --deals 50`: one process on an idle
machine (Linux container, 4 vCPU Intel Xeon, Python 3.12.3), default equity
samples (probability 500, style bots 200), preflop cache filled first
(36.9 s), 100 hands per matchup.

| Matchup | Hands/s | Decisions/s | ms per decision | Decisions per hand |
|---|---|---|---|---|
| random vs random (no equity) | 1,312.9 | 4,463.9 | 0.22 | 3.40 |
| solid vs solid (scripted only) | 2.7 | 22.3 | 44.89 | 8.18 |
| maniac vs nit (scripted only) | 4.9 | 26.8 | 37.35 | 5.43 |
| probability vs solid | 1.6 | 12.9 | 77.67 | 8.26 |

**Bottleneck.** A cProfile run of probability vs solid attributed 99.9% of
run time to `estimate_equity`, including 96.2% inside PokerKit's hand
evaluator (`StandardHighHand.from_game`). Game logic (legal actions and
PokerKit state updates) took about 0.1%. The random-vs-random row confirms
this: without equity, a decision costs 0.22 ms instead of 37–78 ms.

### Sanity matches (diagnostic only)

The five planned 1,000-deal matches were stopped after about 12 minutes to
save time. None had finished, so **no results from them exist**. One
(vs random) had finished playing but was interrupted while writing its
logs; that led to the atomic-write fix above.

Replacement diagnostic matches: probability agent vs each opponent, 75
seat-swapped deals (150 hands) each, seed 2026, default settings, 5
processes in parallel (139 s in total). **These results are diagnostic
only. With 75 deal pairs the intervals are wide, and they are not evidence
about agent strength.** Their purpose is to show that full matches complete
and log correctly.

| Opponent | Hero bb/100 | 95% CI (deal pairs) | SE paired | SE naive (per hand) |
|---|---|---|---|---|
| random | +1167.3 | [+441.5, +1893.2] | 370.3 | 420.5 |
| calling_station | +175.3 | [+115.0, +235.7] | 30.8 | 44.6 |
| maniac | +1118.0 | [+644.3, +1591.7] | 241.7 | 439.0 |
| nit | −15.7 | [−249.8, +218.4] | 119.4 | 137.3 |
| solid | +87.3 | [−215.1, +389.7] | 154.3 | 289.7 |

All five runs wrote complete logs: 150 hands each, 5,569 decision rows in
total (2,805 hero, 2,764 villain). The paired standard error was below the
naive one in every match.

### Log audit on the diagnostic logs

- 45 columns, of which 26 are `obs_` features.
- Rebuilding every row's `obs_` values from the public history and board
  with **fake hole cards** gave **0 mismatches in 5,569 rows**. The
  features contain no private information.
- `(id_match, id_hand_index, id_decision_index)` is present and unique for
  every row.
- `act_bet_to` equals the legal amount for the chosen category in every
  row. 1,387 bet and raise rows used 59 distinct actual amounts. 56
  half-pot or pot raises were capped to all-in and are recorded as such
  (`act_is_all_in`).

### Phase 3 dataset-generation plan (recommended, not yet implemented)

**Goal:** 20,000–50,000 opponent decision rows, reproducible and split by
independent match.

1. **Generate with scripted agents only.** Use StyleAgent against
   StyleAgent, at 22–27 decisions/s per process. Both seats are bots with
   known settings, so every row is a labelled opponent decision. Keep the
   probability agent for evaluation matches, where its 500 samples matter.
2. **Vary opponent parameters.** Use the 4 presets plus 3 randomly shifted
   variants of each (looseness, aggression and bluff rate each moved by up
   to ±0.10, kept within [0, 1]). That gives 16 configurations, each with a
   unique name such as `maniac_v2`. Variant parameters are drawn from a
   seeded generator, written to a dataset manifest, and stored in each
   match's `metadata.json`, never in rows.
3. **Matches and seeds.** Each match pairs one configuration with a
   counterpart drawn from the other configurations, for 60 deals
   (120 hands, about 600–1,000 rows). Every match gets its own master seed
   from a recorded list (e.g. 10000, 10001, …), and seeds are never reused.
   About 48 matches gives about 40,000 rows.
4. **Run time.** At about 25 decisions/s per process, 40,000 rows take
   about 27 minutes in one process. Running 4 independent matches at once
   on 4 cores should take about 7–10 minutes, plus a cache warm-up per
   process. This estimate needs confirming in Phase 3.
5. **Splits, fixed before any training.**
   - Group every split by `id_match`. Both seatings of a deal and all hands
     of a match stay together, so shared cards never cross splits.
   - Train / validation / test: about 70 / 15 / 15 of the matches built from
     the 12 training configurations.
   - **Held-out evaluation set:** the 4 configurations never seen in
     training (one variant per preset), in their own matches with new
     seeds. This tests generalization to unseen opponents, not just new
     cards.
   - Record the split assignment in the manifest.
6. **Leakage rules.**
   - Model inputs come only from `feature_columns()`.
   - Targets come from `act_category` (and optionally `act_bet_to`).
   - Labels come from `label_actor_agent`, for evaluation only.
   - `id_*`, `hidden_*`, `label_*` and `out_*` columns are never inputs.
     `id_deal_seed` determines the cards.
   - The `obs_history` text must be turned into features using only actions
     before the current decision. It already contains nothing else.
7. **Storage.** Raw runs go under `data/raw/simulations/<dataset>/`, which
   git ignores. The small manifest (configurations, seeds, splits) is
   committed so the dataset can be regenerated exactly.

### Known problems and limitations

- **Speed.** Monte Carlo equity dominates run time. Statistically
  meaningful probability-agent evaluations (hundreds to thousands of deal
  pairs) will take tens of minutes to hours. They are not optimized in this
  phase, by decision.
- **No progress output.** `run_match.py` reports only at the end of each
  match; there are no partial results.
- **Synthetic opponents.** Models will learn rules we wrote. This is stated
  openly and can be checked against known parameters.
- **Abstract actions.** Only five actions, with fixed 100 BB stacks.
- **Untuned thresholds.** The probability agent's thresholds are set by
  reasoning, not tuned.
- **Normal-approximation CI.** It is too narrow with very few deal pairs.

### Next milestone

Phase 3: generate the dataset per the plan above, engineer features from
`obs_` columns, and train supervised opponent models against a simple
baseline. It needs a plan approved before work starts.

## Phase 3: Supervised opponent modeling (in progress)

Branch: `phase-3-machine-learning`.

The approved design is in [`docs/phase3_plan.md`](phase3_plan.md). It
covers the 16 opponent configurations, the 48 matches from master seed
3000, the 26/5/5 + 12 held-out match splits, Feature Sets A and B, the
models, metrics and leakage tests.

### Stage 1: pilot (2026-11-12): completed work

- `opponent_configs.py`: 4 presets plus 3 seeded variants each. One
  variant per preset is held out (calling_station_v3, maniac_v3, nit_v1,
  solid_v2).
- `dataset_manifest.py`:
  - 36 training-pool matches from a round-robin schedule (each
    configuration plays exactly 6, no repeated pairs);
  - a balanced 26/5/5 split, accepted on the first draw;
  - 12 held-out matches;
  - a 4-match pilot with separate seeds.
  Both manifests are committed under `data/manifests/` and rebuild
  byte-identically.
- `dataset_generation.py`, `scripts/generate_dataset.py`: parallel
  generation from a manifest.
- `dataset_loader.py`: accepts only complete runs that match the manifest
  (seed, configurations, manifest hash).
- `features.py`: Feature Set A, 47 features (situation, legal actions,
  board texture, betting history).
- `opponent_history.py`: Feature Set B, with 13 history features from
  earlier deals only. The mirror hand is excluded, the player role comes
  from public seating, and rates use alpha = 10 smoothing toward
  train-only priors.
- `action_probabilities.py`:
  - fixed class order;
  - legal-action mask, a 1e-6 floor and renormalization;
  - raw probabilities kept for diagnostics.
- `leakage.py`: audits L1–L11. Each is also tested against a deliberately
  leaky input.
- `scripts/pilot_report.py` produces
  [`results/phase3/pilot_report.md`](../results/phase3/pilot_report.md).

### Engineering decisions (Stage 1)

| Decision | Reason |
|---|---|
| Manifest has no timestamps, versions or git commit | It must rebuild byte-identically. Those details are in each run's `metadata.json` and in `generation_summary.json`. |
| Feature builders select an explicit column list first | They physically cannot read hidden, label, outcome or id columns. |
| Player role from `id_seat_swap` and `obs_position` | Tracks "the opponent at this seat" the way a real player could, without reading labels. |
| History counts are summed per deal, then shifted by one deal | Excluding the whole current deal (both seatings) is built into the computation, not a filter that could be forgotten. |
| Audits tested against deliberate leaks | A passing audit only means something if it fails on a leak. |

### Pilot results (4 matches, 60 deals each; validation only, not used for any reported result)

- **Size:** 3,669 decision rows (3,133 scored). Rows per match ranged
  from 698 (maniac vs nit_v2) to 1,052; the mean was 917, or 5.8–8.8
  decisions per hand.
- **Runtime:** 93.8 s wall time with 4 worker processes on 4 CPUs.
  Each process ran at 14.0 decisions/s while running in parallel, about
  half the single-process rate from Phase 2. The preflop-cache warm-up
  took up to 16.7 s per worker.
- **Projection (extrapolated, not measured):** about 44,000 rows for
  48 matches, about 13 min wall time with 4 workers.
- **Actions:**

  | Action | Rows | Share |
  |---|---|---|
  | check_call | 2,810 | 76.6% |
  | raise_half_pot | 420 | 11.4% |
  | raise_pot | 258 | 7.0% |
  | fold | 147 | 4.0% |
  | all_in | 34 | 0.9% |

  `all_in` is below 1% and is flagged as a rare class. Action mixes differ
  clearly by style: calling-station configurations chose check_call 95%
  of the time; maniacs raised 57% of the time; nits folded 14% of the
  time.
- **Features:**
  - No missing values in A or B.
  - All history rates lie within [0, 1].
  - At deal 0 the history features equal the priors, with zero counts.
  - Earlier-hand counts never decrease.
  - `a_legal_check_call` is constant: check or call is always legal.
  - By deals 40–59, average history features differ by style. For
    example, the facing-a-bet fold rate is 0.28 for nits and 0.01 for
    calling stations, against a prior of 0.15. This is descriptive only,
    not a model result.
- **Audits:** L1–L11 all passed on the pilot data:
  - 3,669 rows replayed with fake hole cards gave 0 mismatches;
  - the player role matched in 100% of rows;
  - all 52 seeds are distinct;
  - a regenerated match was byte-identical (223,957 bytes).

### Tests executed (Stage 1)

Local, Linux, Python 3.12.3: `python -m pytest` gave
`279 passed in 101.36s` (183 from earlier phases and 96 new).

### Known problems and limitations (Stage 1)

- **Held-out configurations are close to their presets.** For example,
  calling_station_v3 differs from calling_station only by bluff rate
  0.027. The held-out evaluation therefore tests generalization to near
  variants, not to new styles.
- **Rare classes.** `all_in` is 0.9% of rows overall, and calling
  stations never chose `raise_pot` or `all_in`. Macro-F1 will be noisy on
  rare classes, and accuracy alone would be misleading: always predicting
  check_call scores 77%.
- **Family balance.** Maniac matches have shorter hands, so maniacs
  produce fewer rows (296 of 3,669 in the pilot).
- **Sampled audits.** L3 truncation checks a sample of 150 rows, and L4/L5
  check sampled deals per match. L2 and L6–L10 cover every row.
- **Parallel speed.** Throughput per process roughly halves when 4
  processes share 4 CPUs.

### Next milestone (Stage 1)

The project owner approved the pilot on 2026-11-12 and authorized Stage 2.

### Stage 2: full dataset (2026-11-12)

Generated from the committed manifest with
`scripts/generate_dataset.py --workers 4`, then audited with
`scripts/dataset_report.py --regenerate 0 47`. The full report is
[`results/phase3/dataset_report.md`](../results/phase3/dataset_report.md).
Raw logs are under `data/raw/simulations/phase3_s3000/` and are not
committed. No strategies, features or classes were changed, nothing was
rebalanced, and no models were trained.

**Completeness and runtime (measured)**

- 48 of 48 runs have the `metadata.json` completion marker.
- Every run has 120 hands, the manifest seed and the manifest hash, and
  no leftover temporary files.
- Every run passed the loader's configuration checks.
- Wall time was 12.8 min with 4 workers for 43,856 decisions:
  57.1 decisions/s overall, 14.9 per process. Matches took 33–83 s each.
  The pilot projection had been about 44,000 rows and 13 min.

**Decision counts (measured)**

| Set | Matches | Rows used |
|---|---|---|
| train | 26 | 23,603 |
| validation | 5 | 4,252 |
| test | 5 | 4,895 |
| held-out (scored rows only) | 12 | 5,570 |
| **Total used** | 48 | **38,320** |

Another 5,536 rows are the training-pool counterparts' decisions in
held-out matches. They are generated but never trained on or scored.

By style family (rows used):

| Family | Rows |
|---|---|
| calling_station | 11,386 |
| solid | 9,847 |
| maniac | 8,777 |
| nit | 8,310 |

**Split separation**

- No match is in more than one split.
- No held-out configuration has rows in train, validation or test.
- Only the 4 held-out configurations are scored in the held-out set.
- Every validation and test configuration also appears in train.
- No deal seed is shared between matches.

**Action classes (rows used)**

| Action | Rows | Share |
|---|---|---|
| check_call | 27,696 | 72.3% |
| raise_half_pot | 4,724 | 12.3% |
| raise_pot | 3,930 | 10.3% |
| fold | 1,612 | 4.2% |
| all_in | 358 | 0.9% |

By style family:

- **nit:** fold 14.2%, never all-in.
- **calling_station:** check_call 97.1%; it never chose raise_pot or
  all-in, and folded twice in total.
- **maniac:** raised 59% of the time (half-pot 28.0%, pot 28.9%,
  all-in 2.0%).
- **solid:** in between, with 1.9% all-in.

**Conditioned on legal availability**

- **fold** was legal in 36.7% of decisions (only when facing a bet) and
  was chosen in 11.5% of those. By family: nit 35.1%, solid 10.8%,
  maniac 2.1%, calling_station 0.0%.
- **all_in** was legal in 98.3% of decisions and was chosen in 1.0% of
  those. By family: solid 1.9%, maniac 2.0%, nit and calling_station 0.
- check_call was always legal, so `a_legal_check_call` is constant.

**Rare classes and imbalance across sets**

- all_in is the only class below 1% overall. It is below 1% within
  train (0.9%) and validation (0.4%, only 19 rows). Test has 69 all_in
  rows and the held-out set 57.
- Class shares differ from train by at most 6.3 percentage points
  (validation check_call +6.3 pp; test +4.7 pp; held-out +2.7 pp). Only
  validation crosses the 5 pp descriptive flag that was set before the
  data was examined.
- The cause is which configurations landed in the 5 validation matches:
  only 366 solid rows and 756 maniac rows, against 1,612 calling_station
  rows. Shares also vary widely between individual matches; for
  example, check_call ranges from 45.6% to 100% across train matches.

**Audits on the full dataset:** L1–L11 all passed.

- L2, L6–L10 and L11a cover every row:
  - 43,856 rows replayed with fake hole cards gave 0 mismatches;
  - the player role matched in 100% of rows;
  - the priors were fitted on 23,603 train rows only.
- L3 checked 300 rows from 6 matches covering every split.
- L4 and L5 checked 282 and 240 sampled deals.
- L11b: matches 0 (validation) and 47 (held-out) were regenerated, and
  both their `decisions.csv` and `hands.csv` are byte-identical.

**Tests:**

- Local, Python 3.12.3: 285 passed.
- GitHub Actions on commit `9b860f1`: Ubuntu (Python 3.12.16) 285 passed
  in 118.22 s; Windows (Python 3.12.10) 285 passed in 115.57 s.

### Problems found in Stage 2

- **Mixed commits recorded during generation (no effect on the data).**
  The report code was committed while generation was running. Matches
  written before that commit recorded `8177a6b` (7 matches); later ones
  recorded `9b860f1` (41). The commits differ only by the new
  `reporting.py`, which generation does not import. `git diff` confirms
  the generation, agent, simulator and logging code is identical.
  `generate_dataset.py` now also records the commit and whether there
  were uncommitted changes at the **start** of a run.
- **Broken Markdown tables.** The column name `chosen | legal` broke the
  report's tables. `md_table` now escapes pipe characters (tested), and
  the report was regenerated.

### Implications for Stage 3 (for decision before training)

- **Validation is the most imbalanced set.** It has only 19 all_in rows.
  Validation macro-F1, the approved tuning metric, gives all_in one fifth
  of its weight, so model selection may be swayed by a handful of rows.
- **Per-style test results are thin.** Test has 352 maniac rows (one
  configuration) and 450 nit rows (one configuration). The held-out set
  is more even (1,206–1,655 rows per family, one configuration each).
- **Accuracy is easy to inflate.** Predicting check_call every time
  scores 72% on rows used.

### Next milestone (Stage 2)

The project owner approved Stage 2 on 2026-11-12 and authorized Stage 3.
Validation macro-F1 stays the selection metric, and per-class precision,
recall and F1 are reported.

### Stage 3: model training and evaluation (2026-11-12)

Full results are in
[`results/phase3/model_results.md`](../results/phase3/model_results.md),
with figures in `docs/figures/phase3/`. Trained models
(`models/phase3/`) and predictions (`data/processed/phase3/`) are kept
locally and not committed.

**Completed work**

- `opponent_model.py`:
  - feature matrices;
  - a train-only preprocessor that fixes the column order, drops
    columns that are constant in training data (only
    `a_legal_check_call`) and rejects missing values;
  - seeded models;
  - probabilities always in the fixed five-class order.
- `evaluation.py`:
  - accuracy, macro-F1, balanced accuracy, log-loss and per-class
    precision/recall/F1, all checked against scikit-learn;
  - match-level and paired bootstrap.
- `scripts/train_opponent_models.py` ran the full approved grids (36
  Random Forest and 48 HistGradientBoosting settings, each on A and B):
  - fitted on train;
  - selected by validation macro-F1 of legal-masked predictions;
  - every selected model, refitted, gave bit-identical predictions;
  - shuffled-label controls trained with the same settings.
  It took 29.2 min.
- `scripts/evaluate_opponent_models.py` produced:
  - metrics on raw and legal-masked probabilities;
  - 2,000-resample match-level bootstrap;
  - paired comparisons;
  - per-style, per-street and history-length breakdowns;
  - permutation importance by feature group;
  - eight figures.
- `scripts/shuffled_control_spread.py`: a diagnostic described under
  unexpected results.
- matplotlib 3.11.2 added and pinned, with its dependencies.

**Engineering decisions (Stage 3)**

| Decision | Reason |
|---|---|
| Random Forest with `n_jobs=1` | With several threads, scikit-learn adds the trees' probabilities in thread-completion order, so a refit differed in the last digits. One thread makes results bit-reproducible. |
| HistGradientBoosting with `early_stopping=False` | Its internal early stopping holds out random rows, which would break match-level splitting. |
| A class missing from training would get probability 0 (then floored), never be dropped | All five classes are always scored; the task never changes silently. No selected model was missing any class. |
| Primary metrics on legal-masked probabilities; raw reported separately | Masked predictions are what an agent would use. Raw results show how much probability each model put on illegal actions. |
| Per-style comparison uses log-loss and balanced accuracy, not macro-F1 | Macro-F1 averages over all five classes, so styles that never use some actions are capped. |
| No rebalancing of the data | The approved grid's `class_weight` option was the only reweighting, and it was chosen by validation. |

**Results (legal-masked; 95% match-level bootstrap intervals)**

| Model | Test macro-F1 (5 matches) | Held-out macro-F1 (12 matches) | Test log-loss | Held-out log-loss |
|---|---|---|---|---|
| Dummy (prior) | 0.172 [0.159, 0.180] | 0.168 [0.149, 0.183] | 0.814 | 0.867 |
| Random Forest A | 0.252 [0.228, 0.269] | 0.257 [0.235, 0.271] | 1.035 | 1.033 |
| **Random Forest B** | **0.361 [0.315, 0.386]** | **0.372 [0.310, 0.413]** | 0.832 | 0.824 |
| HistGradientBoosting A | 0.241 [0.205, 0.271] | 0.258 [0.222, 0.284] | 1.282 | 1.249 |
| **HistGradientBoosting B** | **0.366 [0.337, 0.383]** | **0.389 [0.325, 0.435]** | 0.892 | 0.886 |

- **Every trained model beats the Dummy on macro-F1 and balanced
  accuracy.** All paired intervals exclude 0.
- **No model has better accuracy than the Dummy.** Always predicting
  check_call scores 0.75 (test) and 0.72 (held-out).
- **Feature Set B beats A** on both sets:

  | Paired B − A | Test | Held-out |
  |---|---|---|
  | RF macro-F1 | +0.108 [+0.060, +0.149] | +0.114 [+0.070, +0.144] |
  | RF log-loss | −0.203 [−0.256, −0.152] | −0.209 [−0.284, −0.148] |
  | HGB macro-F1 | +0.125 [+0.074, +0.160] | +0.131 [+0.077, +0.182] |
  | HGB log-loss | −0.391 [−0.568, −0.169] | −0.363 [−0.599, −0.127] |

- **The gain is not a hyperparameter artifact.** The selected A and B
  models use different settings, so every grid setting was compared on
  validation with identical settings: B beat A in all 36 RF and all 48
  HGB settings. The macro-F1 gain ranged +0.10 to +0.20 and log-loss
  improved by 0.06 to 0.58.
- **Permutation importance (RF-B, held-out):**
  - Shuffling the opponent-history group costs 0.133 macro-F1 and adds
    0.50 to log-loss. It is the most important group, ahead of the
    current situation (0.066).
  - For RF-A, current-hand betting history (0.069) and situation (0.064)
    matter most.
- **History length:** RF-B's log-loss falls from 0.94 (0–9 earlier
  hands) to 0.81–0.83 (10+ hands). RF-A stays flat.
- **Per-class F1:**

  | Class | RF-B test | RF-B held-out | RF-A test | RF-A held-out |
  |---|---|---|---|---|
  | fold | 0.49 | 0.39 | 0.15 | 0.14 |
  | raise_pot | 0.28 | 0.39 | 0.18 | 0.21 |
  | all_in | 0.00 | 0.02 | 0.02 | 0.00 |

  all_in is essentially not predicted. HGB does best on all_in, with
  F1 0.11 (test) and 0.05 (held-out).
- **Per style (held-out log-loss, Dummy → RF-B):**

  | Style | Dummy | RF-B |
  |---|---|---|
  | calling_station | 0.359 | 0.197 |
  | maniac | 1.406 | 1.308 |
  | nit | 0.947 | 0.891 |
  | solid | 0.893 | 1.054 (worse than Dummy) |

**Unexpected results and explanations**

1. **Selected models are poorly calibrated.** Their log-loss is no better
   than the Dummy's: RF-B vs Dummy is +0.019 [−0.069, +0.095] on test and
   −0.043 [−0.137, +0.048] on held-out. The A models are worse than the
   Dummy. Validation macro-F1 favours deep forests and class-balanced
   weights, which give overconfident or distorted probabilities:
   - RF-B train log-loss is 0.31, against 0.68 on validation;
   - shuffling feature groups in RF-A *improves* its log-loss, a sign of
     overconfidence.

   The same grid contains much better-calibrated settings. The lowest
   validation log-loss is 0.521 for RF-B and 0.527 for HGB-B, against
   0.786 for the Dummy, at macro-F1 0.38–0.40. That is a validation-only
   observation; those settings were not evaluated on test data.
2. **Shuffled-label controls score slightly above the Dummy on
   macro-F1.** This is chance, not leakage:
   - The Dummy always predicts check_call, so any model that sometimes
     guesses other legal actions earns some minority-class F1.
   - A random legal guess drawn from the prior scores 0.204–0.205.
   - Every shuffled control has much worse log-loss than the Dummy.
   - HGB-B's control reached 0.221 on held-out. Retrained on five other
     shuffles it ranged 0.166–0.206 held-out and 0.172–0.190 test, with
     log-loss 1.21–1.27.
3. **Lower accuracy than the Dummy** is the expected price of predicting
   minority actions; it is why macro-F1 and log-loss are the main
   metrics.
4. **all_in is not learned.** There are only 213 training rows, and the
   bots' all-in decisions depend on private equity (≥ 0.9) that public
   features cannot reveal.

**Limitations**

- **Test set.** It has only 5 matches, so its intervals are rough, and
  per-style test results rest on one configuration for maniac and nit.
  The 12 held-out matches give stronger evidence.
- **Held-out opponents are close variants** of the training styles.
- **Synthetic opponents** follow rules we wrote.
- **Overfitting.** RF-B's train macro-F1 is 0.86, against 0.45 on
  validation.

**Provenance**

- Training started at commit `c709e4f` with the then-uncommitted
  training code, which was committed as `778aa77` a few minutes later.
  `git diff` confirms the training code is unchanged since `778aa77`.
- `train_opponent_models.py` now also records whether the working tree
  had uncommitted changes at start.

**Tests:** local, Python 3.12.3: 306 passed (285 earlier and 21 new).

### Phase 3 approval and the Phase 4 probability model (2026-11-12)

The project owner approved Phase 3 as the supervised-learning experiment.
**After inspecting the Stage 3 results**, they decided that the Phase 4
agent's model is selected by validation log-loss (see
`docs/phase3_plan.md` section 13a). Stage 3 results are unchanged.

**Selection (validation only):** among 84 Feature Set B settings, the
lowest validation log-loss of legal-masked probabilities was 0.5209, for
Random Forest grid #22: 300 trees, `max_depth=12`, `min_samples_leaf=20`,
`max_features=0.5`, no class weighting.

- The refit reproduced the grid value exactly.
- The best HistGradientBoosting setting scored 0.5274. Random Forest minus
  HGB on validation is −0.0066 [−0.0119, −0.0007] (5 matches).
- The five lowest validation log-losses are all Random Forest settings
  within 0.002 of each other.

**Evaluation (not used for the choice).** Full report:
[`results/phase3/probability_model_report.md`](../results/phase3/probability_model_report.md),
figures 9–11.

| Model | Test log-loss | Held-out log-loss | Top-label ECE (test + held-out) |
|---|---|---|---|
| Dummy | 0.814 | 0.867 | 0.011 |
| RF-B, macro-F1 selected | 0.832 | 0.824 | 0.058 |
| HGB-B, macro-F1 selected | 0.892 | 0.886 | 0.043 |
| **RF-B, log-loss selected** | **0.656** | **0.676** | **0.014** |

- **Against the Dummy (paired):** log-loss −0.157 [−0.211, −0.108] on test
  and −0.191 [−0.253, −0.128] on held-out. Brier score is also better on
  both sets.
- **Against the macro-F1-selected RF-B:** log-loss −0.176 (test) and
  −0.148 (held-out), with intervals excluding 0.
- **The cost is lower macro-F1:** 0.295 (test) and 0.324 (held-out),
  against 0.361 and 0.372.
- **Calibration:** reliability bins track the diagonal, with two mild
  exceptions:
  - raise_pot is slightly over-predicted in its top equal-count bin
    (probabilities 0.26–0.65): 0.394 predicted against 0.360 observed;
  - all-in is under-predicted in its top bin: 0.029 predicted against
    0.040 observed.

  Raw and masked probabilities are almost identical for this model: only
  0.1–0.2% of raw probability falls on illegal actions, against 3% for the
  Dummy.
- **Overfitting:** little. Skill over the Dummy (1 − log-loss ÷ Dummy
  log-loss) is 0.37 on train and 0.34 on validation; the macro-F1-selected
  RF-B fell from 0.66 to 0.14. Skill drops to 0.19 (test) and 0.22
  (held-out). Three likely causes:
  - set composition: the test set is half Solid rows;
  - different configurations per set;
  - mild optimism from selecting among 84 settings on 5 validation
    matches.
- **Solid opponents:**
  - The candidate beats the Dummy on log-loss: 0.870 against 0.956 (test)
    and 0.840 against 0.893 (held-out). The Stage 3 deficit was a
    calibration problem.
  - Solid's raises and all-ins depend on private equity, which the model
    cannot see.
  - The candidate also beats a label-informed style-prior reference in 11
    of 12 style/set cells. That reference uses true style labels and is
    not deployable.
- **All-in:**
  - 358 rows, all from maniac and solid configurations, and mostly on the
    river.
  - The candidate ranks all-in rows well (AUC 0.855) and gives them about
    3× the probability of other rows (0.027 against 0.009).
  - It never makes all-in the most likely action.
  - No change was made to target it.
- **Speed:** about 15 ms per batched prediction call.

**CI for the final Stage 3 commit `49e3b7f`:** GitHub Actions run 25
completed successfully on Ubuntu and Windows.

**Tests:** local, Python 3.12.3: 312 passed (6 new calibration tests).

### Next milestone (Phase 3)

The project owner approved Random Forest B #22 and the Phase 4 plan, with
refinements, on 2026-11-12. Phase 4 continues below.

## Phase 4: EV agents and profitability experiment (in progress)

Plan: [`docs/phase4_plan.md`](phase4_plan.md).

- **Primary comparison:** ML EV Agent minus Frequency EV Agent.
- **Key secondary comparison:** ML EV Agent minus ProbabilityAgent.

Work is in stages 4A to 4D, each reviewed before the next.

### Stage 4A: decision equations, opponent tracking, simulator integration (2026-11-12)

**Completed work**

- `tests/test_phase2_regression.py`: SHA-256 hashes of `decisions.csv` and
  `hands.csv` for three fixed matches, recorded and committed (`466dbb0`)
  **before** any Phase 2 code changed.
- `hand_log.observation_columns(obs)`: the `obs_` columns extracted into
  one shared function, used by the logger and by the agents.
- Public end-of-hand notification:
  - `PublicHandSummary` carries the full betting history, the board,
    the player's position and the deal/seating indices. It carries no
    hole cards, payoffs or showdown cards.
  - `Agent.observe_hand_end` does nothing by default.
  - `run_match` calls it for both players after every hand.
- `ev.py`: the EV equations for fold, check, call (including a short
  call) and bet/raise (fold/call/re-raise branches, uncalled chips
  returned), with the assumptions in the module text. Each action's
  value comes with a plain-language explanation.
- `opponent_tracker.py`:
  - records the opponent's public actions;
  - recovers the amount faced from the history;
  - infers the current deal so the mirror hand is excluded;
  - computes Feature Set B with the **same** `history_features` function
    and frozen priors used in training.
- `counterfactual.py`: the opponent's hypothetical observation after a
  candidate hero action. It is rebuilt from public history and board
  with fake hole cards, checked against the hero's real observation, and
  stripped of hole cards.
- `opponent_predictor.py`:
  - loads a Feature Set B bundle (optional SHA-256 check);
  - builds features via `observation_columns` → `feature_set_a` plus the
    tracker's history;
  - returns legal-masked probabilities, keeping raw ones for diagnostics.

**Verification**

- The reference hashes still match after both Phase 2 changes.
  Regenerating pilot match 3 also produced byte-identical `decisions.csv`
  and `hands.csv` compared with the logs written before the change.
- Live history features equal the offline training features exactly,
  checked for both players in two matches.
- In three matches, every hypothetical opponent observation built from
  the hero's view equals the opponent's real next observation exactly
  (more than 50 action pairs).
- After a hero all-in, the opponent's legal actions are fold and call
  only, and the predictor gives raises probability 0.
- The frozen model, SHA-256
  `5d4c8235e142a2fdd23a2b370def8183aabfad72b7998120cbe4fb711dda7b31`,
  loads through the predictor.

**Distribution-shift finding (limitation)**

- Only 441 of 23,603 training rows (1.9%) show a player facing an
  all-in. Of these, 11 are preflop: 10 maniac and 1 solid, all calls.
- For a hypothetical preflop shove the model predicts a 0.84 call rate,
  essentially the training-wide facing-all-in call rate (0.846), for any
  opponent.
- This is recorded in the Phase 4 plan as an experimental limitation.
  Stage 4B will log how often decisions rely on such poorly covered
  states.

**Tests:** local, Python 3.12.3: 357 passed. The 45 new tests are:

| File | Tests |
|---|---|
| Phase 2 regression | 3 |
| end-of-hand summary | 7 |
| EV equations | 17 |
| opponent tracker | 9 |
| counterfactual and predictor | 9 |

### Next milestone (Stage 4A)

The project owner approved Stage 4A and the Stage 4B plan on 2026-11-12.
Phase 3 was merged into `main` through colinbern8/poker-bot#5 (merge commit
`04e3e8c`, CI run 32 passed). Stage 4A continues on `phase-4-ev-agents`.

### Stage 4B: the two EV agents (2026-11-12)

**Completed work**

- `agents/ev_agent.py`: one `EVAgent` class.
  - The Frequency EV Agent uses the global training-split prior, which is
    legal-masked and **not** conditioned on the betting situation.
  - The ML EV Agent uses the frozen RF-B #22, verified by SHA-256, with
    live opponent history.
  - Both use the same equity (`hand_strength`, 500 samples), the same
    EV equations and the same tie-break (fewest additional chips).
- **Per-decision diagnostics:** equity, all action EVs, raw and masked
  opponent probabilities, the hypothetical opponent observation, training
  coverage (diagnostic only), the opponent's history length, and timing
  (equity vs model inference).
- `state_coverage.py` with `scripts/build_phase4_artifacts.py`, which
  writes `results/phase3/frequency_prior.json` and
  `results/phase3/state_coverage.json` (train split only, with a
  `--check` mode). The prior equals the trained Dummy's class prior
  exactly.
- `scripts/ev_decision_examples.py` writes
  `results/phase4/stage4b_examples.md`: illustrative spots only, not a
  tournament.

**Tests:** local, Python 3.12.3: 378 passed (21 new in
`tests/test_ev_agent.py`). They use controlled spots with injected
equity and stub opponents:

- **Checks and folds:** a free check beats bets that get re-raised; zero
  equity still checks rather than folds.
- **Calls:** call or fold flips exactly at break-even equity, with the tie
  going to fold. Facing a raise, only the new chips are valued.
- **Bet sizes:** an always-folding opponent gets the smallest bet; with a
  certain win, check ties with the bets and wins the tie; an
  always-calling opponent gives hand-computed EVs for every size.
- **Re-raises:** an always-re-raising opponent is never bet into with the
  half-pot or pot sizes.
- **All-in:** after a hero all-in, re-raise probability is masked to 0.
  Facing an all-in, only fold or call is offered and no model call is
  made. Uncalled chips are returned.
- **Same rule for both agents:** given identical probabilities, they make
  identical decisions and payoffs over a whole match.
- **Equity:** identical to the ProbabilityAgent's for the same seed.
- **Hypothetical states:** they equal the opponent's actual next
  observation.
- **History:** live opponent history equals the offline training
  features.
- **Diagnostics:** complete for every decision.
- **Determinism:** EV-agent match logs are byte-identical across runs.
- **Artifacts:** checked.
- **Frozen model:** a real-model test runs locally and is skipped in CI,
  because the model file is outside the repository.

**Example decisions** (illustrative; see the examples file):

- **The ML agent adapts to its opponent.** Facing a half-pot flop bet
  after watching 8 deals of a nit, it predicts a 0.42 fold rate to a
  pot-size raise; after a maniac, 0.02 folds and about 0.5 re-raises.
  The Frequency agent's predictions are the same in every spot.
- **Coverage flags work.** A preflop all-in opening leads to a state
  with 0 training rows.

**Finding (needs a decision before Stage 4C).** The approved EV rule
overvalues large bets, especially all-in. In the "opponent calls" branch,
equity is still against a random hand, so a shove looks very profitable
whenever equity is above about 50%.

- Both agents went all-in on 6 of 12 decisions in the smoke matches.
- With queens on a K-7-2 flop (77% equity), all-in is valued at +102
  (Frequency) and +74 (ML), against +3 for checking.

Options are in `docs/phase4_plan.md` section 10. The recommendation is
to value the called branch against the opponent's predicted continuing
range. No equation was changed.

**Timing note.** In the smoke runs, equity took about 230 ms per
decision on a cold preflop cache and close to 0 ms once warm; the model
call took 2 ms (Frequency) and about 52 ms (ML, including feature
building). Stage 4C will measure median and 95th-percentile latency with
the cache warmed.

### Stage 4B continued: continuing-range correction (2026-11-12)

The project owner approved Option A. Its implementation and review are in
`docs/phase4_plan.md` section 11.

**Change.** A bet's "called" branch now uses the hero's equity against the
opponent's estimated continuing range: the strongest
`P(call) + P(re-raise)` fraction of its unblocked hands, using public
information only. The same calculation is used for both agents.

**Estimator defect found and fixed.** Independent 200-sample estimates
were noisier than the correction itself, so they were replaced by a
common-random-numbers difference: one shared run of 400 samples.

**Audit** (300 fixed validation-split spots):

- The ML agent's all-in rate fell from 47.3% to 32.7%.
- Its all-ins with equity below 0.70 fell from 29.7% to 15.7%.
- The Frequency agent changed only slightly: all-in 46.0% to 43.0%.

**Runtime:** median 435 ms (ML) and 523 ms (Frequency) per decision; 95th
percentile 523 ms and 625 ms. About 2× the old rule.

**Tests:** local, Python 3.12.3: 399 passed. New tests:

- `test_range_equity.py` (12): blockers, rankings, exactness on the river,
  monotonicity, seeding, and the low-noise estimator.
- `test_ev_agent.py` (+9): always-calling, always-folding and
  frequently-re-raising opponents; strong vs weak hands; small vs large
  bets; preflop and postflop; all-ins and short stacks; QQ no longer
  shoving against a selective opponent; and public-only inputs.

The Phase 2 regression hashes still match.

**Remaining issue.** All-in is still the chosen action in 33–43% of
audited spots, because the one-step rule's called-branch value grows with
bet size whenever the hero is ahead of the calling range (the approved
"no future betting" assumption). All-in responses are also poorly covered
in the training data. A decision is needed before Stage 4C.

### Stage 4B review outcome (2026-11-12)

The project owner reviewed Stage 4B and decided:

- **No restriction on all-ins** and no change to the betting rules or the
  shared EV equations. Stage 4C measures the all-in tendency instead.
- **Add a stronger control:** a situation-aware frequency baseline.
- **Proceed to Stage 4C development** on master seed 5000.

### Stage 4C: situation-aware baseline and development evaluation (2026-11-12)

**Repository verification (start of session)**

- Branch `phase-4-ev-agents`, HEAD `4446e64`, clean working tree.
- GitHub Actions run 34 for `4446e64`: completed successfully on Ubuntu
  and Windows.
- Local, Python 3.12.3, pinned `requirements.txt`: 398 passed, 1 skipped
  (the frozen-model test, before the model file was restored).
- The model file is git-ignored and was not in the fresh environment. It
  was rebuilt from scratch:
  1. `scripts/generate_dataset.py` regenerated the Phase 3 dataset from the
     committed manifest (48 matches, 17 min on 3 workers).
  2. `scripts/build_phase4_artifacts.py --check`: the committed
     `frequency_prior.json` and `state_coverage.json` came out
     byte-identical.
  3. `scripts/select_probability_model.py` refitted RF-B #22. Its SHA-256 is
     `5d4c8235…7b31`, **identical to the approved artifact**. The selection
     results were identical too (only the provenance commit and run time
     differ, so the committed JSON was left unchanged).

**Situation-aware frequency baseline** (`situation_frequency.py`)

- Opponent model of a fourth hero, the **Situation-Aware Frequency EV
  Agent**. Same `EVAgent`, equity, EV equations, continuing-range
  correction and tie-break as the other EV agents. Only the opponent model
  differs.
- **Conditions on:**
  - street;
  - whether the opponent faces a bet (`to_call > 0`);
  - whether it faces an all-in (a bet, and the bettor has no chips
    behind);
  - raises this street, capped at 3 ("3 or more").
- **Training split only:** 23,603 rows, counted into 27 situations in
  `results/phase3/situation_frequency_prior.json`. Column totals equal the
  global prior exactly (tested).
- **Sparse situations: hierarchical shrinkage.** Each situation's shares
  are pulled toward its parent situation:
  `p = (counts + K × p_parent) / (rows + K)`, with `K = 30` pseudo-rows and
  the order global → street → facing a bet → facing an all-in → raises.
  An unseen situation inherits its parent's shares. K equals the
  low-coverage threshold already fixed in Stage 4B. The order and K were
  fixed before any development match and were not tuned on any test,
  held-out or Phase 4 result.
- Legal-masked per hypothetical state, like the other models.
- **Examples** (training data, smoothed shares before legal masking):

  | Situation | Rows | Fold | Call | Raise (any) |
  |---|---|---|---|---|
  | Global prior (any situation) | 23,603 | 0.043 | 0.707 | 0.249 |
  | Flop, facing the first bet | 1,381 | 0.188 | 0.654 | 0.159 |
  | River, facing an all-in (1 raise) | 147 | 0.188 | 0.809 | 0.003, masked to 0 |
  | Preflop, facing an all-in (3+ raises) | 11 | 0.046 | 0.869 | 0.085 (borrowed from the parent), masked to 0 |

- **What it does not control for.** It is stronger than the global
  baseline but ignores the opponent's identity and history, bet and pot
  sizes beyond "a bet exists", position, board texture and earlier
  streets. The ML model sees many of these. A gain of ML over this baseline
  therefore still mixes the value of opponent-specific history with the
  value of the current-hand features the frequency table lacks.
- The **global-frequency agent is kept unchanged** as an additional
  reference.

**Evaluation tooling**

- `phase4_eval.py`, `scripts/run_phase4_dev.py`: four heroes,
  16 opponents, seat-swapped matches with shared deals
  (`derive_seed(5000, "dev", i)` for opponent `i`; seed 4000 is refused).
  Records every hand and hero decision. Reports bb/100, paired
  differences, all-in statistics, low-coverage reliance, latency, errors,
  reproducibility and sample-size estimates.
- **Tests:** 25 new. 17 in `test_situation_frequency.py`: keys, hand-
  computed shrinkage, fallback, masking, public-only inputs, artifact
  totals, deterministic play. 8 in `test_phase4_eval.py`: seeds, statistics
  against the Phase 2 `win_rate`, sample-size formulas, shared cards,
  diagnostics alignment, replays, error capture.
- Local, Python 3.12.3: **424 passed** (including the real frozen-model
  test).

**Model restoration for future environments**

- `scripts/restore_phase4_model.py` restores the model in one of three
  ways. Each accepts the file only if its SHA-256 matches:
  - `--from <copy>`: copies a saved file, in seconds;
  - no option: verifies the file already in place;
  - `--rebuild`: regenerates the deterministic dataset and refits only
    RF-B #22, about 20 min on 4 cores.
- Steps are in the README ("Restoring the frozen Phase 4 opponent model").
- The `--from` and verify paths were tested, including the refusal of a
  wrong file. `--rebuild` chains the exact commands run by hand in this
  session.

**Development evaluation (master seed 5000)**

Full report: `results/phase4/stage4c_dev_report.md`. Analysis and
recommendations: `docs/phase4_plan.md` section 13.

- **Setup:**
  - 4 heroes × 16 opponents.
  - 100-deal seat-swapped matches with shared deals: 12,800 hands.
  - Commit `43d819d`, model hash verified.
  - 52.9 min on 4 processes.
- **bb/100, equal weight over the 16 opponents:**
  - ProbabilityAgent +383 [+316, +450];
  - Global Frequency EV +782 [+671, +894];
  - Situation-Aware Frequency EV +770 [+659, +880];
  - ML EV +831 [+726, +935].
- **Paired differences:**
  - ML − Situation-Aware +61 [−11, +133];
  - ML − Global +48 [−24, +121];
  - ML − ProbabilityAgent +448 [+335, +560];
  - Situation-Aware − Global −13 [−57, +32].
  - Against solid opponents: ML − Situation-Aware +292 [+109, +474].
- **All-in:**
  - The EV agents choose all-in in 22–31% of decisions (preflop 30–41%).
  - Hands with a shove produce all of their profit.
  - Against solid opponents the frequency EV agents lose about 420 bb/100
    to the ProbabilityAgent.
  - The ML agent shoves much less against nits (12.8% against about 29%)
    and solid opponents (18.6% against about 30%). This is where its gain
    comes from.
- **Low coverage:** 15.1% of the ML agent's decisions, and 67% of its
  all-ins, lead to opponent states with fewer than 30 training rows.
- **Latency:**
  - EV agents: median 348–434 ms, 95th percentile 579–595 ms;
  - ProbabilityAgent: 215 / 286 ms.
- **Errors:** 0 errors or illegal actions. Deals are identical across
  heroes, and replays are exact.
- **Sample size:** about 0.85 h per 100 deal pairs (all heroes, 16
  opponents, 4 cores). Recommended: 500 pairs, ±32 bb/100 for the primary
  comparison, ≈ 4.3 h.

**Known problems**

- **The one-step EV rule is shove-heavy.** Selective opponents (solid,
  nit) exploit it. It is a consequence of the approved "no future betting"
  assumption, and it is shared by all EV agents.
- **The situation-aware control behaves almost like the global one** in
  play.
- **The ML agent's key all-in decisions depend on poorly covered states.**
- **These are development results.** Every interval except ML minus the
  ProbabilityAgent overall, and the solid-opponent gains, includes 0.

### Stage 4C review outcome and freeze preparation (2026-11-13)

**Decisions approved by the project owner** (`docs/phase4_plan.md`
section 14):

- keep the one-step EV policy, with excessive all-ins and no future-betting
  reasoning documented as major limitations;
- primary endpoint: ML EV − Situation-Aware Frequency EV;
- secondary comparisons: ML EV − ProbabilityAgent and ML EV − Global;
- 500 deal pairs per match, after a resource check;
- master seed 4000;
- freeze everything before any final run.

**Verification** (`99bb8f3`):

- CI run 35 passed on Ubuntu and Windows.
- Local tests: 424 passed.
- The model hash matches.
- An independent re-check of the development records confirmed shared
  cards, the seat swaps, the reported intervals and the absence of serial
  correlation. The bootstrap and batch-means checks agree with the normal
  interval.
- Workload: about 4.3 h on 4 cores. Resources are sufficient.

**Freeze candidate**

- `data/manifests/phase4_eval_manifest.json` pins:
  - every match seed, 500 deals, seat swaps;
  - the exact hero configurations and the 16 opponents;
  - the model hash and the hashes of 46 source and artifact files;
  - the library versions;
  - the analysis plan.
- `docs/phase4_analysis_plan.md` states:
  - the primary metric and its paired 95% interval;
  - the decision rule;
  - the secondary comparisons;
  - the exploratory treatment of subgroups and individual opponents;
  - a bootstrap sensitivity analysis;
  - validity checks, error handling, and what will not be done.
- `phase4_final.py` and `scripts/run_phase4_final.py`:
  - pre-run verification: refuses to play unless the manifest, file hashes,
    packages, model, hero configurations, the `phase4-freeze` tag and a
    clean tree all check out;
  - resumable per-match checkpoints;
  - the pre-specified primary analysis, which refuses failed or incomplete
    runs.
- `phase4_report.py`: the development analysis moved into the package. The
  Stage 4C report regenerates byte-identically.
- **Tests:** 17 new in `test_phase4_final.py`, one of which is skipped
  without the model file. They cover:
  - seed formula and distinctness;
  - no overlap with earlier match or deal seeds;
  - manifest hashing and tamper detection (changed, missing or unlisted
    files);
  - line-ending independence;
  - wrong master seed;
  - missing tag;
  - committed manifest consistency;
  - an exact-zero paired difference for identical heroes;
  - bootstrap against the normal interval;
  - conclusion wording;
  - the primary analysis against a hand computation;
  - refusal of failed or incomplete runs;
  - resume without replaying, with identical results.

  No test plays a seed-4000 hand.

Local, Python 3.12.3: **441 passed**.

No final hand has been played. `scripts/run_phase4_final.py --check` passes
every check except the expected one: there is no `phase4-freeze` tag yet.

### Stage 4D: final evaluation (2026-11-13)

**Freeze and execution**

- **Freeze.** Tag `phase4-freeze` → `d50af2b`.
  - It was created by the project owner as a GitHub release, because tag
    pushes are blocked in the cloud environment.
  - Manifest `213f4070…`, model `5d4c8235…`.
  - CI run 36 passed on Ubuntu and Windows. Local tests: 441 passed.
- **The runner's preflight passed every check** before any final hand:
  - manifest and file hashes;
  - library versions;
  - model;
  - agent configurations;
  - tag and clean tree.
- **Execution in two parts:**
  1. **Cloud environment, 2026-11-13 01:08 UTC.** Four matches finished,
     all four agents against `solid`. The machine was then restarted by the
     environment between sessions, which killed the run. The finished
     matches were on disk and were backed up to the branch
     `phase4-final-checkpoints`.
  2. **The owner's GitHub Codespace**, 4 cores, Python 3.12.11, from
     2026-11-13 14:37 UTC. It played the remaining 60 matches and the 8
     replays in one uninterrupted session of 9.41 h.

  No code, seed, agent or analysis setting changed between the two parts.
- **The pre-registered dependence check**
  (`scripts/phase4_dependence_sensitivity.py`) was requested after the
  freeze. It was written before any final hand and identified by its
  SHA-256 `65f4a409…`. It was run unchanged.

**Verification** (`results/phase4/stage4d_verification.md`)

- All 64 matches and 8 replays were present, complete and error-free. Every
  checkpoint was validated against the manifest and against the SHA-256
  index of the backup (`results/phase4/stage4d_checkpoint_index.json`).
- The report was regenerated from the frozen code on a second machine. It
  is byte-identical to the run's report except for the reporting machine's
  Python version line. The recomputed endpoints equal the run's summary
  exactly.
- **Cross-machine reproducibility.** The first 6 deals of 8
  Codespace-played matches were re-played in the cloud environment (Python
  3.12.3). They were identical in cards, agent actions and chips.
- The run's own checks also passed:
  - 0 errors or illegal actions in 64 matches;
  - every agent received identical cards against each opponent;
  - all 8 replays were identical.

**Confirmed results (pre-registered, `results/phase4/stage4d_final_report.md`)**

| Endpoint | bb/100, 95% CI | Decision rule |
|---|---|---|
| **Primary: ML EV − Situation-Aware Frequency EV** | **+84.8 [+51.6, +117.9]** | **Met:** the interval lies above 0 |
| Secondary: ML EV − Global Frequency EV | +102.1 [+69.6, +134.6] | Above 0 |
| Secondary: ML EV − ProbabilityAgent | +469.4 [+419.0, +519.9] | Above 0 |

- **The primary success criterion was met.** With the decision rule held
  fixed, the agent using the supervised opponent model won more than the
  same agent using situation-conditioned training frequencies: 8,000 deal
  pairs per comparison, 16 opponents with equal weight.
- **Win rates,** equal weight over 16 opponents:
  - ML EV +843.2;
  - Situation-Aware Frequency EV +758.5;
  - Global Frequency EV +741.1;
  - ProbabilityAgent +373.8 bb/100.

**Sensitivity analyses (supporting; they do not replace the registered result)**

- **Pre-registered stratified bootstrap** of the primary: [+52.1, +118.1].
- **Dependence between deal pairs in a match**
  (`results/phase4/stage4d_dependence_sensitivity.md`):
  - batch means [+51.6, +118.0];
  - Newey–West [+52.0, +117.5];
  - block bootstrap [+52.0, +117.5].

  The ratios to the registered standard error are 0.99–1.00, and the
  autocorrelations at lags 1–5 lie between −0.014 and +0.018. Both
  secondary comparisons also stay above 0 under every method.
- **Post hoc, descriptive.** Leaving out any one opponent gives +72.8 to
  +97.6 bb/100, with every interval above 0. Leaving out a whole style
  gives +51.0 to +131.9, also all above 0. 13 of 16 opponents have a
  positive point estimate.

**Exploratory results (not confirmatory)**

- **Held-out opponents:** ML − Situation-Aware +96.6 [+30.8, +162.4] on the
  4 opponents never seen in training, against +80.8 on the training pool.
- **By style,** ML − Situation-Aware:

  | Style | bb/100, 95% CI |
  |---|---|
  | Solid | +186.2 [+104.5, +267.8] |
  | Maniac | +126.1 [+61.4, +190.8] |
  | Nit | +83.5 [+37.3, +129.8] |
  | Calling station | −56.8 [−124.4, +10.9] |

- **Mechanism.** The ML agent adapts how often it goes all-in:
  - against nits it shoves in 14.3% of decisions, against 28–31% for the
    frequency agents;
  - against solid opponents 18.9%, against 29–32%;
  - against calling stations it keeps shoving (34.3%).

  Hands containing an ML shove produce +933 bb/100, against +818 for the
  Situation-Aware control. Against solid opponents they produce +350,
  against +73.
- **ML EV against the ProbabilityAgent by style:**
  - calling stations +1,477 and maniacs +432;
  - nits −43.5 [−95.8, +8.8] and solid opponents +12.4 [−91.2, +116.0].

  The gains of the EV rule therefore come from loose opponents. The ML agent
  removes the frequency agents' losses against selective opponents but does
  not beat the simple agent there.
- **Decision latency** in the Codespace (median / 95th percentile):
  - ML EV 647 / 1,435 ms;
  - frequency EV agents 561–582 / about 1,395 ms;
  - ProbabilityAgent 522 / 590 ms.

  The first 4 matches ran on faster hardware, so latency comes from two
  machine types.

**Limitations (major)**

1. **Excessive all-ins and no future-betting reasoning.**
   - The one-step EV rule chose all-in in 23.3% (ML) and 29–32% (frequency)
     of decisions; preflop 31–42%.
   - Every EV agent's profit comes from hands containing a shove; other
     hands lose 52–90 bb/100.
   - This is a property of the shared decision rule, accepted for the
     competition. It would be exploitable by an adaptive opponent.
2. **Poorly covered states.** 67.4% of the ML agent's all-ins lead to
   opponent states with fewer than 30 training rows. Its key decisions
   therefore depend on model extrapolation, mostly through the
   opponent-history features.
3. **The control is incomplete.** The Situation-Aware control conditions on
   the betting situation only. ML − Situation-Aware still mixes the value of
   opponent history with the value of current-hand features (bet sizes,
   position, board, earlier streets).
4. **The continuing range is approximate.** It ranks opponent hands by
   current strength and ignores the earlier action in the hand.
5. **Narrow scope.**
   - All opponents are rule-based bots; the held-out bots are close variants
     of the training styles.
   - Heads-up only, 100 big blinds reset every hand.
   - Results may not carry over to humans or to 6-max play.

**Unexpected findings**

- **The effect was larger than in development:** +84.8 against +61 (100
  deals per match), with a much narrower interval than the ±32 planned
  (±33.2 achieved).
- **The situation-aware control barely improved on the global one:**
  +17.3 [−2.3, +37.0]. Most pivotal decisions are all-ins into sparse
  situations, where both controls predict similar call rates.
- **The ML agent was not better than the controls against calling
  stations** (−56.8, interval includes 0). It shoves slightly more there.
- **Runtime:** 9.41 h in the Codespace against the 4.3 h estimate. The
  Codespace CPU is about 2.2× slower per decision.
- **Environment:** the first cloud environment restarts its machine between
  sessions, which kills detached processes, and it blocks tag pushes. The
  backup branch and the Codespace guide
  (`docs/phase4_codespaces_guide.md`) were the remedy.

**Tests:** local, Python 3.12.3: **446 passed** (441 plus 5 for the
dependence check).

### Next milestone

Review and merge the Phase 4 pull requests, in this order:

1. PR A, `phase-4-ev-agents`;
2. PR B, `phase-4-evaluation-support`;
3. PR C, `phase-4d-final-results`.

Then the Phase 5 plan: a Streamlit demonstration.

---

## Phase 5: playable heads-up demonstration (in progress)

Plan and architecture: [`docs/phase5_plan.md`](phase5_plan.md).

### Phase 4 integration (2026-11-16)

The three Phase 4 pull requests were merged into `main` with merge commits,
in the planned order:

| PR | Branch | Merge commit |
|---|---|---|
| #6 | `phase-4-ev-agents` (`d50af2b`, tag `phase4-freeze`) | `f031f45` |
| #7 | `phase-4-evaluation-support` (`fbc546f`) | `a0b9e84` |
| #8 | `phase-4d-final-results` (`e3f6a93`) | `064f4dd` |

After each merge:

- `main`'s tree equalled the branch head;
- all 46 frozen files matched the manifest;
- CI passed on Ubuntu and Windows (444 passed, 2 skipped).

The 72 checkpoint hashes in `stage4d_checkpoint_index.json` match the raw
files on `phase4-final-checkpoints`, which stays unmerged.

### Stage 5A: game engine (2026-11-16)

**Completed**

- `src/hybridpoker_demo/`, a new package outside the frozen one, with:
  - a scripted human agent;
  - a recording AI wrapper (interrupt and replay);
  - match seeds;
  - frozen-model loading with SHA-256 check;
  - `HeadsUpController`.
- Rules as approved: human versus the Hybrid ML Agent, five abstract
  actions (legal only), 200-chip stacks every hand, blinds 1/2, alternating
  button, running score kept separately, AI explanations only after the hand.

**Engineering decisions**

- **Interrupt and replay** instead of a step-by-step copy of the simulator.
  The unchanged `play_hand` is reused, so the game cannot drift from the
  evaluated rules.
- **Exact replay.** The AI's random generator is restored with `setstate`
  after every recorded decision. A negative control shows the tests detect a
  replay that skips this.
- **All-or-nothing updates.** The AI's diagnostics and opponent tracker are
  rolled back on any failure; the controller commits only at the end.
  - **Bug found by the tests and fixed:** the rollback point was first
    taken after the replay instead of at the start of the operation, so a
    failed tracker update left that operation's diagnostics behind.
- **Mucked cards stay hidden.** The AI's cards appear only if the hand reached
  a showdown; its explanations appear after every hand.
- **Artifact checks reuse the frozen `check_manifest`.** New hashes were
  added only for `results/phase4/`, which nothing covered before.

**Tests**

Local, Python 3.12.3, pinned requirements, no model file:

- Baseline before Stage 5A: **444 passed, 2 skipped**.
- After: **484 passed, 5 skipped**:
  - 40 new tests;
  - skipped: the 2 existing model-file tests and 3 opt-in acceptance tests.
- The replay gate covered, for the ML agent alone, 18 hands, 58 human stops
  and 47 AI decisions (26 postflop, 38 computed after a replay), all identical
  to uninterrupted play.

**Performance (development container, small test model)**

- Controller overhead per human action (replay and bookkeeping, AI thinking
  excluded): median 0.8 ms, p95 2.3 ms, max 2.7 ms over 40 hands.
- Preflop cache warm-up: 39.1 s.

**Known problems**

- The real-model acceptance test (`tests/acceptance/`) has **not** been run:
  the frozen model file is not available here and was not rebuilt (no
  retraining). It must pass on the presentation machine before Stage 5B is
  relied on.
- Demo games are not research evidence: one hand per deal and a human
  opponent, unlike the evaluation.

### Next milestone

1. Review and merge the Stage 5A pull request.
2. Run the acceptance test with the verified model on the presentation
   machine.
3. Stage 5B: the Streamlit screen.

### Stage 5B: Streamlit demonstration (2026-11-16)

**Completed**

- `app/streamlit_app.py`: a playable heads-up screen against the Hybrid ML
  Agent, showing:
  - the players, your cards and the face-down AI cards;
  - the board, pot, stacks and bets;
  - the legal action buttons with the engine's chip amounts;
  - the result, and a running score in chips and big blinds (no bb/100);
  - **Next hand** and **New match** (random deal or rehearsal seed);
  - an "AI is thinking" spinner.
- `src/hybridpoker_demo/presentation.py`: explanations built only from the
  recorded diagnostics, and an opponent profile that keeps observed actions,
  model inputs and population averages apart.
- Controller: read-only `opponent_profile()`. Decision reports now carry
  `to_call` and the AI's legal actions, so labels use exact amounts.
- `.streamlit/config.toml`: localhost only, no first-run prompt, no usage
  statistics.
- `docs/phase5_demo_checklist.md`: installation, model restore,
  acceptance tests, startup and latency checks, offline use, rehearsal,
  fallback.

**Engineering decisions**

- Queued actions applied once under the spinner, with tickets, so reruns and
  double clicks never act twice.
- The model is shared between sessions (read-only, cached); the controller,
  AI agent and tracker are per session and per match.
- A missing or wrong model stops the app with restore instructions. It never
  falls back to another agent.
- The app has no test hooks. The AppTest tests substitute the small model
  with pytest's `monkeypatch`.

**Bugs found by the new tests and fixed before commit**

- An AI call that put it all-in was labelled "Call 56" instead of
  "Call 56 (all-in)". Labels now come from the AI's real legal actions.
- Streamlit's `clear_on_submit` is applied by the browser, so AppTest could
  not confirm the typed seed was cleared. The form callback now clears it
  explicitly.

**Bug found by Windows CI and fixed**

- **What failed:** the first CI run of the pull request failed on Windows
  only. The Phase 4 test `test_runs_resume_without_replaying_and_reproduce_exactly`
  reported `BrokenProcessPool`.
- **Cause:** AppTest replaces `sys.modules["__main__"]` with the app script.
  On Windows, worker processes start by re-running the parent's main file
  (`spawn`), so the later pool workers ran the Streamlit page and crashed.
  Linux (`fork`) was unaffected.
- **Fix, in two parts:**
  - the AppTest fixtures restore the original `__main__`;
  - the page now runs only when `__name__ == "__main__"`.
- **Verification:** reproduced on Linux by forcing `spawn`. The fix passes,
  and removing it reproduces the CI failure. A regression test
  (`test_spawned_worker_processes_do_not_run_the_page`) was added. No Phase 4
  file was changed.

**Tests (local, Python 3.12.3, no model file)**

- **518 passed, 6 skipped** (34 new).
- Skipped: the 2 model-file tests and the 4 opt-in acceptance tests.
- Also checked in Chromium, with the small model:
  - the missing-model page;
  - the turn, result, explanation and profile screens;
  - repeated full hands, with every click registering.

**Known problems**

- The real-model acceptance tests (`tests/acceptance/`, 4 tests) have
  **not** been run: the model file is not available here.
- Demo games are not research evidence.

### Next milestone

1. Review and merge the Stage 5B pull request.
2. On the presentation machine, work through `docs/phase5_demo_checklist.md`,
   including the real-model acceptance tests.
3. Rehearse with a fixed seed; record the fallback video.

### Stage 5C-1: model and environment check (2026-11-17)

- The repository matches `main` (`e796c1f`). The environment matches the frozen
  manifest (Python 3.12.3, pinned packages), and all 46 frozen files match.
- **The genuine model was not found** in any of these places:
  - this container (only the 71 KB test bundle);
  - git history on any branch;
  - the `phase4-freeze` release (no attached files);
  - CI (no artifacts are uploaded);
  - the owner's Google Drive.
- Recovery in progress: the owner is checking the Phase 4 Codespace and their
  laptop. A rebuild needs separate approval.
- Real-model acceptance tests: not run (no model). Opted in, they fail at once
  with "model file missing", as intended.

### Stage 5C: reliability hardening (2026-11-17)

- **The app no longer shows raw internal errors.**
  - An unexpected error shows a plain message with a short reference code.
  - The full error and traceback go to the terminal log (logger
    `hybridpoker.demo`) under the same code.
  - Checked under `streamlit run`: one log entry per incident, with a
    timestamp and the full traceback.
  - A rejected action shows a plain message; its detail is logged.
- **The acceptance tests now report the 95th percentile** with the median and
  maximum, compared with the targets (p95 < 2 s, startup < 90 s). Targets are
  reported, never asserted.
  - `HYBRIDPOKER_ACCEPTANCE_HANDS` lets the app acceptance test play more
    hands, for a more reliable 95th percentile.
- Tests (local, Python 3.12.3, no model file): **522 passed, 6 skipped** (4 new).
- Deferred: a double click on "Start new match" can start two empty matches.
  This is harmless; it will be revisited only if real testing shows a problem.

### Stage 5C: real-model validation (2026-11-17)

- **Model recovery.** The genuine frozen model was recovered from the owner's
  Codespace and attached to the `phase4-freeze` release.
  - Its SHA-256 equals `5d4c8235…7b31`, by GitHub's digest and by our own
    check.
  - It was restored in the development container with
    `restore_phase4_model.py --from`. It is never committed.
- **Acceptance tests.** All 4 real-model tests passed.
  - Extended 20-hand app test: 42 AI decisions; median 319 ms, p95 620 ms,
    max 753 ms.
  - Cold startup 45.8 s, of which cache warm-up was 44.3 s and model load
    0.09 s.
- **Full suite with the model present:** 524 passed, 4 skipped (the opt-in
  acceptance tests, run separately). Frozen checks passed.

### Stage 5D: earth-tone table interface (2026-11-17)

**Completed** (see `docs/phase5_plan.md`, Stage 5D):

- The approved forest-and-cream table layout and earth-tone palette, with no
  animations.
- Betting buttons beneath the table; the table and buttons fit 1366×768
  without scrolling.
- A compact collapsed action history.
- Concise AI explanations with "Technical details" expanders.

**Unchanged:** frozen code, the model, EV calculations, the five action
categories, the controller and the hidden-information rules.

**Tests**

- New `tests/test_demo_table_view.py`:
  - layout order, the 5 board positions, stacks, bets and pot;
  - the AI's cards as backs during a hand and faces only at a showdown;
  - escaping and suit colours;
  - WCAG contrast for every text colour pair;
  - a guard against animation, transition, gradient and box-shadow.
- AppTests now read the table HTML. The hidden-card checks cover it, and the
  score line is checked.

**Screens checked with the genuine model:** at 1366×768 and 1920×1080, for
gameplay, showdown and explanation.

**Deferred:** custom raise amounts, until after the presentation (feasibility
review in `docs/phase5_plan.md`).

**Investigation: AI preflop all-in during manual testing (2026-11-17).** A
manual test saw the AI go all-in preflop from the big blind, leaving the human
two buttons.

- **Findings.** No controller or UI bug was found.
  - The shove was legal: both players start each hand with 200 chips.
  - The human may then only fold or call all-in. The call was labelled
    "Call 198 (all-in)"; it now reads "Call all-in (198)", approved as a
    presentation-only change. Nothing is left to raise with.
  - The shove is the frozen agent's highest-EV action. It matches an
    uninterrupted `play_hand` reference exactly.
  - This is documented Phase 4 behaviour: ML EV chose all-in on 31.0% of
    preflop decisions in the final evaluation. The opponent state it predicts
    (facing an all-in preflop) has no training rows, and the "few similar
    training examples" warning flags it.
- **Sample.** In a real-model sample (seeds 1–10, four scripted human
  styles), the AI shoved in 48 of 120 big-blind hands. That was 32 of 40 on
  the first hand of a match, falling to 8 of 40 on each of the third and fifth
  hands.
- **New regression tests.**
  - Controller and screen tests with a stand-in shoving AI.
  - An opt-in real-model test pinning seed 1.
- **No strategy change.**

**All-in call label (2026-11-17, approved).**

- **Change.** A call that puts the player all-in now reads "Call all-in (N)",
  with the chips that call adds, on the betting buttons and in the action
  history. The old label was "Call N (all-in)".
- **Scope.** One line in `presentation.py`; other labels are unchanged.
- **Tests.**
  - Label cases for 198, 194, 150, 56 and 1 chips.
  - The controller test checks the button and the history line for calls of
    198, 196 and 194 chips, from both seats.
  - The screen test and the opt-in real-model test use the new label.
- **Results.**
  - Full suite with the model present: 542 passed, 5 skipped (the opt-in
    acceptance tests).
  - Real-model shove test: passed.

**Phase 5D refinements after manual testing (2026-11-17, approved).**
Presentation only.

- **Seat names.** The table names the seats "You" and "Hybrid AI". The
  position (Button or Big blind) is a small tag beside the name, still read
  from the controller. The sidebar keeps the full name, "Hybrid ML Agent".
- **AI action announcement.** It sits between the AI's seat and the pot,
  for example "PREFLOP AI goes all-in for 200 chips" or "AI calls 1 chip".
  - It is built only from the AI's last entry in the recorded public
    history, so it always agrees with the action history. If the AI acts
    twice in one advance (calling, then leading on the next street), the
    newest action is shown.
  - Amounts: a call names the chips added; a bet, raise or all-in names the
    total bet on the street.
  - It sits in the normal layout, so it never covers cards or buttons.
  - Before the AI acts, an invisible placeholder keeps the layout still.
  - No JavaScript, timers or animation.
- **Score wording.**
  - The header reads "Session profit: −400 chips (−200 bb)", with a
    typographic minus.
  - After a hand, each seat reads "This hand: +4 chips".
  - The calculations are unchanged.
- **Phones.** A narrow-screen CSS rule makes the table less rounded and the
  cards slightly smaller, so text never meets the rail.
- **Checked in a browser with the genuine model** (seed 1):
  - At 1366×768 the table spans 70–603 px. The lowest betting button ends at
    667 px and "Next hand" at 739 px.
  - Also checked at 1920×1080 and on a 390 px phone screen.
- **Tests:**
  - announcement wording for every action type, with singular and plural
    chips;
  - the latest-action rule, including two AI actions in a row;
  - the signed-amount format;
  - the table: names, position tags, announcement and "This hand" wording,
    over many hands;
  - an AppTest checking the announcement at every step of four hands, and the
    "Session profit" header.
- **Results.**
  - Full suite with the model present: 558 passed, 5 skipped (the opt-in
    acceptance tests).
  - All 5 real-model acceptance tests passed.
  - The frozen manifest check passed and the model's SHA-256 is unchanged.

### Stage 5E-0: clearer AI explanations (2026-11-18)

Phase 5E (demo readiness and release) starts on branch `phase-5e-release`.
Stage 5E-0 makes the after-hand explanation readable in about ten seconds by a
casual player. **Presentation only:** frozen code, the model, EV calculations,
the opponent tracker, poker rules and the controller are unchanged.

**Completed**

- `presentation.default_explanation(report)` builds, only from the recorded
  `DecisionDiagnostics`:
  - a headline worded like the table announcement ("AI calls 4 chips.");
  - one or two sentences on why the action had the highest estimated value;
  - a comparison with the next-best legal option ("Estimated value: Call
    +1.3 chips | Fold 0 chips");
  - for a bet, raise or all-in only, the model's predicted fold rate for that
    exact action, if recorded;
  - a low-coverage warning only when it applies to the **chosen** action.
- The screen shows these lines by default. The previous summary, both
  warnings, the EV table, the response predictions, equity against a random
  hand and the decision time are under "Detailed analysis · {Street}".
- **Bug fixed:** the ⚠ flag appeared whenever any warning existed, so a check
  or call was flagged when only an unchosen raise had low coverage.

**Engineering decisions**

- Ties use the agent's own rule (values within 1e-9). A lead under 0.5 chips is
  worded "only slightly ahead of" (wording only; the decision rule is
  unchanged).
- Values are shown with one decimal, and with up to three when needed so that
  unequal values never look tied and a non-zero value never looks like 0.
- Missing or inconsistent diagnostics (no diagnostics, values not recorded for
  every legal action, a recorded choice that differs from the action played or
  is not the best value) give a plain notice and no comparison, rather than an
  invented explanation.
- Default text avoids "EV", equity and any claim about the human's cards.

**Fold investigation (read-only, 2026-11-17).** A manual test reported that
Fold "sometimes disappears". Fold is offered exactly when the human owes chips;
it is not offered when checking is free (`hybridpoker.actions.legal_actions`,
the Phase 1 action design). The controller and screen add no filtering. In a
scratch run of 1,684 human turns with scripted AIs there were no exceptions.
No rule was changed; regression tests were added.

**Tests added**

- `tests/test_demo_default_explanation.py`: every action type, exact and
  near ties, rounding, a single legal action, missing values and predictions,
  mismatched diagnostics, a wording guard, and real played decisions (small
  test model) checked against their recorded values.
- `tests/test_demo_fold_availability.py`: with a scripted stand-in AI, Fold is
  offered facing a post-flop bet, raise and all-in, and not when checking is
  free.
- `tests/test_demo_app.py`: the default lines and "Detailed analysis"
  sections on screen; the ⚠ flag only for chosen bets (every bet option marked
  low); Fold button visibility in the same post-flop spots.

**Results** (Python 3.12.3 with the pinned requirements, frozen model absent):

- New and changed demo tests: 82 passed.
- Full suite: 584 passed, 7 skipped. The skipped tests all need the frozen
  model: the 5 opt-in real-model acceptance tests and 2 model-file checks.
- `test_phase4_freeze_guard.py` passed, and `git diff` against `main` shows no
  change under `src/hybridpoker/`, `results/`, `models/` or `data/`. The
  model's SHA-256 could not be checked here because the file is absent.

**Known limitations**

- The genuine model was not available in the development container, so the
  real-model acceptance tests were skipped and the screen was previewed with
  the small test model. A genuine-model check is needed before the
  presentation.

**Genuine-model verification of Stage 5E-0 (2026-11-18).** Run before merging
PR #13, in a Linux container with Python 3.12.3 and the pinned requirements:

- The model from the `phase4-freeze` release matched the frozen SHA-256
  (`5d4c8235…7b31`); `scripts/restore_phase4_model.py` accepted it.
- The 5 opt-in acceptance tests and the 2 model-file checks passed. Full suite
  with the model in place: 586 passed, 5 skipped (the opt-in tests).
- In 79 genuine-model AI decisions, every default explanation matched its
  recorded diagnostics. Rehearsal seed 1 reproduced the pinned preflop shove
  with the expected explanation and the low-coverage warning.
- Startup 37.7 s (model load 0.1 s, warm-up about 39 s in the live app); AI
  decisions median 343 ms, p95 436 ms (4 cores).
- Merged as `2089814`; post-merge CI passed on Ubuntu and Windows.

### Stage 5E-1: research results panel (2026-11-18)

**Completed**

- A read-only panel, "Research results (Phase 4 evaluation, simulated)",
  collapsed by default and always last in the main column: below the welcome
  text, below the action history during a hand, and below the explanations
  after it. The table, buttons and explanations are unchanged.
- It shows the pre-specified primary result (+84.8 bb/100, 95% confidence
  interval [+51.6, +117.9]), bb/100 in plain English, a short interpretation,
  the derived 11.2% (labelled as derived, with its formula), 64,000 simulated
  hands (4 agents × 16,000), the baseline, and four limitations. The secondary
  endpoints are left out.
- `src/hybridpoker_demo/research_results.py` reads every figure from
  `results/phase4/stage4d_final_summary.json`; no result is stored in code.

**Engineering decisions**

- **Integrity.** The file is used only if its SHA-256 (CRLF normalized to LF,
  as the freeze guard hashes it) equals the freeze guard's pinned value; a test
  checks that the two pinned values are identical. The extracted figures must
  also agree with each other (the primary difference equals the difference of
  the two agents' win rates; all agents played 16,000 hands; and so on).
- **Fail closed.** A missing, altered or inconsistent file shows only "Research
  results are unavailable…", with no figures; the reason goes to the developer
  log. The game is unaffected.
- **Derived percentage.** 11.2% = the primary difference ÷ the baseline's
  average win rate (84.76 ÷ 758.49 bb/100). Labelled "derived" and "not a
  separately tested result".
- **Limitation figures** come from the same file: all-in share 23.3% of the
  ML agent's decisions; low-coverage chosen actions in 15.7% of its decisions
  (67.4% of its all-ins), threshold 30 from the frozen `state_coverage` code.
  They match the frozen report's tables, which a test checks.
- The existing screen test "no bb/100 on the screen" now applies to everything
  except the research panel: the demo's own results still never use bb/100.

**Tests added**

- `tests/test_demo_research_panel.py`: the pinned hash equals the freeze
  guard's; the file is never modified; missing, altered and empty files show no
  figures; Windows line endings still verify; inconsistent figures are rejected;
  every figure equals the frozen JSON; the approved figures; agreement with the
  frozen report; baseline and limitation wording; no secondary endpoints.
- `tests/test_demo_app.py`: the panel is collapsed and last on the welcome
  page, during a hand and after it; a failed verification shows the
  unavailable message, no figures, a log entry, and the game still starts.

**Results (Stage 5E-1; recorded from the PR #14 description and the GitHub
check runs, completed on 2026-12-01)**

- Python 3.12.3, pinned requirements, genuine model in place:
  - Full suite: **608 passed, 5 skipped**. The skips are the opt-in
    real-model tests, which were run separately.
  - Genuine-model acceptance tests on `2aafc87`: **5 passed**. Startup 37.9 s;
    AI decisions median 364 ms, p95 433 ms.
- Freeze guard passed. No change under `src/hybridpoker/`, `results/`,
  `models/`, `data/` or `scripts/`.
- Browser check with the genuine model at 1366×768: the table and buttons are
  unchanged (the lowest betting button still ends at 667 px). The panel is
  collapsed below the action history.
- CI (Ubuntu and Windows) passed on `2aafc87`, on `8965f06` (the final wording
  change: each limitation percentage names its denominator), and on the merge
  commit `fedd93d`.
- The genuine-model acceptance tests were not rerun on `8965f06`. That commit
  changes only the panel's wording.

**Known limitations (Stage 5E-1)**

- The panel's figures appear only while the frozen summary file verifies. An
  accidental edit to `results/phase4/` hides them, as designed, and fails the
  freeze guard.

### Next milestone (Phase 5E)

Phase 5E-1 was merged as `fedd93d` (PR #14). GitHub Codespaces then stopped
being dependable for the presentation (monthly storage allowance exhausted),
so presentation readiness continues as Phase 5F: hosting on Streamlit
Community Cloud.

## Phase 5F: Cloud deployment and presentation readiness (completed 2026-12-02)

Goal: the genuine frozen Hybrid ML Agent can be played in a browser from
Streamlit Community Cloud, without Codespaces or a local installation. This is
**deployment only**. The 46 frozen files, the model, the evaluation artifacts,
the tags, the AI's decisions, the gameplay and the explanations are
unchanged. Branch: `claude/bold-brown-jus3bg`. Guide:
`docs/phase5f_cloud_deployment.md`.

### Feasibility assessment (2026-12-01, read-only)

- Deployed unchanged, the app would fail with `ModuleNotFoundError`.
  Community Cloud installs from `requirements.txt` and ignores
  `pyproject.toml` when one exists, so the project itself (`-e .`) would not
  be installed. The root `requirements.txt` is a frozen file.
- Cloud looks for a dependency file next to the entrypoint first. Tested with
  uv and pip: `-r` paths resolve relative to the file, but `.` resolves
  relative to the **working directory** (the repository root for a correct
  install).
- The `phase4-freeze` release asset is public (21,065,585 bytes), and its
  SHA-256 equals the frozen hash. Python's standard-library download took
  1.8 s.
- Local copy of `main` with the genuine model, pinned to **one CPU core**:
  - ready to play after 64.0 s (model load 0.1 s, warm-up 59.9 s);
  - resident memory 314 MB at start and 310–331 MB with 1–5 sessions, below
    Cloud's documented 690 MB minimum.
- Every pinned wheel needs glibc 2.28 or older. Cloud documents Debian 11
  (glibc 2.31).
- Cloud facts (docs read 2026-12-01):
  - apps sleep after 12 hours without traffic, and any viewer can wake them;
  - the Python version is chosen at deployment and cannot be changed later;
  - Cloud overrides `browser.gatherUsageStats` to true;
  - no uptime guarantee is stated.

### Stage 5F-1: implementation and local validation (2026-12-01)

**Completed**

- `app/requirements.txt` (new; used only by Community Cloud): `-r ../requirements.txt`
  and `-e .`, so Cloud installs exactly the frozen pins and the project, the
  same as the local install command.
- `src/hybridpoker_demo/model_download.py` (new): an opt-in download of the
  frozen model from the `phase4-freeze` release.
- `src/hybridpoker_demo/resources.py`: the download happens only if the file
  is missing **and** `HYBRIDPOKER_MODEL_DOWNLOAD = "1"` is set (environment or
  Streamlit secrets). Then the unchanged frozen loader checks the SHA-256
  again before deserializing.
- `.streamlit/config.toml`: a comment corrected. Community Cloud sends usage
  statistics despite `gatherUsageStats = false`. The setting itself is
  unchanged. Matching notes were added to the README and the local checklist.
- `docs/phase5f_cloud_deployment.md` (new): deployment, automatic updates,
  sleep, limits, reboot and recovery, rollback, the local backup, and a
  presentation-day checklist.

**Engineering decisions**

- **Off by default.** Local installations have no such setting, so they never
  connect to the network. A test blocks all socket connections and confirms
  that none is attempted.
- **Verify before installing, and again before loading.**
  - The file is streamed into a temporary file in the same folder and hashed
    on the way in.
  - It is moved into place with one atomic `os.replace`, only if the size and
    SHA-256 equal the frozen values.
  - The expected hash is imported from the frozen code, not retyped, and
    GitHub's reported digest is not trusted.
  - A `.joblib` file can run code when it is loaded, so nothing is ever
    deserialized before verification.
- **Bounded.** A 30 s timeout per read. The download stops as soon as it
  exceeds the frozen size. Up to 3 attempts for network errors, 2 s apart. A
  wrong hash is never retried. Redirects must stay on HTTPS.
- **One download at a time.** A lock makes concurrent sessions wait for the
  first download. `st.cache_resource` already shares the loaded model between
  sessions.
- **An existing file is never replaced.** A corrupted local file is refused
  by the loader, exactly as before.
- **No fallback.** A failed download shows the existing "model file is
  missing" page. A rejected one shows "does not match the frozen SHA-256".
  In both cases no agent is created, and the reasons go to the log.
- Speculative configuration changes were **not** made. In particular,
  `server.address = "localhost"` stays until a Cloud trial shows whether it
  matters.

**Tests added**

- `tests/test_demo_model_download.py` (24 tests; fake network):
  - the fixed source and the frozen hash;
  - the Cloud dependency file adds nothing but the frozen pins and the
    project;
  - verified install with no temporary file left behind;
  - a wrong hash is rejected and not retried;
  - an oversized download stops early;
  - wrong length, truncated, malformed-header and non-HTTPS responses;
  - retry then success, and giving up after the attempt limit;
  - an existing file is never overwritten;
  - 8 concurrent threads produce exactly one download;
  - the opt-in setting (environment and secrets);
  - offline by default (sockets blocked);
  - failed and tampered downloads are never deserialized;
  - an existing corrupted model is rejected, not replaced;
  - 6 concurrent loader starts share one download;
  - an opt-in real-asset test (`HYBRIDPOKER_NETWORK=1`).
- `tests/test_demo_app.py` (3 AppTests):
  - a Cloud start downloads once for two browser sessions, and those sessions
    stay isolated (separate games, agents and trackers; one shared model);
  - a failed download stops with no fallback and no internal details on
    screen;
  - a tampered download is refused with no fallback.

**Local results (Python 3.12.3, pinned requirements)**

- Full suite without the model file (as in CI): **632 passed, 9 skipped**.
- The repository's environment was installed through `app/requirements.txt`
  itself, with uv from the repository root.
- Real download through the app: `streamlit run` with
  `HYBRIDPOKER_MODEL_DOWNLOAD=1` and no model file downloaded the release
  asset **once** while 5 sessions loaded at the same time. It took 1.5 s on
  the first attempt, and the installed file matched `5d4c8235…7b31`.
- **Decision parity with `main`** (browser test, Playwright):
  - 5 rehearsal seeds (1, 7, 42, 2026, 918273645), 4 hands each, always
    Check/Call: 20 hands and 50 AI decisions.
  - The feature-branch app (downloaded model, all 5 sessions **at the same
    time**) and an unchanged copy of `main` (same model, sessions one after
    another) showed **identical** tables, action histories, explanations, EV
    tables, model predictions, results and profiles.
  - Seed 1's first hand is the preflop all-in with the low-coverage warning
    recorded in the Stage 5E-0 verification.
- Hidden cards: in 56 checks, one at every human turn, the AI seat showed
  exactly 2 face-down cards and none of the AI's actual cards (computed from
  the seeds) appeared in the table.
- Protected paths (`src/hybridpoker/`, `results/`, `data/`, `scripts/`,
  `requirements.txt`, `pyproject.toml`): no difference from `main`.
- Full suite with the genuine model in place and every opt-in test enabled
  (`HYBRIDPOKER_REAL_MODEL=1`, `HYBRIDPOKER_NETWORK=1`): **641 passed, 0
  skipped**.
  - The real release asset downloaded and verified in 1.7 s.
  - Genuine-model acceptance tests (rerun to record their output), 5 passed:
    - app startup 56.7 s (target < 90 s);
    - app, 4 hands: 10 AI decisions, median 511 ms, p95 711 ms;
    - seed 1201: 19 decisions, median 324 ms, p95 554 ms;
    - seed 1202: 20 decisions, median 439 ms, p95 532 ms;
    - pinned preflop shove: all-in EV +12.79.
- Final run on the committed tree without the model file, as in CI: **632
  passed, 9 skipped, 3 warnings**. The warnings are the existing `fork()`
  DeprecationWarning from `tests/test_phase4_final.py`, not from Phase 5F.

**Known limitations (Stage 5F-1)**

- Everything above was measured locally. **Nothing has been measured on
  Community Cloud yet.** Cloud figures are added only after the trial
  deployment.
- Two things are undocumented by Cloud, and only the trial deployment will
  show them:
  - whether Cloud installs from the repository root (which `-e .` needs);
  - whether it overrides `server.address = "localhost"`.
- The local parity test runs the app twice on the same machine. Whether Cloud
  makes the same decisions is checked separately on the trial deployment.
- After a hash check, the frozen loader opens the file a second time to
  deserialize it. This is a theoretical gap: only a process already running on
  the server could swap the file in between.

### Next milestone (Phase 5F)

1. The owner deploys the feature branch on Community Cloud (Python 3.12,
   secret `HYBRIDPOKER_MODEL_DOWNLOAD = "1"`).
2. Validate on the actual deployment:
   - dependency installation;
   - model download and SHA-256 check;
   - cold start, warm-up and decision latency;
   - complete hands and concurrent sessions;
   - hidden cards and explanations;
   - decision parity with the local frozen model on the same 5 seeds.
3. Record the Cloud results here, then review and merge the PR. Deploy from
   `main` afterwards.

### Stage 5F-2: Community Cloud trial deployment and validation (2026-12-02)

The owner deployed branch `claude/bold-brown-jus3bg` (commit `ddceaa1`) as
`https://hybridpoker-trial.streamlit.app/`, with Python 3.12 and the secret
`HYBRIDPOKER_MODEL_DOWNLOAD = "1"`. All figures below were **measured on that
deployment**, unless they are labelled local or estimate. The
measurements were taken with `tools/browser_validation/`; its README covers
its source, dependencies and how to run it.

**Deployment (from the owner's Cloud log)**

- **Dependencies:** installed from `app/requirements.txt` with uv, including
  `hybridpoker @ file:///mount/src/poker-bot`. That confirms the editable
  install from the repository root. All 51 pinned packages were installed.
- **Python:** 3.12.16.
- **Deviation: pyarrow 24.0.0 instead of 26.0.1.** After our install, Cloud
  replaced the pinned version, citing a known segfault (apache/arrow#50471). It
  also upgraded certifi (to 2026.11.20) and pip. These are platform actions,
  not our configuration.
- **Model:** `model downloaded and SHA-256 verified in 0.8 s (attempt 1)`.
  The sidebar reported "SHA-256 verified" and "Model load 0.9 s · warm-up
  73.0 s".
- **Build:** cloning to server start took 16 s (13:10:57 → 13:11:13).
- `server.address = "localhost"` caused no problem: Cloud runs the server on
  `localhost:8501` behind its own proxy. No configuration change was needed.

**Decision parity, explanations, complete hands, hidden cards**

Three browser runs, each covering 5 rehearsal seeds (1, 7, 42, 2026,
918273645), with 4 complete hands per seed and the human always playing
Check/Call:
- local reference: unchanged `main` (`fedd93d`) with the genuine model, run
  locally with sessions one after another;
- Cloud, sessions one after another;
- Cloud, all **5 sessions at the same time**.

| Seed | Fingerprint of the recorded play (identical in all three runs) |
|---|---|
| 1 | `88be668ef4100a57cdbd6c5e8d4273473de6dfc28834b99ca11cef8d7c931567` |
| 7 | `18f2bb408e1a202c64cd073c9fe0c14911cf695e528885c890b81cdcdbb4ba24` |
| 42 | `93d44e486b28066f0a7a21a097299889529e865565c5e3035859296db64296b0` |
| 2026 | `6a741df07e94f8a79d486a03527685f3c823c271a00298e046463133953c8b72` |
| 918273645 | `48c74664dc476804671a9e558d4ecc954b05b6d8414c85791a8918d41d41c8ac` |

- Each run covers 20 complete hands and 50 AI decisions. The recorded tables,
  action histories, explanations, EV tables, model predictions, results and
  opponent profiles were **identical** across all three runs.
- Seed 1's first hand is the preflop all-in with the low-coverage warning
  (EV +12.8 chips), as in the Stage 5E-0 genuine-model verification.
- **Hidden cards:** in 56 checks per run (168 in total), one at every human
  turn, the AI seat showed exactly 2 face-down cards. Neither of the AI's real
  cards (computed from the seeds) appeared in the table, so there were 0
  violations.
- **Session isolation:**
  - The concurrent run gave the same play as the sequential runs, so no
    session's play was affected by the others.
  - All sessions reported the same server start (warm-up 73.0 s). That means
    they shared one loaded model, with no restart and no second download.
  - The owner's log shows a single download line.

**pyarrow 24.0.0 (local check of Cloud's substitution)**

- pandas 3.1.1 stores strings as `ArrowStringArray`, so pyarrow is indirectly
  part of the feature pipeline.
- Locally, in an environment identical except for pyarrow 24.0.0, with the
  genuine model and every opt-in test: **641 passed**.
  - Acceptance tests: startup 44.0 s; AI decisions p95 336–590 ms.
  - The pinned preflop shove is unchanged (all-in EV +12.79).
- Together with the identical Cloud play, there is no evidence that the
  substitution changes any decision. The evidence covers the validated seeds
  and tests, not every possible state.

**Performance on Community Cloud (measured)**

| Measurement | Result |
|---|---|
| AI decision time, one session at a time (server-reported, 50 decisions) | median 0.73 s, p95 0.84 s, max 0.90 s |
| AI decision time, 5 sessions at once (server-reported, 50 decisions) | median 1.25 s, p95 2.51 s, max 2.99 s |
| Click to next state, browser, one session (56 clicks) | median 1.43 s, p95 1.75 s, max 1.88 s |
| Click to next state, browser, 5 sessions at once (56 clicks) | median 1.57 s, p95 3.99 s, max 4.39 s |
| Page ready, app already warm | 10.9–14.3 s |
| Model download and verification, load, warm-up | 0.8 s; 0.9 s (including the download); 73.0 s |

For comparison, the local reference (4 cores, sessions one after another):
AI decisions median 0.42 s, p95 0.56 s, and warm-up 44.6 s.

**Not measured, or not measurable**

- **A true cold start** (after a reboot or after sleep) was not timed,
  because the app was already warm when validation began. **Estimate:** about
  75 s until the page is playable (0.9 s load including download, plus 73.0 s
  warm-up, plus page load). The owner could reboot the app to measure it.
- **Waking from sleep** needs 12 hours without traffic, so it was not tested.
- **Memory use** on Cloud is not visible to the app owner or the browser.
  Locally it was 310–331 MB.
- The browser's click-to-next-state includes the network between this
  container and Cloud, so it may differ in a classroom.

**Validation tool (new; not a project dependency)**

- `tools/browser_validation/`:
  - `validate.js` plays the scenarios with Playwright;
  - `ai_cards.py` writes the hidden-card reference;
  - `compare.py` reports parity, per-seed fingerprints and timings;
  - `package.json` and `package-lock.json` pin Playwright 1.63.0 for this
    folder only;
  - the README has the run instructions.
- Node and Playwright are not in `requirements.txt` or `pyproject.toml`, and
  the app, CI and pytest do not use them.
- A clean `npm ci` from the lockfile was tested, followed by a run against
  the Cloud app.
- `tests/test_browser_validation_tool.py` (4 tests):
  - the hidden-card reference equals the AI seat of each dealt hand;
  - `compare.py` passes identical play and fails on a different decision or a
    leaked card.

**Tests (Stage 5F-2, local, Python 3.12.3, final tree without the model file, as in CI)**

- Full suite: **636 passed, 9 skipped, 3 warnings**: the 632 earlier tests
  plus the 4 new tool tests. The warnings are the existing `fork()`
  DeprecationWarning in `tests/test_phase4_final.py`.
- The freeze guard passed. No difference from `main` under
  `src/hybridpoker/`, `results/`, `data/`, `scripts/`, `requirements.txt` or
  `pyproject.toml`.

**Known limitations (Stage 5F-2)**

- Parity covers 5 seeds × 4 hands with one human policy (always Check/Call).
  Other actions are covered by the AppTests, not on Cloud.
- With 5 people playing at once, the 95th percentile of AI decision time
  (2.51 s) exceeds the project's 2 s target. With one player it is 0.84 s.
- Community Cloud may change its limits, its Python patch version or its
  package substitutions without notice. Rerun the validation before the
  presentation.

### Next milestone (Phase 5F)

1. Owner review of PR #15, then merge after explicit approval.
2. After merging: deploy from `main` (Python 3.12, the same secret). Delete
   the trial app, or keep it until the `main` app is validated. Rerun
   `tools/browser_validation` against the `main` app.
3. Presentation readiness (`docs/phase5f_cloud_deployment.md`):
   - check from the university network;
   - prepare the local offline backup;
   - pre-warm the app on the day;
   - push nothing to `main` from December 6 to 9.

### Stage 5F-3: production deployment and final acceptance (2026-12-02)

**Merge**

- Before merging PR #15, the following were confirmed:
  - no conflicts, and `main` unchanged since the branch;
  - all 4 CI checks passed on head `af254c7`;
  - the freeze guard and research-panel tests passed (23);
  - `check_manifest` reported 0 problems across the 46 frozen files;
  - the model hash and the release asset digest were unchanged;
  - `phase4-freeze` still points to `d50af2b`;
  - no difference under the protected paths.
- Merged as **`f9d9b6c`**. CI on `main` passed on Ubuntu and Windows.

**Production deployment**

- **https://hybridpoker-ai.streamlit.app/**: branch `main`, commit
  `f9d9b6c`, Python 3.12.16, secret `HYBRIDPOKER_MODEL_DOWNLOAD = "1"`.
- **Provisioning delay (operational limitation; cause not confirmed).**
  - The first production deployment stayed at infrastructure provisioning:
    its log stopped before cloning. One reboot and one delete-and-recreate
    did not help.
  - At the same time, the trial app built normally from an identical file
    tree (`main` and the trial branch were both `f9d9b6c`, tree `34f727c`).
  - The production app later started normally. streamlitstatus.com reported
    no incident.
  - No root cause is claimed. The deployment guide records how to respond.
- The trial app was deleted by the owner after production was running.
- **Log (owner):**
  - clone to server start in 26 s (14:42:28 → 14:42:54);
  - all 51 pins installed from `app/requirements.txt`, including
    `hybridpoker` from the repository;
  - `model downloaded and SHA-256 verified in 0.8 s (attempt 1)`.
- **Substitutions:** the same as on the trial (pyarrow 26.0.1 → 24.0.0,
  certifi 2026.11.20, pip 26.3, rich). There were no new ones.

**Production acceptance (measured on production with
`tools/browser_validation/`)**

- **Decision and explanation parity:** three runs of 5 rehearsal seeds × 4
  complete hands (20 hands and 50 AI decisions each):
  - one session at a time;
  - all 5 sessions at once;
  - one session at a time again, after the reboot below, in a fresh
    container with a fresh model download.

  Every run is **identical** to the local `main` reference, and every seed's
  fingerprint equals the Stage 5F-2 value.
- **Hidden cards:** 168 checks across the three runs, 0 violations.
- **Session isolation:** the concurrent run gave the same play as the
  sequential runs, and all sessions shared one server start.
- **Latency** (server-reported AI decision time, 50 decisions each):
  - one session: median 0.84 s, p95 1.02 s, max 1.09 s;
  - after the reboot: median 0.88 s, p95 1.27 s;
  - 5 sessions at once: median 1.44 s, **p95 3.33 s**, max 3.54 s. This is
    an accepted hosting limitation (the trial measured 2.51 s).
- **Controlled cold start:** the owner rebooted from the app list, and
  `cold_start.js` was the first visitor. It was not flagged as already warm.
  - server down 34 s (15:05:44 → 15:06:19 UTC);
  - first visit to playable 147.9 s;
  - **reboot to playable 182 s (about 3 minutes)**;
  - the sidebar: model load including the download 1.4 s, warm-up 129.2 s.
  - The Stage 5F-2 estimate of about 75 s was too low. Warm-up varied from
    73 s to 129 s across Cloud starts of identical code.
- **Still not measured:** waking from sleep (needs 12 hours without
  traffic); memory use on Cloud (not exposed).

**Offline backup (verified in this container, 2026-12-02)**

- The model was downloaded with `curl` from the release URL. The documented
  `gh release download` could not be checked here, because this environment
  blocks GitHub's GraphQL API. The guide therefore gives `curl` and the
  browser instead.
- `restore_phase4_model.py --from` verified it into a clean copy of `main`.
- In a network namespace with **no network interfaces**, the 5 genuine-model
  acceptance tests passed: startup 40.4 s, AI decisions p95 393–495 ms, and
  the pinned shove EV +12.79.

**Tool changes (no application code changed)**

- `validate.js` now waits for the sidebar caption before reading it; one run
  had recorded `None`.
- `compare.py` no longer crashes on a missing server timing. Parity results
  were unaffected, and a regression test was added (5 tool tests).
- `cold_start.js` (new) is the reboot watcher used above.

**Documentation**

- `docs/phase5f_cloud_deployment.md`:
  - the production section;
  - measured trial and production columns, and the measured cold start;
  - the provisioning delay;
  - the verified backup commands;
  - the release freeze;
  - the final presentation-day checklist.
- README: the production URL.
- `phase5_demo_checklist.md`: where to download the model.

### Phase 5F summary: what kind of evidence each figure is

| Kind | Where | Examples |
|---|---|---|
| **Simulated research results** (the research question) | `results/phase4/` (frozen) | +84.8 bb/100 versus the statistical baseline, 95% CI [+51.6, +117.9], over 64,000 simulated hands. Unchanged by Phase 5F |
| **Local measurements** (this container or a disposable copy) | Stages 5F-1, 5F-2, 5F-3 | Test suites; feasibility at 1 core (64.0 s to playable, 310–331 MB); offline acceptance (startup 40.4 s) |
| **Production measurements** (Community Cloud) | Stages 5F-2 (trial) and 5F-3 (production) | Parity on 5 seeds; hidden-card checks on Cloud: 112 (trial, 2 runs) and 168 (production, 3 runs), 0 violations; decision p95 1.02 s (1 session) and 3.33 s (5 sessions); cold start 182 s |

### Known limitations at the end of Phase 5F

- The parity evidence covers 5 seeds × 4 hands with one human policy (always
  Check/Call). Other actions are covered by the AppTests.
- Community Cloud substitutes pyarrow 24.0.0. There is no evidence of any
  effect on decisions within the tested seeds and tests.
- With 5 simultaneous players, the 95th percentile of AI decision time is
  3.33 s, over the 2 s target (accepted).
- A cold start takes about 3 minutes. Waking from sleep and memory use are
  not measured.
- There is no uptime guarantee. The provisioning delay was seen once, with
  no known cause.
- Community Cloud sends Streamlit's usage statistics (local runs do not).

### Presentation release freeze (from 2026-12-02)

- The accepted state is `main` at `f9d9b6c`, deployed at
  https://hybridpoker-ai.streamlit.app/. This documentation PR is the only
  planned change.
- Until after the presentation (December 7–9), only fixes for critical bugs
  that would stop the demonstration are considered. Each needs owner
  approval, a pull request, the full suite and CI, and the browser validation
  rerun.
- No pushes to `main` from December 6 to 9.
- The tag `presentation-2026-12` is created only after owner approval, on
  the merge commit of this documentation PR.
- The presentation-day checklist is in `docs/phase5f_cloud_deployment.md`.

### Next milestone

The presentation (December 7–9, 2026): follow the final checklist. After the
presentation, the freeze ends. Future work toward 6-max No-Limit Hold'em
starts from the tagged state.

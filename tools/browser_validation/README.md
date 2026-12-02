# Browser validation (Phase 5F)

This tool plays the **running** HybridPoker demo in a real browser and checks
four things:

- **Decision parity.** Two deployments (for example, Streamlit Community Cloud
  and a local copy) make exactly the same decisions and explanations on fixed
  rehearsal seeds.
- **Hidden cards.** The AI's cards never appear on the table during a hand.
- **Session isolation.** Optionally, all sessions play at the same time, each
  in its own independent browser session.
- **Timings.** The AI decision times the app reports from the server, and the
  click-to-next-state time seen by the browser.

It is a validation tool only. The app, its tests and CI do not use it, and its
Node and Playwright dependencies are **not** project dependencies. They live
only in this folder's `package.json` and `package-lock.json`.

## Files

| File | Role |
|---|---|
| `validate.js` | Plays the scenarios in Chromium (Playwright) and writes a JSON record |
| `ai_cards.py` | Writes the hidden-card reference: the AI's cards for each seed and hand, computed exactly as the demo deals them |
| `cold_start.js` | Measures a true cold start: polls Cloud's health endpoint, detects a reboot, then opens the app as the first visitor and times it until playable |
| `compare.py` | Compares two records. Exit code 0 only if every seed's play is identical and there are no hidden-card violations. Prints a per-seed fingerprint and timing statistics |
| `package.json`, `package-lock.json` | Pin Playwright 1.63.0 for this tool |

## What a run does

For each seed (default: 1, 7, 42, 2026 and 918273645), the tool opens a
**fresh browser context**, which is a new, independent Streamlit session. It
then:

1. Starts a match with that rehearsal seed.
2. Plays 4 hands, always clicking **Check/Call**.
3. At every human turn, checks the AI seat: it must show exactly 2 face-down
   cards, and neither of the AI's actual cards may appear anywhere in the
   table.
4. After each hand, waits until the whole page is drawn: the research panel is
   last, nothing is stale or running, and the page is unchanged for 3 s.
5. Records the table, the action history, the explanations, the EV and
   prediction tables, the result and the opponent profile, with decision
   times masked.

A stale-click or error notice stops the run, because it would make the
comparison meaningless.

## Requirements

- Python 3.12 with the project installed:
  `python -m pip install -r requirements.txt -e .`
- Node.js 18 or newer.
- The genuine frozen model, if you run a local reference (see
  `docs/phase5_demo_checklist.md`, step 2).

## Running it

All commands run from the repository root. Install the tool's dependencies
once:

```bash
npm ci --prefix tools/browser_validation
```

```bash
cd tools/browser_validation && npx playwright install chromium && cd ../..
```

Write the hidden-card reference:

```bash
python tools/browser_validation/ai_cards.py --out tools/browser_validation/out/ai_cards.json
```

Start a **local reference** app with the genuine model, in a second terminal:

```bash
streamlit run app/streamlit_app.py
```

Record the reference, sessions one after another:

```bash
node tools/browser_validation/validate.js http://localhost:8501 tools/browser_validation/out/local_reference.json
```

Record the deployment, first one session at a time, then all at once:

```bash
node tools/browser_validation/validate.js https://hybridpoker-trial.streamlit.app/ tools/browser_validation/out/cloud_sequential.json
```

```bash
node tools/browser_validation/validate.js https://hybridpoker-trial.streamlit.app/ tools/browser_validation/out/cloud_concurrent.json --concurrent
```

Compare each deployment record with the reference:

```bash
python tools/browser_validation/compare.py tools/browser_validation/out/local_reference.json tools/browser_validation/out/cloud_sequential.json
```

```bash
python tools/browser_validation/compare.py tools/browser_validation/out/local_reference.json tools/browser_validation/out/cloud_concurrent.json
```

Run outputs go to `out/`, which git ignores. In a network that requires an
HTTPS proxy, `validate.js` uses `HTTPS_PROXY` for remote URLs. Elsewhere it
connects directly.

## Measuring a cold start

Start the watcher **before** the owner reboots the app. The owner reboots
from the app list at share.streamlit.io (**⋮ → Reboot**) and then must
**not** open the app page:

```bash
NODE_USE_ENV_PROXY=1 node tools/browser_validation/cold_start.js https://hybridpoker-ai.streamlit.app/ tools/browser_validation/out/cold_start.json 120
```

- The health endpoint opens no Streamlit session, so polling does not load
  the model.
- When the server comes back, the watcher becomes the first visitor and
  records:
  - how long the server was down;
  - the time from the first visit to playable;
  - the server's model-load and warm-up times.
- A run that was playable in under 20 s is flagged as probably already warm.
- `NODE_USE_ENV_PROXY=1` is needed only behind an HTTPS proxy, because
  Node's `fetch` ignores `HTTPS_PROXY` otherwise.

## Reading the results

- `PARITY: IDENTICAL, no hidden-card violations` means every seed's recorded
  play matched exactly.
- The per-seed fingerprints can be checked against those in
  `docs/progress.md` (Stages 5F-2 and 5F-3). They are valid for the default seeds and
  hands, the Check/Call policy, and this version of the screen text.
- Server-reported AI decision time is measured by the app itself, so it does
  not include network delay. Click-to-next-state also includes the network
  and the browser.
- A **warm** app shows the server's start-up timings in the sidebar
  ("Model load … · warm-up …"). A run does not measure a cold start unless
  the app was just started.

## Limitations

- One fixed human policy (always Check/Call). Other actions are covered by the
  app's AppTests, not by this tool.
- The tool reads the rendered page. A change to the page's wording changes the
  fingerprints, but not the parity test, because both sides are recorded with
  the same code.
- Memory use on Community Cloud cannot be measured from a browser.

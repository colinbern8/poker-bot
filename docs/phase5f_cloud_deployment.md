# Phase 5F: Streamlit Community Cloud Deployment

This guide covers hosting the demonstration on **Streamlit Community Cloud**, so
it can be played in a browser without GitHub Codespaces or a local Python
installation. The research code, the frozen model, the gameplay and the
explanations are exactly the ones used locally. Only the way the app is
started differs.

The **local offline installation** in
[`phase5_demo_checklist.md`](phase5_demo_checklist.md) remains the backup.
Prepare it as well (see [Local offline backup](#local-offline-backup)).

## How it works

| Step | What happens on Community Cloud |
|---|---|
| Install | Cloud reads `app/requirements.txt`, because a dependency file next to the entrypoint takes precedence over the one at the repository root. That file only includes the frozen pins (`-r ../requirements.txt`) and installs this project (`-e .`). It is the same as the local command `python -m pip install -r requirements.txt -e .`. |
| Model | The model is not in git. On the first page view after each start, the app downloads it **once** from the `phase4-freeze` release, then checks its size and SHA-256 against the frozen values. Only then is it moved into place. The loader checks the SHA-256 a second time before deserializing it. See `src/hybridpoker_demo/model_download.py`. |
| Opt-in | The download happens only if the Cloud secret `HYBRIDPOKER_MODEL_DOWNLOAD = "1"` is set **and** the file is missing. Local installations have no such setting, so they never download anything. |
| Failure | A failed or rejected download shows the usual "model file is missing" or "does not match the frozen SHA-256" page. No game can start, and no other agent is used. Each failed attempt is written to the app log. |
| Warm-up | As locally, the equity tables are warmed once per server start. This is the slowest part of a cold start. |

Nothing else changes. Hidden cards, per-session state, the explanation panel
and the research panel behave exactly as locally.

## Initial deployment (owner only, in the browser)

These steps need the repository owner's GitHub account. They cannot be done
from code.

1. Open **https://share.streamlit.io** and choose **Continue with GitHub**.
   Sign in as the owner of `colinbern8/poker-bot` and authorize Streamlit.
2. Click **Create app**, then choose to deploy an app **from GitHub**.
3. Fill in:
   - **Repository:** `colinbern8/poker-bot`
   - **Branch:** the branch to deploy (the Phase 5F feature branch for the trial, `main` afterwards)
   - **Main file path:** `app/streamlit_app.py`
   - **App URL:** choose a subdomain (6–63 characters), for example `hybridpoker-demo`
4. Open **Advanced settings**:
   - **Python version: 3.12.** This is required, because the project supports
     only 3.12, and the version **cannot be changed after deployment**.
   - **Secrets:** paste exactly this one line:
     ```toml
     HYBRIDPOKER_MODEL_DOWNLOAD = "1"
     ```
     It is not a secret, but the Secrets box is Community Cloud's only way to
     set a value for the app.
5. Click **Save**, then **Deploy**. The first build installs the pinned
   dependencies. Then open the app URL. The spinner stays up while the model
   downloads and the warm-up runs.
6. Check the sidebar: it shows **"SHA-256 verified"** and the model load and
   warm-up times.

The repository is public, so the app is public. Anyone with the link can play.

## Automatic updates after a push

- Every push to the deployed branch updates the running app within moments.
  Open sessions may restart, which **ends the current match** for players.
- A change to a dependency file triggers a **full redeploy**: a new install,
  download and warm-up.
- Cloud processes at most five updates from GitHub per minute.
- **Rule for December 6–9: do not merge or push to the deployed branch.** If a
  fix is unavoidable, reboot the app afterwards and wait for the warm-up
  before presenting.

## Sleep and cold starts

- An app with **no traffic for 12 hours goes to sleep**. Anyone who opens the
  link sees a "Yes, get this app back up!" button. Waking the app restarts it,
  which means a full cold start: install if needed, then download and warm-up.
- The app's files are copied from GitHub at each start. The downloaded model
  is not kept between restarts (this is assumed, because Cloud does not
  document persistence), so each cold start downloads it again.
- Once warm, the model and equity tables stay in memory for every visitor
  until the next restart.

| Measurement | Local, 1 CPU core (feasibility test, 2026-12-01) | Community Cloud trial (measured 2026-12-02) |
|---|---|---|
| Build: clone and install dependencies | about 46 s (pip install) | **16 s** (log 13:10:57 → server up 13:11:13) |
| Model download and SHA-256 check | 1.8 s | **0.8 s** (app log) |
| Model load, including the download | 0.1 s (no download) | **0.9 s** (sidebar) |
| Warm-up | 59.9 s | **73.0 s** (sidebar) |
| Page ready to play, cold start | 64.0 s | *not measured directly*. **Estimate:** about 75 s (0.9 s + 73.0 s, plus page load) |
| Page ready, app already warm | — | **10.9–14.3 s** (browser, including Cloud's page frame) |
| AI decision time, one session at a time | — | **median 0.73 s, p95 0.84 s, max 0.90 s** (50 decisions, server-reported) |
| AI decision time, 5 sessions at once | — | **median 1.25 s, p95 2.51 s, max 2.99 s** (50 decisions, server-reported) |
| Click to next state (browser), one session | — | **median 1.43 s, p95 1.75 s** |
| Memory (resident) | 314 MB at start, 310–331 MB with 1–5 sessions | *not measurable*: Community Cloud does not show it |

Local figures are from a disposable copy of `main` with the genuine model,
pinned to one CPU core. The Cloud figures were measured on the trial
deployment of the Phase 5F branch with `tools/browser_validation/`. A true
cold start (after a reboot or after sleep) was not timed; the estimate adds
its measured parts.

**For the presentation:** with one player, AI moves on Cloud took under 1 s.
With 5 people playing at once, the 95th percentile rose to 2.5 s, above the
project's 2 s target. If the audience plays along, expect slower moves.

## What Community Cloud did differently (observed in the trial)

- **Python 3.12.16** (local: 3.12.3).
- **pyarrow 24.0.0 instead of the pinned 26.0.1.** After installing our pins,
  Cloud replaced pyarrow, citing a known segfault (apache/arrow#50471).
  - pandas 3 uses pyarrow for its string columns, so this was checked
    directly. The genuine-model suite and acceptance tests pass locally under
    pyarrow 24.0.0.
  - The Cloud app's decisions are identical to local `main` on every
    validated seed.
- **certifi 2026.11.20** (pinned: 2026.10.23), and newer pip. These are
  platform updates and do not affect the app's decisions.
- A warning that several dependency files exist. Cloud used
  `app/requirements.txt` as intended.
- `server.address = "localhost"` is harmless. Cloud runs the server on
  `localhost:8501` behind its own proxy, so no configuration change was
  needed.

## Known resource limits

Community Cloud states that its limits "may change at any time without
notice". As documented in February 2024:

- CPU: 0.078 to 2 cores, shared between apps. Warm-up and AI decisions can be
  slower than locally, and the speed can vary from minute to minute.
- Memory: 690 MB to 2.7 GB. The app used about 310–330 MB locally.
- There is no uptime guarantee. Apps are hosted in the United States, and
  service status is at https://www.streamlitstatus.com.
- Cloud **overrides `browser.gatherUsageStats` to true**. A Cloud deployment
  therefore sends Streamlit's usage statistics; a local run does not. Cloud
  also turns off XSRF protection for apps.
- The app's log (including the model download attempts and incident
  reference codes) is under **Manage app** in the lower-right corner of the
  app page, visible to the owner.

## Reboot and recovery

| Problem | What to do |
|---|---|
| App asleep | Click **"Yes, get this app back up!"**, then wait for the cold start (spinner) |
| "Model file is missing" page on Cloud | Open **Manage app → logs** and look for `model download attempt … failed`. If GitHub is unreachable, wait and **Reboot**. Check that the secret `HYBRIDPOKER_MODEL_DOWNLOAD = "1"` is set (app **Settings → Secrets**) |
| "Does not match the frozen SHA-256" page | Do not work around it: the downloaded file was not the frozen model. Check that the `phase4-freeze` release asset is unchanged, then **Reboot**. Use the local backup for the presentation |
| App slow or stuck | **Manage app → ⋮ → Reboot app**. This clears memory and restarts the app, interrupting anyone playing, and takes a few minutes plus the warm-up |
| "Something went wrong (reference XXXXXX)" | The game is unchanged: click again or start a new match. The reference code is in the Cloud log |
| Cloud down, or the classroom network blocks it | Switch to the local backup |

## Rollback

Community Cloud keeps no version history of its own. **GitHub is the source
of truth**, so a rollback is a Git change:

1. Revert the faulty commit on the deployed branch with a normal pull request
   (`git revert <commit>`). The merge updates the app automatically.
2. If a dependency file changed, also **Reboot** the app after the revert.
3. If the deployment itself is broken (for example, a wrong Python version),
   **delete** the app in the Cloud dashboard and deploy again. The same
   subdomain becomes free immediately, but the secret must be pasted again.
4. Removing the Phase 5F change entirely is safe. The local workflow does not
   depend on it, and without the secret the code is never used.

## Local offline backup

Always prepare the local installation, whatever the state of Cloud:

1. Follow [`phase5_demo_checklist.md`](phase5_demo_checklist.md) steps 1–5 on
   the presentation laptop: install, restore the model, run the tests, launch,
   and test offline.
2. The model file can be fetched once while online. The restore script
   checks its SHA-256 before copying it into place:
   ```bash
   gh release download phase4-freeze --repo colinbern8/poker-bot --pattern random_forest_logloss_B.joblib --dir ~/Downloads
   ```
   ```bash
   python scripts/restore_phase4_model.py --from ~/Downloads/random_forest_logloss_B.joblib
   ```
   Without `gh`, download the asset in a browser from the repository's
   **Releases → Phase 4 freeze** page. Keep a copy on a USB stick.
3. The local app never downloads anything and needs no network.

## Presentation-day checklist (Community Cloud)

At least two days before (by December 5):

- [ ] The app is deployed from `main` with Python 3.12, and the sidebar shows
      "SHA-256 verified".
- [ ] Open the app **from the university network** (on a classroom computer
      if possible) and play a complete hand. A firewall may block
      `*.streamlit.app` or WebSockets.
- [ ] Play rehearsal seed `1` and check that the AI makes the same preflop
      all-in, with the same explanation and low-coverage warning, as in the
      Stage 5E-0 genuine-model verification (`docs/progress.md`).
- [ ] The local backup laptop is prepared and tested offline.
- [ ] A screen recording of the rehearsed hands exists (last-resort fallback).

On the day:

- [ ] **60 minutes before:** open the app URL. If it is asleep, wake it. Wait
      for the welcome page and the sidebar's "SHA-256 verified".
- [ ] Play one hand to confirm the AI responds, then start a new match.
- [ ] Start the local backup app on the laptop and leave it running.
- [ ] Nothing is merged or pushed to `main` from December 6 to 9.
- [ ] If the Cloud page is not ready **10 minutes before**, present with the
      local backup.

# Phase 5F: Streamlit Community Cloud Deployment

This guide covers hosting the demonstration on **Streamlit Community Cloud**, so
it can be played in a browser without GitHub Codespaces or a local Python
installation. The research code, the frozen model, the gameplay and the
explanations are exactly the ones used locally. Only the way the app is
started differs.

The **local offline installation** in
[`phase5_demo_checklist.md`](phase5_demo_checklist.md) remains the backup.
Prepare it as well (see [Local offline backup](#local-offline-backup)).

## Production deployment (accepted 2026-12-02)

| | |
|---|---|
| **URL** | **https://hybridpoker-ai.streamlit.app/** |
| Branch and entrypoint | `main`, `app/streamlit_app.py` |
| Deployed commit | `f9d9b6c` (merge of PR #15) |
| Python | 3.12.16 (selected: 3.12) |
| Secret | `HYBRIDPOKER_MODEL_DOWNLOAD = "1"` |
| Model | Downloaded from the `phase4-freeze` release and SHA-256 verified (`5d4c8235…7b31`) at every start |
| Acceptance | Decisions and explanations identical to local `main` on 5 rehearsal seeds, in 3 runs: one session at a time, 5 sessions at once, and after a reboot. 168 hidden-card checks, 0 violations. Details in `docs/progress.md`, Stage 5F-3 |
| Status | **Presentation release freeze** (see below) |

The trial app (`hybridpoker-trial`) was deleted after production was
running. Its results remain recorded in `docs/progress.md` (Stage 5F-2).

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
   - **Branch:** `main` (production). Only a trial uses a feature branch.
   - **Main file path:** `app/streamlit_app.py`
   - **App URL:** a subdomain of 6–63 characters. Production uses `hybridpoker-ai`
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

## Presentation release freeze

From the acceptance of production (2026-12-02) until after the presentation
(December 7–9), `main` is frozen at the accepted state:

- **Allowed:** only a fix for a critical bug that would stop the
  demonstration (for example, the app fails to start, or a game cannot be
  played). It needs the owner's approval, a pull request, a full test suite
  and CI pass, and the browser validation rerun against production.
- **Not allowed:** new features, gameplay or UI changes, dependency changes,
  and changes to the model, the decision engine or the frozen Phase 4 files.
- **Never:** pushes to `main` from December 6 to 9, or a reboot in the
  hour before presenting (a reboot costs about 3 minutes; see below).
- The accepted state is marked by the Git tag `presentation-2026-12`, once
  the owner has approved it.

## Sleep and cold starts

- An app with **no traffic for 12 hours goes to sleep**. Anyone who opens the
  link sees a "Yes, get this app back up!" button. Waking the app restarts it,
  which means a full cold start: install if needed, then download and warm-up.
- The app's files are copied from GitHub at each start. The downloaded model
  is not kept between restarts (this is assumed, because Cloud does not
  document persistence), so each cold start downloads it again.
- Once warm, the model and equity tables stay in memory for every visitor
  until the next restart.

| Measurement | Local, 1 CPU core (feasibility, 2026-12-01) | Cloud trial (2026-12-02) | **Cloud production** (2026-12-02) |
|---|---|---|---|
| Build: clone to server start (log) | — (pip install about 46 s) | 16 s | **26 s** |
| Model download and SHA-256 check (app log) | 1.8 s | 0.8 s | **0.8 s** |
| Model load, including the download (sidebar) | 0.1 s (no download) | 0.9 s | **0.9 s; 1.4 s after the reboot** |
| Warm-up (sidebar) | 59.9 s | 73.0 s | **85.8 s; 129.2 s after the reboot** |
| **Cold start: reboot to playable** | 64.0 s (process start to playable) | not measured | **182 s (about 3 min)**: server down 34 s, then 147.9 s from the first visit to playable |
| Page ready, app already warm (browser) | — | 10.9–14.3 s | **10.2–13.9 s** |
| AI decision time, one session at a time (server-reported, 50 decisions) | — | median 0.73 s, p95 0.84 s | **median 0.84 s, p95 1.02 s; after the reboot median 0.88 s, p95 1.27 s** |
| AI decision time, 5 sessions at once (server-reported, 50 decisions) | — | median 1.25 s, p95 2.51 s | **median 1.44 s, p95 3.33 s, max 3.54 s** |
| Click to next state, one session (browser) | — | median 1.43 s, p95 1.75 s | **median 1.54 s, p95 1.98 s** |
| Memory (resident) | 310–331 MB | *not measurable* | *not measurable*: Community Cloud does not show it |
| Waking from sleep | — | *not measured* | *not measured* (needs 12 hours without traffic); expect at least a cold start |

- **Local** figures come from a disposable copy of `main` with the genuine
  model, pinned to one CPU core.
- **Trial** and **production** figures were measured on Community Cloud with
  `tools/browser_validation/`.
- The production cold start was measured once, by a controlled reboot started
  from the app list, with `cold_start.js` as the first visitor.
- The warm-up varied from 73 s to 129 s across Cloud starts with identical
  code, so Cloud's CPU speed varies.
- None of these are research results. The research results are the
  **simulated** Phase 4 evaluation in `results/phase4/`.

**For the presentation:**
- With one player, AI moves on production took about 1 s (p95 1.0–1.3 s).
- With 5 people playing at once, the 95th percentile rose to 3.3 s, above the
  project's 2 s target. This is an accepted hosting limitation.
- A cold start (after a reboot or sleep) takes **about 3 minutes**, so the app
  must be warm well before the talk.

## What Community Cloud did differently (observed in the trial and in production)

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
- Production showed exactly the same substitutions as the trial.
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
- **Provisioning delay (operational limitation, cause not confirmed).** The
  first production deployment stayed at machine provisioning: its log stopped
  before the repository was cloned, through one reboot and one delete and
  recreate.
  - At the same time, a trial app from an identical file tree built normally.
  - The production app later started normally. streamlitstatus.com reported
  no incident that day.
  - No root cause is known. If it happens again:
    - do not keep recreating the app;
    - use the local backup;
    - submit a support case (community.snowflake.com → SUPPORT → Submit A
      Case → "I am a Streamlit Community Cloud user").
- The app's log (including the model download attempts and incident
  reference codes) is under **Manage app** in the lower-right corner of the
  app page, visible to the owner.

## Reboot and recovery

| Problem | What to do |
|---|---|
| App asleep | Click **"Yes, get this app back up!"**, then wait for the cold start (about 3 minutes or more) |
| Deployment stuck at provisioning (log stops before cloning) | Wait, check streamlitstatus.com, and use the local backup. Do not recreate the app repeatedly. See the provisioning delay under Known resource limits |
| "Model file is missing" page on Cloud | Open **Manage app → logs** and look for `model download attempt … failed`. If GitHub is unreachable, wait and **Reboot**. Check that the secret `HYBRIDPOKER_MODEL_DOWNLOAD = "1"` is set (app **Settings → Secrets**) |
| "Does not match the frozen SHA-256" page | Do not work around it: the downloaded file was not the frozen model. Check that the `phase4-freeze` release asset is unchanged, then **Reboot**. Use the local backup for the presentation |
| App slow or stuck | Reboot from the app list at share.streamlit.io (**⋮ → Reboot**). This clears memory and restarts the app, interrupting anyone playing. Measured: **about 3 minutes** until playable |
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
2. Fetch the model file once while online. `curl` is built into Windows 10+,
   macOS and Linux:
   ```bash
   curl -L --fail -o random_forest_logloss_B.joblib https://github.com/colinbern8/poker-bot/releases/download/phase4-freeze/random_forest_logloss_B.joblib
   ```
   Or download it in a browser from the repository's **Releases → Phase 4
   freeze** page. Then copy it into place. The restore script checks its
   SHA-256 first:
   ```bash
   python scripts/restore_phase4_model.py --from random_forest_logloss_B.joblib
   ```
   Keep a copy on a USB stick.
3. The local app never downloads anything and needs no network.
   - **Verified 2026-12-02:** the `curl` download plus the restore script
     produced a hash-verified model in a clean copy of `main`.
   - In a namespace with **no network interfaces**, the 5 genuine-model
     acceptance tests then passed. Startup took 40.4 s, and the AI decisions'
     p95 was 393–495 ms.

## Presentation-day checklist (final)

Production: **https://hybridpoker-ai.streamlit.app/** · backup: the local
laptop (`docs/phase5_demo_checklist.md`).

By December 5:

- [ ] Open the production URL **from the university network**, on a
      classroom computer if possible, and play a complete hand. A firewall may
      block `*.streamlit.app` or WebSockets. If it is blocked, the local
      backup is the primary option.
- [ ] Play rehearsal seed `1` (sidebar → **Rehearsal seed** → `1` → **Start
      new match**, then Call). The AI goes all-in preflop, and the
      explanation shows the low-coverage warning (estimated value +12.8
      chips).
- [ ] Prepare the local backup laptop: install, restore the model, run the
      tests, then turn Wi-Fi off and play 3 hands.
- [ ] Record a 2–3 minute screen video of the rehearsed hands, as the
      last-resort fallback.
- [ ] Bookmark the production URL, and keep `share.streamlit.io` signed in on
      the presenting computer.

On December 6–9:

- [ ] Nothing is merged or pushed to `main` (release freeze).
- [ ] Open the app at least once a day, so it never reaches 12 hours without
      traffic.

On the day:

- [ ] **60 minutes before:** open the production URL. If it shows "Yes, get
      this app back up!", click it and allow **at least 3 minutes**. Wait for
      the welcome page and the sidebar's "SHA-256 verified".
- [ ] Play one hand to confirm the AI responds, then click **Start new
      match**. Leave the tab open.
- [ ] Start the local backup app on the laptop and leave it running.
- [ ] **Do not reboot** the app in the last hour. A reboot takes about 3
      minutes.
- [ ] Ask the audience to watch rather than play along. With 5 simultaneous
      players, AI moves can take over 3 s.
- [ ] If the production page is not playable **10 minutes before**, present
      with the local backup.
- [ ] Say clearly that demo games are not research evidence. The research
      result is the simulated Phase 4 evaluation (research panel, and
      `results/phase4/stage4d_final_report.md`).

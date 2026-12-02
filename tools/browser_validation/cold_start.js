// Cold-start measurement for a Streamlit Community Cloud app (Phase 5F). Not part of the app or its tests.
//
// Usage: node cold_start.js <app-url> <out.json> [max-minutes]
//
// Start it BEFORE the owner reboots the app (from the app list at share.streamlit.io, without opening
// the app page afterwards). It polls Cloud's health endpoint every 2 s (this does not open a Streamlit
// session, so it does not load the model). When the server goes down and comes back, it immediately
// opens the app as the first visitor and times how long the page takes to become playable; it then
// reads the server's own model-load and warm-up times from the sidebar. If the page is playable in
// under 20 s, the app was probably already warm (someone else visited first) and the result is flagged.
'use strict';
const { chromium } = require('playwright');
const fs = require('fs');

const [url, outFile, maxMinutes = '120'] = process.argv.slice(2);
if (!url || !outFile) { console.error('usage: node cold_start.js <app-url> <out.json> [max-minutes]'); process.exit(2); }
const base = url.replace(/\/+$/, '');
const health = `${base}/~/+/_stcore/health`;
const now = () => new Date().toISOString();
const log = message => console.log(`${now()} ${message}`);

async function healthy() {
  try {
    const response = await fetch(health, { redirect: 'manual', signal: AbortSignal.timeout(10000) });
    return response.status === 200 && (await response.text()).trim() === 'ok';
  } catch { return false; }
}

async function firstVisit() {
  const remote = !/^https?:\/\/(localhost|127\.0\.0\.1)/.test(url);
  const proxy = remote && process.env.HTTPS_PROXY ? { proxy: { server: process.env.HTTPS_PROXY } } : {};
  const browser = await chromium.launch(proxy);
  const page = await browser.newPage({ viewport: { width: 1366, height: 768 } });
  const started = Date.now();
  await page.goto(url, { timeout: 900000 });
  let frame = null;
  for (let i = 0; i < 1800 && !frame; i++) {  // up to 30 minutes
    for (const f of page.frames()) {
      if (await f.getByRole('button', { name: /Start new match/ }).count().catch(() => 0)) { frame = f; break; }
    }
    if (!frame) await page.waitForTimeout(1000);
  }
  const playable = frame ? (Date.now() - started) / 1000 : null;
  let timings = null;
  if (frame) {
    const sidebar = frame.locator('[data-testid="stSidebar"]');
    await sidebar.getByText(/Model load .* warm-up/).waitFor({ timeout: 60000 }).catch(() => {});
    timings = (await sidebar.innerText()).match(/Model load.*$/m)?.[0] ?? null;
  }
  await browser.close();
  return { first_visit_to_playable_seconds: playable, server_timings: timings };
}

(async () => {
  const record = { url, started: now(), went_down: null, back_up: null };
  let wasUp = await healthy();
  log(`watching ${health}; currently ${wasUp ? 'up' : 'down'}`);
  const deadline = Date.now() + Number(maxMinutes) * 60000;
  while (Date.now() < deadline) {
    const up = await healthy();
    if (wasUp && !up && !record.went_down) { record.went_down = now(); log('server went down (reboot started)'); }
    if (!wasUp && up && record.went_down) { record.back_up = now(); log('server is back up; opening the app as the first visitor'); break; }
    wasUp = up;
    await new Promise(resolve => setTimeout(resolve, 2000));
  }
  if (!record.back_up) { log('no complete reboot observed before the deadline'); fs.writeFileSync(outFile, JSON.stringify(record, null, 1)); process.exit(1); }
  Object.assign(record, await firstVisit(), { playable_at: now() });
  record.server_down_seconds = (Date.parse(record.back_up) - Date.parse(record.went_down)) / 1000;
  record.reboot_to_playable_seconds = (Date.parse(record.playable_at) - Date.parse(record.went_down)) / 1000;
  record.probably_already_warm = record.first_visit_to_playable_seconds !== null && record.first_visit_to_playable_seconds < 20;
  fs.writeFileSync(outFile, JSON.stringify(record, null, 1));
  log(`server down ${record.server_down_seconds.toFixed(0)} s; first visit to playable ` +
      `${record.first_visit_to_playable_seconds?.toFixed(1)} s; reboot to playable ${record.reboot_to_playable_seconds.toFixed(0)} s; ` +
      `server: ${record.server_timings}${record.probably_already_warm ? ' (WARNING: probably already warm)' : ''}`);
})().catch(error => { console.error(error); process.exit(1); });

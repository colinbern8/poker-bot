// Browser validation of the HybridPoker demo (Phase 5F). Not part of the app or its tests.
//
// Usage (from this folder, after `npm ci` and generating the AI-card reference; see README.md):
//   node validate.js <app-url> <out.json> [--concurrent] [--cards <ai_cards.json>]
//
// For every rehearsal seed in the AI-card reference, a fresh browser context (an independent
// Streamlit session) starts a match with that seed and plays HANDS hands, always clicking
// Check/Call. It records:
//   * everything that defines the AI's play: the table after each hand, the action history,
//     the explanations, EV tables, model predictions, results and opponent profile
//     (decision times are masked, so runs can be compared exactly);
//   * the AI decision times the app itself reports (measured on the server);
//   * the click-to-next-state time seen by the browser;
//   * hidden-card checks at every human turn: the AI seat must show exactly two face-down cards,
//     and neither of the AI's actual cards (computed from the seed) may appear in the table.
// With --concurrent all seeds run at the same time, which also tests session isolation.
'use strict';
const { chromium } = require('playwright');
const fs = require('fs');
const path = require('path');

const args = process.argv.slice(2);
const flag = name => { const i = args.indexOf(name); return i >= 0 ? args.splice(i, 2)[1] : undefined; };
const cardsFile = flag('--cards') || path.join(__dirname, 'out', 'ai_cards.json');
const concurrent = args.includes('--concurrent');
const [url, outFile] = args.filter(a => a !== '--concurrent');
if (!url || !outFile) {
  console.error('usage: node validate.js <app-url> <out.json> [--concurrent] [--cards <ai_cards.json>]');
  process.exit(2);
}
const AI_CARDS = JSON.parse(fs.readFileSync(cardsFile, 'utf8'));
const SEEDS = Object.keys(AI_CARDS).map(Number);
const HANDS = Math.min(...SEEDS.map(s => AI_CARDS[s].length));
const BUSY = '[data-testid="stStatusWidget"] :text("Running"), [data-testid="stSpinner"], [data-stale="true"]';
const PAGE_BLOCKS = '[data-testid="stMarkdownContainer"], [data-testid="stCaptionContainer"], ' +
                    '[data-testid="stTable"], [data-testid="stAlert"]';

async function appFrame(page) {  // Community Cloud serves the app in an iframe; locally it is the page itself
  for (let i = 0; i < 1200; i++) {
    for (const f of page.frames()) {
      if (await f.locator('[data-testid="stApp"]').count().catch(() => 0)) return f;
    }
    await page.waitForTimeout(500);
  }
  throw new Error('no Streamlit app frame found');
}

async function idle(f) {  // the current script run has finished
  await f.waitForTimeout(150);
  for (let stable = 0, i = 0; stable < 3 && i < 6000; i++) {
    stable = (await f.locator(BUSY).count()) ? 0 : stable + 1;
    await f.waitForTimeout(100);
  }
}

async function historyCount(f) {
  const labels = (await f.locator('[data-testid="stExpander"] summary').allTextContents()).join(' ');
  const m = labels.match(/Action history \((\d+)\)/);
  return m ? Number(m[1]) : -1;
}

async function advanced(f, before, timeoutMs = 600000) {  // the click was applied: history grew or the hand ended
  for (const end = Date.now() + timeoutMs; Date.now() < end; ) {
    if (await f.getByRole('button', { name: /Next hand/ }).count() || (await historyCount(f)) > before) return;
    await f.waitForTimeout(50);
  }
  throw new Error('the game did not advance after a click');
}

const clean = s => s.replace(/decision time [0-9.]+ s/g, 'decision time <t> s').replace(/\s+/g, ' ').trim();

async function completePage(f, seed, h) {
  // Complete = the research panel (always drawn last) is the last element, nothing is stale or
  // running, and the page has not changed for 3 seconds.
  const main = f.locator('[data-testid="stMain"]');
  const snap = () => main.locator(PAGE_BLOCKS).evaluateAll(els => els.map(e => e.textContent));
  let blocks = await snap(), stable = 0;
  for (let i = 0; i < 300 && stable < 3; i++) {
    await f.waitForTimeout(1000);
    const again = await snap();
    const last = again[again.length - 1] || '';
    const done = !(await f.locator(BUSY).count()) && last.startsWith('Source: results/phase4');
    stable = done && JSON.stringify(again) === JSON.stringify(blocks) ? stable + 1 : 0;
    blocks = again;
  }
  if (stable < 3) throw new Error(`seed ${seed} hand ${h}: the page never became complete`);
  return blocks;
}

async function scenario(browser, seed) {
  const context = await browser.newContext({ viewport: { width: 1366, height: 768 } });
  const page = await context.newPage();
  const t0 = Date.now();
  await page.goto(url, { timeout: 900000 });
  const f = await appFrame(page);
  await f.getByRole('button', { name: /Start new match/ }).waitFor({ timeout: 900000 });
  const sidebar = f.locator('[data-testid="stSidebar"]');
  await sidebar.getByText(/Model load .* warm-up/).waitFor({ timeout: 60000 }).catch(() => {});  // drawn after the button
  const record = {
    seed, ready_seconds: (Date.now() - t0) / 1000,
    server_timings: (await sidebar.innerText()).match(/Model load.*$/m)?.[0] ?? null,
    hands: [], hidden_card_checks: 0, hidden_card_violations: [], round_trip_ms: [], ai_decision_seconds: [],
  };
  await f.getByText('Rehearsal seed', { exact: true }).click();
  await f.getByLabel(/Rehearsal seed \(only/).fill(String(seed));
  await f.getByRole('button', { name: /Start new match/ }).click();
  await idle(f);
  for (let h = 0; h < HANDS; h++) {
    for (let guard = 0; guard < 40; guard++) {
      if (await f.getByRole('button', { name: /Next hand/ }).count()) break;
      record.hidden_card_checks++;
      const table = await f.locator('.hp-table').first().evaluate(e => e.outerHTML);
      for (const card of AI_CARDS[seed][h]) {
        if (table.includes(card)) record.hidden_card_violations.push({ hand: h, card });
      }
      const aiSeat = await f.locator('.hp-table .hp-seat').first().evaluate(e => ({
        named: e.outerHTML.includes('Hybrid AI'), faces: e.querySelectorAll('.hp-face').length,
        backs: e.querySelectorAll('.hp-back').length }));
      if (!aiSeat.named || aiSeat.faces !== 0 || aiSeat.backs !== 2) record.hidden_card_violations.push({ hand: h, aiSeat });
      const before = await historyCount(f);
      const started = Date.now();
      await f.getByRole('button').filter({ hasText: /^(Check|Call)/ }).first().click();
      await advanced(f, before);
      await idle(f);
      record.round_trip_ms.push(Date.now() - started);
    }
    const blocks = await completePage(f, seed, h);
    if (blocks.some(b => /already handled|not allowed right now|Something went wrong/.test(b))) {
      throw new Error(`seed ${seed} hand ${h}: unexpected notice on the page`);
    }
    const times = blocks.join(' ').match(/decision time ([0-9.]+) s/g) || [];
    record.ai_decision_seconds.push(...times.map(t => parseFloat(t.split(' ')[2])));
    const table = await f.locator('.hp-table').first().evaluate(e => e.textContent);
    record.hands.push({ table: clean(table), blocks: blocks.map(clean).filter(b => b && !/^Research results/.test(b)) });
    await f.getByRole('button', { name: /Next hand/ }).click();
    for (let i = 0; i < 6000 && await f.getByRole('button', { name: /Next hand/ }).count(); i++) await f.waitForTimeout(50);
    await idle(f);
  }
  await context.close();
  return record;
}

(async () => {
  // Inside a network that requires an HTTPS proxy (HTTPS_PROXY set), the browser uses it; otherwise none.
  const remote = !/^https?:\/\/(localhost|127\.0\.0\.1)/.test(url);
  const proxy = remote && process.env.HTTPS_PROXY ? { server: process.env.HTTPS_PROXY } : undefined;
  const browser = await chromium.launch(proxy ? { proxy } : {});
  const results = concurrent
    ? await Promise.all(SEEDS.map(seed => scenario(browser, seed)))
    : await SEEDS.reduce(async (done, seed) => [...await done, await scenario(browser, seed)], Promise.resolve([]));
  await browser.close();
  fs.mkdirSync(path.dirname(path.resolve(outFile)), { recursive: true });
  fs.writeFileSync(outFile, JSON.stringify({ url, concurrent, finished: new Date().toISOString(), results }, null, 1));
  for (const r of results) {
    console.log(`seed ${r.seed}: ready ${r.ready_seconds.toFixed(1)} s, ${r.hands.length} hands, ` +
      `${r.hidden_card_checks} hidden-card checks, ${r.hidden_card_violations.length} violations, ` +
      `${r.ai_decision_seconds.length} AI decisions; server: ${r.server_timings}`);
  }
})().catch(error => { console.error(error); process.exit(1); });

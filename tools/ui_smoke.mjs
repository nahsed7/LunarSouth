// Browser smoke test: open every tab (fresh page per tab via ?tab=…), fail on Streamlit exceptions.
// Usage: NODE_PATH=~/.local/share/pw/node_modules node tools/ui_smoke.mjs [url] [outdir] [tab-filter]
import { createRequire } from "module";
const require = createRequire(import.meta.url);
const { chromium } = require("playwright");

const url = (process.argv[2] || "http://localhost:8501").replace(/\/$/, "");
const out = process.argv[3] || "/tmp";
const filter = process.argv[4] || "";
const browser = await chromium.launch({ args: ["--disable-gpu", "--disable-dev-shm-usage"] });

async function open(q) {
  const page = await browser.newPage({ viewport: { width: 1500, height: 950 } });
  const errors = [];
  page.on("pageerror", e => errors.push(String(e).split("\n")[0]));
  await page.goto(url + q, { waitUntil: "domcontentloaded", timeout: 120000 });
  await page.waitForSelector('[role="tab"]', { timeout: 300000 });
  // wait until the script run finishes (status widget gone) and the page is quiet
  await page.waitForFunction(() => !document.querySelector('[data-testid="stStatusWidget"]'), null, { timeout: 300000 }).catch(() => {});
  await page.waitForTimeout(2500);
  return { page, errors };
}

const first = await open("");
const labels = (await first.page.locator('[role="tab"]').allInnerTexts()).map(s => s.trim());
await first.page.close();
let failures = 0;
for (const [i, label] of labels.entries()) {
  if (filter && !label.includes(filter)) continue;
  const t0 = Date.now();
  const { page, errors } = await open("/?tab=" + encodeURIComponent(label));
  const active = (await page.locator('[role="tab"][aria-selected="true"]').innerText()).trim();
  const exc = await page.locator('[data-testid="stException"]').allInnerTexts();
  const charts = await page.locator(".js-plotly-plot").count();
  const s0 = Date.now();
  await page.evaluate(() => 1);
  const lag = Date.now() - s0;
  const safe = label.replace(/[^A-Za-z0-9]+/g, "_").replace(/^_|_$/g, "").slice(0, 40) || `tab${i}`;
  await page.screenshot({ path: `${out}/tab_${String(i).padStart(2, "0")}_${safe}.png`, timeout: 120000 })
    .catch(e => console.log(`  screenshot skipped: ${String(e).split("\n")[0]}`));
  const bad = exc.length || active !== label;
  if (bad) failures++;
  console.log(`${bad ? "FAIL" : "ok  "} ${label.padEnd(30)} ${((Date.now() - t0) / 1000).toFixed(1)}s charts=${charts} lag=${lag}ms`
    + (active !== label ? ` (opened "${active}")` : "") + (errors.length ? ` jserr=${errors.length}` : ""));
  for (const e of exc) console.log("    " + e.split("\n").slice(0, 5).join("\n    "));
  await page.close();
}
console.log(`${labels.length} tabs, ${failures} failed`);
await browser.close();
process.exit(failures ? 1 : 0);

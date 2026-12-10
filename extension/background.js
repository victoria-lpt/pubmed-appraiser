// Talks to the pubmed-appraiser server (default: your local `pubmed-appraiser serve`).
// Requests are made here, not in the page, so PubMed's page never contacts the server directly.

const DEFAULT_SERVER = "http://127.0.0.1:8765";
const WEEK_MS = 7 * 24 * 3600 * 1000;

async function serverUrl() {
  const { server } = await chrome.storage.sync.get({ server: DEFAULT_SERVER });
  return server.replace(/\/+$/, "");
}

async function cached(key) {
  const hit = (await chrome.storage.local.get(key))[key];
  return hit && Date.now() - hit.at < WEEK_MS ? hit.value : null;
}

// Drop expired verdicts so the cache (10 MB in Chrome) doesn't fill up over time.
async function evictExpired() {
  const all = await chrome.storage.local.get(null);
  const old = Object.keys(all).filter((k) => !all[k]?.at || Date.now() - all[k].at >= WEEK_MS);
  if (old.length) await chrome.storage.local.remove(old);
}

// Caching is a nice-to-have: a full or failing cache must never hide a verdict the server returned.
async function remember(key, value) {
  if (value?.paper) value = { ...value, paper: { ...value.paper, full_text: undefined } };
  try {
    await chrome.storage.local.set({ [key]: { at: Date.now(), value } });
  } catch {
    try {
      await evictExpired();
      await chrome.storage.local.set({ [key]: { at: Date.now(), value } });
    } catch {
      // Still full: skip caching this one.
    }
  }
}

chrome.runtime.onStartup.addListener(() => evictExpired().catch(() => {}));
chrome.runtime.onInstalled.addListener(() => evictExpired().catch(() => {}));

// Appraise PMIDs; returns { results: {pmid: appraisal}, problems: [...] }.
async function appraise(pmids, fullText) {
  const results = {};
  const missing = [];
  for (const id of pmids) {
    const hit = await cached(`${id}:${fullText ? "full" : "abstract"}`);
    if (hit) results[id] = hit;
    else missing.push(id);
  }
  let problems = [];
  if (missing.length) {
    const server = await serverUrl();
    const url = `${server}/api/appraise?refs=${encodeURIComponent(missing.join(" "))}&full_text=${fullText}`;
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`Server answered ${resp.status}`);
    const body = await resp.json();
    problems = body.problems || [];
    for (const a of body.results) {
      results[a.paper.pmid] = a;
      await remember(`${a.paper.pmid}:${fullText ? "full" : "abstract"}`, a);
    }
  }
  return { results, problems, server: await serverUrl() };
}

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (msg?.type !== "appraise") return false;
  appraise(msg.pmids, msg.fullText)
    .then((data) => sendResponse({ ok: true, ...data }))
    .catch(async (err) => sendResponse({ ok: false, error: String(err.message || err), server: await serverUrl() }));
  return true; // keep the channel open for the async answer
});

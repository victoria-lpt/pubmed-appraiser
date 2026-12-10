// Talks to the pubmed-appraiser server (default: your local `pubmed-appraiser serve`).
// Requests are made here, not in the page, so PubMed's page never contacts the server directly.

// The shared public server (Google Cloud Run). The options can switch to one on this computer.
const DEFAULT_SERVER = "https://pubmed-appraiser-909463295457.us-central1.run.app";
const WEEK_MS = 7 * 24 * 3600 * 1000;
const DEFAULT_BATCH = 20; // papers per request when the server doesn't say (public servers allow 20)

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
chrome.runtime.onInstalled.addListener(({ reason }) => {
  // A new version may judge papers differently, so verdicts cached by the old one are dropped.
  const job = reason === "update" ? chrome.storage.local.clear() : evictExpired();
  job.catch(() => {});
  if (reason === "install") chrome.runtime.openOptionsPage();
});
chrome.action.onClicked.addListener(() => chrome.runtime.openOptionsPage());

// An error the user can act on. kind: "offline" (no answer at all) or "server" (it answered with an error).
class AppraiserError extends Error {
  constructor(kind, message) {
    super(message);
    this.kind = kind;
  }
}

async function getJson(url) {
  let resp;
  try {
    resp = await fetch(url);
  } catch {
    throw new AppraiserError("offline", "no answer");
  }
  let body = null;
  try {
    body = await resp.json();
  } catch {
    // not JSON: fall through with the status code
  }
  if (!resp.ok) {
    const detail = typeof body?.detail === "string" ? body.detail : `The appraiser answered ${resp.status}.`;
    throw new AppraiserError("server", detail);
  }
  return body;
}

// How many papers the server accepts per request (it may be a shared public server with lower limits).
async function batchSize(server) {
  try {
    const { max_papers: n } = await getJson(`${server}/api/limits`);
    return Number.isInteger(n) && n > 0 ? n : DEFAULT_BATCH;
  } catch {
    return DEFAULT_BATCH; // older servers have no /api/limits
  }
}

// Appraise PMIDs; returns { results: {pmid: appraisal}, problems: [...] }.
async function appraise(pmids, fullText) {
  const kind = fullText ? "full" : "abstract";
  const results = {};
  const missing = [];
  for (const id of pmids) {
    const hit = await cached(`${id}:${kind}`);
    if (hit) results[id] = hit;
    else missing.push(id);
  }
  const server = await serverUrl();
  let problems = [];
  if (missing.length) {
    const size = await batchSize(server);
    for (let i = 0; i < missing.length; i += size) {
      const chunk = missing.slice(i, i + size);
      const body = await getJson(
        `${server}/api/appraise?refs=${encodeURIComponent(chunk.join(" "))}&full_text=${fullText}`,
      );
      problems = problems.concat(body.problems || []);
      for (const a of body.results || []) {
        results[a.paper.pmid] = a;
        await remember(`${a.paper.pmid}:${kind}`, a);
      }
    }
  }
  return { results, problems, server };
}

chrome.runtime.onMessage.addListener((msg, _sender, sendResponse) => {
  if (msg?.type !== "appraise") return false;
  appraise(msg.pmids, msg.fullText)
    .then((data) => sendResponse({ ok: true, ...data }))
    .catch(async (err) =>
      sendResponse({
        ok: false,
        kind: err.kind || "offline",
        error: String(err.message || err),
        server: await serverUrl(),
      }),
    );
  return true; // keep the channel open for the async answer
});

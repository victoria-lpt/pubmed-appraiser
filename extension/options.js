const DEFAULT_SERVER = "https://pubmed-appraiser-909463295457.us-central1.run.app";
const LOCAL_SERVER = "http://127.0.0.1:8765";
const input = document.getElementById("server");
const status = document.getElementById("status");

function say(text, cls = "") {
  status.textContent = text;
  status.className = cls;
}

chrome.storage.sync.get({ server: DEFAULT_SERVER }).then(({ server }) => (input.value = server));

document.getElementById("use-shared").addEventListener("click", (e) => { e.preventDefault(); input.value = DEFAULT_SERVER; });
document.getElementById("use-local").addEventListener("click", (e) => { e.preventDefault(); input.value = LOCAL_SERVER; });

async function test(origin) {
  try {
    const resp = await fetch(`${origin}/api/limits`);
    return resp.ok;
  } catch {
    return false;
  }
}

document.getElementById("save").addEventListener("click", async () => {
  let url;
  try {
    url = new URL(input.value.trim() || DEFAULT_SERVER);
  } catch {
    say("That isn't a valid address.", "bad");
    return;
  }
  const local = ["127.0.0.1", "localhost"].includes(url.hostname);
  if (url.protocol !== "https:" && !(local && url.protocol === "http:")) {
    say("Use an https:// address (plain http:// only works for a server on this computer).", "bad");
    return;
  }
  // The browser asks the user before the extension may contact a server it has no permission for yet.
  const origins = [`${url.origin}/*`];
  const allowed =
    (await chrome.permissions.contains({ origins }).catch(() => false)) ||
    (await chrome.permissions.request({ origins }).catch(() => false));
  if (!allowed) {
    say("Permission to contact that server was not granted.", "bad");
    return;
  }
  await chrome.storage.sync.set({ server: url.origin });
  await chrome.storage.local.clear(); // cached verdicts came from the old server
  say(`Saved. Testing ${url.origin}…`);
  const ok = await test(url.origin);
  if (ok) say(`Saved. Connected to ${url.origin}.`, "ok");
  else if (local) say(`Saved, but ${url.origin} isn't answering. Start it with "uv run pubmed-appraiser serve".`, "bad");
  else say(`Saved, but ${url.origin} isn't answering yet.`, "bad");
});

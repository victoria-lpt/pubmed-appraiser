const DEFAULT_SERVER = "http://127.0.0.1:8765";
const input = document.getElementById("server");
const status = document.getElementById("status");

chrome.storage.sync.get({ server: DEFAULT_SERVER }).then(({ server }) => (input.value = server));

document.getElementById("save").addEventListener("click", async () => {
  let url;
  try {
    url = new URL(input.value.trim() || DEFAULT_SERVER);
  } catch {
    status.textContent = "That isn't a valid address.";
    return;
  }
  const origin = `${url.protocol}//${url.host}/*`;
  // A server other than the local default needs the browser's permission to be contacted.
  const granted = await chrome.permissions.request({ origins: [origin] }).catch(() => false);
  if (!granted && !origin.startsWith("http://127.0.0.1:8765") && !origin.startsWith("http://localhost:8765")) {
    status.textContent = "Permission to contact that server was not granted.";
    return;
  }
  await chrome.storage.sync.set({ server: url.origin });
  await chrome.storage.local.clear(); // cached verdicts came from the old server
  status.textContent = `Saved. Using ${url.origin}.`;
});

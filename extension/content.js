// Adds verdicts to PubMed: a panel on article pages, small chips on search results.

const COLORS = {
  supported: "#1f8a4c",
  mostly_supported: "#5f9a2c",
  weakly_supported: "#b7791f",
  not_supported: "#c2410c",
  unreliable: "#b3261e",
  no_results: "#6b7280",
};

function el(tag, props = {}, ...children) {
  const node = Object.assign(document.createElement(tag), props);
  for (const c of children) node.append(c);
  return node;
}

async function ask(pmids, fullText) {
  try {
    return await chrome.runtime.sendMessage({ type: "appraise", pmids, fullText });
  } catch (err) {
    // The extension was updated or reloaded while this page was open.
    return { ok: false, kind: "reload", error: String(err?.message || err) };
  }
}

// What went wrong, in words the reader can act on.
function problemMessage(res) {
  if (res?.kind === "server") return `The appraiser couldn't check this: ${res.error}`;
  if (res?.kind === "reload") return "PubMed Appraiser was updated. Reload this page to see verdicts.";
  const local = !res?.server || /^http:\/\/(127\.0\.0\.1|localhost)[:/]/.test(res.server);
  return local
    ? `Can't reach the appraiser at ${res?.server || "127.0.0.1:8765"}. Start it with "uv run pubmed-appraiser serve", ` +
        "or set another server in the extension's options."
    : `Can't reach the appraiser at ${res.server}. Check your connection, or try again in a minute.`;
}

// --- article page -----------------------------------------------------------------

async function articlePage(pmid) {
  const anchor = document.querySelector("h1.heading-title") || document.querySelector("main h1");
  if (!anchor || document.getElementById("pa-panel")) return;
  const panel = el("section", { id: "pa-panel", className: "pa-panel" },
    el("div", { className: "pa-loading", textContent: "PubMed Appraiser: checking the evidence…" }));
  anchor.insertAdjacentElement("afterend", panel);

  const res = await ask([pmid], true);
  panel.replaceChildren();
  if (!res?.ok) {
    panel.append(el("div", { className: "pa-error", textContent: problemMessage(res) }));
    return;
  }
  const a = res.results[pmid];
  if (!a) {
    panel.append(el("div", { className: "pa-error", textContent: "No appraisal returned for this paper." }));
    return;
  }
  const v = a.verdict;
  const list = (items, cls) => el("ul", { className: cls }, ...items.slice(0, 3).map((t) => el("li", { textContent: t })));
  panel.append(
    el("div", { className: "pa-head", style: `background:${COLORS[v.key] || "#555"}` },
      el("strong", { textContent: v.label }), el("span", { textContent: " — " + v.summary })),
    ...(v.strengths.length ? [el("div", { className: "pa-sub", textContent: "Why it holds up" }), list(v.strengths, "pa-good")] : []),
    ...(v.concerns.length ? [el("div", { className: "pa-sub", textContent: "Why to be careful" }), list(v.concerns, "pa-bad")] : []),
    el("a", {
      className: "pa-more",
      href: `${res.server}/?q=${encodeURIComponent(pmid)}`,
      target: "_blank",
      rel: "noopener",
      textContent: "Full report →",
    }),
  );
}

// --- search results -----------------------------------------------------------------

async function searchPage() {
  const links = [...document.querySelectorAll("article.full-docsum a.docsum-title[data-article-id]")];
  const fresh = links.filter((l) => !l.parentElement.querySelector(".pa-chip"));
  if (!fresh.length) return;
  for (const l of fresh) {
    l.insertAdjacentElement("afterend", el("span", { className: "pa-chip pa-pending", textContent: "checking…" }));
  }
  // Abstract-only is much faster; open a paper for the full-text check.
  const res = await ask(fresh.map((l) => l.dataset.articleId), false);
  for (const l of fresh) {
    const chip = l.parentElement.querySelector(".pa-chip");
    const a = res?.ok ? res.results[l.dataset.articleId] : null;
    if (!a) {
      chip.textContent = res?.ok ? "no verdict" : res?.kind === "server" ? "not checked" : "appraiser offline";
      chip.title = res?.ok ? "" : problemMessage(res);
      chip.className = "pa-chip pa-none";
      continue;
    }
    chip.textContent = a.verdict.label;
    chip.title = a.verdict.summary + " (from the abstract; open the paper for the full check)";
    chip.className = "pa-chip";
    chip.style.background = COLORS[a.verdict.key] || "#555";
  }
}

// --- route ---------------------------------------------------------------------------

const article = location.pathname.match(/^\/(\d{1,9})\/?$/);
if (article) {
  articlePage(article[1]);
} else if (document.querySelector("article.full-docsum")) {
  searchPage();
  // PubMed loads more results without reloading the page ("Show more"): check new ones too.
  new MutationObserver(() => searchPage()).observe(document.body, { childList: true, subtree: true });
}

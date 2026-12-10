# Publishing to the Chrome Web Store

Notes for submitting the extension. One-off cost: the Chrome Web Store's US$5 developer registration fee.

## Before submitting

1. **A server people can use.** Done: the shared server runs on Google Cloud Run
   (`https://pubmed-appraiser-909463295457.us-central1.run.app`, see [hosting.md](hosting.md)) and is the
   extension's default. If its address changes, update `DEFAULT_SERVER` in `extension/background.js` and
   `extension/options.js`, and `host_permissions` in `extension/manifest.json`.
2. Bump `version` in `extension/manifest.json`.
3. Build the zip from the folder's contents (the manifest must be at the top of the zip):

   ```bash
   cd extension && zip -r ../pubmed-appraiser-extension.zip . -x '.*' && cd ..
   ```

4. Load the folder unpacked once more and check an article page, a search page and the options page.

## Listing

- **Name:** PubMed Appraiser
- **Summary (132 characters max):** Shows whether a PubMed study has enough evidence to back its own
  conclusion, with the reasons, right on PubMed.
- **Category:** Tools (or Education)
- **Description:**

  > See at a glance whether a medical study backs its own conclusion, right on PubMed.
  >
  > Open any PubMed article and a panel under the title gives a plain-language verdict (Supported, Mostly
  > supported, Weakly supported, Not supported, Unreliable) with the reasons: does the study design fit
  > the claim, do the paper's own numbers back it, does it match its trial registration, do its statistics
  > add up. Search results get a coloured verdict chip.
  >
  > Free and open source. The verdicts come from a free shared appraiser server, or one on your own
  > computer; only PubMed IDs are sent to it. The verdict is a triage aid, not medical advice and no substitute for
  > reading the paper. How it works and how well it does: https://github.com/victoria-lpt/pubmed-appraiser

- **Screenshots (1280×800):** an article page with the panel, and a search page with chips. Retake
  `docs/screenshots/extension-*.png` at 1280×800.
- **Small promo tile (440×280):** optional.
- **Privacy policy URL:** https://github.com/victoria-lpt/pubmed-appraiser/blob/main/docs/privacy.md

## Privacy practices tab

- **Single purpose:** Show an evidence verdict for the PubMed papers on the page the user is viewing.
- **Permission justifications:**
  - `storage`: remembers the chosen server address and caches verdicts for a week, so revisited papers
    load instantly.
  - Host permission `https://pubmed-appraiser-909463295457.us-central1.run.app/*`: the default (shared)
    appraiser server. `http://127.0.0.1:8765/*`, `http://localhost:8765/*`: an appraiser on the user's own
    computer, one click away in the options.
  - Optional host permissions (`https://*/*`, `http://localhost/*`, `http://127.0.0.1/*`): requested only
    for the single server address the user enters in the options, and only when they save it.
  - Content script on `https://pubmed.ncbi.nlm.nih.gov/*`: adds the verdict panel and chips to PubMed.
- **Remote code:** No. All code ships in the package.
- **Data usage:** the extension handles no personal data (it sends PubMed IDs of public papers only).
  Certify: not sold, not used for unrelated purposes, not used for creditworthiness.

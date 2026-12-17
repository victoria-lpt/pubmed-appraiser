# pubmed-appraiser

[![tests](https://github.com/victoria-lpt/pubmed-appraiser/actions/workflows/tests.yml/badge.svg)](https://github.com/victoria-lpt/pubmed-appraiser/actions/workflows/tests.yml)

**See at a glance whether a medical study has enough evidence to back its own conclusion — right on PubMed.**

[Add to Chrome](https://chromewebstore.google.com/detail/pubmed-appraiser/pknfbbcojkoknmnpmkmapdonjdnkflcl) · [Try the demo](https://huggingface.co/spaces/victoria-lpt/pubmed-appraiser)

![The PubMed Appraiser panel under a PubMed article title: Supported, with the reasons why](docs/screenshots/extension-article.png)

Open any article on PubMed and a panel under the title gives you a plain-language verdict and the
reasons behind it. Each reason is tied to a quote from the paper, a number from its results, or its
public trial registration. Search results get a coloured verdict chip too.

- **Free.** No accounts, no paid API keys.
- **Private.** Only the papers' PubMed IDs leave your browser, and you can run the whole thing on your own
  computer instead of the shared server.
- **Honest about itself.** Every check is measured against experts, and the weak results are published
  next to the strong ones ([see how well it works](#how-well-does-it-work)).

**Contents:** [Chrome extension](#chrome-extension) · [Reading the verdict](#reading-the-verdict) ·
[Other ways to use it](#other-ways-to-use-it) · [How it works](#how-it-works) ·
[How well does it work?](#how-well-does-it-work) · [Limitations](#limitations)

---

## Chrome extension

### What you get

**On an article page:** a verdict panel under the title, with the strongest reasons for and against,
and a link to the full report.

**On search results:** a coloured chip next to every result, so you can see at a glance which studies
back their conclusions. Chips use the abstract for speed; open a paper for the full check.

![Verdict chips next to each PubMed search result for "vitamin D supplementation depression"](docs/screenshots/extension-search.png)

### Install it

**[Add PubMed Appraiser to Chrome](https://chromewebstore.google.com/detail/pubmed-appraiser/pknfbbcojkoknmnpmkmapdonjdnkflcl)** from the Chrome Web Store, then open any
[PubMed](https://pubmed.ncbi.nlm.nih.gov/) page. That's it: verdicts come from a shared appraiser
server, so there's nothing else to install.

Want to try it first? The [online demo](https://huggingface.co/spaces/victoria-lpt/pubmed-appraiser) shows example verdicts without installing anything.

<details>
<summary>Install from source instead</summary>

1. [Download this repository](https://github.com/victoria-lpt/pubmed-appraiser/archive/refs/heads/main.zip)
   and unzip it (or `git clone` it).
2. Open `chrome://extensions` and switch on **Developer mode** (top right).
3. Click **Load unpacked** and choose the `extension/` folder inside it.

</details>

The first check of a paper takes a few seconds while it is downloaded and read; after a quiet spell the
shared server also needs a few seconds to wake up. Verdicts are then cached in your browser for a week.

### Run your own appraiser

The shared server is free and has limits (20 papers per request, 20 requests a minute) and no
risk-of-bias models, whose training data can't be published. Running the appraiser on your own computer
removes the limits, uses those models if you build them, and keeps everything on your machine. You need
[uv](https://docs.astral.sh/uv/getting-started/installation/), which installs the right Python for you.

```bash
git clone https://github.com/victoria-lpt/pubmed-appraiser.git
cd pubmed-appraiser
uv sync --extra web
uv run pubmed-appraiser download-models
uv run pubmed-appraiser serve       # leave this running while you browse
```

Then click the extension's icon, choose **Use this computer** and **Save and test**.

<details>
<summary><b>Privacy, servers and options</b></summary>

- The extension runs only on `pubmed.ncbi.nlm.nih.gov` and sends only the PubMed IDs of the papers on
  the page to the appraiser server: the shared one by default, or the one you set in its options.
- To use another server, set its `https://` address in the extension's **Options** (click the
  extension's icon). Chrome asks your permission for that one server.
- Full details: the extension's [privacy policy](docs/privacy.md).
- The appraiser downloads papers from free public sources: PubMed, PubMed Central, NIH iCite and
  ClinicalTrials.gov.
- A local appraiser caches responses in `~/.cache/pubmed-appraiser` (searches for a day, records for a
  week, full texts for a month). Clear it with `uv run pubmed-appraiser clear-cache`, or turn it off with
  `PUBMED_APPRAISER_CACHE=off`.

</details>

---

## Reading the verdict

| Verdict | Meaning |
|---|---|
| 🟢 **Supported** | Design and conduct are strong enough to back the conclusion |
| 🟡 **Mostly supported** | Reasonable evidence, but weaknesses mean it could change |
| 🟠 **Weakly supported** | Limited evidence — treat the conclusion as tentative |
| 🔴 **Not supported** | This study alone is not enough evidence for its conclusion |
| ⛔ **Unreliable** | Retracted, or the reported numbers have serious errors |
| ⚪ **No results yet** | A study protocol or design paper: it describes a plan, not findings |

**Narrative reviews** have no results of their own, so they are judged on the studies they cite for each
claim instead. They get 🟢 **Well backed**, 🟠 **Partly backed** or 🔴 **Weakly backed**.

![A narrative review on coffee: each claim in its conclusion with the strength of the studies cited for it](docs/screenshots/review-evidence.jpg)

> **What it is not.** The verdict says whether *this study* is enough to back *its own conclusion*.
> It does not say whether the conclusion is ultimately true, and it is no substitute for reading
> the paper. Use it to triage, and to know where to look.

---

## Other ways to use it

### Web page

With the appraiser running (`uv run pubmed-appraiser serve`), open <http://127.0.0.1:8765>. Paste a
PubMed link, a PMC link, a DOI or a PMID, or type a search to rank the top results.

![The full report for a randomised trial: Weakly supported, with the reasons for and against](docs/screenshots/verdict-card.png)

Search results are ranked from best supported to least. **Download CSV** saves them as a spreadsheet,
and every result has its own link you can share, e.g.
`http://127.0.0.1:8765/?q=https://pubmed.ncbi.nlm.nih.gov/30221596/`.

![Search results ranked from best supported to least](docs/screenshots/search-results.png)

### Bookmarklet

No extension at all: at the bottom of the appraiser's web page, drag **Check this paper** to your
bookmarks bar. Clicking it on any PubMed article opens that paper's verdict.

### Command line

```bash
# One or more papers: PubMed, PMC or DOI links, or plain IDs
uv run pubmed-appraiser appraise https://pubmed.ncbi.nlm.nih.gov/30221596/
uv run pubmed-appraiser appraise 10.1056/NEJMoa1800722 PMC6521546 31043513

# Search PubMed and rank the results
uv run pubmed-appraiser search "vitamin D supplementation depression" -n 10

# Many papers at once: one row per paper in a CSV (opens in Excel or Google Sheets)
uv run pubmed-appraiser batch --file my_papers.txt --out appraisals.csv

# JSON for your own analysis
uv run pubmed-appraiser appraise 30221596 --json
```

`download-models` fetches the pre-trained models from the
[models-v1 release](https://github.com/victoria-lpt/pubmed-appraiser/releases/tag/models-v1) and checks
their SHA-256 checksums. The appraiser runs on Python 3.11–3.13.

---

## How it works

The tool works in two stages. **Trained models read the paper** and turn free text into structure:
what kind of study it is, which sentences are results and which are the conclusion, and whether two
descriptions of an outcome mean the same thing. **Deterministic checks then compare that structure
with facts**: the paper's own numbers, its registration, and its statistics.

```mermaid
flowchart TD
    IN["Your input<br/>link · PMID · DOI · search"] --> FETCH

    FETCH["<b>Fetch</b><br/>PubMed abstract and indexing · PMC full text and tables<br/>NIH iCite citations · ClinicalTrials.gov record · papers a review cites"]

    FETCH --> READ

    subgraph READ["1 · Read the paper — trained models"]
        direction LR
        DESIGN["<b>Study type</b><br/>RCT, cohort, review…"]:::ml
        ROLES["<b>Sentence roles</b><br/>results vs conclusions"]:::ml
        MEANING["<b>Meaning matching</b><br/>same outcome?"]:::ml
        BIAS["<b>Risk of bias</b><br/>per Cochrane domain"]:::ml
    end

    READ --> CHECK

    subgraph CHECK["2 · Check the claim against facts — rules and arithmetic"]
        direction LR
        CLAIM["<b>Claim</b><br/>effect · link · no effect"]:::rule
        RESULT["<b>Main result</b><br/>does it back the claim?<br/>right direction?"]:::rule
        REG["<b>Registry</b><br/>registered vs published"]:::rule
        STATS["<b>Statistics</b><br/>do the numbers add up?"]:::rule
    end

    CHECK --> VERDICT["<b>Verdict</b><br/>GRADE-style: the design sets a ceiling<br/>for the kind of claim made; problems lower it"]:::rule
    VERDICT --> OUT["Web page · command line · JSON"]

    classDef ml fill:#EEEDFE,stroke:#534AB7,color:#26215C
    classDef rule fill:#E1F5EE,stroke:#0F6E56,color:#04342C
```

<sub>Purple: trained models. Green: deterministic rules and arithmetic.</sub>

### What gets checked

- **Does the design fit the claim?** A randomised trial can show that a treatment *causes* an effect.
  A survey can only show that two things are *linked*. A conclusion that claims more than its design can
  show is flagged as overstated.
- **Do the paper's own numbers back the conclusion?** The tool finds the main result — an effect size
  with its 95% confidence interval, a p-value, or a statement in words — and checks that it is
  statistically significant when the conclusion claims an effect, that it points the same way as the
  claim (e.g. "reduces" with a ratio below 1), and that the conclusion doesn't contradict it.
- **Does the paper match its registration?** Trials publish their plan on ClinicalTrials.gov before
  starting. The tool compares the two: registered before or after the trial began, primary outcome
  the same or apparently swapped for a secondary one, blinding claimed in the paper but not registered.
- **Do the statistics add up?** Reported p-values are recomputed from their test statistics, and
  reported means are checked for arithmetic possibility (the GRIM test).
- **What does a review stand on?** A narrative review is only as strong as the studies it cites, so the
  tool reads its reference list, fetches each cited paper and classifies it (meta-analysis, trial, cohort,
  lab study…). It splits the conclusion into separate claims, finds the review's own sentences that make
  each point, and grades each claim by the best evidence cited there. Claims of cause and effect need
  trials or meta-analyses of trials. Claims of a link can rest on good observational studies. It also
  checks items from SANRA, a published quality scale for narrative reviews, such as a described
  literature search and discussion of the level of evidence.
- **Special designs are judged on their own terms.** A Mendelian randomisation study may claim cause and
  effect, with a caveat about its genetic assumptions. It is checked for instrument strength, pleiotropy-robust
  methods and reverse-direction tests (after STROBE-MR). A diagnostic accuracy study is checked for a reference
  standard, blinded reading and consecutive enrolment (after QUADAS-2), and is flagged if it claims that using
  the test improves outcomes.
- **Were the standard safeguards used?** Randomisation, allocation concealment, blinding, a power
  calculation, adjustment for confounders, a systematic literature search — each with the sentence
  that shows it.

---

## How the models were trained

Every model follows the same recipe: **find labels that already exist, train a small model, and test
it on data it has never seen.** All of them are classical machine-learning models from
[scikit-learn](https://scikit-learn.org/), plus one small biomedical embedding model. They train in
minutes on a laptop CPU.

```mermaid
flowchart LR
    A["<b>Existing labels</b><br/>no hand-labelling"] --> B["<b>Features</b><br/>text → numbers"] --> C["<b>Small model</b><br/>fast, inspectable"] --> D["<b>Held-out test</b><br/>papers it never saw"] --> E["<b>Measured accuracy</b><br/>published here"]
```

<details>
<summary><b>Each model in detail</b></summary>

### 1 · Study type

```mermaid
flowchart LR
    Q["PubMed searches<br/>one per study type"] --> L["3,960 abstracts<br/>labelled by NLM indexers"]
    L --> F["TF-IDF<br/>word and word-pair weights"]
    F --> M["Logistic regression<br/>10 study types"]
    M --> T["Test: 20% held out<br/><b>82% accuracy</b>"]
```

PubMed's indexers tag every paper's study type. The model learns to recognise the type **from the
abstract alone**, so it also works on papers that haven't been indexed yet. When the indexing exists,
the tool simply uses it.

### 2 · Sentence roles

```mermaid
flowchart LR
    S["4,239 structured abstracts<br/>with section headings"] --> L["Each sentence labelled<br/>background · methods ·<br/>results · conclusions"]
    L --> F["TF-IDF + position<br/>in the abstract"]
    F --> M["Logistic regression<br/>+ ordered decoding"]
    M --> T["Test: 848 unseen abstracts<br/><b>93.5% of sentences</b>"]
```

Many abstracts have headings ("Results:", "Conclusions:"), and those headings label every sentence for
free. The model learns what results and conclusions sound like, so it can find them in abstracts
**without** headings — the majority of what a PubMed search returns. A final step (Viterbi decoding)
keeps the labels in a sensible order: results never come before methods.

### 3 · Meaning matching

```mermaid
flowchart LR
    A["Outcome texts<br/>e.g. “PUQE score”"] --> X["Expand acronyms<br/>from the paper itself"]
    X --> E["PubMedBERT embeddings<br/>meaning as numbers"]
    E --> C["Cosine similarity"]
    C --> K["Thresholds learned from<br/>242 trials vs random pairs<br/><b>AUC 0.97</b>"]
```

To tell whether "PUQE score" and "nausea and vomiting" are the same outcome, the tool first expands
acronyms using the paper's own definitions ("Pregnancy-Unique Quantification of Emesis"), then compares
meanings with a small biomedical embedding model
([NeuML/pubmedbert-base-embeddings-8M](https://huggingface.co/NeuML/pubmedbert-base-embeddings-8M),
about 30 MB, runs locally). The cut-offs were learned by comparing 242 real trials with their own
registrations and with other trials' registrations.

### 4 · Risk of bias, checked against Cochrane reviewers

```mermaid
flowchart LR
    R["RoBBR benchmark<br/>202 Cochrane-rated trials<br/>+ 496 more for training"] --> L["Expert labels<br/>low · high · unclear risk<br/>per bias domain"]
    L --> F["Sentences about each domain<br/>+ what the rules say"]
    F --> M["One model per domain<br/>or the rules, whichever<br/>agrees better"]
    M --> T["5-fold test, papers kept apart<br/><b>74.6% agreement</b><br/>(rules alone: 65.1%)"]
```

Cochrane reviewers judge each trial's risk of bias in standard domains. The
[RoBBR benchmark](https://github.com/RoBBR-Benchmark/RoBBR) pairs those judgements with the papers.
For each domain the tool tests both its hand-written rules and a trained model, and keeps whichever
agrees better with the experts — or neither, when both are close to chance:

| Domain | Rules | Model | Used |
|---|---|---|---|
| Random sequence generation | 0.76 | **0.76** | model |
| Allocation concealment | 0.65 | **0.72** | model |
| Blinding | 0.59 | **0.66** | model |
| Incomplete outcome data | 0.53 | 0.52 | neither |
| Selective reporting | 0.57 | 0.49 | neither (the registry check covers it) |

<sub>Balanced accuracy, where 0.50 is chance.</sub>

Reports show a domain judgement only when it is confident, together with how often that check agrees
with Cochrane reviewers.

</details>

---

## How well does it work?

Everything is measured against experts, and the weak results are reported as well as the strong ones.

| What was tested | Against | Result |
|---|---|---|
| Study type | NLM indexers, 792 unseen abstracts | 82% correct |
| Sentence roles | Abstract headings, 848 unseen abstracts | 93.5% of sentences correct |
| Outcome matching | 242 trials vs random pairs | AUC 0.97 |
| Risk of bias, 3 domains | Cochrane reviewers, 202 trials | 74.6% agreement (rules: 65.1%) |
| Outcome switching | 218 expert-checked trials ([HiddenOutcomeChanges](https://github.com/Martin-R-H/HiddenOutcomeChanges)) | catches 79% of "primary taken from a secondary"; right 46% of the time it fires |
| Whole verdict | Cochrane's overall rating, 197 trials | weak: AUC 0.60 |
| Learned risk estimate | Same 197 trials | AUC 0.66 |
| Review claims linked to their sources | Hand labels, 80 linked sentences in 12 random 2024 reviews | 95% of claims get at least one sentence that makes the point; 65% of linked sentences make it, 96% are on topic |

**What the weak numbers mean.** The verdict asks whether a study backs *its conclusion*; Cochrane's
rating covers *bias* only, and calls a trial high-risk if any one domain is. So the two are related but
not the same, and agreement is only partial. A model that combines all the checks predicts Cochrane's
rating a little better (AUC 0.66 vs 0.60); reports show it as a separate, clearly labelled estimate for
trials rather than letting it replace the verdict.

**The review check is the least tested.** No public gold standard exists for linking a review's claims
to its citations, so the numbers above come from one reader's labels (not blinded), on a small sample. Most
"on topic but not the point" sentences are neighbours pulled in for context, so a claim's grade can include
a study that sits next to the point rather than making it. The labels are in
`evaluation/review_matching_labels.json`, so you can check or redo them.

**Lessons the measurements taught.** The first outcome-switching flag looked reasonable but caught *none*
of 59 real switches; it was replaced by the structural check above. Late trial registration turned out
not to predict Cochrane's ratings, so it is still shown but no longer lowers the verdict.

---

## Reproduce the measurements

The trained risk-of-bias models use data licensed **CC BY-NC 4.0 (non-commercial)**, so they are not
published here. To build them, download `Main_task_Cochrane_train.json`, `Main_task_Cochrane_test.json`
and `Main_task_Non_Cochrane_test.json` from
[huggingface.co/datasets/RoBBR-Benchmark/RoBBR](https://huggingface.co/datasets/RoBBR-Benchmark/RoBBR)
into `data/robbr/`. Without them the tool falls back to its rules.

```bash
uv run pubmed-appraiser train-design         # study type (~1 min)
uv run pubmed-appraiser train-roles          # sentence roles (~1.5 min)
uv run pubmed-appraiser calibrate-outcomes   # outcome-matching thresholds (~1 min)
uv run pubmed-appraiser train-bias           # risk-of-bias domains (needs RoBBR)
uv run pubmed-appraiser train-risk           # learned risk estimate (needs RoBBR)
uv run pubmed-appraiser eval-verdict         # verdict vs Cochrane (needs RoBBR)
uv run pubmed-appraiser eval-registry        # registry check vs Cochrane (needs RoBBR)
uv run pubmed-appraiser eval-switching       # outcome switching (needs HiddenOutcomeChanges in data/switching/)
uv run pubmed-appraiser eval-review-matching # review claim linking vs the hand labels (--dump FILE for a new sample)
```

Optional extras:

- `NCBI_API_KEY` — a free key from your NCBI account makes PubMed access faster.
- `NCBI_EMAIL` — a contact address NCBI can reach you at if you send a lot of requests.
- `PUBMED_APPRAISER_MODEL_DIR` — where models are kept (default: `models/` in a source checkout,
  otherwise `~/.local/share/pubmed-appraiser/models`).
- To run a server for other people, see [docs/hosting.md](docs/hosting.md) (Docker, Google Cloud Run, limits).
- `PUBMED_APPRAISER_LLM=ollama` — adds checklist judgements from a local model via
  [Ollama](https://ollama.com) (`ollama pull llama3.1:8b`); every quote it gives is verified against the paper.
- `PUBMED_APPRAISER_EMBEDDINGS=off` — use word matching instead of the embedding model.

## Development

```bash
uv run pytest                 # offline tests
uv run pytest -m network      # live PubMed tests
uv run ruff check src tests
```

GitHub Actions runs the linter and the tests on every push, without models or network access.

## Limitations

- **Abstract-only papers** are judged on less information: safeguards may have been used but not mentioned.
- **Rules detect mentions, not quality.** "Randomised" in the text doesn't prove randomisation was done well.
- **The main result is found automatically** and can be the wrong one, especially when an abstract gives
  results only in words. Most trial tables list group means rather than effect sizes, so reading tables
  rarely helps.
- **Direction checks** cover ratios (HR, OR, RR) and firm claims only; "may"/"should" statements and
  mean differences are notes at most.
- **Registry checks** use the current registry record. ClinicalTrials.gov offers no public version
  history, so edits made after a trial started can't be seen.
- **Risk-of-bias models** learned from about 700 trials; incomplete outcome data and selective reporting
  could not be judged reliably from text.
- **Review claims are linked to citations by wording and meaning**, so a claim can miss a citation
  that makes the point in different words, or pick up a nearby one. "Where the review says it" shows
  the sentences used, so you can check. Linking needs PMC full text. Otherwise only the overall
  reference list is profiled.
- **Mendelian randomisation and diagnostic-accuracy studies** are recognised by their wording, not by the
  trained classifier. On 2024 PubMed samples this caught 60/60 MR studies and 48/60 diagnostic-accuracy
  studies, with no false alarms among 120 cohort and prediction-model papers.
- **GRIM flags** apply only to whole-number data; a flag means "check this", not misconduct.

## License

MIT — see [LICENSE](LICENSE). The pre-trained models in the release are covered by the same licence.
Third-party data (RoBBR, HiddenOutcomeChanges) keeps its own terms and is not included.

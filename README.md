# pubmed-appraiser

[![tests](https://github.com/victoria-lpt/pubmed-appraiser/actions/workflows/tests.yml/badge.svg)](https://github.com/victoria-lpt/pubmed-appraiser/actions/workflows/tests.yml)

Paste a PubMed link and find out whether the study has **enough evidence to back its own
conclusion** — and why.

It reads the authors' conclusion, works out what kind of claim it makes (an effect, a
link, or no effect), and checks it against facts it can verify: the study design, the
safeguards reported, the paper's own effect sizes and confidence intervals, whether the
statistics add up, and what the authors registered before the study began.

It needs no paid API keys: data comes from free NIH services (PubMed, PMC, iCite) and
ClinicalTrials.gov. An optional local LLM (Ollama) can add checklist judgements.

> **What the verdict means.** It is an automated appraisal in the spirit of GRADE and
> Cochrane risk-of-bias tools. It says whether *this study* is enough to back *its
> conclusion* — not whether the conclusion is ultimately true. Use it to triage and to
> know where to look, not as a substitute for reading the paper.

## Verdicts

| Verdict | Meaning |
|---|---|
| 🟢 Supported | Design and conduct are strong enough to back the conclusion |
| 🟡 Mostly supported | Reasonable evidence, but weaknesses mean it could change |
| 🟠 Weakly supported | Limited evidence — treat the conclusion as tentative |
| 🔴 Not supported | This study alone is not enough evidence for its conclusion |
| ⛔ Unreliable | Retracted, or the reported numbers have serious errors |

Every verdict lists **why it holds up** and **why to be careful**, each reason tied to a
quoted sentence, a number from the paper, or the registry record.

## Architecture

```mermaid
flowchart TD
    IN["Link, PMID, DOI or search"] --> FETCH

    FETCH["<b>Fetch layer</b> · httpx, ElementTree<br/>PubMed E-utilities · PMC full text · NIH iCite · ClinicalTrials.gov API v2"]

    FETCH --> UNDERSTAND

    subgraph UNDERSTAND["1 · Understand the paper (trained models)"]
        direction LR
        DESIGN["<b>Study type</b><br/>scikit-learn TF-IDF +<br/>logistic regression"]:::ml
        ROLES["<b>Sentence roles</b><br/>scikit-learn + Viterbi<br/>background / methods /<br/>results / conclusions"]:::ml
        EMB["<b>Meaning matching</b><br/>PubMedBERT embeddings<br/>(Model2Vec, local) +<br/>acronym expansion"]:::ml
    end

    UNDERSTAND --> CHECK

    subgraph CHECK["2 · Check the claim against facts"]
        direction LR
        CLAIM["<b>Claim type</b><br/>effect / link /<br/>no effect"]:::rule
        RESULTS["<b>Results vs claim</b><br/>effect sizes, 95% CI,<br/>p-values, direction"]:::rule
        REG["<b>Registry</b><br/>registered vs<br/>published"]:::rule
        STATS["<b>Statistics</b><br/>SciPy p-value<br/>recompute, GRIM"]:::rule
        SAFE["<b>Safeguards</b><br/>28 rules with<br/>quoted evidence"]:::rule
    end

    CHECK --> VERDICT["<b>Verdict engine</b><br/>GRADE-style rules · Pydantic models"]:::rule
    OPT["<b>Optional</b>: local LLM (Ollama) · bias calibration (gradient boosting)"]:::opt -.-> VERDICT
    VERDICT --> CLI["<b>Command line</b><br/>Typer"]
    VERDICT --> WEB["<b>Web UI</b><br/>FastAPI + plain JS"]

    classDef ml fill:#EEEDFE,stroke:#534AB7,color:#26215C
    classDef rule fill:#E1F5EE,stroke:#0F6E56,color:#04342C
    classDef opt fill:#F1EFE8,stroke:#888780,color:#2C2C2A,stroke-dasharray: 4 3
```

Purple = trained models, green = deterministic checks, grey = optional. The models turn
free text into structure — which sentence is a result, what the conclusion claims, whether
two outcome descriptions mean the same thing — and the checks then compare that structure
with verifiable facts. All models run locally; the same paper always gets the same verdict.

### Trained models and how well they work

| Model | Trained on | Held-out result |
|---|---|---|
| Study type (TF-IDF + logistic regression) | 3,960 PubMed abstracts labelled by NLM indexers | 82% accuracy, 10 study types |
| Sentence roles (TF-IDF + logistic regression + ordered Viterbi decoding) | 4,239 structured PubMed abstracts (NLM section labels), split by abstract | 93.5% sentence accuracy on 848 unseen abstracts |
| Outcome matching (PubMedBERT-8M embeddings + Schwartz–Hearst acronym expansion) | Thresholds learned from 242 real trials: paper's primary outcome vs its own registration vs a random trial's | AUC 0.97; flags 1.2% of real pairs as switched (the old word-overlap rule: AUC 0.90, flagged 26%) |
| Risk of bias per Cochrane domain (rules or TF-IDF + logistic regression, chosen per domain) | 956 Cochrane judgements on 202 trials, plus 2,033 non-Cochrane judgements on 496 trials for training only (RoBBR) | Agrees with Cochrane reviewers 74.6% of the time on the domains used (the rules alone: 65.1%) — see below |

Retrain or recalibrate any time:

```bash
uv run pubmed-appraiser train-design         # study-type classifier
uv run pubmed-appraiser train-roles          # sentence-role model
uv run pubmed-appraiser calibrate-outcomes   # outcome-matching thresholds
uv run pubmed-appraiser train-bias           # risk-of-bias domains (needs the RoBBR data, see below)
```

### What each module does

| Module | Technology | What it does |
|---|---|---|
| Fetch | `httpx`, `xml.etree` | PubMed metadata, abstract, publication types, MeSH, registry IDs, retraction notices; PMC open-access full text (JATS XML); iCite citation metrics; ClinicalTrials.gov records |
| Study type | `scikit-learn` | Uses NLM indexing when present, otherwise the trained classifier |
| Sentence roles | `scikit-learn`, Viterbi decoding | Finds the results and conclusion sentences in abstracts without headings (most abstracts returned by relevance search are unstructured) |
| Meaning matching | `model2vec` with `NeuML/pubmedbert-base-embeddings-8M` | Expands acronyms using the paper's own definitions, then compares outcome descriptions by meaning — e.g. “PUQE score” vs “nausea and vomiting” |
| Claim type | Python regex | Classifies the authors' main claim as effect, link, no effect or descriptive, noting cautious wording |
| Results vs claim | regex + arithmetic + models above | Extracts effect sizes with 95% CIs, p-values or significance statements — from the abstract, the full text and PMC results tables (effect and p-value columns); picks the result closest in meaning to the stated primary outcome; flags conclusions that go beyond it (spin), contradict it, or omit the primary outcome |
| Direction of effect | regex + meaning matching | Splits the conclusion into claims (“may increase central obesity”, “unlikely to affect metabolic syndrome”), pairs each with the result *for the same outcome*, and checks that a claimed rise or fall matches the ratio's side of 1 — reading survival hazard ratios as the risk of death. Results about a different outcome are not counted as support |
| Registry | ClinicalTrials.gov API v2 + meaning matching | Late registration (shown, not scored), a reported primary that resembles a registered *secondary* outcome (possible switch, shown, not scored), blinding/randomisation mismatches, under-recruitment, early termination, unposted results |
| Statistics | `scipy.stats` | Recomputes p-values from reported t, F, r, χ², z statistics (statcheck-style) and tests means for arithmetic possibility (GRIM) |
| Safeguards | Python regex | Randomisation, allocation concealment, blinding, ITT, registration, power calculation, confounder adjustment, systematic search, risk-of-bias assessment, data availability, spin wording — with negation handling |
| Local LLM (optional) | Ollama HTTP API | Checklist judgements; every quote is verified against the paper text |
| Risk-of-bias domains | `scikit-learn`, RoBBR expert labels | For randomised trials: judges random sequence generation, allocation concealment and blinding, using whichever of the rules or the trained model agreed better with Cochrane reviewers; shows a judgement only when it is confident, with how often that check agrees with the experts |
| Calibration (optional) | `scikit-learn` gradient boosting + isotonic | Learns from expert risk-of-bias labels and reports cross-validated AUC |
| Verdict | Pydantic | GRADE logic: design sets the starting point *for the kind of claim made*, then downgrades for spin, registry red flags, missing safeguards, small samples and statistical errors |

## Setup

```bash
uv sync --extra web
uv run pubmed-appraiser download-models      # pre-trained models from the GitHub release (checksum-verified)
```

Or train them yourself (about 4 minutes in total):

```bash
uv run pubmed-appraiser train-design
uv run pubmed-appraiser train-roles
uv run pubmed-appraiser calibrate-outcomes
```

The risk-of-bias model is not published (its training data is non-commercial); build it with
`train-bias` as described below, or the tool falls back to the safeguard rules.

The first run downloads the 8M-parameter embedding model (~30 MB) from Hugging Face and
caches it; after that everything runs offline. Set `PUBMED_APPRAISER_EMBEDDINGS=off` to
use word-overlap matching instead.

Optional: set `NCBI_API_KEY` (free, from your NCBI account) for faster PubMed access.

## Usage

```bash
uv run pubmed-appraiser search "vitamin D supplementation depression" -n 10
uv run pubmed-appraiser appraise https://pubmed.ncbi.nlm.nih.gov/21249663/
uv run pubmed-appraiser appraise https://doi.org/10.1056/NEJMoa1800722 PMC6521546 31043513 --json
uv run pubmed-appraiser serve                # web UI at http://127.0.0.1:8765
```

`appraise` and the web UI accept PubMed links, PMC links, Europe PMC links, DOI links or
bare DOIs, PMIDs and PMCIDs — paste one or many. In the web UI, pasting links into the box
appraises those papers; typing words runs a search.

### Optional local LLM

```bash
ollama pull llama3.1:8b
PUBMED_APPRAISER_LLM=ollama uv run pubmed-appraiser appraise 31043513
```

`OLLAMA_MODEL` and `OLLAMA_HOST` override the defaults.

### How well it agrees with Cochrane reviewers

The [RoBBR benchmark](https://github.com/RoBBR-Benchmark/RoBBR) pairs 202 trial reports with the
risk-of-bias judgements Cochrane reviewers made about them (low, high or unclear risk in each
domain). `train-bias` measures the safeguard rules against those 956 judgements, trains one model per
domain, and keeps whichever agrees better with the experts — or neither, when both are close to chance.
All numbers are 5-fold cross-validated with papers kept apart, so every paper is judged by a model
that never saw it.

| Cochrane domain | Rules | Trained model | Model AUC | Used |
|---|---|---|---|---|
| Random sequence generation | 0.76 | **0.76** | 0.86 | model |
| Allocation concealment | 0.65 | **0.72** | 0.81 | model |
| Blinding | 0.59 | **0.66** | 0.71 | model |
| Incomplete outcome data | 0.53 | 0.52 | 0.61 | neither (too close to chance) |
| Selective reporting | 0.57 | 0.49 | 0.57 | neither — the registry check covers this |

Balanced accuracy on the 202 Cochrane-rated trials (0.50 = chance). The models also train on RoBBR's
496 non-Cochrane-reviewed trials (2,033 judgements), which are never used for testing. On the three
domains used, agreement with Cochrane reviewers rises from **65.1% (rules) to 74.6%** (70.1% before the
extra training papers). Each judgement in a report says how often that check agrees with the experts,
and only confident ones (below 35% or above 65% chance of low risk) are shown.

To reproduce, download `Main_task_Cochrane_train.json`, `Main_task_Cochrane_test.json` and
`Main_task_Non_Cochrane_test.json` from
[huggingface.co/datasets/RoBBR-Benchmark/RoBBR](https://huggingface.co/datasets/RoBBR-Benchmark/RoBBR)
into `data/robbr/`, then run `uv run pubmed-appraiser train-bias`. The RoBBR data is licensed
**CC BY-NC 4.0 (non-commercial)**, so neither the data nor the model trained on it is included in this
repository; without it the tool falls back to the rules.

### The verdict as a whole vs Cochrane reviewers

`uv run pubmed-appraiser eval-verdict` runs the full appraisal on 197 RoBBR trials and compares the verdict
with Cochrane's overall risk-of-bias rating (high if any domain is high, low if all are low). Domain
judgements come from models that never saw the paper being judged.

| Verdict | Trials | Cochrane: low risk | Cochrane: high risk |
|---|---|---|---|
| Supported | 35 | 20% | 49% |
| Mostly supported | 80 | 25% | 46% |
| Weakly supported | 63 | 6% | 62% |
| Not supported | 18 | 17% | 44% |

The verdict goes the right way but only weakly (Spearman 0.11; AUC 0.60 for picking out Cochrane's
low-risk trials). That is expected in part: the verdict asks whether a study backs *its conclusion*,
which also depends on claim wording and the paper's own numbers, while Cochrane's rating covers bias
alone and calls a trial high risk if any single domain is (52% of these trials). The domain bias model
did not move any verdict on this set.

### Learning how to combine the checks

`uv run pubmed-appraiser train-risk` turns every check on each of those 197 trials into numbers
(safeguards, design, claim fit, main-result significance, registry flags, domain judgements) and learns
how to combine them to predict Cochrane's overall rating, with repeated 5-fold cross-validation.

| Predicting | Hand-set verdict | Logistic regression | Gradient boosting |
|---|---|---|---|
| Low risk overall (AUC) | 0.60 | **0.66 ± 0.04** | 0.65 ± 0.04 |
| Not high risk (AUC) | 0.54 | 0.57 ± 0.03 | **0.59 ± 0.02** |

A learned combination beats the hand-set rules, but only modestly, and with 34 low-risk trials the
uncertainty is large (± about 0.04). The blinding judgement is the strongest single input. Because this
predicts Cochrane's risk-of-bias rating rather than whether a study backs its conclusion, it does not
replace the verdict: for randomised trials, reports add a separate line, "Estimated chance that Cochrane
reviewers would rate this trial at low risk of bias", with its measured accuracy. Like the bias model it
is trained on RoBBR (CC BY-NC 4.0) and stays local.

### Outcome switching vs expert-checked trials

`uv run pubmed-appraiser eval-switching` uses the HiddenOutcomeChanges reference set (Holst et al., PLoS
Medicine 2023): 218 trials where reviewers compared registered and published outcomes; 59 had a major
switch (new primary, primary taken from or moved to a secondary, primary dropped, or measurement changed).

- **A low meaning-match score alone does not find switches** (AUC 0.67; the first version's threshold
  caught none of the 59). Switched outcomes are usually *related* outcomes from the same trial.
- **"The reported primary looks more like a registered secondary"** works better: it catches 79% of
  primary-from-secondary switches and 36% of all major switches, and is right 46% of the time when it
  fires (base rate 27%), with false alarms on 16% of unchanged trials. Reports show it as a concern to
  check; it does not lower the verdict.

The HiddenOutcomeChanges file has no stated licence, so it is used locally only (`data/switching/`).

### Calibrating against expert ratings

Prepare `labels.csv` with `pmid,label` (1 = low risk of bias / good quality, 0 = high
risk / poor), e.g. from Cochrane risk-of-bias tables or the RoBBR benchmark:

```bash
uv run pubmed-appraiser calibrate labels.csv
```

It prints cross-validated AUC for the learned model next to the hand-weighted score, so
you can see whether the ML actually helps.

## Examples

All output below is real, produced by `pubmed-appraiser` on live PubMed and ClinicalTrials.gov data.

### Search and rank a topic

```bash
uv run pubmed-appraiser search "coffee consumption cross-sectional" -n 8
```

| Verdict | Study type | Claim | PMID | Title |
|---|---|---|---|---|
| Supported | meta analysis | association | 37447390 | Coffee Consumption and Risk of Hypertension in Adults: Systematic Review and Met |
| Supported | meta analysis | no effect | 40007731 | Coffee Consumption, General Obesity and Abdominal Obesity in Adults: A Systemati |
| Weakly supported | cross sectional | descriptive | 35458223 | Caffeine Intake among Undergraduate Students: Sex Differences, Sources, Motivati |
| Weakly supported | cross sectional | descriptive | 38624077 | Coffee Consumption Among Adolescents: A Cross-Sectional Study. |
| Not supported | cross sectional | effect | 39390756 | Association between coffee consumption and metabolic syndrome: A cross-sectional |
| Not supported | cross sectional | no effect | 37916247 | Caffeine Consumption and Depression, Anxiety, and Stress Levels Among University |
| Not supported | narrative review | association | 34455881 | Coffee consumption, health benefits and side effects: a narrative review and upd |
| Not supported | cross sectional | descriptive | 38396066 | Coffee Consumption in Association with Serum Iron Levels: A Cross-sectional Stud |

Meta-analyses that support their claims rise to the top; cross-sectional studies that
claim an effect, or report a link their main result does not show, sink.

### A large trial that backs its "no effect" conclusion

```bash
uv run pubmed-appraiser appraise https://pubmed.ncbi.nlm.nih.gov/30221596/
```

**🟢 Verdict: Supported**
The study's design and conduct are strong enough to back its conclusion.

**What the authors conclude** (claims no effect):
> Aspirin use in healthy elderly persons did not prolong disability-free survival over a period of 5 years but led to a higher rate of major hemorrhage than placebo. (Funded by the National Institute on Aging and others; ASPREE ClinicalTrials.gov number, NCT01038583 .).

**Checked against**
- Main result (closest in meaning to the stated primary outcome): hazard ratio 1.01 (95% CI 0.92 to 1.11) — not statistically significant
- Registry: [NCT01038583](https://clinicaltrials.gov/study/NCT01038583) — Aspirin in Reducing Events in the Elderly

**Why it holds up**
- ✔ This is a randomised controlled trial — random allocation is the most reliable single-study way to show cause and effect.
- ✔ The 'no effect' conclusion matches the first reported result — hazard ratio 1.01 (95% CI 0.92 to 1.11).
- ✔ Registered before the study began (2009-12-21, start 2010-01), so the plan was public before any results.
- ✔ The paper's primary outcome matches the registered one (“The primary endpoint is death from any cause or incident, dementia or persistent physical disability.”; similarity 0.86 by embedding).
- ✔ Reports key safeguards: random allocation described; blinding / masking; prospective registration / protocol; intention-to-treat analysis; sample size / power calculation.
- ✔ Large study (about 19,114 people).

**Why to be careful**
- ✘ Not reported: method of random sequence generation stated; allocation concealment.

_Safeguards reported: 64/100 · based on full text · n ≈ 19,114_

### A trial with registry red flags

```bash
uv run pubmed-appraiser appraise https://pubmed.ncbi.nlm.nih.gov/36078602/
```

The abstract has no section headings; its conclusion and results were found by the
sentence-role model. The registry check finds the trial was registered five years after it
started (shown, but not scored — see the registry evaluation), and that the registry records it as
open label although the paper describes blinding.

**🟠 Verdict: Weakly supported**
The evidence is limited — treat the conclusion as tentative, not established.

**What the authors conclude** (claims an effect (X changes Y)):
> The P6 acupressure was efficacious in alleviating nausea and vomiting among hyperemesis gravidarum women. The trial was retrospectively registered on ClinicalTrials.gov (NCT05175079).

**Checked against**
- Main result (first p-value in the results): p8hours= 0.001 — statistically significant
- Registry: [NCT05175079](https://clinicaltrials.gov/study/NCT05175079) — Acupressure in Hyperemesis Gravidarum

**Why it holds up**
- ✔ This is a randomised controlled trial — random allocation is the most reliable single-study way to show cause and effect.
- ✔ An effect claim (“efficacious”) is the kind of conclusion this design is built to test.
- ✔ The conclusion is backed by the first reported result: p8hours= 0.001, which is statistically significant.
- ✔ The paper's primary outcome matches the registered one (“Degree of nausea and vomiting”; similarity 0.30 by embedding).
- ✔ Random sequence generation: likely low risk of bias (94%; this check agrees with Cochrane reviewers about 8 times in 10).
- ✔ Allocation concealment: likely low risk of bias (67%; this check agrees with Cochrane reviewers about 7 times in 10).
- ✔ Reports key safeguards: random allocation described; blinding / masking; prospective registration / protocol; method of random sequence generation stated; intention-to-treat analysis.

**Why to be careful**
- ✘ Registered late: the study started 2016-10-01 but was only registered on 2021-12-13 (~63 months later), so the outcomes could have been chosen after data were already coming in.
- ✘ The paper describes blinding, but the registry records the trial as open label (no masking).
- ✘ Several expected quality safeguards are missing or not reported (59/100).
- ✘ Not reported: sample size / power calculation.

_Safeguards reported: 59/100 · based on full text_

### A conclusion that goes further than the main result

```bash
uv run pubmed-appraiser appraise 42884592
```

**🔴 Verdict: Not supported**
This study on its own is not enough evidence for its conclusion.

**What the authors conclude** (claims a link (X is associated with Y)):
> Vitamin D deficiency was associated with greater depressive symptom burden. However, the association was imprecise, attenuated after sleep adjustment, and absent when 25(OH)D was modeled continuously; causality cannot be established.

**Checked against**
- Main result (first result in the results section): β 4.69 (95% CI -0.16 to 9.55) — not statistically significant

**Why it holds up**
- ✔ The conclusion is framed as a link (“associated”), which matches what a cross-sectional study can show.
- ✔ Reports key safeguards: confounders adjusted for; follows a reporting guideline; sensitivity analyses; effect sizes with confidence intervals; data / code availability.

**Why to be careful**
- ✘ The conclusion points to a link, but the first reported result — β 4.69 (95% CI -0.16 to 9.55) — includes 0 (no difference). The cautious wording (“imprecise”) softens this, but the main result does not show it. The conclusion seems to rest on other, secondary results (3 significant).
- ✘ Small study (about 91 people), so the results are imprecise and may not hold up.

_Safeguards reported: 61/100 · based on full text · n ≈ 91_

### JSON for your own analysis

```bash
uv run pubmed-appraiser appraise 30221596 --json | jq '.[0].verdict.label, .[0].results_check.primary.text'
```

## Development

```bash
uv run pytest                 # offline unit tests
uv run pytest -m network      # live PubMed tests
```

## Limitations

- Abstract-only appraisals under-count safeguards that were done but not reported there.
- Regex signals detect *mentions*, not correct execution ("not blinded" vs "blinded" is
  handled only partly).
- The sentence-role model is trained on structured abstracts and applied to unstructured
  ones, so its accuracy there is likely somewhat below the 93.5% measured.
- The small static embedding model misses some medical synonyms (e.g. “emesis” = vomiting);
  acronym expansion from the paper's own text covers the most common case.
- Registry checks compare the *current* registry record; earlier edits to it are not seen.
  ClinicalTrials.gov's public API has no version history, and the history behind its website blocks
  automated access, so this cannot be added on a supported source.
- Most trial tables report group means rather than effect sizes or a p-value column, so reading
  tables rarely changes the main result chosen (0 of 19 recent open-access trials in a spot check).
- Direction checks only cover ratios (HR, OR, RR) and firm claims; “may”/“should” statements and
  mean differences (whose sign depends on which group is subtracted) are reported as notes at most.
  On 45 recent papers it raised no false contradictions after tuning, but true contradictions are rare,
  so its hit rate on real ones is not yet measured.
- Mendelian randomisation studies are treated as plain observational ones.
- GRIM only applies to integer-valued data; a GRIM flag means "check this", not misconduct.
- The design classifier is trained on weak labels from PubMed indexing.
- The risk-of-bias models learned from only 202 trials; incomplete outcome data and selective
  reporting could not be judged reliably from text and are left to other checks.

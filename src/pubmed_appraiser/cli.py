"""Command-line interface: `pubmed-appraiser --help`."""

from __future__ import annotations

import json
from pathlib import Path

import typer

app = typer.Typer(add_completion=False, help="Appraise the quality of PubMed studies.", no_args_is_help=True)


def _emit(appraisals, as_json: bool) -> None:
    from .report import to_markdown

    if as_json:
        typer.echo(json.dumps([a.model_dump(mode="json") for a in appraisals], indent=2))
        return
    if not appraisals:
        typer.echo("No papers found.")
    for a in appraisals:
        typer.echo(to_markdown(a))


@app.command()
def appraise(
    refs: list[str] = typer.Argument(..., help="PubMed / PMC / DOI links, PMIDs or PMCIDs"),
    as_json: bool = typer.Option(False, "--json", help="Output JSON instead of Markdown"),
    no_full_text: bool = typer.Option(False, "--abstract-only", help="Skip PMC full-text download"),
) -> None:
    """Appraise specific papers: paste PubMed links, PMC links, DOIs or PMIDs."""
    from .pipeline import appraise_references

    results, problems = appraise_references(" ".join(refs), full_text=not no_full_text)
    for p in problems:
        typer.echo(f"⚠ {p}", err=True)
    _emit(results, as_json)
    if not results:
        raise typer.Exit(1)


@app.command()
def batch(
    refs: list[str] = typer.Argument(None, help="PubMed / PMC / DOI links or IDs (or use --file)"),
    file: Path = typer.Option(None, "--file", "-f", exists=True, help="Text or CSV file with one link or ID per line"),
    out: Path = typer.Option(Path("appraisals.csv"), "--out", "-o", help="Where to write the CSV"),
    no_full_text: bool = typer.Option(False, "--abstract-only"),
) -> None:
    """Appraise many papers at once and save one row per paper to a CSV (opens in Excel / Sheets)."""
    import csv

    from .pipeline import appraise_references
    from .report import CSV_COLUMNS, to_csv_row

    text = " ".join(refs or [])
    if file:
        text += "\n" + file.read_text(encoding="utf-8", errors="replace")
    if not text.strip():
        raise typer.BadParameter("Give links or IDs, or --file with one per line")
    results, problems = appraise_references(text, full_text=not no_full_text, max_refs=500)
    for p in problems:
        typer.echo(f"⚠ {p}", err=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
        w.writeheader()
        for a in results:
            w.writerow(to_csv_row(a))
    counts: dict[str, int] = {}
    for a in results:
        counts[a.verdict.label] = counts.get(a.verdict.label, 0) + 1
    typer.echo(f"Wrote {len(results)} papers to {out}: " + ", ".join(f"{v} {k}" for k, v in counts.items()))


@app.command()
def search(
    query: str = typer.Argument(..., help='PubMed query, e.g. "vitamin D depression"'),
    limit: int = typer.Option(10, "--limit", "-n", min=1, max=200),
    as_json: bool = typer.Option(False, "--json"),
    no_full_text: bool = typer.Option(False, "--abstract-only"),
) -> None:
    """Search PubMed and appraise the top results, best-supported first."""
    from .pipeline import search_and_appraise

    results = search_and_appraise(query, limit=limit, full_text=not no_full_text)
    results.sort(key=lambda a: (-a.verdict.rank, -a.quality_score))
    if not as_json:
        typer.echo("| Verdict | Study type | Claim | PMID | Title |\n|---|---|---|---|---|")
        for a in results:
            typer.echo(
                f"| {a.verdict.label} | {a.design.design.value.replace('_', ' ')} | {a.claim.kind.replace('_', ' ')} "
                f"| {a.paper.pmid} | {a.paper.title[:80]} |"
            )
        typer.echo("")
    _emit(results, as_json)


@app.command("download-models")
def download_models_cmd(overwrite: bool = typer.Option(False, help="Replace models that already exist")) -> None:
    """Download the pre-trained study-type and sentence-role models and outcome thresholds (checksum-verified)."""
    from .ml.release import RELEASE_TAG, download_models

    got = download_models(overwrite=overwrite)
    typer.echo(f"Downloaded {', '.join(got)} from release {RELEASE_TAG}" if got else "Models already present.")


@app.command("eval-review-matching")
def eval_review_matching(
    dump: Path = typer.Option(None, help="Write a fresh sample (claims + matched sentences) here for labelling"),
) -> None:
    """Score review claim-to-sentence linking against the hand labels (or dump a new sample to label)."""
    import json

    from .ml.review_eval import sample, score

    if dump:
        rows = sample()
        dump.write_text(json.dumps(rows, indent=1))
        typer.echo(f"Wrote {len(rows)} claims to {dump}.")
        return
    s = score()
    typer.echo(
        f"{s['reviews']} reviews, {s['claims_extracted']} claims extracted ({s['not_claims']} not real claims), "
        f"{s['sentences']} linked sentences.\n"
        f"Sentence makes the claim's point: {s['relevant']:.0%}; on topic: {s['on_topic']:.0%}.\n"
        f"Claims with at least one relevant sentence: {s['claims_with_relevant_match']:.0%}."
    )


@app.command("clear-cache")
def clear_cache() -> None:
    """Delete cached PubMed / PMC / iCite responses (they also expire on their own)."""
    from .cache import HttpCache, cache_dir

    n = HttpCache().clear()
    typer.echo(f"Removed {n} cached responses from {cache_dir()}.")


@app.command("train-design")
def train_design(
    per_class: int = typer.Option(400, help="Abstracts to download per study-design class"),
    data: Path = typer.Option(Path("data/design_dataset.jsonl"), help="Where to cache the dataset"),
    refresh: bool = typer.Option(False, help="Re-download even if the dataset exists"),
) -> None:
    """Train the study-design classifier on PubMed abstracts labelled by NLM indexing."""
    from .ml.train_design import build_dataset, load_dataset, train

    if data.exists() and not refresh:
        rows = load_dataset(data)
        typer.echo(f"Using cached dataset {data} ({len(rows)} abstracts)")
    else:
        typer.echo("Downloading labelled abstracts from PubMed…")
        rows = build_dataset(per_class, data)
    result = train(rows)
    typer.echo("\nHeld-out evaluation (20% test split):\n")
    typer.echo(result["report"])
    typer.echo("Model saved to models/design_classifier.joblib")


@app.command("train-roles")
def train_roles(
    abstracts: int = typer.Option(4000, help="Structured abstracts to download for training"),
    data: Path = typer.Option(Path("data/sentence_roles.jsonl"), help="Where to cache the dataset"),
    refresh: bool = typer.Option(False, help="Re-download even if the dataset exists"),
) -> None:
    """Train the sentence-role model (background / methods / results / conclusions) on structured abstracts."""
    from .ml.sentence_roles import build_dataset, load_dataset, train

    if data.exists() and not refresh:
        rows = load_dataset(data)
        typer.echo(f"Using cached dataset {data} ({len(rows)} abstracts)")
    else:
        typer.echo("Downloading structured abstracts from PubMed…")
        rows = build_dataset(abstracts, data)
    result = train(rows)
    typer.echo(f"\nHeld-out abstracts: {result['n_test_abstracts']}")
    typer.echo(
        f"Sentence accuracy: {result['accuracy_raw']:.3f} per sentence, {result['accuracy_ordered']:.3f} with ordered decoding\n"
    )
    typer.echo(result["report"])
    typer.echo("Model saved to models/sentence_roles.joblib")


@app.command("train-bias")
def train_bias(
    data: Path = typer.Option(Path("data/robbr"), help="Folder with the RoBBR Main_task_Cochrane_*.json files"),
    use_extra: bool = typer.Option(True, "--extra/--no-extra", help="Also train on Main_task_Non_Cochrane_test.json"),
) -> None:
    """Measure the safeguard rules against Cochrane reviewers and train per-domain risk-of-bias models (RoBBR)."""
    from .ml.bias_model import cross_validate_and_train, load_robbr

    files = sorted(data.glob("Main_task_Cochrane_*.json"))
    if not files:
        raise typer.BadParameter(f"No Main_task_Cochrane_*.json in {data} (see README: Bias model)")
    rows = [r for f in files for r in load_robbr(f)]
    extra_file = data / "Main_task_Non_Cochrane_test.json"
    extra = load_robbr(extra_file) if use_extra and extra_file.exists() else []
    rep = cross_validate_and_train(rows, extra_rows=extra)
    if extra:
        typer.echo(
            f"Extra training data (never tested on): {rep['n_extra_training_papers']} papers, "
            f"{rep['n_extra_training_judgements']} judgements from non-Cochrane reviews"
        )
    typer.echo(f"{rep['n_papers']} papers, {rep['n_judgements']} expert judgements, 5-fold cross-validation by paper\n")
    typer.echo(f"{'domain':<26}{'rules':>7}{'model':>7}{'AUC':>6}  used")
    for k, r in rep["domains"].items():
        typer.echo(
            f"{k:<26}{r['rules_balanced_accuracy']:>7.2f}{r['model_balanced_accuracy']:>7.2f}{r['model_auc']:>6.2f}  {r['used']}"
        )
    o = rep["overall_used_domains"]
    typer.echo(
        f"\nAgreement with Cochrane reviewers on the domains used: rules {o['rules_accuracy']:.1%} -> shipped "
        f"{o['shipped_accuracy']:.1%} (balanced {o['rules_balanced_accuracy']:.2f} -> {o['shipped_balanced_accuracy']:.2f})"
    )
    typer.echo("Saved to models/bias_domains.joblib (local only: the RoBBR data is CC BY-NC 4.0)")


@app.command("eval-registry")
def eval_registry(
    data: Path = typer.Option(Path("data/robbr"), help="Folder with the RoBBR Main_task_Cochrane_*.json files"),
    refresh: bool = typer.Option(False, help="Re-fetch PubMed and ClinicalTrials.gov records"),
) -> None:
    """Compare the registry check with Cochrane reviewers' selective-reporting judgements (RoBBR)."""
    from .ml.registry_eval import collect, evaluate

    cache = data / "registry_eval.jsonl"
    if refresh and cache.exists():
        cache.unlink()
    typer.echo(json.dumps(evaluate(collect(data, cache)), indent=2))


@app.command("eval-switching")
def eval_switching(
    data: Path = typer.Option(
        Path("data/switching/hidden_outcome_changes.tsv"), help="HiddenOutcomeChanges registry-vs-publication TSV"
    ),
) -> None:
    """Validate outcome-switching detection on expert-labelled trials (HiddenOutcomeChanges)."""
    from .ml.switch_eval import evaluate

    typer.echo(json.dumps(evaluate(data), indent=2))


@app.command("eval-verdict")
def eval_verdict(data: Path = typer.Option(Path("data/robbr"))) -> None:
    """Compare the final verdict with Cochrane reviewers' overall risk-of-bias rating (RoBBR)."""
    from .ml.verdict_eval import evaluate

    typer.echo(json.dumps(evaluate(data), indent=2))


@app.command("train-risk")
def train_risk(data: Path = typer.Option(Path("data/robbr"))) -> None:
    """Learn how to combine all checks into a Cochrane-style risk estimate; compare with the verdict (RoBBR)."""
    from .ml.verdict_eval import appraise_all, learned_vs_rules, train_risk_model

    apps, y = appraise_all(data)
    res = learned_vs_rules(apps, y)
    typer.echo(json.dumps(res, indent=2))
    learner = max(("logistic", "boosting"), key=lambda k: res["low_risk"][f"{k}_auc_mean"])
    auc = res["low_risk"][f"{learner}_auc_mean"]
    if auc > res["low_risk"]["rules_verdict_auc"]:
        train_risk_model(apps, y, auc, learner)
        typer.echo(f"Saved models/risk_estimate.joblib (cross-validated AUC {auc:.2f}; local only, CC BY-NC data)")
    else:
        typer.echo("The learned combination did not beat the verdict; nothing saved.")


@app.command("calibrate-outcomes")
def calibrate_outcomes(
    trials: int = typer.Option(250, help="Real trials (paper + registry record) to calibrate on"),
    data: Path = typer.Option(Path("data/outcome_pairs.jsonl")),
    refresh: bool = typer.Option(False),
) -> None:
    """Learn outcome-switching thresholds from real paper/registry pairs vs random pairs."""
    from .ml.outcome_match import calibrate, collect_pairs, load_pairs, save_pairs

    if data.exists() and not refresh:
        pairs = load_pairs(data)
    else:
        typer.echo(f"Collecting up to {trials} trials with a stated primary outcome and a registry record…")
        pairs = collect_pairs(trials)
        save_pairs(pairs, data)
    th = calibrate(pairs)
    typer.echo(json.dumps(th, indent=2))


@app.command()
def calibrate(
    labels: Path = typer.Argument(..., exists=True, help="CSV with columns pmid,label (1 = low risk / good quality)"),
    abstract_only: bool = typer.Option(False, "--abstract-only"),
) -> None:
    """Fit the quality calibrator against expert labels and report cross-validated accuracy."""
    from .llm.base import NoLLM
    from .ml.calibrate import fit, read_labels
    from .pipeline import appraise_pmids

    lab = read_labels(labels)
    typer.echo(f"Appraising {len(lab)} labelled papers (no LLM)…")
    appraisals = appraise_pmids(list(lab), full_text=not abstract_only, llm=NoLLM())
    appraisals = [a for a in appraisals if a.paper.pmid in lab]
    metrics = fit(appraisals, [lab[a.paper.pmid] for a in appraisals])
    typer.echo(json.dumps(metrics, indent=2))
    typer.echo(
        f"\nCross-validated AUC {metrics['cv_auc']:.3f} vs {metrics['rule_score_auc']:.3f} for the hand-weighted score."
    )


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", envvar="HOST", help="Use 0.0.0.0 to accept other machines (e.g. in Docker)"),
    port: int = typer.Option(8765, envvar="PORT", help="Cloud Run and similar hosts set $PORT"),
) -> None:
    """Start the web UI (requires the `web` extra)."""
    import uvicorn

    uvicorn.run("pubmed_appraiser.web.app:app", host=host, port=port)


if __name__ == "__main__":
    app()

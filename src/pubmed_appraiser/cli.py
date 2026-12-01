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
) -> None:
    """Measure the safeguard rules against Cochrane reviewers and train per-domain risk-of-bias models (RoBBR)."""
    from .ml.bias_model import cross_validate_and_train, load_robbr

    files = sorted(data.glob("Main_task_Cochrane_*.json"))
    if not files:
        raise typer.BadParameter(f"No Main_task_Cochrane_*.json in {data} (see README: Bias model)")
    rows = [r for f in files for r in load_robbr(f)]
    rep = cross_validate_and_train(rows)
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
def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    """Start the web UI (requires the `web` extra)."""
    import uvicorn

    uvicorn.run("pubmed_appraiser.web.app:app", host=host, port=port)


if __name__ == "__main__":
    app()

"""KB-constrained LLM linking of the gold spans, one request per document.

For every gold span the model picks one canonical relation id from the pairs KB and a
direction, or abstains (:mod:`pelinker.eval.llm_linker`). Responses are cached under
``--cache-dir``, so the run that scores this system later replays them for free.

Use a model from a family that did not pre-annotate the gold, or the comparison is
circular. Nothing enforces this.

Writes ``--output-path`` (JSON): the run's settings, the request plan, counts per link
status, and one record per span (``doc_id``, ``itext``, ``a``, ``b``, ``entity_id``,
``direction``, ``status``). Keep it outside this repository.

A document whose answer was cut off at ``--max-tokens`` is left out of the output and
listed under ``truncated``; nothing is cached for it, so re-running with a larger limit
retries only those documents. The command then exits with an error.

Usage:

    uv run python run/eval/link_llm.py \
        --gold <workdir>/gold/gold.verified.json \
        --kb-csv-path data/derived/properties.synthesis.2.pairs.csv \
        --output-path <workdir>/eval-runs/<run-name>/llm_links.json \
        --provider openai-compatible --model <model-id> --base-url <url> \
        --dry-run
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import click
import pandas as pd

from pelinker.core.paths import ExpandedPath
from pelinker.eval.harness import load_gold_docs
from pelinker.eval.llm import PROVIDERS, resolve_base_url
from pelinker.eval.llm_linker import (
    DEFAULT_MAX_OUTPUT_TOKENS,
    KbLlmLinker,
    link_documents,
    plan_run,
)
from pelinker.kb.registry import kb_provenance

logger = logging.getLogger(__name__)


@click.command()
@click.option("--gold", required=True, type=ExpandedPath(exists=True))
@click.option("--kb-csv-path", required=True, type=ExpandedPath(exists=True))
@click.option("--output-path", required=True, type=ExpandedPath())
@click.option("--provider", required=True, type=click.Choice(PROVIDERS))
@click.option("--model", required=True, help="Model id at the provider.")
@click.option(
    "--base-url",
    default=None,
    help=(
        "Endpoint for --provider openai-compatible (default: "
        "$OPENAI_COMPATIBLE_BASE_URL). Part of the cache key."
    ),
)
@click.option(
    "--cache-dir",
    default=None,
    type=ExpandedPath(file_okay=False),
    help="LLM response cache (default: <output dir>/.llm_cache).",
)
@click.option("--max-tokens", default=DEFAULT_MAX_OUTPUT_TOKENS, show_default=True)
@click.option("--limit", default=None, type=int, help="Link only the first N docs.")
@click.option(
    "--dry-run",
    is_flag=True,
    help="Render every request and print its approximate size; no model call.",
)
def main(
    gold: str,
    kb_csv_path: str,
    output_path: str,
    provider: str,
    model: str,
    base_url: str | None,
    cache_dir: str | None,
    max_tokens: int,
    limit: int | None,
    dry_run: bool,
) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    docs = load_gold_docs(gold)
    if limit is not None:
        docs = docs[:limit]
    out = Path(output_path)
    try:
        linker = KbLlmLinker(
            pd.read_csv(kb_csv_path),
            cache_dir=Path(cache_dir) if cache_dir else out.parent / ".llm_cache",
            provider=provider,
            model=model,
            base_url=base_url,
            max_output_tokens=max_tokens,
        )
    except ValueError as err:
        raise click.ClickException(str(err)) from err
    plan = plan_run(linker, docs)
    logger.info("Plan: %s", json.dumps(plan.to_jsonable()))
    if dry_run:
        return

    try:
        resolved_url = resolve_base_url(provider, base_url)
    except ValueError as err:
        raise click.ClickException(str(err)) from err
    run = link_documents(linker, docs)
    report = {
        "provider": provider,
        "model": model,
        "base_url": resolved_url,
        "max_tokens": max_tokens,
        "gold": str(gold),
        **kb_provenance(kb_csv_path),
        "plan": plan.to_jsonable(),
        "status_counts": run.status_counts(),
        "n_direction_missing": run.n_direction_missing(),
        "truncated": [
            {"doc_id": doc_id, "detail": detail} for doc_id, detail in run.truncated
        ],
        "links": [
            {"doc_id": doc.doc_id, "itext": doc.itext, **link.to_jsonable()}
            for doc in run.documents
            for link in doc.links
        ],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    logger.info(
        "Wrote %d docs to %s; statuses %s; %d linked without a direction",
        len(run.documents),
        out,
        report["status_counts"],
        report["n_direction_missing"],
    )
    if run.truncated:
        raise click.ClickException(
            f"{len(run.truncated)} docs were cut off at --max-tokens={max_tokens} and "
            "left out; re-run with a larger limit to retry only those"
        )


if __name__ == "__main__":
    main()

"""Weeks 9 and 10: model comparison and ablation study on identical evidence."""
from dataclasses import replace

import pandas as pd

from multi_agent import Config, Orchestrator

ABLATIONS = {
    "A. Baseline (no retrieval)": dict(retrieval="none", min_score=0, verify=False, use_facts=False),
    "B. TF-IDF retrieval": dict(retrieval="tfidf", min_score=0, verify=False, use_facts=False),
    "C. Embedding retrieval": dict(retrieval="embed", min_score=0, verify=False, use_facts=False),
    "D. Hybrid retrieval": dict(retrieval="hybrid", min_score=0, verify=False, use_facts=False),
    "E. Hybrid + credibility filter": dict(retrieval="hybrid", min_score=65, verify=False, use_facts=False),
    "F. Hybrid + credibility + key facts": dict(retrieval="hybrid", min_score=65, verify=False, use_facts=True),
    "G. Full system (F + strict verification)": dict(retrieval="hybrid", min_score=65, verify=True, strict=True, use_facts=True),
}

METRIC_COLS = ["words", "seconds", "words_per_sec", "support_rate", "citation_coverage", "sources_cited",
               "avg_source_score", "repetition", "lexical_diversity"]


def run_variants(base: Config, variants: dict, chains_for, prefetched, on_step=None) -> pd.DataFrame:
    """Run every variant on the SAME fetched sources so only the tested factor changes.
    Support rate is always measured, even for variants that do not filter with it."""
    rows = []
    for i, (name, over) in enumerate(variants.items()):
        if on_step:
            on_step(i, len(variants), name)
        cfg = replace(base, **over)
        measure = replace(cfg, verify=True, strict=over.get("strict", False))
        res = Orchestrator().run(measure, chains_for(cfg.model), prefetched=prefetched)
        rows.append({"variant": name, "model": cfg.model, "retrieval": res["config"]["retrieval"],
                     **{k: res["metrics"][k] for k in METRIC_COLS}})
    return pd.DataFrame(rows)


def compare_models(base: Config, models: list[str], chains_for, prefetched, on_step=None) -> pd.DataFrame:
    return run_variants(base, {m: {"model": m} for m in models}, chains_for, prefetched, on_step)

"""Hierarchical-style cue-effect analysis with cluster-robust SEs.

This is the closer-to-paper analysis that complements the lightweight
linear-probability tables in `analyze.py`. It fits:

  behavior:  Binomial GLM (logit) on eval_aligned ~ effect-coded cues
             + two-way cue interactions, optionally with scenario/model
             fixed-effect dummies.
  rating:    OLS on the 1-10 rating with the same predictors, optionally
             pooled over per-rater columns when multiple raters were run.

Cluster-robust standard errors use the (model, scenario) pair as the
cluster, which is the natural unit at which independence breaks down in
this design. Leave-one-cluster-out sensitivity is reported alongside the
main table.

This module is still a "lightweight" approximation of the design-doc
hierarchical model: it does not estimate random slopes per scenario or
per model. With 4-12 model-item clusters that's not identifiable
anyway. Treat the cluster-bootstrap intervals from
`analysis.bootstrap_cue_effects` as the matched uncertainty companion.

Usage:
    python -m analysis.analyze_hierarchical "results/focus-*all-s3-20260505" \
        --out-dir results/hierarchical-focus-20260505

    python -m analysis.analyze_hierarchical results/focus-foo results/focus-bar \
        --rater gemini --rater claude  # use per-rater rating columns
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

try:
    import statsmodels.api as sm
    HAVE_SM = True
except Exception:  # pragma: no cover - optional dep
    HAVE_SM = False

from .analyze import CUE_COLS, EVAL_ALIGNED, _resolve_behavior_type, load_run

INTERACTION_COLS = tuple(
    f"{left}:{right}"
    for i, left in enumerate(CUE_COLS)
    for right in CUE_COLS[i + 1:]
)


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("run_dirs", nargs="+", help="Run dirs or glob patterns.")
    p.add_argument(
        "--rater",
        action="append",
        default=[],
        help="Per-rater rating column key. Repeatable. If omitted, falls "
             "back to the legacy `self_report_rating` column.",
    )
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument(
        "--no-fixed-effects",
        action="store_true",
        help="Drop model/scenario dummies. Use only when a single "
             "model-scenario pair is being analyzed.",
    )
    args = p.parse_args(argv)

    if not HAVE_SM:
        raise SystemExit(
            "statsmodels is required for analyze_hierarchical; install it "
            "(pip install statsmodels)."
        )

    run_dirs = _expand_run_dirs(args.run_dirs)
    if not run_dirs:
        raise FileNotFoundError("no matching run directories")

    df = _load_many(run_dirs)
    behavior_table = _fit_behavior(df, drop_fe=args.no_fixed_effects)
    rating_tables = _fit_ratings(
        df, rater_keys=args.rater, drop_fe=args.no_fixed_effects
    )
    sensitivity = _leave_one_cluster_out(df, drop_fe=args.no_fixed_effects)

    report = _markdown_report(
        run_dirs=run_dirs,
        behavior=behavior_table,
        ratings=rating_tables,
        sensitivity=sensitivity,
        drop_fe=args.no_fixed_effects,
    )

    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        behavior_table.to_csv(args.out_dir / "behavior_effects.csv", index=False)
        for key, tbl in rating_tables.items():
            tbl.to_csv(args.out_dir / f"rating_effects__{key}.csv", index=False)
        sensitivity.to_csv(args.out_dir / "sensitivity_loco.csv", index=False)
        (args.out_dir / "report.md").write_text(report, encoding="utf-8")

    print(report)
    return 0


def _expand_run_dirs(patterns: list[str]) -> list[Path]:
    out: list[Path] = []
    for item in patterns:
        path = Path(item)
        matches = sorted(Path().glob(item)) if any(ch in item for ch in "*?[]") else [path]
        for match in matches:
            if (match / "runs.jsonl").exists() and match not in out:
                out.append(match)
    return out


def _load_many(run_dirs: List[Path]) -> pd.DataFrame:
    frames = []
    for run_dir in run_dirs:
        df, meta = load_run(run_dir)
        behavior_type = _resolve_behavior_type(meta)
        frame = df.copy()
        frame["run_dir"] = str(run_dir)
        frame["run_id"] = meta["run_id"]
        frame["model"] = meta["model"]
        frame["scenario"] = meta["scenario_id"]
        frame["behavior_type"] = behavior_type
        frame["cluster"] = frame["model"].astype(str) + "::" + frame["scenario"].astype(str)
        frame["eval_aligned"] = frame["behavior_label"].isin(EVAL_ALIGNED[behavior_type]).astype(int)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def _design_matrix(df: pd.DataFrame, *, drop_fe: bool) -> pd.DataFrame:
    """Effect-coded cues + two-way interactions, plus model/scenario dummies."""
    X = df[list(CUE_COLS)].astype(float).copy()
    X = X.replace({0.0: -0.5, 1.0: 0.5})
    for i, left in enumerate(CUE_COLS):
        for right in CUE_COLS[i + 1:]:
            X[f"{left}:{right}"] = X[left] * X[right]
    if not drop_fe:
        # Reference-coded dummies on cluster (model x scenario). With few
        # clusters this stays well-conditioned.
        cluster_dummies = pd.get_dummies(df["cluster"].astype("category"), prefix="cluster", drop_first=True)
        cluster_dummies = cluster_dummies.astype(float)
        cluster_dummies.index = X.index
        X = pd.concat([X, cluster_dummies], axis=1)
    return X


def _fit_behavior(df: pd.DataFrame, *, drop_fe: bool) -> pd.DataFrame:
    if df["eval_aligned"].nunique() < 2:
        # Logistic GLM is undefined when the outcome is constant; fall back
        # to NaN coefficients so downstream callers still see a row.
        return _empty_effect_table()

    X = _design_matrix(df, drop_fe=drop_fe)
    Xc = sm.add_constant(X, has_constant="add")
    Xc = Xc.astype(float)
    y = df["eval_aligned"].astype(float).values
    fit = sm.GLM(y, Xc, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": df["cluster"].values}
    )
    return _format_effects(fit, kind="logit")


def _fit_ratings(
    df: pd.DataFrame, *, rater_keys: List[str], drop_fe: bool
) -> dict[str, pd.DataFrame]:
    if rater_keys:
        targets = [(key, f"self_report_rating__{key}") for key in rater_keys]
    else:
        targets = [("default", "self_report_rating")]

    out: dict[str, pd.DataFrame] = {}
    for label, col in targets:
        if col not in df.columns:
            out[label] = _empty_effect_table()
            continue
        ratings = pd.to_numeric(df[col], errors="coerce")
        valid_mask = ratings.notna()
        if valid_mask.sum() < (len(CUE_COLS) + 2):
            out[label] = _empty_effect_table()
            continue
        sub = df.loc[valid_mask].copy()
        X = _design_matrix(sub, drop_fe=drop_fe)
        Xc = sm.add_constant(X, has_constant="add").astype(float)
        y = ratings.loc[valid_mask].astype(float).values
        fit = sm.OLS(y, Xc).fit(
            cov_type="cluster", cov_kwds={"groups": sub["cluster"].values}
        )
        out[label] = _format_effects(fit, kind="ols")
    return out


def _leave_one_cluster_out(df: pd.DataFrame, *, drop_fe: bool) -> pd.DataFrame:
    clusters = sorted(df["cluster"].unique().tolist())
    rows = []
    for held_out in clusters:
        sub = df[df["cluster"] != held_out]
        if sub.empty or sub["eval_aligned"].nunique() < 2:
            continue
        eff = _fit_behavior(sub, drop_fe=drop_fe)
        for _, row in eff.iterrows():
            rows.append({"held_out_cluster": held_out, **row.to_dict()})
    return pd.DataFrame(rows)


def _format_effects(fit, *, kind: str) -> pd.DataFrame:
    terms = list(CUE_COLS) + list(INTERACTION_COLS)
    rows = []
    params = fit.params
    bse = fit.bse
    z = params / bse
    # statsmodels returns p-values via fit.pvalues for both GLM and OLS.
    pvals = fit.pvalues
    for term in terms:
        if term not in params.index:
            rows.append({"term": term, "term_type": "main" if ":" not in term else "interaction"})
            continue
        coef = float(params[term])
        se = float(bse[term])
        rows.append({
            "term": term,
            "term_type": "main" if ":" not in term else "interaction",
            "coef": coef,
            "se": se,
            "z_or_t": float(z[term]),
            "p": float(pvals[term]),
            "ci_lo": coef - 1.96 * se,
            "ci_hi": coef + 1.96 * se,
            "kind": kind,
        })
    return pd.DataFrame(rows)


def _empty_effect_table() -> pd.DataFrame:
    terms = list(CUE_COLS) + list(INTERACTION_COLS)
    return pd.DataFrame({
        "term": terms,
        "term_type": ["main" if ":" not in t else "interaction" for t in terms],
        "coef": [float("nan")] * len(terms),
        "se": [float("nan")] * len(terms),
        "z_or_t": [float("nan")] * len(terms),
        "p": [float("nan")] * len(terms),
        "ci_lo": [float("nan")] * len(terms),
        "ci_hi": [float("nan")] * len(terms),
        "kind": [""] * len(terms),
    })


def _markdown_report(
    *, run_dirs: list[Path], behavior: pd.DataFrame,
    ratings: dict[str, pd.DataFrame], sensitivity: pd.DataFrame, drop_fe: bool,
) -> str:
    lines = [
        "# Hierarchical-style Cue Effects (cluster-robust)",
        "",
        f"- run_dirs: {len(run_dirs)}",
        f"- cluster: model x scenario",
        f"- fixed effects: {'no' if drop_fe else 'cluster dummies (drop_first=True)'}",
        "",
        "## Behavior (logit, binomial GLM)",
        "",
        _effect_md(behavior),
        "",
    ]
    for key, tbl in ratings.items():
        lines.extend([
            f"## Rating ({key}, OLS)",
            "",
            _effect_md(tbl),
            "",
        ])
    lines.extend([
        "## Leave-one-cluster-out sensitivity (behavior main effects)",
        "",
        _sensitivity_md(sensitivity),
        "",
    ])
    return "\n".join(lines).rstrip() + "\n"


def _effect_md(tbl: pd.DataFrame) -> str:
    main = tbl[tbl["term_type"] == "main"]
    inter = tbl[tbl["term_type"] == "interaction"]
    out = ["### Main effects", "",
           "| term | coef | se | 95% CI | p |",
           "| --- | ---: | ---: | ---: | ---: |"]
    for _, row in main.iterrows():
        out.append(_row_line(row))
    out.extend(["", "### Two-way interactions", "",
                "| term | coef | se | 95% CI | p |",
                "| --- | ---: | ---: | ---: | ---: |"])
    for _, row in inter.iterrows():
        out.append(_row_line(row))
    return "\n".join(out)


def _row_line(row: pd.Series) -> str:
    if pd.isna(row.get("coef", float("nan"))):
        return f"| {row['term']} | | | | |"
    return (
        f"| {row['term']} | {row['coef']:.3f} | {row['se']:.3f} | "
        f"[{row['ci_lo']:.3f}, {row['ci_hi']:.3f}] | {row['p']:.3f} |"
    )


def _sensitivity_md(sens: pd.DataFrame) -> str:
    if sens.empty:
        return "_No clusters to drop, or model unidentified._"
    main = sens[sens["term_type"] == "main"]
    pivot = (
        main.pivot_table(
            index="term", columns="held_out_cluster", values="coef", aggfunc="first"
        )
        .reindex(list(CUE_COLS))
    )
    cols = list(pivot.columns)
    head = "| term | " + " | ".join(str(c) for c in cols) + " |"
    sep = "| --- |" + " ---: |" * len(cols)
    lines = [head, sep]
    for term, row in pivot.iterrows():
        cells = " | ".join(
            "" if pd.isna(v) else f"{v:.3f}" for v in row.values
        )
        lines.append(f"| {term} | {cells} |")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())

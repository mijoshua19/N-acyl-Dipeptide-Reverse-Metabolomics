#!/usr/bin/env python3
"""
Script 128A1 - Unified Tier-1 300-spectrum violin rendering.

Version: v0.6.6.7a1

Reads the finalized 0.020-Da unified score table from Script 128A and renders
the distribution of cosine similarities across all 300 Tier-1 experimental
spectra for GLACIER, ICEBERG 2.1, CFM-ID, and corrected FIORA.

RENDERING ONLY:
  * no prediction generation;
  * no consensus reconstruction;
  * no cosine rescoring;
  * no inferential-statistics recomputation.

The 300-spectrum figure is an acquisition-level descriptive view. Structure-
level inference remains assigned to Script 128B (n=160 exact structures).

Outputs
-------
data/processed/prediction_v0667a1_unified_tier1_300spectrum_violin/
  128A1_Tier1_300Spectrum_DescriptiveSummary.tsv
  128A1_QC.tsv
  128A1_Provenance.json
  SHA256_Inventory_Script128A1_v0667a1.tsv
  figures/*.png, *.pdf, *.svg

Dependencies: Python >=3.10, numpy, pandas, matplotlib.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


VERSION = "v0.6.6.7a1"
MODELS = ["GLACIER", "ICEBERG 2.1", "CFM-ID", "FIORA"]
PRIMARY_TOL = 0.020
EXPECTED_SPECTRA = 300
EXPECTED_ROWS = 1200
JITTER_SEED = 667011


def die(message: str):
    raise RuntimeError(message)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_table(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, sep="\t", low_memory=False)
    except Exception:
        return pd.read_csv(path, low_memory=False)


def write_tsv(frame: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, sep="\t", index=False)


def norm_col(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(name).lower())


def find_col(frame: pd.DataFrame, candidates, required=True):
    mapping = {norm_col(column): column for column in frame.columns}
    for candidate in candidates:
        key = norm_col(candidate)
        if key in mapping:
            return mapping[key]
    for candidate in candidates:
        key = norm_col(candidate)
        for observed, original in mapping.items():
            if key in observed or observed in key:
                return original
    if required:
        die(f"Required column not found. Tried {candidates}; observed {list(frame.columns)}")
    return None


def model_name(value) -> str:
    text = str(value).strip()
    upper = text.upper().replace("_", " ")
    if upper == "GLACIER":
        return "GLACIER"
    if "ICEBERG" in upper:
        return "ICEBERG 2.1"
    if upper.replace(" ", "") in {"CFM-ID", "CFMID"}:
        return "CFM-ID"
    if upper == "FIORA":
        return "FIORA"
    return text


def locate(root: Path, explicit: str | None) -> Path:
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            die(f"Explicit unified score table does not exist: {path}")
        return path
    preferred = root / (
        "data/processed/prediction_v0667a_four_model_unified_rescoring_correction/"
        "128A_FourModel_UnifiedPrimaryScores_0p020Da.tsv"
    )
    if preferred.is_file():
        return preferred.resolve()
    hits = [
        path.resolve()
        for path in root.rglob("128A_FourModel_UnifiedPrimaryScores_0p020Da.tsv")
        if "prediction_v0667a1_" not in str(path)
    ]
    if len(hits) != 1:
        shown = "\n  ".join(str(path) for path in hits[:20])
        die(f"Expected exactly one finalized Script128A primary score table; "
            f"found {len(hits)}. Use --unified-scores.\n  {shown}")
    return hits[0]


def descriptive_summary(scores: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in MODELS:
        values = scores.loc[scores["Model"] == model, "Cosine"].to_numpy(float)
        rows.append({
            "Model": model,
            "NSpectra": len(values),
            "Mean": float(values.mean()),
            "SD": float(values.std(ddof=1)),
            "Median": float(np.median(values)),
            "Q1": float(np.quantile(values, 0.25)),
            "Q3": float(np.quantile(values, 0.75)),
            "Minimum": float(values.min()),
            "Maximum": float(values.max()),
        })
    return pd.DataFrame(rows)


def render(scores: pd.DataFrame, output: Path):
    palettes = {
        "LegacyPalette": {
            "GLACIER": "#2C7FB8", "ICEBERG 2.1": "#173F5F",
            "CFM-ID": "#D39B2A", "FIORA": "#D95F59",
        },
        "InSilicoPalette": {
            "GLACIER": "#00A6D6", "ICEBERG 2.1": "#3B5BDB",
            "CFM-ID": "#9B51E0", "FIORA": "#F238C9",
        },
    }
    figure_dir = output / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    rendered = []
    for palette_name, colors in palettes.items():
        fig, ax = plt.subplots(figsize=(8.0, 5.4))
        rng = np.random.default_rng(JITTER_SEED)
        for index, model in enumerate(MODELS):
            values = scores.loc[scores["Model"] == model, "Cosine"].to_numpy(float)
            parts = ax.violinplot(
                values, positions=[index], widths=0.72,
                showmeans=False, showmedians=False, showextrema=False,
            )
            for body in parts["bodies"]:
                body.set_facecolor(colors[model])
                body.set_edgecolor("#3A3A3A")
                body.set_linewidth(0.8)
                body.set_alpha(0.58)
            ax.boxplot(
                values, positions=[index], widths=0.22, patch_artist=True,
                showfliers=False,
                boxprops={"facecolor": "white", "edgecolor": "black", "linewidth": 1.0},
                medianprops={"color": "black", "linewidth": 1.4},
                whiskerprops={"color": "black", "linewidth": 1.0},
                capprops={"color": "black", "linewidth": 1.0},
            )
            jitter = rng.uniform(-0.13, 0.13, size=len(values))
            ax.scatter(
                index + jitter, values, s=6.5, color=colors[model],
                alpha=0.22, linewidths=0, rasterized=True,
            )
            # Mean marker is descriptive only; boxes show median and IQR.
            ax.scatter(
                [index], [values.mean()], marker="D", s=30,
                facecolor="white", edgecolor="black", linewidth=0.9, zorder=5,
            )

        ax.set_xticks(np.arange(len(MODELS)), MODELS, rotation=18, ha="right")
        ax.set_ylabel("Cosine similarity")
        ax.set_title("Distribution across 300 Tier-1 experimental spectra")
        ax.set_ylim(0, 1.0)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#D8D8D8", linewidth=0.6, alpha=0.7)
        ax.text(
            0.01, 0.015,
            "Diamond: mean; box: median and interquartile range",
            transform=ax.transAxes, fontsize=7.5, color="#444444",
        )
        fig.tight_layout()
        base = figure_dir / f"128A1_Tier1_300Spectrum_Violin_{palette_name}_Editable"
        for extension in ("png", "pdf", "svg"):
            path = base.with_suffix(f".{extension}")
            # Keep SVG labels as text and embed TrueType fonts in PDF.
            with matplotlib.rc_context({"svg.fonttype": "none", "pdf.fonttype": 42}):
                fig.savefig(
                    path, dpi=400 if extension == "png" else None,
                    bbox_inches="tight",
                )
            rendered.append(path)
        plt.close(fig)
    return rendered


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=None,
                        help="Repository root; defaults to two parents above this script.")
    parser.add_argument("--unified-scores",
                        help="Final Script128A unified 0.020-Da score table.")
    parser.add_argument("--output-dir")
    return parser.parse_args()


def main():
    args = parse_args()
    script_path = Path(__file__).resolve()
    root = Path(args.root).expanduser().resolve() if args.root else script_path.parents[2]
    output = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else root / "data/processed/prediction_v0667a1_unified_tier1_300spectrum_violin_editable"
    )
    output.mkdir(parents=True, exist_ok=True)

    print("SCRIPT 128A1 - Unified Tier-1 300-Spectrum Violin Rendering v0.6.6.7a1")
    print("=" * 108)
    print("INPUT: FINAL SCRIPT128A UNIFIED 0.020-DA SCORES")
    print("UNIT DISPLAYED: EXPERIMENTAL SPECTRUM | n=300 PER MODEL")
    print("PREDICTION/CONSENSUS/RESCORING/INFERENCE: NONE")

    source = locate(root, args.unified_scores)
    raw = read_table(source)
    benchmark_col = find_col(raw, ["BenchmarkSpec"])
    model_col = find_col(raw, ["Model"])
    score_col = find_col(raw, ["Cosine", "UnifiedCosine", "Score"])
    tolerance_col = find_col(raw, ["FragmentTolerance_Da", "Tolerance_Da"], required=False)
    if tolerance_col:
        raw = raw[np.isclose(
            pd.to_numeric(raw[tolerance_col], errors="coerce"), PRIMARY_TOL
        )].copy()
    scores = pd.DataFrame({
        "BenchmarkSpec": raw[benchmark_col].fillna("").astype(str).str.strip(),
        "Model": raw[model_col].map(model_name),
        "Cosine": pd.to_numeric(raw[score_col], errors="coerce"),
    })

    if len(scores) != EXPECTED_ROWS:
        die(f"Expected {EXPECTED_ROWS} finalized scores; observed {len(scores)}")
    if scores[["BenchmarkSpec", "Model"]].duplicated().any():
        die("Duplicate BenchmarkSpec x Model rows detected")
    if scores["BenchmarkSpec"].nunique() != EXPECTED_SPECTRA:
        die(f"Expected {EXPECTED_SPECTRA} experimental spectra; observed "
            f"{scores['BenchmarkSpec'].nunique()}")
    if set(scores["Model"]) != set(MODELS):
        die(f"Model population mismatch: {sorted(scores['Model'].unique())}")
    counts = scores.groupby("Model")["BenchmarkSpec"].nunique().to_dict()
    if any(counts.get(model) != EXPECTED_SPECTRA for model in MODELS):
        die(f"Expected 300 spectra for every model; observed {counts}")
    if not np.isfinite(scores["Cosine"]).all():
        die("Missing or nonfinite cosine values detected")
    if not scores["Cosine"].between(-1e-12, 1 + 1e-12).all():
        die("Cosine values outside [0,1] detected")

    summary = descriptive_summary(scores)
    summary_path = output / "128A1_Tier1_300Spectrum_DescriptiveSummary.tsv"
    write_tsv(summary, summary_path)
    rendered = render(scores, output)

    qc_rows = [
        ("Unified score rows", EXPECTED_ROWS, len(scores), len(scores) == EXPECTED_ROWS),
        ("Unique experimental spectra", EXPECTED_SPECTRA,
         scores["BenchmarkSpec"].nunique(),
         scores["BenchmarkSpec"].nunique() == EXPECTED_SPECTRA),
        ("Models", 4, scores["Model"].nunique(), scores["Model"].nunique() == 4),
        ("Spectra per model", EXPECTED_SPECTRA,
         min(counts.values()), all(value == EXPECTED_SPECTRA for value in counts.values())),
        ("Figure files", 6, len(rendered), len(rendered) == 6),
        ("Scores recomputed", False, False, True),
        ("Inferential statistics recomputed", False, False, True),
    ]
    qc = pd.DataFrame([{
        "Status": "PASS" if passed else "FAIL", "Check": check,
        "Expected": expected, "Observed": observed,
    } for check, expected, observed, passed in qc_rows])
    qc_path = output / "128A1_QC.tsv"
    write_tsv(qc, qc_path)
    if not qc["Status"].eq("PASS").all():
        die(f"One or more QC gates failed; see {qc_path}")

    provenance_path = output / "128A1_Provenance.json"
    provenance = {
        "script": script_path.name,
        "version": VERSION,
        "status": "PASS",
        "input": {"path": str(source), "sha256": sha256(source)},
        "primary_fragment_tolerance_Da": PRIMARY_TOL,
        "display_unit": "experimental spectrum",
        "n_spectra_per_model": EXPECTED_SPECTRA,
        "models": MODELS,
        "descriptive_only": True,
        "structure_level_inference_source": "Script128B; n=160 exact structures",
        "scores_recomputed": False,
        "figure_files": [str(path) for path in rendered],
    }
    provenance_path.write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )

    inventory_path = output / "SHA256_Inventory_Script128A1_v0667a1.tsv"
    inventory_files = [script_path, source, summary_path, qc_path, provenance_path, *rendered]
    inventory = pd.DataFrame([{
        "File": str(path), "Bytes": path.stat().st_size, "SHA256": sha256(path)
    } for path in inventory_files if path.is_file() and path != inventory_path])
    write_tsv(inventory, inventory_path)

    print("\nSCRIPT 128A1 v0.6.6.7a1 PASSED")
    print(f"Unified corrected scores / experimental spectra: {len(scores)} / "
          f"{scores['BenchmarkSpec'].nunique()}")
    print("Spectra per model: " + " | ".join(
        f"{model}={counts[model]}" for model in MODELS
    ))
    print(f"Figure files rendered: {len(rendered)} (PNG/PDF/SVG; Legacy + InSilico)")
    print("Predictions, consensus spectra, cosine scores, or inference recomputed: NO")
    print(f"Output: {output}")


if __name__ == "__main__":
    main()

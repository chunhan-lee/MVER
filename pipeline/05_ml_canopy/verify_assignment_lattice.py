"""Assignment-quality harness for the ML canopy grid fit (Step 5/6).

Two independent questions, neither answerable from the pipeline's own residual:

  drift  Can a capture's grid have slipped off the consensus labelling?
         Measures the furthest an in-frame node moves between the consensus
         transform and the per-capture Stage-1 transform, in column pitches.
         >= 0.5 means some node reached its neighbour's cell; >= 1.0 is a whole
         column slip (the failure mode where one wrong edge plot takes the whole
         capture with it). The pinned origin is what keeps this near zero.

  loo    Does the per-row/column regression GENERALISE, or interpolate noise?
         The in-sample residual cannot answer this: node centres are fitted to
         the very detections they are then compared against. So each matched
         node is held out, its row and column lines refitted WITHOUT it, and the
         prediction compared to where its detection actually was. That error is
         what a YOLO-missed plot suffers, and it is directly comparable to the
         affine baseline on the same node.

Neither metric needs ground truth, which is the point — they run on any flight.

Usage
-----
    python pipeline/05_ml_canopy/verify_assignment_lattice.py \
        --date 2026-05-15 --results-dir results/pipeline_test/2026-05-15
    ... --checks drift              # skip the (slower) leave-one-out pass
    ... --overlays                  # also redraw every capture's overlay PNG

Output -> <results-dir>/assignment_check/
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pipeline.canopy_segment.canopy_alignment import strategy4_image_lattice as strategy4
from pipeline.plot_selection import load_plot_boundaries
from pipeline.ml_canopy._yolo_v5_core import _predict_node_centres
from pipeline.ml_canopy._yolo_v5_pipeline import (
    _compute_global_consensus,
    _stage0_capture,
    _stage1_compute,
)

logger = logging.getLogger(__name__)


def _load_captures(cfg: dict, results_dir: Path, date: str, shapefile: str | None):
    """Run Stage 0 (YOLO + projection + ICP) over every materialised capture."""
    mat_dir = results_dir / "ml_canopy_segment" / "materialized"
    if not mat_dir.is_dir():
        raise SystemExit(f"No materialised PNGs under {mat_dir} — run Step 5/6 first.")
    meta_csv = results_dir / "metadata_all.csv"
    if not meta_csv.is_file():
        raise SystemExit(f"Missing {meta_csv}")

    # config.yaml's default shapefile is one particular field; a run on another
    # field is launched with an override (the UI does this per date, and the
    # resolved value is printed in that run's pipeline_log_*.txt under
    # "paths.shapefile"). Pointing this harness at the wrong field silently
    # produces zero matches and an empty report, so it is worth being explicit.
    shp = shapefile or cfg["paths"]["shapefile"]
    logger.info("Using shapefile: %s", shp)
    plots = load_plot_boundaries(shp, epsg=cfg["crs"]["epsg"])
    if "plot_id" not in plots.columns:
        plots["plot_id"] = ["R" + str(int(r)) + "C" + str(int(c))
                            for r, c in zip(plots["ROW"], plots["COL"])]
    meta = pd.read_csv(meta_csv)
    meta["capture_idx"] = meta["capture_idx"].map(strategy4._normalize_capture_idx)

    proc = cfg["processing"]
    weights = Path(proc["ml_yolo_weights"])
    model = strategy4._load_yolo_model(weights if weights.is_absolute() else ROOT / weights)
    device = str(proc.get("ml_yolo_device", strategy4._default_yolo_device()))
    conf = float(proc.get("ml_yolo_conf", 0.4))
    imgsz = int(proc.get("ml_yolo_imgsz", 1280))

    caches, s0s = [], []
    for png in sorted(mat_dir.glob(f"{date}_*_nir_r_g.png")):
        cap = png.stem.split("_")[1]
        row = meta[meta.capture_idx == cap]
        if row.empty:
            logger.warning("No metadata row for capture %s — skipped", cap)
            continue
        cache, s0 = _stage0_capture(png, row.iloc[0], cfg, plots, cap, png.stem,
                                    model, conf, imgsz, device)
        caches.append(cache)
        s0s.append(s0)
    if not caches:
        raise SystemExit(f"No captures matched {date}_*_nir_r_g.png in {mat_dir}")
    return caches, s0s


def _column_pitch(cache, R: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, dict, float]:
    """Projected node positions, their (row, col) lookup, and the column pitch."""
    gps = np.array([[n.gps_cx, n.gps_cy] for n in cache.nodes], dtype=float)
    pos = (R @ gps.T).T + t
    by_rc = {(n.row, n.col): pos[i] for i, n in enumerate(cache.nodes)}
    steps = [by_rc[(r, c + 1)] - p for (r, c), p in by_rc.items() if (r, c + 1) in by_rc]
    pitch = float(np.median(np.hypot(*np.array(steps).T))) if steps else 80.0
    return pos, by_rc, pitch


def run_drift(caches, s1s, R_g, t_g) -> pd.DataFrame:
    rows = []
    for cache, s1 in zip(caches, s1s):
        if not s1.assignments:
            continue
        base, _, pitch = _column_pitch(cache, R_g, t_g)
        cur, _, _ = _column_pitch(cache, s1.R, s1.t)
        inf = ((base[:, 0] >= 0) & (base[:, 0] <= cache.width) &
               (base[:, 1] >= 0) & (base[:, 1] <= cache.height))
        if not inf.any():
            continue
        d = np.hypot(*(cur - base).T)[inf] / pitch
        rows.append({
            "capture": cache.capture_idx,
            "n_assigned": len(s1.assignments),
            "pitch_px": round(pitch, 1),
            "scale": round(float(np.hypot(s1.R[0, 0], s1.R[1, 0])), 4),
            "drift_median": round(float(np.median(d)), 3),
            "drift_max": round(float(d.max()), 3),
            "could_change_cell": bool(d.max() >= 0.5),
            "whole_column_slip": bool(d.max() >= 1.0),
        })
    return pd.DataFrame(rows)


def run_loo(caches, s1s) -> pd.DataFrame:
    """Hold out each matched node and predict it from the others only."""
    recs = []
    for cache, s1 in zip(caches, s1s):
        if len(s1.assignments) < 10:
            continue
        _, by_rc, pitch = _column_pitch(cache, s1.R, s1.t)
        truth = {(p.row, p.col): np.array([a.centroid_col, a.centroid_row])
                 for a, p, _ in s1.assignments}
        for held, actual in truth.items():
            if held not in by_rc:
                continue
            others = {k: v for k, v in truth.items() if k != held}
            pred = _predict_node_centres([held], np.array([by_rc[held]]), others,
                                         max_shift=pitch * 0.5)[0]
            recs.append({
                "capture": cache.capture_idx,
                "plot": f"R{held[0]}C{held[1]}",
                "loo_err": round(float(np.hypot(*(pred - actual))) / pitch, 4),
                "affine_err": round(float(np.hypot(*(by_rc[held] - actual))) / pitch, 4),
            })
    return pd.DataFrame(recs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", required=True, help="flight date tag, e.g. 2026-05-15")
    ap.add_argument("--results-dir", required=True, type=Path,
                    help="pipeline output dir for that date (holds metadata_all.csv)")
    ap.add_argument("--config", type=Path, default=ROOT / "config.yaml")
    ap.add_argument("--shapefile", default=None,
                    help="override paths.shapefile (no extension); required when "
                         "the run used a field other than the config default")
    ap.add_argument("--checks", choices=["drift", "loo", "both"], default="both")
    ap.add_argument("--overlays", action="store_true",
                    help="also redraw every capture's assignment overlay PNG")
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    results_dir = args.results_dir if args.results_dir.is_absolute() else ROOT / args.results_dir
    out_dir = results_dir / "assignment_check"
    out_dir.mkdir(parents=True, exist_ok=True)

    caches, s0s = _load_captures(cfg, results_dir, args.date, args.shapefile)
    R_g, t_g = _compute_global_consensus(s0s)
    global_rot = float(np.degrees(np.arctan2(R_g[1, 0], R_g[0, 0])))
    s1s = [_stage1_compute(c, R_g, t_g, s0["rot_deg"], global_rot)
           for c, s0 in zip(caches, s0s)]
    n_asgn = sum(len(s.assignments) for s in s1s)
    if n_asgn == 0:
        raise SystemExit(
            f"{len(caches)} captures loaded but nothing was assigned. The usual "
            f"cause is the wrong field: pass --shapefile (see 'paths.shapefile' "
            f"in {results_dir.name}/pipeline_log_*.txt).")
    logger.info("%d captures, %d assignments", len(caches), n_asgn)

    if args.checks in {"drift", "both"}:
        df = run_drift(caches, s1s, R_g, t_g)
        df.to_csv(out_dir / "drift.csv", index=False)
        print("\n=== grid drift off the consensus labelling (column pitches) ===")
        print(df.to_string(index=False))
        print(f"\n  median of per-capture max : {df.drift_max.median():.3f}")
        print(f"  worst capture             : {df.drift_max.max():.3f} "
              f"({df.loc[df.drift_max.idxmax(), 'capture']})")
        print(f"  >= 0.5 (node could change cell) : "
              f"{int(df.could_change_cell.sum())}/{len(df)}")
        print(f"  >= 1.0 (whole-column slip)      : "
              f"{int(df.whole_column_slip.sum())}/{len(df)}")

    if args.checks in {"loo", "both"}:
        df = run_loo(caches, s1s)
        df.to_csv(out_dir / "leave_one_out.csv", index=False)
        print(f"\n=== leave-one-out node prediction ({len(df)} nodes, column pitches) ===")
        print(f"{'quantile':>10}{'affine':>10}{'regression':>12}")
        for p in (0.5, 0.9, 0.95, 0.99, 1.0):
            lbl = "max" if p == 1.0 else f"p{int(p * 100)}"
            print(f"{lbl:>10}{df.affine_err.quantile(p):>10.3f}"
                  f"{df.loo_err.quantile(p):>12.3f}")
        print(f"\n  beyond the 0.5 assignment gate — "
              f"affine {int((df.affine_err > 0.5).sum())}, "
              f"regression {int((df.loo_err > 0.5).sum())}")
        print("\n  worst held-out predictions:")
        print(df.nlargest(10, "loo_err").to_string(index=False))

    if args.overlays:
        from PIL import Image
        from pipeline.ml_canopy._yolo_v5_core import draw_overlay_v2
        for cache, s1 in zip(caches, s1s):
            img = np.array(Image.open(cache.mat_png).convert("RGB"))
            draw_overlay_v2(img, cache.all_anns, s1.assignments, s1.predicted,
                            s1.n_icp_iters_s1, s1.rot_s1, s1.trans_px,
                            out_dir / f"{cache.capture_idx}_overlay.png")

    print(f"\nOutput -> {out_dir}")


if __name__ == "__main__":
    main()

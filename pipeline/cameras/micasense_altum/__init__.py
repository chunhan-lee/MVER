"""MicaSense Altum-PT backend: Step 1 and Step 2 for a camera that is not a DJI M3M.

Called from ``run_pipeline`` when ``pipeline.cameras`` finds Altum-PT images in the folder.  It returns
the same tables as the M3M path (a DJI-style metadata table, ``{capture: {band: reflectance}}``), so
Steps 3 to 8 run unchanged.  What the Altum files lack is replaced here:

* no gimbal: the airframe attitude (XMP Yaw/Pitch/Roll, Pix4D's definition) is rewritten as DJI angles;
* no height record: the flight height comes from a DEM, a fixed ground height, or, with
  ``altum.ground: baro_mver``, from the barometer refined by MVER's own plot scale (a first pass up
  to Step 6 measures it, see ``prepare`` and ``height.py``);
* no reflectance-panel folder: the panel is a frame shot on the ground, without a position fix.

The ``altum:`` block of the config::

    altum:
      panel_albedo_csv: path/to/serial_data_<panel>.csv    # else the nearest one, else paths.panel_albedo_csv
      ground: baro_mver        # or ground_m: 138.5, or ground_dem: path/{date}_dem.tif
      align: micasense         # MicaSense's ECC alignment (slow); "translation" = phase correlation only
      alignment_json: path/to/altum_calibration.json     # optional: reuse the homographies of an earlier run
      attitude: {yaw_sign: 1, yaw_offset: 0, pitch_sign: 1, roll_sign: -1, roll_first: false}
"""
from __future__ import annotations

import json
import logging
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

__all__ = ["aligned_bands", "finish", "prepare", "step1", "step2"]

_state: dict[str, Any] = {}   # per process: output folder, flight height, slopes, homographies
_BASE_BANDS = ["Blue", "Green", "Red", "RedEdge", "NIR"]


def _cfg(cfg: dict) -> dict:
    return cfg.get("altum", {})


@lru_cache(maxsize=8)
def _captures(raw_dir: Path) -> dict:
    from pipeline.cameras.micasense_altum.captures import list_captures

    return list_captures(raw_dir)


def _ground(cfg: dict, raw_dir: Path) -> float:
    from pipeline.cameras.micasense_altum.height import flight_medians
    from pipeline.cameras.micasense_altum.metadata import ground_height

    a = _cfg(cfg)
    if a.get("ground") == "baro_mver":
        flight_alt, baro = flight_medians(_captures(raw_dir))
        if "agl" not in _state:   # no measuring pass ran (a preview): the barometer alone
            logger.warning("flight height from the barometer only (%.2f m); the full run refines it", baro)
        return flight_alt - _state.get("agl", baro)
    if "ground_m" in a:
        return float(a["ground_m"])
    if "ground_dem" in a:
        return ground_height(Path(str(a["ground_dem"]).format(date=raw_dir.name)))
    raise ValueError("altum: set one of ground: baro_mver, ground_m, ground_dem in the config")


def step1(cfg: dict, raw_dir: Path, output_dir: Path, progress: Any = None) -> pd.DataFrame:
    """Step 1: the metadata table of the captures with a position fix (ground frames have none)."""
    from pipeline.cameras.micasense_altum.metadata import Attitude, build_metadata

    conv = Attitude(**_cfg(cfg).get("attitude", {}))
    ground = _ground(cfg, Path(raw_dir))
    df = build_metadata(Path(raw_dir), ground, conv)
    logger.info("Altum Step 1: %d captures with a fix; ground %.2f m; AGL median %.2f m; tilt median %.1f deg",
                len(df), ground, df.RelativeAltitude.median(), df.tilt_deg.median())
    output_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_dir / "metadata_all.csv", index=False)
    _state["output_dir"] = output_dir
    return df


def _albedo_csv(cfg: dict, raw_dir: Path) -> Path:
    if _cfg(cfg).get("panel_albedo_csv"):
        return Path(_cfg(cfg)["panel_albedo_csv"])
    import run_pipeline as base

    return base.find_nearest_albedo(raw_dir) or Path(cfg["paths"]["panel_albedo_csv"])


def _homographies(a: dict, spread: list, raw_dir: Path, align: str | None) -> dict[str, np.ndarray]:
    """Band -> NIR homographies: from an earlier run's json, from this process, or estimated."""
    import pipeline.cameras.micasense_altum.calibration as C

    if a.get("alignment_json"):
        saved = json.loads(Path(a["alignment_json"]).read_text(encoding="utf-8"))["homographies"]
        logger.info("band alignment read from %s", a["alignment_json"])
        return {k: np.array(v) for k, v in saved.items()}
    if _state.get("aligned") == (raw_dir, align):   # second pass of the height measurement
        return _state["homographies"]
    if align in ("micasense", "micasense_pan"):
        from pipeline.cameras.micasense_altum.alignment import estimate_rig_homographies

        # Pan: the official Alignment notebook's pyramid_levels=0 for rigs with RigRelatives (the default
        # 8 levels does not converge at 4112 px)
        pan = {"reference": "Pan", "pyramid_levels": 0, "max_iterations": 200} if align == "micasense_pan" else {}
        return estimate_rig_homographies(spread, **pan)
    return C.estimate_rig_homographies(spread)


def step2(cfg: dict, metadata_df: pd.DataFrame, raw_dir: Path, panel_info: Any = None,
          override_masks: Any = None, timing_summary: dict | None = None,
          panel_dls_from_flight: bool = False, irradiance_report: dict | None = None):
    """Step 2: reflectance of every capture in ``metadata_df`` (see ``calibration``)."""
    import cv2

    import pipeline.cameras.micasense_altum.calibration as C
    from pipeline.cameras import apply_band_order
    from pipeline.cameras.micasense_altum.captures import read_band

    started = time.perf_counter()
    raw_dir = Path(raw_dir)
    a = _cfg(cfg)
    caps = _captures(raw_dir)
    albedo = _albedo_csv(cfg, raw_dir)
    flight = [caps[str(i)] for i in metadata_df["capture_idx"]]
    # the panel is shot on the ground, before and/or after the flight: frames with no position fix
    candidates = [k for k, paths in caps.items() if read_band(paths["NIR"])["xy_acc"] <= 0]
    align = a.get("align")
    bands = list(C.BANDS) + (["Pan"] if align == "micasense_pan" else [])
    apply_band_order(_BASE_BANDS + (["Pan"] if "Pan" in bands else []))   # Step 5 writes every band returned here
    if not candidates:
        raise RuntimeError(f"no panel capture (a frame without position fix) in {raw_dir}")
    median_e = {n: float(np.median([read_band(p[n])["e_horizontal"] for p in flight])) for n in bands}
    best = None
    for key in candidates:
        try:
            px = C.panel_x_rel(caps[key], bands=tuple(bands))
        except RuntimeError as exc:   # no panel in the frame
            logger.info("panel candidate %s: no panel found (%s)", key, str(exc)[:60])
            continue
        if max(px[n]["cv"] for n in bands) > 0.06:   # a clean panel is ~2 %
            logger.info("panel candidate %s: region is not uniform (CV %.1f %%), skipped", key,
                        100 * max(px[n]["cv"] for n in bands))
            continue
        score = max(abs(np.log(px[n]["e_panel"] / median_e[n])) for n in bands)
        logger.info("panel candidate %s: worst-band |log(E_panel/E_flight)| = %.3f", key, score)
        if best is None or score < best[0] - 0.05:
            best = (score, key, px)
    if best is None:
        raise RuntimeError(f"no panel detected in any candidate frame of {raw_dir}")
    _, key, px = best
    slopes = {n: C.panel_albedo(albedo, read_band(caps[key][n])) / px[n]["x_rel"] for n in bands}
    logger.info("panel %s slopes %s; panel CV %s", key, {n: round(v, 3) for n, v in slopes.items()},
                {n: round(px[n]["cv"], 3) for n in bands})
    if irradiance_report is not None:
        irradiance_report.update({n: {"panel": px[n]["e_panel"], "flight_median": median_e[n],
                                      "ratio": px[n]["e_panel"] / median_e[n], "suspect": 0.0} for n in bands})
    spread = [flight[i] for i in np.linspace(3, len(flight) - 4, min(24, len(flight) - 6)).astype(int)]
    homographies = _homographies(a, spread, raw_dir, align)
    _state.update(slopes=slopes, homographies=homographies, panel=key, aligned=(raw_dir, align))
    calib_dir = Path(_state.get("output_dir", cfg["paths"]["output_dir"]))
    calib_dir.mkdir(parents=True, exist_ok=True)
    (calib_dir / "altum_calibration.json").write_text(json.dumps(
        {"panel_capture": key, "slopes": slopes, "panel": px, "flight_median_irradiance": median_e,
         "homographies": {k: v.tolist() for k, v in homographies.items()}}, indent=2), encoding="utf-8")

    out: dict[str, dict[str, np.ndarray]] = {}
    workers = int(cfg.get("processing", {}).get("n_workers", 4)) or 4

    def one(cid: str) -> tuple[str, dict[str, np.ndarray]]:
        cv2.setNumThreads(0)
        return cid, C.capture_reflectance(caps[cid], slopes, homographies)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i, (cid, refl) in enumerate(pool.map(one, [str(c) for c in metadata_df["capture_idx"]]), 1):
            out[cid] = refl
            if i % 10 == 0:
                logger.info("  Calibrated %d/%d captures", i, len(metadata_df))
    metadata_df.loc[:, "band_align_nmi"] = np.nan
    if timing_summary is not None:
        timing_summary["calibration_wall_s"] = time.perf_counter() - started
    return out, None


def aligned_bands(date_dir: Path, capture_id: str) -> dict[str, np.ndarray] | None:
    """The NIR, Red and Green bands of the plot detector's composite, undistorted and aligned as in Step 2.

    The composite is stretched with shared percentiles, so the relative-reflectance scale does not matter.
    """
    import pipeline.cameras.micasense_altum.calibration as C
    from pipeline.cameras.micasense_altum.captures import read_band

    paths = _captures(Path(date_dir)).get(str(capture_id).lstrip("0").zfill(4))
    if paths is None or "homographies" not in _state:
        return None
    ref = read_band(paths["NIR"])
    return {name: C.undistort_to_ref(C.rel_reflectance(paths[name]), read_band(paths[name]), ref,
                                     None if name == "NIR" else _state["homographies"][name])
            for name in ("NIR", "Red", "Green")}


def prepare(cfg: dict, raw_dir: Path, date_output_dir: Path, scout: Callable[[Path], Any] | None) -> None:
    """With ``ground: baro_mver``: run the pipeline once up to Step 6 to measure the flight height.

    ``scout(folder)`` runs that pass into ``folder``. Its plot scale (detected / projected plot spacing)
    corrects the barometric height: ``AGL = barometric AGL / scale``. The folder is deleted afterwards.
    With ``scout`` None (a run without Step 5) only the state of the previous date is cleared.
    """
    from pipeline.cameras.micasense_altum.height import flight_medians, mver_scale

    raw_dir = Path(raw_dir)
    _state.pop("agl", None)
    _state.pop("height", None)
    if _cfg(cfg).get("ground") != "baro_mver" or scout is None:
        return
    baro = flight_medians(_captures(raw_dir))[1]
    _state["agl"] = baro
    first = Path(date_output_dir) / "_height_pass"
    scout(first)
    scale, n = mver_scale(pd.read_csv(first / "ml_canopy_segment" / "v5_geometry_trace.csv"))
    _state["agl"] = baro / scale
    _state["height"] = {"baro_agl_m": baro, "first_pass_scale": scale, "agl_m": _state["agl"], "captures": n}
    shutil.rmtree(first)


def finish(cfg: dict, raw_dir: Path, date_output_dir: Path) -> None:
    """Record the measured flight height next to the results and check that the final scale is 1."""
    from pipeline.cameras.micasense_altum.height import mver_scale

    record = _state.get("height")
    if not record:
        return
    date_output_dir = Path(date_output_dir)
    trace = date_output_dir / "ml_canopy_segment" / "v5_geometry_trace.csv"
    if not trace.exists():
        return
    final = mver_scale(pd.read_csv(trace))[0]
    record = {k: record[k] for k in ("baro_agl_m", "first_pass_scale", "agl_m")} | {
        "final_scale": final, "captures": record["captures"]}
    (date_output_dir / "altum_height.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    log = logger.warning if abs(1 - final) > 0.02 else logger.info
    log("flight height: barometer %.2f m -> %.2f m from MVER's plot scale (%d captures); final scale %.4f",
        record["baro_agl_m"], record["agl_m"], record["captures"], final)

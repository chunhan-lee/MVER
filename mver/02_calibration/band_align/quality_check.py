"""
02_calibration/band_align/quality_check.py
============================================
Band alignment quality metrics for DJI M3M captures.

Metric: Normalized Mutual Information (NMI)
-------------------------------------------
NMI measures the information shared between two images regardless of their
spectral characteristics.  It is suitable for multispectral alignment
verification because it does not require the bands to have the same dynamic
range or histogram shape.

    NMI = 2 × I(A; B) / (H(A) + H(B))    ∈ [0, 1]

    where I(A; B) is mutual information and H(·) is Shannon entropy.

Alignment quality interpretation
---------------------------------
Since different spectral bands naturally share different amounts of
information, absolute NMI thresholds are scene-dependent.  This module
uses a **relative comparison** strategy:

    NMI gain = NMI(aligned) / NMI(unaligned baseline)

    - NMI gain ≥ 1.0  → alignment improved or maintained information sharing.
    - NMI gain < 0.9  → alignment significantly degraded quality (warning).

IMPORTANT — the ``raw_bands`` comparison images must be in the **same
radiometric-processing state** as ``aligned_bands`` (i.e. calibrated,
just not yet H-matrix-warped), not raw uncalibrated DN. Vignette
correction removes a shading pattern that is roughly shared across bands
(similar radial falloff per lens), which inflates NMI between raw
uncalibrated images independent of geometric alignment; DLS/empirical-line
rescaling shifts NMI further. Comparing calibrated+aligned against
uncalibrated+unaligned conflates the calibration step's effect on NMI with
the alignment step's effect and produces false FAILs on well-aligned
captures (measured ~44% NMI drop from calibration alone, unrelated to
alignment quality — see _archived/band_align_orb/ for the writeup that
found this). Pass the pre-warp calibrated bands as ``raw_bands`` so "gain"
isolates only what the H-matrix warp changed.

An absolute floor (``nmi_min``) is also checked to catch catastrophic
failures (e.g., completely wrong H-matrix or mismatched images).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Core NMI computation
# ---------------------------------------------------------------------------


def compute_nmi(
    img_a: np.ndarray,
    img_b: np.ndarray,
    n_bins: int = 64,
    mask: np.ndarray | None = None,
) -> float:
    """
    Compute Normalized Mutual Information between two single-band images.

    Uses a 2-D histogram approximation of the joint probability distribution.
    Both images are contrast-stretched to [0, 1] before binning so that
    different dynamic ranges do not bias the result.

    Parameters
    ----------
    img_a, img_b : np.ndarray, shape (H, W)
        Input images (any numeric dtype; float with NaN is accepted).
    n_bins : int
        Number of histogram bins per dimension (default 64).
    mask : np.ndarray of bool, shape (H, W) | None
        If provided, only the True pixels are included.  If None, all
        finite (non-NaN) pixels shared by both images are used.

    Returns
    -------
    float
        NMI value in [0, 1], or ``nan`` if fewer than 100 valid pixels.
    """
    a = img_a.astype(np.float64)
    b = img_b.astype(np.float64)

    if mask is None:
        mask = np.isfinite(a) & np.isfinite(b)
    else:
        mask = mask & np.isfinite(a) & np.isfinite(b)

    av, bv = a[mask].ravel(), b[mask].ravel()
    if av.size < 100:
        return float("nan")

    # Contrast-stretch each image independently to [0, 1]
    a_min, a_max = av.min(), av.max()
    b_min, b_max = bv.min(), bv.max()
    if a_max <= a_min or b_max <= b_min:
        return float("nan")

    an = (av - a_min) / (a_max - a_min)
    bn = (bv - b_min) / (b_max - b_min)

    # Joint 2-D histogram → joint probability distribution
    hist_2d, _, _ = np.histogram2d(an, bn, bins=n_bins, range=[[0, 1], [0, 1]])
    p_ab = hist_2d / hist_2d.sum()
    p_a  = p_ab.sum(axis=1)
    p_b  = p_ab.sum(axis=0)

    def _entropy(p: np.ndarray) -> float:
        pnz = p[p > 0]
        return float(-np.sum(pnz * np.log2(pnz)))

    h_a  = _entropy(p_a)
    h_b  = _entropy(p_b)
    h_ab = _entropy(p_ab.ravel())

    denom = h_a + h_b
    if denom <= 0:
        return float("nan")

    mi  = h_a + h_b - h_ab
    nmi = 2.0 * mi / denom
    return float(np.clip(nmi, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Alignment quality check
# ---------------------------------------------------------------------------


def check_alignment_quality(
    aligned_bands: dict[str, np.ndarray],
    raw_bands: dict[str, np.ndarray] | None = None,
    reference_band: str = "NIR",
    nmi_min: float = 0.02,
    nmi_gain_min: float = 0.90,
    n_bins: int = 64,
) -> dict[str, dict[str, Any]]:
    """
    Measure and report alignment quality for all bands relative to a reference.

    For each non-reference band, compute NMI against the reference band:
      - In aligned space (required).
      - In raw (unaligned) space (optional, if ``raw_bands`` is provided).

    Quality criteria
    ----------------
    A band **passes** if:
    1. NMI(aligned) ≥ ``nmi_min``  (absolute floor — catches catastrophic failure)
    2. If ``raw_bands`` given: NMI(aligned) ≥ NMI(raw) × ``nmi_gain_min``
       (alignment must not significantly degrade information sharing)

    Parameters
    ----------
    aligned_bands : dict[str, np.ndarray]
        Aligned float32 images with NaN borders (output of
        ``align_capture_bands``).
    raw_bands : dict[str, np.ndarray] | None
        Unaligned comparison images, in the *same calibration state* as
        ``aligned_bands`` (e.g. calibrated-but-pre-warp, not raw uncalibrated
        DN — see module docstring). If None, only absolute NMI is checked.
    reference_band : str
        The band used as reference (default ``'NIR'``).
    nmi_min : float
        Absolute NMI floor (default 0.02).
    nmi_gain_min : float
        Minimum ratio NMI(aligned) / NMI(raw) (default 0.90).
    n_bins : int
        Histogram bins for NMI computation (default 64).

    Returns
    -------
    dict[str, dict]
        Band name → result dict with keys:
        ``'nmi_aligned'``, ``'nmi_raw'`` (or None), ``'nmi_gain'`` (or None),
        ``'n_valid_px'``, ``'pass'``, ``'fail_reasons'``.

    Raises
    ------
    KeyError
        If ``reference_band`` is not in ``aligned_bands``.
    """
    if reference_band not in aligned_bands:
        raise KeyError(
            f"reference_band='{reference_band}' not found in aligned_bands. "
            f"Available bands: {list(aligned_bands.keys())}"
        )

    ref_aligned = aligned_bands[reference_band]
    ref_raw     = raw_bands[reference_band] if raw_bands else None
    results: dict[str, dict[str, Any]] = {}

    for band, arr in aligned_bands.items():
        if band == reference_band:
            continue

        # Valid pixel mask (both bands must be finite)
        valid_mask = np.isfinite(ref_aligned) & np.isfinite(arr)
        n_valid = int(valid_mask.sum())

        # NMI in aligned space
        nmi_aln = compute_nmi(ref_aligned, arr, n_bins=n_bins, mask=valid_mask)

        # NMI in raw space (no masking — raw images are all-valid uint16)
        nmi_raw: float | None = None
        nmi_gain: float | None = None
        if raw_bands and band in raw_bands and ref_raw is not None:
            nmi_raw  = compute_nmi(ref_raw, raw_bands[band], n_bins=n_bins)
            nmi_gain = (nmi_aln / nmi_raw) if nmi_raw and nmi_raw > 0 else None

        # Quality checks
        fail_reasons: list[str] = []
        if np.isnan(nmi_aln):
            fail_reasons.append(f"NMI(aligned) is NaN (n_valid={n_valid})")
        elif nmi_aln < nmi_min:
            fail_reasons.append(
                f"NMI(aligned)={nmi_aln:.4f} < nmi_min={nmi_min}"
            )
        if nmi_gain is not None and nmi_gain < nmi_gain_min:
            fail_reasons.append(
                f"NMI gain={nmi_gain:.2f} < {nmi_gain_min} "
                f"(aligned={nmi_aln:.4f}, raw={nmi_raw:.4f})"
            )

        passed = len(fail_reasons) == 0
        result = {
            "nmi_aligned":   nmi_aln,
            "nmi_raw":       nmi_raw,
            "nmi_gain":      nmi_gain,
            "n_valid_px":    n_valid,
            "pass":          passed,
            "fail_reasons":  fail_reasons,
        }
        results[band] = result

        if passed:
            logger.debug(
                "Alignment QC %s→%s: NMI(aln)=%.4f  NMI(raw)=%s  gain=%s  PASS",
                reference_band, band,
                nmi_aln,
                f"{nmi_raw:.4f}" if nmi_raw is not None else "N/A",
                f"{nmi_gain:.2f}x" if nmi_gain is not None else "N/A",
            )
        else:
            logger.warning(
                "Alignment QC %s→%s: FAIL — %s",
                reference_band, band, "; ".join(fail_reasons),
            )

    return results


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------


def _to_display_uint8(
    img: np.ndarray,
    lo_pct: float = 2.0,
    hi_pct: float = 98.0,
) -> np.ndarray:
    """Contrast-stretch a single-band image to uint8 [0, 255]."""
    arr = img.astype(np.float32)
    flat = arr.ravel()
    finite = flat[np.isfinite(flat)]
    if finite.size == 0:
        return np.zeros(img.shape, dtype=np.uint8)
    lo = float(np.percentile(finite, lo_pct))
    hi = float(np.percentile(finite, hi_pct))
    clipped = np.clip(arr, lo, hi)
    scaled = (clipped - lo) / (hi - lo + 1e-9) * 255
    return scaled.astype(np.uint8)


def plot_alignment_report(
    aligned_bands: dict[str, np.ndarray],
    qc_results: dict[str, dict[str, Any]],
    raw_bands: dict[str, np.ndarray] | None = None,
    out_path: str | Path | None = None,
    reference_band: str = "NIR",
    crop_size: int = 600,
) -> None:
    """
    Generate a two-panel alignment quality report figure.

    Left panel — NMI bar chart
        Shows NMI(aligned) and NMI(raw) for each non-reference band.
        Bars are coloured green (pass) or red (fail).  A horizontal
        dashed line marks the absolute NMI floor (``nmi_min`` default
        0.02) for reference.

    Right panel — False colour composite (NIR / Red / Green)
        Centre-crop of the aligned composite (NIR→R, Red→G, Green→B).
        NaN border pixels are shown as black.

    Parameters
    ----------
    aligned_bands : dict[str, np.ndarray]
        Aligned float32 images (output of ``align_capture_bands``).
    qc_results : dict[str, dict]
        Output of ``check_alignment_quality``.
    raw_bands : dict[str, np.ndarray] | None
        Raw (unaligned) images; used to plot raw-NMI bars.
    out_path : str | Path | None
        File path to save the figure (.png).  If None the figure is
        displayed interactively (requires a GUI backend).
    reference_band : str
        Name of the reference band (default ``'NIR'``).
    crop_size : int
        Pixel size of the centre-crop for the false-colour panel.

    Raises
    ------
    KeyError
        If ``reference_band`` or any required band is absent from
        ``aligned_bands``.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ImportError as exc:
        raise ImportError(
            "matplotlib is required for plot_alignment_report. "
            "Install it with: pip install matplotlib"
        ) from exc

    bands = sorted(qc_results.keys())
    n_bands = len(bands)
    x = list(range(n_bands))

    # Colour per band: green = pass, red = fail
    bar_colors = [
        "#4caf50" if qc_results[b]["pass"] else "#f44336"
        for b in bands
    ]

    fig, (ax_nmi, ax_fc) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(
        f"Band Alignment Quality Report  (reference: {reference_band})",
        fontsize=13, fontweight="bold",
    )

    # ------------------------------------------------------------------ #
    # Left: NMI bar chart
    # ------------------------------------------------------------------ #
    bar_w = 0.35
    nmi_aln_vals = [qc_results[b]["nmi_aligned"] for b in bands]
    bars_aln = ax_nmi.bar(
        [xi - bar_w / 2 for xi in x],
        nmi_aln_vals,
        width=bar_w,
        color=bar_colors,
        alpha=0.85,
        label="NMI (aligned)",
    )

    # Raw NMI bars (grey) when available
    if raw_bands is not None:
        nmi_raw_vals = [
            qc_results[b]["nmi_raw"]
            for b in bands
        ]
        if any(v is not None for v in nmi_raw_vals):
            ax_nmi.bar(
                [xi + bar_w / 2 for xi in x],
                [v if v is not None else 0.0 for v in nmi_raw_vals],
                width=bar_w,
                color="#9e9e9e",
                alpha=0.65,
                label="NMI (raw)",
            )

    # Annotate NMI gain on each aligned bar
    for xi, band, val in zip(x, bands, nmi_aln_vals):
        gain = qc_results[band]["nmi_gain"]
        label = f"{val:.3f}"
        if gain is not None:
            label += f"\n×{gain:.1f}"
        ax_nmi.text(
            xi - bar_w / 2, val + 0.002, label,
            ha="center", va="bottom", fontsize=8,
        )

    ax_nmi.set_xticks(x)
    ax_nmi.set_xticklabels(bands, fontsize=11)
    ax_nmi.set_ylabel("Normalized Mutual Information", fontsize=10)
    ax_nmi.set_ylim(0, max(nmi_aln_vals) * 1.35 + 0.02)
    ax_nmi.axhline(0.02, color="#555", linestyle="--", linewidth=0.8,
                   label="NMI floor (0.02)")
    ax_nmi.legend(fontsize=9)

    # Pass / Fail legend patches
    pass_patch = mpatches.Patch(color="#4caf50", label="Pass")
    fail_patch = mpatches.Patch(color="#f44336", label="Fail")
    ax_nmi.legend(
        handles=[pass_patch, fail_patch,
                 mpatches.Patch(color="#9e9e9e", label="Raw NMI")],
        fontsize=9, loc="upper right",
    )
    ax_nmi.set_title("NMI per Band (aligned vs raw)", fontsize=11)

    # ------------------------------------------------------------------ #
    # Right: False colour composite (NIR=R, Red=G, Green=B)
    # ------------------------------------------------------------------ #
    if all(b in aligned_bands for b in [reference_band, "Red", "Green"]):
        H, W = aligned_bands[reference_band].shape
        cy, cx = H // 2, W // 2
        h = w = min(crop_size, H, W)
        r0 = max(0, cy - h // 2)
        r1 = min(H, cy + h // 2)
        c0 = max(0, cx - w // 2)
        c1 = min(W, cx + w // 2)
        s = np.s_[r0:r1, c0:c1]

        def _safe_crop(band_name: str) -> np.ndarray:
            arr = aligned_bands[band_name][s].astype(np.float32)
            return np.where(np.isfinite(arr), arr, 0.0)

        fc_rgb = np.stack([
            _to_display_uint8(_safe_crop(reference_band)),
            _to_display_uint8(_safe_crop("Red")),
            _to_display_uint8(_safe_crop("Green")),
        ], axis=-1)
        ax_fc.imshow(fc_rgb)
        ax_fc.set_title(
            f"Aligned False Colour Composite\n"
            f"{reference_band}=R  Red=G  Green=B  "
            f"(centre crop {r1 - r0}×{c1 - c0} px)",
            fontsize=10,
        )
    else:
        ax_fc.text(0.5, 0.5, "NIR / Red / Green bands required\nfor false colour composite",
                   ha="center", va="center", transform=ax_fc.transAxes, fontsize=11)
        ax_fc.set_title("False Colour Composite (unavailable)", fontsize=11)

    ax_fc.axis("off")
    fig.tight_layout()

    if out_path is not None:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")
        logger.info("Alignment report saved: %s", out_path)
    else:
        plt.show()
    plt.close(fig)

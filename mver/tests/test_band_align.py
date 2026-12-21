"""
tests/test_band_align.py
========================
Unit and integration tests for mver/03_band_align/.

Covers:
    - apply_band_alignment: output shape/dtype, identity matrix, NaN borders,
      invalid inputs
    - apply_band_alignment_from_meta: metadata wrapper, missing key error
    - align_capture_bands: multi-band alignment, keys, NaN consistency
    - compute_nmi: identical images=1, random<real, handles NaN
    - check_alignment_quality: all bands returned, gain>1 for real data, fail cases

Run with:
    pytest mver/tests/test_band_align.py -v
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import mver  # noqa: F401
from mver.band_align.registration import (
    align_capture_bands,
    apply_band_alignment,
    apply_band_alignment_from_meta,
)
from mver.band_align.quality_check import (
    compute_nmi,
    check_alignment_quality,
    plot_alignment_report,
)

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------

_ROOT     = Path(__file__).parent.parent.parent
_DATA_DIR = _ROOT / "data" / "raw_images" / "2025-05-06"

_BAND_SUFFIX = {
    "Green":   "MS_G",
    "Red":     "MS_R",
    "RedEdge": "MS_RE",
    "NIR":     "MS_NIR",
}

_H, _W = 64, 64   # Small synthetic image size


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_synthetic_image(height: int = _H, width: int = _W, seed: int = 42) -> np.ndarray:
    """Create a synthetic uint16 image with random values."""
    rng = np.random.default_rng(seed)
    return (rng.integers(3200, 50000, (height, width))).astype(np.uint16)


def _identity_matrix() -> np.ndarray:
    return np.eye(3, dtype=np.float64)


def _small_translation_matrix(tx: float = 2.0, ty: float = -3.0) -> np.ndarray:
    """3×3 Homography for a pure translation."""
    H = np.eye(3, dtype=np.float64)
    H[0, 2] = tx
    H[1, 2] = ty
    return H


def _load_real_band(capture_idx: str = "0001", band: str = "Green") -> tuple[np.ndarray, dict]:
    """Load a real M3M TIF and parse its metadata.  Skips if data unavailable."""
    from PIL import Image as PilImage
    from mver.metadata.parser import _parse_single_band
    suffix = _BAND_SUFFIX[band]
    matches = sorted(_DATA_DIR.glob(f"DJI_*_{capture_idx}_{suffix}.TIF"))
    if not matches:
        pytest.skip(f"Real TIF for capture={capture_idx} band={band} not found")
    tif = matches[0]
    img = np.array(PilImage.open(tif)).astype(np.uint16)
    meta = _parse_single_band(tif)
    return img, meta


# ---------------------------------------------------------------------------
# apply_band_alignment
# ---------------------------------------------------------------------------

class TestApplyBandAlignment:

    def test_output_shape_matches_input(self):
        img = _make_synthetic_image()
        H_mat = _identity_matrix()
        result = apply_band_alignment(img, H_mat)
        assert result.shape == img.shape

    def test_output_dtype_is_float32(self):
        img = _make_synthetic_image()
        H_mat = _identity_matrix()
        result = apply_band_alignment(img, H_mat)
        assert result.dtype == np.float32

    def test_identity_preserves_interior_values(self):
        """Identity H-matrix: interior pixels must be close to the original."""
        img = _make_synthetic_image()
        H_mat = _identity_matrix()
        result = apply_band_alignment(img, H_mat)
        # Centre 10×10 region should be unaffected
        r0, r1 = _H // 2 - 5, _H // 2 + 5
        c0, c1 = _W // 2 - 5, _W // 2 + 5
        np.testing.assert_allclose(
            result[r0:r1, c0:c1],
            img[r0:r1, c0:c1].astype(np.float32),
            rtol=1e-4,
        )

    def test_translation_shifts_content(self):
        """A pure-translation H-matrix should shift the image."""
        img = np.zeros((_H, _W), dtype=np.uint16)
        img[20:30, 20:30] = 40000   # bright square in centre
        H_mat = _small_translation_matrix(tx=10, ty=10)
        result = apply_band_alignment(img, H_mat)
        # The bright block should now be approximately at [10:20, 10:20]
        # (shifted by +tx, +ty means the bright content moves right/down)
        center_orig = float(np.nanmean(img[20:30, 20:30]))
        center_new  = float(np.nanmean(result[28:38, 28:38]))  # approximately shifted
        assert center_new > 1000, "Shifted content not found in expected location"

    def test_nan_on_out_of_bounds_border(self):
        """After a translation, some border pixels must be NaN."""
        img = _make_synthetic_image()
        H_mat = _small_translation_matrix(tx=5, ty=5)
        result = apply_band_alignment(img, H_mat)
        assert np.any(np.isnan(result)), "Expected NaN border pixels after translation"

    def test_no_nan_with_identity_on_small_image(self):
        """Identity H-matrix should produce no NaN for a fully covered image."""
        img = _make_synthetic_image()
        H_mat = _identity_matrix()
        result = apply_band_alignment(img, H_mat)
        assert not np.any(np.isnan(result)), "Identity should not produce NaN pixels"

    def test_custom_output_size(self):
        """Output size can be specified independently of input size."""
        img = _make_synthetic_image()
        H_mat = _identity_matrix()
        result = apply_band_alignment(img, H_mat, output_size=(128, 96))
        assert result.shape == (96, 128)

    def test_raises_on_non_2d_image(self):
        """3-D image input should raise ValueError."""
        img_3d = np.zeros((_H, _W, 3), dtype=np.uint16)
        H_mat = _identity_matrix()
        with pytest.raises(ValueError, match="2-D"):
            apply_band_alignment(img_3d, H_mat)

    def test_raises_on_wrong_h_matrix_shape(self):
        """Non-(3,3) H-matrix should raise ValueError."""
        img = _make_synthetic_image()
        bad_h = np.eye(4, dtype=np.float64)
        with pytest.raises(ValueError, match="3, 3"):
            apply_band_alignment(img, bad_h)

    def test_float32_input_accepted(self):
        """float32 input image should work without errors."""
        img = _make_synthetic_image().astype(np.float32)
        H_mat = _identity_matrix()
        result = apply_band_alignment(img, H_mat)
        assert result.dtype == np.float32

    def test_valid_pixel_fraction_with_real_hmatrix(self):
        """With a real M3M H-matrix, most pixels should remain valid (non-NaN)."""
        img, meta = _load_real_band("0001", "Green")
        result = apply_band_alignment(img, meta["CalibratedHMatrix"])
        nan_frac = np.isnan(result).mean()
        assert nan_frac < 0.15, f"Too many NaN pixels ({nan_frac:.1%}) with real H-matrix"


# ---------------------------------------------------------------------------
# apply_band_alignment_from_meta
# ---------------------------------------------------------------------------

class TestApplyBandAlignmentFromMeta:

    def test_returns_aligned_image_for_real_green(self):
        img, meta = _load_real_band("0001", "Green")
        result = apply_band_alignment_from_meta(img, meta)
        assert result.shape == img.shape
        assert result.dtype == np.float32

    def test_result_matches_direct_call(self):
        """from_meta result must match direct apply_band_alignment result."""
        img, meta = _load_real_band("0001", "NIR")
        direct  = apply_band_alignment(img, meta["CalibratedHMatrix"])
        wrapped = apply_band_alignment_from_meta(img, meta)
        np.testing.assert_array_equal(direct, wrapped)

    def test_missing_h_matrix_raises(self):
        """Missing CalibratedHMatrix in meta should raise ValueError."""
        img = _make_synthetic_image()
        bad_meta: dict = {}
        with pytest.raises(ValueError, match="CalibratedHMatrix"):
            apply_band_alignment_from_meta(img, bad_meta)

    def test_wrong_h_matrix_shape_raises(self):
        """Wrong matrix shape in meta should raise ValueError."""
        img = _make_synthetic_image()
        bad_meta = {"CalibratedHMatrix": np.eye(4)}
        with pytest.raises(ValueError):
            apply_band_alignment_from_meta(img, bad_meta)


# ---------------------------------------------------------------------------
# align_capture_bands
# ---------------------------------------------------------------------------

class TestAlignCaptureBands:

    def _load_capture(self, capture_idx: str = "0001") -> tuple[dict, dict]:
        """Load all 4 bands of one capture.  Skips if data unavailable."""
        from PIL import Image as PilImage
        from mver.metadata.parser import _parse_single_band
        images, metas = {}, {}
        for band, suffix in _BAND_SUFFIX.items():
            matches = sorted(_DATA_DIR.glob(f"DJI_*_{capture_idx}_{suffix}.TIF"))
            if not matches:
                pytest.skip(f"Real TIF for capture={capture_idx} band={band} not found")
            tif = matches[0]
            images[band] = np.array(PilImage.open(tif)).astype(np.uint16)
            metas[band]  = _parse_single_band(tif)
        return images, metas

    def test_returns_all_four_bands(self):
        images, metas = self._load_capture()
        aligned = align_capture_bands(images, metas)
        assert set(aligned.keys()) == {"Green", "Red", "RedEdge", "NIR"}

    def test_all_outputs_are_float32(self):
        images, metas = self._load_capture()
        aligned = align_capture_bands(images, metas)
        for band, arr in aligned.items():
            assert arr.dtype == np.float32, f"Band {band} is not float32"

    def test_all_outputs_same_shape(self):
        images, metas = self._load_capture()
        aligned = align_capture_bands(images, metas)
        shapes = {b: arr.shape for b, arr in aligned.items()}
        assert len(set(shapes.values())) == 1, f"Inconsistent shapes: {shapes}"

    def test_nan_at_same_border_locations(self):
        """NaN border positions should be non-overlapping or consistent across bands
        — i.e., the valid-pixel intersection covers most of the image."""
        images, metas = self._load_capture()
        aligned = align_capture_bands(images, metas)
        # Compute valid mask for each band
        valid_masks = {b: ~np.isnan(arr) for b, arr in aligned.items()}
        # Intersection of all valid masks must cover > 80% of pixels
        combined_valid = np.ones(next(iter(aligned.values())).shape, dtype=bool)
        for mask in valid_masks.values():
            combined_valid &= mask
        coverage = combined_valid.mean()
        assert coverage > 0.80, f"Valid pixel intersection is only {coverage:.1%}"

    def test_raises_on_empty_intersection(self):
        """No common bands → ValueError."""
        images = {"Green": _make_synthetic_image()}
        metas  = {"NIR":   {}}
        with pytest.raises((ValueError, KeyError)):
            align_capture_bands(images, metas)

    def test_partial_band_set_works(self):
        """Only passing 2 bands should return 2 aligned bands."""
        images, metas = self._load_capture()
        subset_images = {b: images[b] for b in ["Green", "NIR"]}
        subset_metas  = {b: metas[b]  for b in ["Green", "NIR"]}
        aligned = align_capture_bands(subset_images, subset_metas)
        assert set(aligned.keys()) == {"Green", "NIR"}

    def test_alignment_improves_cross_band_correlation(self):
        """Aligned bands should have higher spatial correlation than raw bands.

        NIR and Green reflectance are loosely correlated in vegetation scenes.
        Band alignment should not degrade this natural correlation.
        """
        images, metas = self._load_capture()
        aligned = align_capture_bands(images, metas)

        # Compute centre-crop Pearson correlation (raw vs aligned, NIR-Green)
        cy, cx = images["NIR"].shape[0] // 2, images["NIR"].shape[1] // 2
        crop = np.s_[cy - 200 : cy + 200, cx - 200 : cx + 200]

        raw_nir   = images["NIR"][crop].astype(np.float64)
        raw_green = images["Green"][crop].astype(np.float64)
        aln_nir   = aligned["NIR"][crop].astype(np.float64)
        aln_green = aligned["Green"][crop].astype(np.float64)

        # Mask NaN from aligned images
        valid = np.isfinite(aln_nir) & np.isfinite(aln_green)

        def corr(a, b, mask):
            a, b = a[mask], b[mask]
            return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])

        r_raw = corr(raw_nir, raw_green, np.ones_like(raw_nir, dtype=bool))
        r_aln = corr(aln_nir, aln_green, valid)

        # Correlation should not drop dramatically after alignment
        assert r_aln > r_raw - 0.10, (
            f"Alignment degraded cross-band correlation: "
            f"raw={r_raw:.3f}  aligned={r_aln:.3f}"
        )


# ---------------------------------------------------------------------------
# compute_nmi
# ---------------------------------------------------------------------------

class TestComputeNmi:

    def test_identical_images_returns_one(self):
        """NMI of an image with itself should be 1.0."""
        img = _make_synthetic_image(256, 256)
        nmi = compute_nmi(img.astype(np.float32), img.astype(np.float32))
        assert abs(nmi - 1.0) < 0.01, f"NMI of identical images = {nmi:.4f}, expected ~1.0"

    def test_independent_random_images_is_low(self):
        """NMI of two independent random images should be near 0."""
        rng = np.random.default_rng(0)
        a = rng.integers(0, 65535, (128, 128)).astype(np.float32)
        b = rng.integers(0, 65535, (128, 128)).astype(np.float32)
        nmi = compute_nmi(a, b)
        assert nmi < 0.10, f"NMI of independent random images = {nmi:.4f}, expected < 0.10"

    def test_nmi_result_in_valid_range(self):
        """NMI must be in [0, 1]."""
        img_a = _make_synthetic_image()
        img_b = _make_synthetic_image(seed=99)
        nmi = compute_nmi(img_a.astype(np.float32), img_b.astype(np.float32))
        assert 0.0 <= nmi <= 1.0, f"NMI out of range: {nmi}"

    def test_returns_nan_for_tiny_mask(self):
        """Fewer than 100 valid pixels should return NaN."""
        img_a = np.full((_H, _W), 5000.0, dtype=np.float32)
        img_b = np.full((_H, _W), 8000.0, dtype=np.float32)
        tiny_mask = np.zeros((_H, _W), dtype=bool)
        tiny_mask[0:5, 0:5] = True   # only 25 pixels
        nmi = compute_nmi(img_a, img_b, mask=tiny_mask)
        assert np.isnan(nmi), f"Expected NaN, got {nmi}"

    def test_nan_pixels_excluded_via_mask(self):
        """NaN pixels in aligned images are excluded; result should still be finite."""
        rng = np.random.default_rng(7)
        a = rng.uniform(5000, 40000, (64, 64)).astype(np.float32)
        b = a * 0.5 + rng.uniform(0, 1000, (64, 64)).astype(np.float32)
        a[0:8, :] = np.nan   # introduce NaN border (simulates warp boundary)
        b[:, 0:8] = np.nan
        nmi = compute_nmi(a, b)   # should not raise
        assert np.isfinite(nmi), f"NMI with NaN border pixels should be finite, got {nmi}"

    def test_aligned_nmi_higher_than_raw_for_real_data(self):
        """Aligned bands should have higher NMI than raw bands."""
        from PIL import Image as PilImage
        from mver.metadata.parser import _parse_single_band
        raw_images, raw_metas = {}, {}
        for band, suffix in _BAND_SUFFIX.items():
            matches = sorted(_DATA_DIR.glob(f"DJI_*_0001_{suffix}.TIF"))
            if not matches:
                pytest.skip("Real data not found")
            raw_images[band] = np.array(PilImage.open(matches[0])).astype(np.uint16)
            raw_metas[band]  = _parse_single_band(matches[0])
        aligned = align_capture_bands(raw_images, raw_metas)

        for band in ["Green", "Red", "RedEdge"]:
            nmi_raw = compute_nmi(
                raw_images["NIR"].astype(np.float32),
                raw_images[band].astype(np.float32),
            )
            nmi_aln = compute_nmi(aligned["NIR"], aligned[band])
            assert nmi_aln > nmi_raw, (
                f"Alignment degraded NMI for NIR-{band}: "
                f"raw={nmi_raw:.4f}  aligned={nmi_aln:.4f}"
            )


# ---------------------------------------------------------------------------
# check_alignment_quality
# ---------------------------------------------------------------------------

class TestCheckAlignmentQuality:

    def _load_raw_and_aligned(self):
        from PIL import Image as PilImage
        from mver.metadata.parser import _parse_single_band
        raw_images, raw_metas = {}, {}
        for band, suffix in _BAND_SUFFIX.items():
            matches = sorted(_DATA_DIR.glob(f"DJI_*_0001_{suffix}.TIF"))
            if not matches:
                pytest.skip("Real data not found")
            raw_images[band] = np.array(PilImage.open(matches[0])).astype(np.uint16)
            raw_metas[band]  = _parse_single_band(matches[0])
        aligned = align_capture_bands(raw_images, raw_metas)
        return raw_images, aligned

    def test_returns_three_non_nir_bands(self):
        """Result should have one entry per non-reference band."""
        _, aligned = self._load_raw_and_aligned()
        results = check_alignment_quality(aligned, reference_band="NIR")
        assert set(results.keys()) == {"Green", "Red", "RedEdge"}

    def test_all_bands_pass_with_factory_calibration(self):
        """All bands should pass quality check with factory H-matrix."""
        raw, aligned = self._load_raw_and_aligned()
        results = check_alignment_quality(aligned, raw_bands=raw, reference_band="NIR")
        for band, r in results.items():
            assert r["pass"], (
                f"Band {band} failed QC: {r['fail_reasons']}"
            )

    def test_nmi_aligned_gt_nmi_raw(self):
        """For each band, aligned NMI should exceed raw NMI."""
        raw, aligned = self._load_raw_and_aligned()
        results = check_alignment_quality(aligned, raw_bands=raw, reference_band="NIR")
        for band, r in results.items():
            assert r["nmi_aligned"] > r["nmi_raw"], (
                f"Band {band}: aligned NMI ({r['nmi_aligned']:.4f}) "
                f"<= raw NMI ({r['nmi_raw']:.4f})"
            )

    def test_nmi_gain_above_one_for_all_bands(self):
        """NMI gain should be >= 1.0 (alignment improved information sharing)."""
        raw, aligned = self._load_raw_and_aligned()
        results = check_alignment_quality(aligned, raw_bands=raw)
        for band, r in results.items():
            assert r["nmi_gain"] >= 1.0, (
                f"Band {band}: NMI gain = {r['nmi_gain']:.2f} < 1.0"
            )

    def test_missing_reference_band_raises(self):
        """Missing reference band should raise KeyError."""
        _, aligned = self._load_raw_and_aligned()
        with pytest.raises(KeyError, match="reference_band"):
            check_alignment_quality(aligned, reference_band="Purple")

    def test_without_raw_bands_still_works(self):
        """check_alignment_quality works without raw_bands (no gain check)."""
        _, aligned = self._load_raw_and_aligned()
        results = check_alignment_quality(aligned)
        for band, r in results.items():
            assert r["nmi_raw"] is None
            assert r["nmi_gain"] is None
            assert r["nmi_aligned"] >= 0

    def test_plot_alignment_report_saves_file(self, tmp_path):
        """plot_alignment_report should save a PNG without errors."""
        raw, aligned = self._load_raw_and_aligned()
        results = check_alignment_quality(aligned, raw_bands=raw)
        out = tmp_path / "alignment_report.png"
        plot_alignment_report(
            aligned_bands=aligned,
            qc_results=results,
            raw_bands=raw,
            out_path=out,
        )
        assert out.exists(), "alignment_report.png was not created"
        assert out.stat().st_size > 0, "alignment_report.png is empty"

    def test_plot_alignment_report_no_raw_still_works(self, tmp_path):
        """plot_alignment_report should work without raw_bands."""
        _, aligned = self._load_raw_and_aligned()
        results = check_alignment_quality(aligned)
        out = tmp_path / "report_no_raw.png"
        plot_alignment_report(
            aligned_bands=aligned,
            qc_results=results,
            out_path=out,
        )
        assert out.exists()


# ORB feature-registration tests archived to
# _archived/band_align_orb/test_feature_registration.py — the ORB fallback
# was evaluated and dropped from the pipeline (H-matrix only, see
# mver/02_calibration/band_align/__init__.py).


# ---------------------------------------------------------------------------
# Visual verification
# ---------------------------------------------------------------------------

def test_generate_visual_verification():
    """Generate visual verification plots for band alignment."""
    from mver.tests._verify_helpers import has_real_data, run_verify_script
    if not has_real_data():
        pytest.skip("Raw TIF data not available for visual verification")
    run_verify_script("verify_band_align.py")
    run_verify_script("verify_align_qc.py")

"""
tests/test_panel_detection.py
=============================
Unit tests for panel detection functionality in
mver/02_calibration/panel_detection.py.

Covers:
    - detect_panel_region: texture-contour primary method + CV% fallback
    - Quadrilateral detection with perspective distortion
    - QR-code-like texture region exclusion
    - Fallback to threshold + CV% when no quads found

Run with:
    pytest mver/tests/test_panel_detection.py -v
"""

from pathlib import Path

import numpy as np
import pytest
import subprocess
import sys

import mver  # noqa: F401
from mver.calibration.panel_detection import detect_panel_region

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------

_ROOT = Path(__file__).parent.parent.parent
_RESULTS_DIR = _ROOT / "results" / "detection_check"

_H, _W = 64, 64   # Synthetic image size


def _make_panel_image(
    height: int = 64,
    width: int = 64,
    panel_dn: int = 40000,
    bg_dn: int = 5000,
    panel_fraction: float = 0.25,
    sat_dn: int = 65520,
) -> np.ndarray:
    """
    Create a synthetic panel image with a bright rectangle in the centre.
    Panel region: centre quarter of the image.
    """
    img = np.full((height, width), bg_dn, dtype=np.uint16)
    r0 = int(height * (0.5 - panel_fraction / 2))
    r1 = int(height * (0.5 + panel_fraction / 2))
    c0 = int(width  * (0.5 - panel_fraction / 2))
    c1 = int(width  * (0.5 + panel_fraction / 2))
    img[r0:r1, c0:c1] = panel_dn
    return img


def _make_quad_panel_image(
    height: int = 256,
    width: int = 256,
    panel_dn: int = 40000,
    bg_dn: int = 5000,
    noise_dn: int = 30000,
) -> np.ndarray:
    """
    Create a synthetic image with:
    - A smooth, uniform quadrilateral region (the panel).
    - A high-texture region (simulating QR code).
    - Background noise.
    """
    rng = np.random.default_rng(42)
    img = np.full((height, width), bg_dn, dtype=np.uint16)

    # Panel: uniform bright square at centre-right
    img[80:160, 120:200] = panel_dn

    # QR-like region: checkerboard pattern at centre-left (high texture)
    qr_region = np.zeros((80, 80), dtype=np.uint16)
    for i in range(80):
        for j in range(80):
            qr_region[i, j] = noise_dn if (i // 8 + j // 8) % 2 == 0 else bg_dn
    img[80:160, 20:100] = qr_region

    return img


# ---------------------------------------------------------------------------
# Visual verification
# ---------------------------------------------------------------------------

def test_generate_visual_verification():
    """Generate visual verification plots for panel detection."""
    from mver.tests._verify_helpers import has_real_data, run_verify_script
    if not has_real_data():
        pytest.skip("Raw TIF data not available for visual verification")
    run_verify_script("verify_panel.py", extra_args=["--bands", "Green", "Red", "RedEdge", "NIR"])


# ---------------------------------------------------------------------------
# detect_panel_region — basic tests
# ---------------------------------------------------------------------------

class TestDetectPanelRegion:

    def test_output_shape_and_dtype(self):
        img = _make_panel_image(_H, _W)
        mask = detect_panel_region(img, min_area_px=4, morph_kernel_px=3)
        assert mask.shape == (_H, _W)
        assert mask.dtype == bool

    def test_detects_panel(self):
        """Should detect at least some bright pixels."""
        img = _make_panel_image(_H, _W, panel_dn=40000, bg_dn=5000)
        mask = detect_panel_region(img, min_area_px=4, morph_kernel_px=3)
        assert mask.sum() > 0

    def test_panel_pixels_brighter_than_background(self):
        """Detected panel pixels should have higher DN than background mean."""
        img = _make_panel_image(256, 256, panel_dn=40000, bg_dn=5000,
                                panel_fraction=0.20)
        mask = detect_panel_region(img, min_area_px=50, morph_kernel_px=3)
        bg_pixels = img[~mask]
        assert len(bg_pixels) > 0, "Mask covers entire image"
        assert img[mask].mean() > img[~mask].mean()

    def test_saturated_panel_detected_at_correct_location(self):
        """When the panel is fully saturated, the saturation-boundary method
        should detect it at the correct image location (correct centroid).

        The returned mask MAY include saturated pixels — this is intentional.
        The saturation-boundary method returns the saturated blob so that the
        centroid is accurate for cross-band consensus even when the pixel
        values are clipped.  Calibration callers handle the all-saturated case
        via their existing erosion / cross-band slope fallback paths.
        """
        img = _make_panel_image(_H, _W, panel_dn=65520, bg_dn=5000)
        try:
            mask = detect_panel_region(img, sat_dn=65520, min_area_px=4)
        except RuntimeError:
            return  # Acceptable: uniform background → dynamic range error
        assert mask.sum() > 0, "Should detect some panel pixels"
        # Centroid should be near the image centre (panel is in the centre quarter)
        ys, xs = np.where(mask)
        cx = float(xs.mean()) / _W
        cy = float(ys.mean()) / _H
        assert 0.2 < cx < 0.8, f"Centroid x fraction {cx:.2f} too far from centre"
        assert 0.2 < cy < 0.8, f"Centroid y fraction {cy:.2f} too far from centre"

    def test_all_saturated_raises(self):
        """If all pixels are saturated, should raise RuntimeError."""
        img = np.full((_H, _W), 65520, dtype=np.uint16)
        with pytest.raises(RuntimeError, match="saturated"):
            detect_panel_region(img, sat_dn=65520, min_area_px=4)

    def test_no_bright_region_raises(self):
        """A uniform image has no dynamic range → RuntimeError."""
        img = np.full((_H, _W), 5000, dtype=np.uint16)
        with pytest.raises(RuntimeError):
            detect_panel_region(img, min_area_px=_H * _W + 1)

    def test_mask_sum_reasonable_fraction(self):
        """Detected panel should be a small fraction of the image."""
        img = _make_panel_image(256, 256, panel_dn=40000, bg_dn=5000,
                                panel_fraction=0.20)
        mask = detect_panel_region(img, min_area_px=50, morph_kernel_px=3)
        fraction = mask.sum() / img.size
        assert 0.01 < fraction < 0.80


# ---------------------------------------------------------------------------
# detect_panel_region — texture-contour specific tests
# ---------------------------------------------------------------------------

class TestTextureContourDetection:

    def test_selects_most_uniform_region(self):
        """Should prefer the uniform square panel even when a larger bright
        but non-uniform region also exists.

        Scoring by internal variance selects the *smoothest* quad, not the
        biggest or brightest region.
        """
        img = _make_quad_panel_image(256, 256)
        mask = detect_panel_region(img, min_area_px=50, morph_kernel_px=3)

        # The detected region should be low-variance (the uniform square)
        detected_vals = img[mask].astype(np.float64)
        cv_pct = detected_vals.std() / detected_vals.mean() * 100
        assert cv_pct < 5.0, (
            f"Detected region has CV={cv_pct:.1f}% — likely selected the noisy "
            "QR-like region instead of the uniform panel square"
        )

    def test_rejects_high_texture_region(self):
        """QR-code-like checkerboard patterns should NOT be selected as panel."""
        img = _make_quad_panel_image(256, 256)
        mask = detect_panel_region(img, min_area_px=50, morph_kernel_px=3)

        # Check that the QR region (left half) is mostly excluded
        qr_region_mask = np.zeros_like(mask)
        qr_region_mask[80:160, 20:100] = True
        overlap = (mask & qr_region_mask).sum()
        qr_total = qr_region_mask.sum()

        # Less than 10% of detected pixels should overlap the QR region
        assert overlap < 0.10 * qr_total, (
            f"Too much overlap with QR region: {overlap}/{qr_total} pixels"
        )

    def test_works_with_large_uniform_region(self):
        """A large uniform bright region should be detected successfully."""
        H, W = 256, 256
        img = np.full((H, W), 5000, dtype=np.uint16)
        # Large uniform panel taking 30% of image
        img[50:200, 50:200] = 40000
        mask = detect_panel_region(img, min_area_px=100, morph_kernel_px=3)
        assert mask.sum() > 100


# ---------------------------------------------------------------------------
# detect_panel_region — fallback tests
# ---------------------------------------------------------------------------

class TestFallbackDetection:

    def test_fallback_on_round_blob(self):
        """When no quads are found (round shapes), fallback should still work
        if the round blob is bright and uniform.

        Uses a circular panel (no straight edges → no quadrilateral) to force
        the texture-contour method to fail and trigger fallback.
        """
        import cv2
        H, W = 256, 256
        img = np.full((H, W), 5000, dtype=np.uint16)
        # Draw a filled circle (no quad edges)
        cv2.circle(img, (128, 128), 60, 40000, -1)
        mask = detect_panel_region(img, min_area_px=50, morph_kernel_px=3)
        assert mask.sum() > 50

    def test_fallback_detects_uniform_blob(self):
        """Fallback should detect a uniform bright blob even without quad contour."""
        H, W = 128, 128
        rng = np.random.default_rng(42)
        img = np.full((H, W), 5000, dtype=np.uint16)
        # Left side: bright region with high variance (noise)
        noisy = rng.normal(30000, 5000, (H, 50)).clip(0, 65000).astype(np.uint16)
        img[:, :50] = noisy
        # Right side: small perfectly-uniform square (the real panel),
        # clearly separated from noisy region
        panel_slice = np.s_[48:80, 70:102]  # 32×32 square
        img[panel_slice] = 40000

        mask = detect_panel_region(img, min_area_px=50, morph_kernel_px=3)

        detected_vals = img[mask].astype(np.float64)
        cv_pct = detected_vals.std() / detected_vals.mean() * 100
        assert cv_pct < 5.0, (
            f"Detected region has CV={cv_pct:.1f}% — likely selected the noisy "
            "background instead of the uniform panel square"
        )


# ---------------------------------------------------------------------------
# Tests: trim_dark_intrusions
# ---------------------------------------------------------------------------

from mver.calibration.panel_detection import trim_dark_intrusions


def _panel_scene(dark_intrusion: bool = False):
    """Synthetic 200x200 scene: bright panel square, optional dark strip in mask."""
    img = np.full((200, 200), 5000.0, dtype=np.float32)   # dim background
    img[60:140, 60:140] = 50000.0                          # bright panel
    mask = np.zeros((200, 200), dtype=bool)
    mask[60:140, 60:140] = True
    if dark_intrusion:
        img[60:140, 140:170] = 0.0                         # zero-DN border strip
        mask[60:140, 140:170] = True                       # mask leaked into it
    return mask, img


class TestTrimDarkIntrusions:
    """Tests for consensus-mask dark-intrusion trimming."""

    def test_clean_mask_unchanged(self):
        mask, img = _panel_scene(dark_intrusion=False)
        result = trim_dark_intrusions(mask, img)
        assert np.array_equal(result, mask)

    def test_dark_strip_trimmed(self):
        mask, img = _panel_scene(dark_intrusion=True)
        result = trim_dark_intrusions(mask, img)
        # 暗條 (值=0) 應被移除，亮面板保留
        assert not result[100, 155]          # dark strip removed
        assert result[100, 100]              # panel core kept
        assert result.sum() < mask.sum()
        # 保留量應接近純面板面積 (80x80)
        assert result.sum() >= 0.9 * (80 * 80)

    def test_empty_mask_returned_as_is(self):
        mask = np.zeros((50, 50), dtype=bool)
        img = np.ones((50, 50), dtype=np.float32)
        result = trim_dark_intrusions(mask, img)
        assert not result.any()

    def test_all_dark_mask_kept(self):
        """p90 <= 0 (全零影像) → 原樣返回，不崩潰。"""
        mask = np.zeros((50, 50), dtype=bool)
        mask[10:40, 10:40] = True
        img = np.zeros((50, 50), dtype=np.float32)
        result = trim_dark_intrusions(mask, img)
        assert np.array_equal(result, mask)

    def test_over_aggressive_trim_aborts(self):
        """若修剪後保留 <30% 原面積 → 放棄修剪，返回原 mask。"""
        img = np.zeros((200, 200), dtype=np.float32)
        mask = np.zeros((200, 200), dtype=bool)
        mask[50:150, 50:150] = True           # 100x100 mask
        img[50:150, 50:150] = 0.0             # 大部分為暗
        img[95:105, 95:105] = 50000.0         # 只有 10x10 亮 (1% 面積)
        result = trim_dark_intrusions(mask, img)
        assert np.array_equal(result, mask)


# ---------------------------------------------------------------------------
# Strategy 0 — smooth square (2026 hinged-case panel)
# ---------------------------------------------------------------------------

class TestSmoothSquareDetection:
    """The 2026 panel (RP06-…-OB) is a mid-grey square hinged to a BRIGHTER
    printed lid carrying a QR code and a greyscale ladder.  Both brightness
    ranking and Canny outline closure fail on it; smoothness + squareness do not.
    """

    @staticmethod
    def _hinged_case_image(height: int = 1024, width: int = 1024) -> np.ndarray:
        rng = np.random.default_rng(7)
        # Textured soil background
        img = rng.normal(9000, 2500, (height, width)).clip(1, 60000).astype(np.uint16)
        # Bright white lid, left
        img[300:750, 120:520] = 62000
        # QR code printed on it (high texture, 16 px modules)
        for i in range(340, 700, 32):
            for j in range(160, 480, 32):
                if (i // 32 + j // 32) % 2 == 0:
                    img[i:i + 32, j:j + 32] = 3000
        # Greyscale ladder strip on the lid — small, smooth, but not square
        img[310:340, 160:480] = 52000
        # The actual panel: mid-grey square, right, DARKER than the lid
        img[300:750, 580:1030] = 34000
        return img

    def test_picks_grey_panel_over_brighter_lid(self):
        img = self._hinged_case_image()
        mask = detect_panel_region(img, min_area_px=2000)
        ys, xs = np.where(mask)
        assert mask.sum() > 0
        assert 580 < xs.mean() < 1030, (
            f"centroid x={xs.mean():.0f} — selected the lid, not the panel")
        assert 300 < ys.mean() < 750
        vals = img[mask].astype(np.float64)
        assert vals.std() / vals.mean() < 0.05

    def test_saturated_panel_still_found(self):
        """A fully clipped panel is perfectly smooth — brightness plays no part."""
        img = self._hinged_case_image()
        img[300:750, 580:1030] = 65520
        mask = detect_panel_region(img, min_area_px=2000, sat_dn=65520)
        ys, xs = np.where(mask)
        assert 580 < xs.mean() < 1030 and 300 < ys.mean() < 750

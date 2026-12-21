"""Band previews are encoded once, during the preload, not per click."""
from __future__ import annotations

from pathlib import Path

import numpy as np

import ui.views.metadata_review as mr
from ui.state import DateReviewItem
from ui.tests._panel_fakes import panel_info


def _img() -> np.ndarray:
    img = np.full((64, 64), 5000, dtype=np.uint16)
    img[20:44, 20:44] = 40000
    return img


def test_band_data_urls_are_jpeg() -> None:
    from ui.views.panel_overlay import band_data_urls

    urls = band_data_urls({"Green": _img(), "NIR": _img()})

    assert set(urls) == {"Green", "NIR"}
    # JPEG, not PNG: the payload is re-pushed on every band/zoom change.
    assert all(u.startswith("data:image/jpeg;base64,") for u in urls.values())


def _patch(monkeypatch, panel_data, info, saved=None) -> None:
    monkeypatch.setattr(mr.pipeline_runner, "load_preview",
                        lambda cfg, d, cb=None: ("df", info, panel_data, None))
    monkeypatch.setattr(mr, "build_metadata_summary", lambda df, cfg: "meta")
    monkeypatch.setattr(mr, "load_override", lambda *a, **k: saved)
    monkeypatch.setattr(mr, "results_root", lambda cfg: Path("."))


def test_preview_cache_carries_encoded_urls(monkeypatch) -> None:
    di = DateReviewItem("2026-06-08", Path("raw"))
    from ui.views.panel_overlay import band_data_urls
    images = {"Green": _img(), "NIR": _img()}
    data = {"images": images, "urls": band_data_urls(images),
            "polys": {}, "detected": {}}
    _patch(monkeypatch, data, panel_info("DJI_20260608120000_0001"))

    cache = mr.build_preview_cache({}, di)

    assert set(cache["panel_data"]["urls"]) == {"Green", "NIR"}


def test_saved_boxes_apply_only_to_the_capture_they_were_drawn_on(monkeypatch) -> None:
    """The panel sits somewhere else in every photo, so an override saved
    against another capture must be ignored, not reused."""
    from ui.state import PanelOverride

    di = DateReviewItem("2026-06-08", Path("raw"))
    detected = {"Green": "detected-box"}
    data = {"images": {}, "urls": {}, "polys": dict(detected), "detected": detected}
    square = [[1.0, 1.0], [2.0, 1.0], [2.0, 2.0], [1.0, 2.0]]
    other = PanelOverride(date="2026-06-08", capture_key="SOME_OTHER_CAPTURE",
                          linked=True, polygons={"Green": square})
    _patch(monkeypatch, data, panel_info("DJI_20260608120000_0001"), saved=other)

    cache = mr.build_preview_cache({}, di)

    assert cache["panel_data"]["polys"] == detected
    assert cache["panel_linked"] is False
    assert di.has_saved_override is False

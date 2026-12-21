"""The review pages follow the detected camera."""
import pandas as pd

from pipeline.cameras import DJI_M3M, MICASENSE_ALTUM, set_active
from ui.services.metadata_summary import build_metadata_summary, panel_status
from ui.state import DateReviewItem

_DF = pd.DataFrame({"GpsLatitude": [51.0, 51.1], "GpsLongitude": [11.0, 11.1], "RelativeAltitude": [24.0, 25.0]})


def _item(available):
    return DateReviewItem(date="2026-06-25", raw_dir=None, panel_available=available)


def test_m3m_summary_keeps_the_panel_flag():
    set_active(DJI_M3M)
    m = build_metadata_summary(_DF, {"sensor": {}})
    assert m.camera == DJI_M3M.label and m.camera_id == "dji_m3m"
    assert panel_status(m, _item(True)) == "yes" and panel_status(m, _item(False)) == "no"


def test_altum_summary_names_the_camera_and_picks_the_panel_itself():
    set_active(MICASENSE_ALTUM)
    try:
        m = build_metadata_summary(_DF, {"sensor": {}})
        assert m.camera == "MicaSense Altum-PT" and m.camera_id == "micasense_altum"
        assert "automatically" in panel_status(m, _item(False))
    finally:
        set_active(DJI_M3M)

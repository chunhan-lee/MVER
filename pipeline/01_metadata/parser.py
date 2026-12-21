"""
01_metadata/parser.py
=====================
Parse EXIF and XMP metadata from a single DJI M3M multispectral image.

The DJI M3M embeds radiometric calibration, GPS/RTK, gimbal attitude, and
band-alignment parameters inside TIFF EXIF tags and the XMP namespace
`http://www.dji.com/drone-dji/1.0/`.

Typical usage
-------------
    from pipeline.metadata.parser import parse_capture

    meta = parse_capture(
        image_paths={
            "Green":   Path("DJI_..._MS_G.TIF"),
            "Red":     Path("DJI_..._MS_R.TIF"),
            "RedEdge": Path("DJI_..._MS_RE.TIF"),
            "NIR":     Path("DJI_..._MS_NIR.TIF"),
        }
    )
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import exifread
import numpy as np
from lxml import etree

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Band name mapping: filename suffix → canonical band key
# ---------------------------------------------------------------------------
BAND_SUFFIX_MAP = {
    "MS_G":   "Green",
    "MS_R":   "Red",
    "MS_RE":  "RedEdge",
    "MS_NIR": "NIR",
}

# XMP namespace
_DJI_NS = "http://www.dji.com/drone-dji/1.0/"
_XMP_NS = "http://ns.adobe.com/xap/1.0/"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _exif_val(tags: dict, key: str) -> Any | None:
    """Return scalar value from an exifread tag, or None if missing."""
    tag = tags.get(key)
    if tag is None:
        return None
    val = tag.values
    if isinstance(val, list):
        if len(val) == 1:
            v = val[0]
            # Ratio → float
            if hasattr(v, "num"):
                return float(v.num) / float(v.den) if v.den != 0 else float("nan")
            return v
        return val
    return val


def _parse_rational_list(tag_val: list) -> list[float]:
    """Convert a list of exifread Ratio objects to floats."""
    result = []
    for v in tag_val:
        if hasattr(v, "num"):
            result.append(float(v.num) / float(v.den) if v.den != 0 else float("nan"))
        else:
            result.append(float(v))
    return result


def _extract_xmp_block(filepath: Path) -> bytes | None:
    """Read raw bytes of the XMP block embedded in a TIFF file."""
    with open(filepath, "rb") as f:
        data = f.read()
    start = data.find(b"<x:xmpmeta")
    end   = data.find(b"</x:xmpmeta>")
    if start == -1 or end == -1:
        return None
    return data[start : end + len(b"</x:xmpmeta>")]  # type: ignore[index]


def _xmp_attr(root, local_name: str, ns: str = _DJI_NS) -> str | None:
    """Return text of first XMP attribute matching {ns}local_name."""
    qname = f"{{{ns}}}{local_name}"
    # Check root attributes
    for elem in root.iter():
        val = elem.get(qname)
        if val is not None:
            return val
        # Also check child elements
        child = elem.find(f".//{qname}")
        if child is not None and child.text:
            return child.text.strip()
    return None


def _parse_matrix_string(s: str) -> np.ndarray | None:
    """Parse a space/comma-separated string of 9 floats into a 3×3 array."""
    if not s:
        return None
    nums = [float(x) for x in re.split(r"[\s,;]+", s.strip()) if x]
    if len(nums) == 9:
        return np.array(nums, dtype=np.float64).reshape(3, 3)
    return None


def _parse_poly_string(s: str) -> list[float] | None:
    """Parse vignette polynomial coefficient string: 'k0,k1,...,k5'."""
    if not s:
        return None
    nums = [float(x) for x in re.split(r"[\s,;]+", s.strip()) if x]
    return nums if nums else None


def _parse_dewarp_string(s: str) -> dict | None:
    """
    Parse DewarpData XMP string.
    DJI M3M format: '<date>;fx,fy,cx,cy,k1,k2,p1,p2[,k3]'
    The leading date stamp (before ';') is stripped first.
    """
    if not s:
        return None
    # Strip optional leading date prefix (e.g. '2024-02-20;')
    if ";" in s:
        s = s.split(";", 1)[1]
    nums = [float(x) for x in re.split(r"[\s,;]+", s.strip()) if x]
    if len(nums) >= 8:
        keys = ["fx", "fy", "cx", "cy", "k1", "k2", "p1", "p2"]
        if len(nums) >= 9:
            keys.append("k3")
        return dict(zip(keys, nums[:len(keys)]))  # type: ignore[index]
    return None


# ---------------------------------------------------------------------------
# Core per-band parser
# ---------------------------------------------------------------------------

def _parse_single_band(filepath: Path) -> dict:
    """
    Extract all metadata from one single-band DJI M3M TIF.

    Returns a flat dict with all fields documented in TODO 1.1.
    Missing values are stored as None.
    """
    meta: dict[str, Any] = {"filepath": str(filepath)}

    # ---- EXIF ----------------------------------------------------------------
    with open(filepath, "rb") as f:
        tags = exifread.process_file(f, details=True, stop_tag="UNDEF")

    def g(key: str) -> Any:
        return _exif_val(tags, key)

    # GPS
    def _gps_dms_to_dd(tag_dms, tag_ref):
        """Convert GPS DMS rational to decimal degrees."""
        if tag_dms is None or tag_ref is None:
            return None
        dms_values = _parse_rational_list(tag_dms.values)
        if len(dms_values) != 3:
            return None
        d, m, s = dms_values
        dd = d + m / 60.0 + s / 3600.0
        ref = str(tag_ref.values).strip().upper()
        if ref in ("S", "W"):
            dd = -dd
        return dd

    meta["GpsLatitude"]  = _gps_dms_to_dd(
        tags.get("GPS GPSLatitude"),  tags.get("GPS GPSLatitudeRef"))
    meta["GpsLongitude"] = _gps_dms_to_dd(
        tags.get("GPS GPSLongitude"), tags.get("GPS GPSLongitudeRef"))

    # Altitude from GPS (fallback); RTK altitude comes from XMP
    alt_tag = tags.get("GPS GPSAltitude")
    meta["GpsAltitude_EXIF"] = (
        float(alt_tag.values[0].num) / float(alt_tag.values[0].den)
        if alt_tag and alt_tag.values else None
    )

    # Image properties
    meta["BitsPerSample"]  = g("Image BitsPerSample")
    meta["ImageWidth"]     = g("Image ImageWidth")
    meta["ImageLength"]    = g("Image ImageLength")

    # ---- XMP -----------------------------------------------------------------
    xmp_bytes = _extract_xmp_block(filepath)
    if xmp_bytes is None:
        logger.warning("No XMP block found in %s", filepath.name)
        xmp_root = None
    else:
        try:
            xmp_root = etree.fromstring(xmp_bytes)
        except etree.XMLSyntaxError as exc:
            logger.warning("XMP parse error in %s: %s", filepath.name, exc)
            xmp_root = None

    def x(attr: str) -> str | None:
        return _xmp_attr(xmp_root, attr) if xmp_root is not None else None

    def x_f(attr: str) -> float | None:
        val = x(attr)
        return float(val) if val is not None else None

    def x_i(attr: str) -> int | None:
        val = x(attr)
        if val is not None:
            try:
                return int(float(val))
            except (ValueError, TypeError):
                return None
        return None

    # --- Location / RTK ---
    meta["AbsoluteAltitude"] = x_f("AbsoluteAltitude")
    meta["RelativeAltitude"] = x_f("RelativeAltitude")
    meta["GpsStatus"]        = x("GpsStatus")
    meta["AltitudeType"]     = x("AltitudeType")
    meta["RtkFlag"]          = x_i("RtkFlag")
    meta["SurveyingMode"]    = x_i("SurveyingMode")
    meta["RtkStdLon"]        = x_f("RtkStdLon")
    meta["RtkStdLat"]        = x_f("RtkStdLat")
    meta["RtkStdHgt"]        = x_f("RtkStdHgt")

    # CaptureUUID links the 4 bands of one capture together
    meta["CaptureUUID"] = x("CaptureUUID")

    # --- Gimbal attitude ---
    meta["GimbalPitchDegree"] = x_f("GimbalPitchDegree")
    meta["GimbalYawDegree"]   = x_f("GimbalYawDegree")
    meta["GimbalRollDegree"]  = x_f("GimbalRollDegree")

    # --- Flight speed ---
    meta["FlightXSpeed"] = x_f("FlightXSpeed")
    meta["FlightYSpeed"] = x_f("FlightYSpeed")

    # --- Radiometric calibration ---
    meta["SensorGain"]           = x_f("SensorGain")
    meta["SensorGainAdjustment"] = x_f("SensorGainAdjustment")
    meta["ExposureTime"]         = x_f("ExposureTime")
    meta["Irradiance"]           = x_f("Irradiance")
    meta["BlackLevel"]           = x_f("BlackLevel")

    # Band info
    meta["BandName"]    = x("BandName")
    meta["SensorIndex"] = x_i("SensorIndex")

    # Vignetting
    raw_vig = x("VignettingData")
    meta["VignettingData"] = _parse_poly_string(raw_vig) if raw_vig else None

    # Vignette center
    meta["CalibratedOpticalCenterX"] = x_f("CalibratedOpticalCenterX")
    meta["CalibratedOpticalCenterY"] = x_f("CalibratedOpticalCenterY")

    # --- Geometric / alignment ---
    raw_dew = x("DewarpData")
    meta["DewarpData"] = _parse_dewarp_string(raw_dew) if raw_dew else None

    # DewarpHMatrix
    raw_dew_hmat = x("DewarpHMatrix")
    meta["DewarpHMatrix"] = _parse_matrix_string(raw_dew_hmat) if raw_dew_hmat else None

    # CalibratedHMatrix
    raw_hmat = x("CalibratedHMatrix")
    meta["CalibratedHMatrix"] = _parse_matrix_string(raw_hmat) if raw_hmat else None

    meta["RelativeOpticalCenterX"] = x_f("RelativeOpticalCenterX")
    meta["RelativeOpticalCenterY"] = x_f("RelativeOpticalCenterY")
    meta["CalibratedFocalLength"]  = x_f("CalibratedFocalLength")
    meta["DewarpFlag"]             = x_i("DewarpFlag")
    meta["VignettingFlag"]         = x_i("VignettingFlag")

    # DLS irradiance sensor status (2 = valid)
    meta["LS_status"] = x_i("LS_status")
    meta["LS_type"]   = x_i("LS_type")

    # Extra identifiers
    meta["BandFreq"]           = x("BandFreq")
    meta["UTCAtExposure"]      = x("UTCAtExposure")
    meta["CameraSerialNumber"] = x("CameraSerialNumber")
    meta["DroneSerialNumber"]  = x("DroneSerialNumber")
    meta["PackageIdx"]         = int(x("Package_idx")) if x("Package_idx") else None

    return meta


# ---------------------------------------------------------------------------
# Capture-level parser  (4 bands → one capture dict)
# ---------------------------------------------------------------------------

def parse_capture(image_paths: dict[str, Path]) -> dict:
    """
    Parse metadata from all 4 bands of one M3M capture.

    Parameters
    ----------
    image_paths : dict
        Keys: "Green", "Red", "RedEdge", "NIR"
        Values: Path to the corresponding TIF file.

    Returns
    -------
    dict with:
        "CaptureUUID"   : str
        "bands"         : dict  { band_key → per-band metadata dict }
        "common"        : dict  { fields shared across bands (GPS, gimbal, RTK …) }
    """
    band_metas: dict[str, dict] = {}
    for band, path in image_paths.items():
        try:
            band_metas[band] = _parse_single_band(path)
        except Exception as exc:
            logger.error("Failed to parse %s (%s): %s", path.name, band, exc)
            band_metas[band] = {"filepath": str(path), "error": str(exc)}

    # Use NIR band as primary source for common fields (RTK, GPS, gimbal)
    primary = band_metas.get("NIR") or next(iter(band_metas.values()))

    common = {
        "CaptureUUID":       primary.get("CaptureUUID"),
        "GpsLatitude":       primary.get("GpsLatitude"),
        "GpsLongitude":      primary.get("GpsLongitude"),
        "AbsoluteAltitude":  primary.get("AbsoluteAltitude"),
        "RelativeAltitude":  primary.get("RelativeAltitude"),
        "GimbalPitchDegree": primary.get("GimbalPitchDegree"),
        "GimbalYawDegree":  primary.get("GimbalYawDegree"),
        "GimbalRollDegree": primary.get("GimbalRollDegree"),
        "FlightXSpeed":     primary.get("FlightXSpeed"),
        "FlightYSpeed":     primary.get("FlightYSpeed"),
        "RtkFlag":          primary.get("RtkFlag"),
        "SurveyingMode":    primary.get("SurveyingMode"),
        "UTCAtExposure":    primary.get("UTCAtExposure"),
        # Geometric parameters (from NIR — same for all bands, camera-intrinsic)
        "DewarpData":       primary.get("DewarpData"),
        "CalibratedFocalLength": primary.get("CalibratedFocalLength"),
    }

    # Compute VZA from gimbal pitch: VZA = |90 + GimbalPitchDegree|
    pitch = common.get("GimbalPitchDegree")
    common["VZA_deg"] = abs(90.0 + pitch) if pitch is not None else None

    return {
        "CaptureUUID": common["CaptureUUID"],
        "common":      common,
        "bands":       band_metas,
    }


# ---------------------------------------------------------------------------
# Utility: infer band key from filename suffix
# ---------------------------------------------------------------------------

def band_key_from_filename(filename: str) -> str | None:
    """Return canonical band key ("Green", "Red", "RedEdge", "NIR") from DJI filename."""
    # Check longest suffixes first to avoid MS_R matching MS_RE
    for suffix, key in sorted(BAND_SUFFIX_MAP.items(), key=lambda x: len(x[0]), reverse=True):
        if suffix in filename:
            return key
    return None


# ---------------------------------------------------------------------------
# Quick standalone test
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import sys, json

    logging.basicConfig(level=logging.INFO)
    if len(sys.argv) < 2:
        print("Usage: python parser.py <path_to_any_band.TIF>")
        sys.exit(1)

    sample = Path(sys.argv[1])
    meta = _parse_single_band(sample)

    # Serialize numpy arrays for display
    def _default(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError

    print(json.dumps(meta, default=_default, indent=2, ensure_ascii=False))

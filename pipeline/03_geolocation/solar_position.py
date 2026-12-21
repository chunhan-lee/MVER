"""
03_geolocation/solar_position.py
=================================
Solar zenith / azimuth angle from capture GPS position + UTC exposure time.

Pure ``math`` + ``datetime`` implementation of the NOAA simplified solar
position algorithm (Spencer 1971 Fourier series for equation-of-time and
declination). Accurate to ~0.01-0.5 degrees, ample for BRDF geometry
bookkeeping -- no external dependency (pvlib/astral/pysolar) needed.

Typical usage
-------------
    from pipeline.geolocation.solar_position import compute_solar_angles

    zenith_deg, azimuth_deg = compute_solar_angles(
        lat_deg=51.497806, lon_deg=6.234, utc_iso="2025-05-06T11:12:18.389725"
    )
"""

from __future__ import annotations

import math
from datetime import datetime

__all__ = ["compute_solar_angles"]


def compute_solar_angles(lat_deg: float, lon_deg: float, utc_iso: str) -> tuple[float, float]:
    """Compute solar zenith and azimuth angle at a given position and UTC time.

    Parameters
    ----------
    lat_deg : float
        Latitude [degrees, WGS84].
    lon_deg : float
        Longitude [degrees, WGS84, east positive].
    utc_iso : str
        UTC timestamp, ISO-8601 (e.g. DJI M3M XMP ``UTCAtExposure``:
        ``"2025-05-06T11:12:18.389725"``).

    Returns
    -------
    tuple[float, float]
        ``(solar_zenith_deg, solar_azimuth_deg)``. Azimuth is compass
        bearing (0=North, clockwise) of the sun as seen from the position.
    """
    dt = datetime.fromisoformat(utc_iso)
    day_of_year = dt.timetuple().tm_yday
    hour_frac = dt.hour + dt.minute / 60 + dt.second / 3600 + dt.microsecond / 3.6e9

    gamma = 2 * math.pi / 365 * (day_of_year - 1 + (hour_frac - 12) / 24)

    eqtime = 229.18 * (
        0.000075
        + 0.001868 * math.cos(gamma)
        - 0.032077 * math.sin(gamma)
        - 0.014615 * math.cos(2 * gamma)
        - 0.040849 * math.sin(2 * gamma)
    )
    decl = (
        0.006918
        - 0.399912 * math.cos(gamma)
        + 0.070257 * math.sin(gamma)
        - 0.006758 * math.cos(2 * gamma)
        + 0.000907 * math.sin(2 * gamma)
        - 0.002697 * math.cos(3 * gamma)
        + 0.00148 * math.sin(3 * gamma)
    )

    time_offset = eqtime + 4 * lon_deg  # minutes; utc_iso has no tz offset term
    true_solar_time = hour_frac * 60 + time_offset  # minutes
    hour_angle_deg = (true_solar_time / 4) - 180

    lat_rad = math.radians(lat_deg)
    ha_rad = math.radians(hour_angle_deg)

    cos_zenith = (
        math.sin(lat_rad) * math.sin(decl)
        + math.cos(lat_rad) * math.cos(decl) * math.cos(ha_rad)
    )
    cos_zenith = max(-1.0, min(1.0, cos_zenith))
    zenith_rad = math.acos(cos_zenith)
    zenith_deg = math.degrees(zenith_rad)

    sin_zenith = math.sin(zenith_rad)
    if abs(sin_zenith) < 1e-6:
        azimuth_deg = 0.0
    else:
        cos_az = (
            (math.sin(lat_rad) * cos_zenith) - math.sin(decl)
        ) / (math.cos(lat_rad) * sin_zenith)
        cos_az = max(-1.0, min(1.0, cos_az))
        az_deg = math.degrees(math.acos(cos_az))
        azimuth_deg = (az_deg + 180) % 360 if hour_angle_deg > 0 else (540 - az_deg) % 360

    return zenith_deg, azimuth_deg


def _demo() -> None:
    """Self-check: near solar noon the sun should be roughly due south
    (northern mid-latitude, summer) and zenith should be lower than 3h away."""
    lat, lon = 45.0, 0.0
    noon_zenith, noon_azimuth = compute_solar_angles(lat, lon, "2025-06-21T12:00:00")
    morning_zenith, _ = compute_solar_angles(lat, lon, "2025-06-21T09:00:00")

    assert 150 < noon_azimuth < 210, f"expected ~south azimuth at solar noon, got {noon_azimuth}"
    assert noon_zenith < morning_zenith, "zenith should be smallest near solar noon"
    assert 0 <= noon_zenith <= 90 and 0 <= morning_zenith <= 90
    print("solar_position self-check OK:", noon_zenith, noon_azimuth)


if __name__ == "__main__":
    _demo()

"""Discover reflectance-panel captures and pick the one to calibrate with.

Panel images live loose under ``<raw_dir>/refl_panel/`` — folder names are
ignored, because they lie: BBG 2026-05-26's panel sat in ``after/`` but its
timestamp is two minutes *before* the flight. before / after / between comes
from the capture timestamp against the flight's first and last capture.

Selection is always a single capture, never an average of two: averaging a
panel shot under different illumination silently biases every reflectance
(2026-04-16's before/after average understated reflectance ~9 %). The default
is the capture whose DLS irradiance sits closest to the flight's, ranked by
the *worst* band — with no averaging downstream, one bad band is one ruined
band and nothing dilutes it.
"""
from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

__all__ = [
    "PanelCapture",
    "discover_candidates",
    "score_candidates",
    "pick_default",
    "IRRADIANCE_RATIO_MAX",
    "TIE_SCORE_MARGIN",
]

logger = logging.getLogger(__name__)

BAND_SUFFIX = {"Green": "G", "Red": "R", "RedEdge": "RE", "NIR": "NIR"}
_NAME_RE = re.compile(r"^DJI_(\d{14})_(\d+)$")

#: Panel/flight irradiance ratio beyond which a capture is called unusable.
IRRADIANCE_RATIO_MAX = 3.0
#: Score difference below which two candidates are indistinguishable and the
#: one closest in time to the flight wins (2026-04-16's five "after" captures
#: score 0.104–0.127, i.e. within measurement noise of each other).
TIE_SCORE_MARGIN = 0.05


@dataclass(frozen=True)
class PanelCapture:
    """One panel capture: all four bands from a single shutter release."""

    key: str
    """Filename prefix before ``_MS_`` — the stable identifier, e.g.
    ``DJI_20260416150345_0005``. Sequence numbers alone collide: 2026-04-16
    has an ``0003`` in each of two ground missions."""
    label: str
    """``before_1`` / ``after_3`` / ``between_1`` — numbered in time order."""
    timestamp: datetime
    band_paths: dict[str, Path]
    irradiance: dict[str, float]
    """Band → DLS irradiance from XMP. Empty until :func:`score_candidates`."""
    ratio: dict[str, float]
    """Band → flight median / this capture's irradiance. Empty until scored."""
    score: float
    """``max(|log(ratio)|)`` — lower is closer to the flight. ``inf`` unscored."""

    @property
    def scored(self) -> bool:
        return math.isfinite(self.score)

    @property
    def usable(self) -> bool:
        """False when even the best band is off by more than the ratio gate."""
        return self.scored and self.score <= math.log(IRRADIANCE_RATIO_MAX)

    def describe(self) -> str:
        """One line for logs and the report."""
        if not self.ratio:
            return f"{self.key} ({self.label}, {self.timestamp:%H:%M:%S})"
        lo, hi = min(self.ratio.values()), max(self.ratio.values())
        return (f"{self.key} ({self.label}, {self.timestamp:%H:%M:%S}, "
                f"DLS ratio {lo:.2f}-{hi:.2f})")


def _capture_times(raw_dir: Path) -> list[datetime]:
    """Flight capture times, straight from the filenames — no EXIF parse, so
    this is usable before Step 1 has run (the dry-run path needs it)."""
    times = []
    for f in raw_dir.glob("DJI_*_MS_G.TIF"):
        m = _NAME_RE.match(f.name.split("_MS_")[0])
        if m:
            times.append(datetime.strptime(m.group(1), "%Y%m%d%H%M%S"))
    return sorted(times)


def discover_candidates(raw_dir: Path) -> tuple[list[PanelCapture], list[str]]:
    """Group ``refl_panel/`` TIFs into captures and label them by timestamp.

    Args:
        raw_dir: This date's raw image folder (the panel folder is under it).

    Returns:
        ``(candidates, rejections)`` — candidates in time order; rejections are
        human-readable reasons, surfaced so a dropped file never just vanishes.
    """
    panel_dir = raw_dir / "refl_panel"
    if not panel_dir.is_dir():
        return [], []

    groups: dict[str, dict[str, Path]] = {}
    for f in panel_dir.rglob("DJI_*_MS_*.TIF"):
        key, _, tail = f.name.partition("_MS_")
        suffix = tail.removesuffix(".TIF")
        band = next((b for b, s in BAND_SUFFIX.items() if s == suffix), None)
        if band and _NAME_RE.match(key):
            groups.setdefault(key, {})[band] = f

    flight = _capture_times(raw_dir)
    rejections: list[str] = []
    kept: list[tuple[datetime, str, str, dict[str, Path]]] = []
    for key, bands in groups.items():
        missing = set(BAND_SUFFIX) - set(bands)
        if missing:
            rejections.append(f"{key}: missing {', '.join(sorted(missing))}")
            continue
        ts = datetime.strptime(_NAME_RE.match(key).group(1), "%Y%m%d%H%M%S")
        if not flight:
            bucket = "before"  # no flight images to compare against
        elif ts < flight[0]:
            bucket = "before"
        elif ts > flight[-1]:
            bucket = "after"
        else:
            bucket = "between"
        kept.append((ts, key, bucket, bands))

    kept.sort()
    counters: dict[str, int] = {}
    candidates = []
    for ts, key, bucket, bands in kept:
        counters[bucket] = counters.get(bucket, 0) + 1
        candidates.append(PanelCapture(
            key=key, label=f"{bucket}_{counters[bucket]}", timestamp=ts,
            band_paths=bands, irradiance={}, ratio={}, score=math.inf,
        ))
    for r in rejections:
        logger.warning("Panel capture dropped — %s", r)
    return candidates, rejections


def _read_irradiance(path: Path) -> float:
    """DLS irradiance from a TIF's XMP. Header read only — no pixel decode, so
    scoring 8 candidates stays in the millisecond range."""
    head = path.open("rb").read(200_000).decode("latin-1", errors="ignore")
    m = re.search(r'Irradiance="([^"]*)"', head)
    return float(m.group(1)) if m else 0.0


def score_candidates(
    candidates: list[PanelCapture],
    flight_median: dict[str, float],
) -> list[PanelCapture]:
    """Score each candidate by how far its DLS sits from the flight's.

    Args:
        candidates: From :func:`discover_candidates`.
        flight_median: Band → median DLS irradiance across the flight captures.

    Returns:
        New PanelCapture objects with irradiance/ratio/score filled in.
        A candidate with an unreadable or zero irradiance keeps ``score=inf``.
    """
    scored = []
    for c in candidates:
        irr = {b: _read_irradiance(p) for b, p in c.band_paths.items()}
        ratio = {b: flight_median[b] / irr[b]
                 for b in irr
                 if irr.get(b, 0) > 0 and flight_median.get(b, 0) > 0}
        score = (max(abs(math.log(r)) for r in ratio.values())
                 if len(ratio) == len(c.band_paths) else math.inf)
        scored.append(PanelCapture(
            key=c.key, label=c.label, timestamp=c.timestamp,
            band_paths=c.band_paths, irradiance=irr, ratio=ratio, score=score,
        ))
    return scored


def pick_default(
    candidates: list[PanelCapture],
    flight: list[datetime] | None = None,
) -> PanelCapture | None:
    """Best candidate: lowest score, ties broken by closeness to the flight.

    Within :data:`TIE_SCORE_MARGIN` the scores are noise (2026-04-16's five
    after-flight captures span 0.104–0.127 yet differ by 2 % in irradiance),
    and the only physically meaningful tiebreak left is which capture was
    taken nearest the flight — the closest illumination conditions.

    ``between`` captures are never chosen: a panel photo timestamped inside
    the flight window is far more likely a misfiled flight image.

    Args:
        candidates: Scored candidates.
        flight: Flight capture times, for the tiebreak. Without it the
            tiebreak falls back to the latest capture.

    Returns:
        The chosen capture, or None if nothing is selectable.
    """
    pool = [c for c in candidates
            if c.scored and not c.label.startswith("between")]
    if not pool:
        # Everything unscored (no flight medians yet) or all between-flight:
        # fall back to the first real candidate so the UI has something to show.
        pool = [c for c in candidates if not c.label.startswith("between")]
        return pool[0] if pool else None

    best = min(c.score for c in pool)
    tied = [c for c in pool if c.score - best <= TIE_SCORE_MARGIN]
    if len(tied) == 1 or not flight:
        return tied[-1] if len(tied) > 1 else tied[0]
    mid = flight[0] + (flight[-1] - flight[0]) / 2
    return min(tied, key=lambda c: abs((c.timestamp - mid).total_seconds()))

"""
06_vi_calculation/indices.py
=============================
Step 6.1: Vegetation Index calculation library.

Provides a registry-based system for computing the 25 vegetation indices
of the manuscript's Table 2 from M3M multispectral reflectance bands
(Green, Red, RedEdge, NIR).

Each VI function accepts ``numpy.ndarray`` inputs and returns an array
of the same shape.  Division-by-zero positions are automatically set
to ``NaN``.

Deliberately absent
-------------------
Six indices were removed because they carry no information the retained
set does not already hold -- verified over 4000 random reflectance draws,
all at ``|r| > 0.999``.  A redundant column inflates the denominator of
any "how many indices improved?" count, and two of these sat in different
VI classes while being the same number, which would corrupt a
class-level comparison outright.

===========  =========================  ==================================
Removed      Equivalent to              Recover as
===========  =========================  ==================================
``NDWI``     ``-GNDVI`` exactly         ``-GNDVI``
``PRI``      ``-GNDVI`` exactly         ``-GNDVI`` (and it was misnamed:
                                        true PRI needs 531/570 nm, which
                                        the M3M does not resolve)
``CTVI``     ``TNDVI`` exactly          ``TNDVI``
``GESAVI``   ``SAVI`` exactly (Z=L=0.5) ``SAVI``
``IPVI``     ``(NDVI + 1) / 2``         ``NDVI``
``ATSAVI``   ``OSAVI`` (r = 0.9997)     ``OSAVI``
===========  =========================  ==================================

Registry v3 (2026-09-25) -- checked against the original papers and the
Index DataBase (indexdatabase.de):

===========  ================================================================
Removed      Why
===========  ================================================================
``CARI``     ``RE*R/G`` is not Kim et al. (1994)'s CARI, nor any published VI
``RARS``     ``R/NIR`` is not Chappelle et al. (1992)'s RARS; it is ``1/RVI``
``SIPI``     needs 445 nm blue, which the M3M does not have
``IRECI``    numerator was ``RE - R`` instead of ``NIR - R``
``CCI``      ``(RE-R)/(RE+R)`` has no source under that name/citation
``GEMI``     dropped from the default set
===========  ================================================================

Fixed: ``MTCI`` was ``(RE-R)/(NIR-R)``, now ``(NIR-RE)/(RE-R)``;
``OSAVI`` now carries the ``(1 + Y)`` factor as in Table 2.
Added: ``NIRv``, ``ARI1``. Results made before this change are archived
under ``_archived/old_vi_registry_20260925/`` and must not be mixed in.

A custom VI defined in the CSV can still reintroduce any of these -- that
is a user's choice, not a default.

Typical usage
-------------
    from pipeline.vi_calculation.indices import (
        compute_vi, list_available_indices, VI_REGISTRY,
    )

    ndvi = compute_vi("NDVI", green=g, red=r, red_edge=re, nir=n)
    all_names = list_available_indices()
"""

from __future__ import annotations

import logging
from typing import Callable, Optional

import numpy as np

logger = logging.getLogger(__name__)

__all__ = [
    "VI_REGISTRY",
    "BUILTIN_VI_NAMES",
    "register_vi",
    "compute_vi",
    "compute_all_vi",
    "list_available_indices",
    "get_vi_function",
    "load_custom_vis_from_csv",
]

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

# Maps VI name (uppercase) → callable(green, red, red_edge, nir) → ndarray
VI_REGISTRY: dict[str, Callable[..., np.ndarray]] = {}


def register_vi(name: str) -> Callable:
    """Decorator to register a VI computation function.

    The decorated function must accept keyword arguments
    ``green, red, red_edge, nir`` (all ``np.ndarray``) and return
    ``np.ndarray``.
    """

    def decorator(func: Callable[..., np.ndarray]) -> Callable:
        VI_REGISTRY[name.upper()] = func
        return func

    return decorator


def get_vi_function(name: str) -> Optional[Callable]:
    """Return the registered VI function, or ``None``."""
    return VI_REGISTRY.get(name.upper())


def list_available_indices() -> list[str]:
    """Return sorted list of all registered VI names."""
    return sorted(VI_REGISTRY.keys())


# ---------------------------------------------------------------------------
# Safe division helper
# ---------------------------------------------------------------------------


def _safe_divide(
    numerator: np.ndarray,
    denominator: np.ndarray,
) -> np.ndarray:
    """Element-wise division that returns NaN where denominator == 0."""
    with np.errstate(divide="ignore", invalid="ignore"):
        result = np.where(
            denominator != 0.0,
            numerator / denominator,
            np.nan,
        )
    return result.astype(np.float32)


# ---------------------------------------------------------------------------
# Normalised / Ratio indices
# ---------------------------------------------------------------------------


@register_vi("NDVI")
def _ndvi(
    green: np.ndarray,
    red: np.ndarray,
    red_edge: np.ndarray,
    nir: np.ndarray,
) -> np.ndarray:
    """Normalized Difference Vegetation Index (Rouse et al. 1974)."""
    return _safe_divide(nir - red, nir + red)


@register_vi("GNDVI")
def _gndvi(
    green: np.ndarray,
    red: np.ndarray,
    red_edge: np.ndarray,
    nir: np.ndarray,
) -> np.ndarray:
    """Green NDVI (Gitelson et al. 1996)."""
    return _safe_divide(nir - green, nir + green)


@register_vi("NDRE")
def _ndre(
    green: np.ndarray,
    red: np.ndarray,
    red_edge: np.ndarray,
    nir: np.ndarray,
) -> np.ndarray:
    """Normalized Difference Red Edge (Barnes et al. 2000)."""
    return _safe_divide(nir - red_edge, nir + red_edge)


@register_vi("GRVI")
def _grvi(
    green: np.ndarray,
    red: np.ndarray,
    red_edge: np.ndarray,
    nir: np.ndarray,
) -> np.ndarray:
    """Green-Red Vegetation Index (Tucker 1979)."""
    return _safe_divide(green - red, green + red)


@register_vi("MTCI")
def _mtci(
    green: np.ndarray,
    red: np.ndarray,
    red_edge: np.ndarray,
    nir: np.ndarray,
) -> np.ndarray:
    """MERIS Terrestrial Chlorophyll Index (Dash & Curran 2004).

    (R754 - R709) / (R709 - R681) mapped onto NIR / RedEdge / Red.
    """
    return _safe_divide(nir - red_edge, red_edge - red)


@register_vi("RVI")
def _rvi(
    green: np.ndarray,
    red: np.ndarray,
    red_edge: np.ndarray,
    nir: np.ndarray,
) -> np.ndarray:
    """Ratio Vegetation Index (Birth & McVey 1968)."""
    return _safe_divide(nir, red)


# ---------------------------------------------------------------------------
# Soil-adjusted indices
# ---------------------------------------------------------------------------


@register_vi("SAVI")
def _savi(
    green: np.ndarray,
    red: np.ndarray,
    red_edge: np.ndarray,
    nir: np.ndarray,
) -> np.ndarray:
    """Soil Adjusted Vegetation Index (Huete 1988). L=0.5."""
    L = 0.5
    return _safe_divide(nir - red, nir + red + L) * (1.0 + L)


@register_vi("MSAVI")
def _msavi(
    green: np.ndarray,
    red: np.ndarray,
    red_edge: np.ndarray,
    nir: np.ndarray,
) -> np.ndarray:
    """Modified Soil Adjusted Vegetation Index (Qi et al. 1994)."""
    inner = (2.0 * nir + 1.0) ** 2 - 8.0 * (nir - red)
    # Clamp to zero before sqrt to avoid NaN from negative values
    inner = np.maximum(inner, 0.0)
    return (0.5 * (2.0 * nir + 1.0 - np.sqrt(inner))).astype(np.float32)


@register_vi("OSAVI")
def _osavi(
    green: np.ndarray,
    red: np.ndarray,
    red_edge: np.ndarray,
    nir: np.ndarray,
) -> np.ndarray:
    """Optimized Soil Adjusted Vegetation Index (Rondeaux et al. 1996). Y=0.16."""
    Y = 0.16
    return _safe_divide(nir - red, nir + red + Y) * (1.0 + Y)


@register_vi("WDVI")
def _wdvi(
    green: np.ndarray,
    red: np.ndarray,
    red_edge: np.ndarray,
    nir: np.ndarray,
) -> np.ndarray:
    """Weighted Difference Vegetation Index (Clevers 1989); soil-line slope a fixed at 0.5."""
    return (nir - 0.5 * red).astype(np.float32)


@register_vi("NIRv")
def _nirv(
    green: np.ndarray,
    red: np.ndarray,
    red_edge: np.ndarray,
    nir: np.ndarray,
) -> np.ndarray:
    """Near-Infrared Reflectance of Vegetation, NIR * NDVI (Badgley et al. 2017)."""
    return (nir * _safe_divide(nir - red, nir + red)).astype(np.float32)


# ---------------------------------------------------------------------------
# Enhanced / Distance indices
# ---------------------------------------------------------------------------


@register_vi("EVI2")
def _evi2(
    green: np.ndarray,
    red: np.ndarray,
    red_edge: np.ndarray,
    nir: np.ndarray,
) -> np.ndarray:
    """Two-band Enhanced Vegetation Index (Jiang et al. 2008)."""
    return _safe_divide(2.5 * (nir - red), nir + 2.4 * red + 1.0)


@register_vi("DVI")
def _dvi(
    green: np.ndarray,
    red: np.ndarray,
    red_edge: np.ndarray,
    nir: np.ndarray,
) -> np.ndarray:
    """Difference Vegetation Index (Richardson & Wiegand 1977)."""
    return (nir - red).astype(np.float32)


@register_vi("RDVI")
def _rdvi(
    green: np.ndarray,
    red: np.ndarray,
    red_edge: np.ndarray,
    nir: np.ndarray,
) -> np.ndarray:
    """Renormalized Difference Vegetation Index (Roujean & Breon 1995)."""
    denom = np.sqrt(np.maximum(nir + red, 0.0))
    return _safe_divide(nir - red, denom)


@register_vi("TNDVI")
def _tndvi(
    green: np.ndarray,
    red: np.ndarray,
    red_edge: np.ndarray,
    nir: np.ndarray,
) -> np.ndarray:
    """Transformed NDVI (Deering et al. 1975)."""
    ndvi = _safe_divide(nir - red, nir + red)
    inner = ndvi + 0.5
    return np.sqrt(np.maximum(inner, 0.0)).astype(np.float32)


@register_vi("TVI")
def _tvi(
    green: np.ndarray,
    red: np.ndarray,
    red_edge: np.ndarray,
    nir: np.ndarray,
) -> np.ndarray:
    """Triangular Vegetation Index (Broge & Leblanc 2001)."""
    return (0.5 * (120.0 * (nir - green) - 200.0 * (red - green))).astype(
        np.float32,
    )


@register_vi("MTVI")
def _mtvi(
    green: np.ndarray,
    red: np.ndarray,
    red_edge: np.ndarray,
    nir: np.ndarray,
) -> np.ndarray:
    """Modified Triangular VI (Haboudane et al. 2004)."""
    return (1.2 * (1.2 * (nir - green) - 2.5 * (red - green))).astype(
        np.float32,
    )


@register_vi("MTVI2")
def _mtvi2(
    green: np.ndarray,
    red: np.ndarray,
    red_edge: np.ndarray,
    nir: np.ndarray,
) -> np.ndarray:
    """Modified Triangular Vegetation Index 2 (Haboudane et al. 2004)."""
    num = 1.5 * (1.2 * (nir - green) - 2.5 * (red - green))
    inner = (2.0 * nir + 1.0) ** 2 - (6.0 * nir - 5.0 * np.sqrt(
        np.maximum(red, 0.0),
    )) - 0.5
    denom = np.sqrt(np.maximum(inner, 0.0))
    return _safe_divide(num, denom)


@register_vi("WDRVI")
def _wdrvi(
    green: np.ndarray,
    red: np.ndarray,
    red_edge: np.ndarray,
    nir: np.ndarray,
) -> np.ndarray:
    """Wide Dynamic Range Vegetation Index (Gitelson 2004)."""
    return _safe_divide(0.1 * nir - red, 0.1 * nir + red)


# ---------------------------------------------------------------------------
# Chlorophyll / Pigment indices
# ---------------------------------------------------------------------------


@register_vi("CIGreen")
def _cigreen(
    green: np.ndarray,
    red: np.ndarray,
    red_edge: np.ndarray,
    nir: np.ndarray,
) -> np.ndarray:
    """Chlorophyll Index Green (Gitelson et al. 2003)."""
    return (_safe_divide(nir, green) - 1.0).astype(np.float32)


@register_vi("CIRedEdge")
def _cirededge(
    green: np.ndarray,
    red: np.ndarray,
    red_edge: np.ndarray,
    nir: np.ndarray,
) -> np.ndarray:
    """Chlorophyll Index RedEdge (Gitelson et al. 2003)."""
    return (_safe_divide(nir, red_edge) - 1.0).astype(np.float32)


@register_vi("ARI1")
def _ari1(
    green: np.ndarray,
    red: np.ndarray,
    red_edge: np.ndarray,
    nir: np.ndarray,
) -> np.ndarray:
    """Anthocyanin Reflectance Index (Gitelson et al. 2001); 700 nm -> RedEdge."""
    inv_green = _safe_divide(np.ones_like(green), green)
    inv_re = _safe_divide(np.ones_like(red_edge), red_edge)
    return (inv_green - inv_re).astype(np.float32)


@register_vi("ARI2")
def _ari2(
    green: np.ndarray,
    red: np.ndarray,
    red_edge: np.ndarray,
    nir: np.ndarray,
) -> np.ndarray:
    """Anthocyanin Reflectance Index 2 (Gitelson et al. 2001)."""
    inv_green = _safe_divide(np.ones_like(green), green)
    inv_re = _safe_divide(np.ones_like(red_edge), red_edge)
    return (nir * (inv_green - inv_re)).astype(np.float32)


@register_vi("MCARI")
def _mcari(
    green: np.ndarray,
    red: np.ndarray,
    red_edge: np.ndarray,
    nir: np.ndarray,
) -> np.ndarray:
    """Modified Chlorophyll Absorption Ratio Index (Daughtry et al. 2000)."""
    ratio = _safe_divide(red_edge, red)
    return (((red_edge - red) - 0.2 * (red_edge - green)) * ratio).astype(
        np.float32,
    )


@register_vi("PSRI")
def _psri(
    green: np.ndarray,
    red: np.ndarray,
    red_edge: np.ndarray,
    nir: np.ndarray,
) -> np.ndarray:
    """Plant Senescence Reflectance Index (Merzlyak et al. 1999)."""
    return _safe_divide(red - green, red_edge)


# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Snapshot of code-defined (builtin) VI names — taken *after* every
# @register_vi(...) above has run, *before* any CSV-defined custom VI is
# registered. UI catalog code uses this to tell "builtin" apart from
# "custom" even though both end up in VI_REGISTRY.
# ---------------------------------------------------------------------------

BUILTIN_VI_NAMES: frozenset[str] = frozenset(VI_REGISTRY.keys())


# ---------------------------------------------------------------------------
# Public API: compute single / all VIs
# ---------------------------------------------------------------------------


def compute_vi(
    name: str,
    *,
    green: np.ndarray,
    red: np.ndarray,
    red_edge: np.ndarray,
    nir: np.ndarray,
) -> np.ndarray:
    """Compute a single vegetation index by name.

    Parameters
    ----------
    name : str
        VI name (case-insensitive), e.g. ``"NDVI"``.
    green, red, red_edge, nir : np.ndarray
        Reflectance arrays (same shape, float32).

    Returns
    -------
    np.ndarray
        VI array (same shape).  NaN where computation is undefined.

    Raises
    ------
    KeyError
        If *name* is not in the registry.
    """
    key = name.upper()
    func = VI_REGISTRY.get(key)
    if func is None:
        raise KeyError(
            f"Unknown VI '{name}'. Available: {list_available_indices()}"
        )
    result = func(green=green, red=red, red_edge=red_edge, nir=nir)
    return result


def compute_all_vi(
    names: list[str],
    *,
    green: np.ndarray,
    red: np.ndarray,
    red_edge: np.ndarray,
    nir: np.ndarray,
) -> dict[str, np.ndarray]:
    """Compute multiple vegetation indices.

    Parameters
    ----------
    names : list[str]
        VI names to compute.
    green, red, red_edge, nir : np.ndarray
        Reflectance arrays (same shape, float32).

    Returns
    -------
    dict[str, np.ndarray]
        Mapping from VI name to computed array.  Skips unknown names
        with a warning.
    """
    results: dict[str, np.ndarray] = {}
    for name in names:
        key = name.upper()
        try:
            results[key] = compute_vi(
                name,
                green=green,
                red=red,
                red_edge=red_edge,
                nir=nir,
            )
        except KeyError:
            logger.warning("Skipping unknown VI: '%s'.", name)
        except Exception:
            # A registered *custom* formula that fails to compute for this
            # data is skipped (可漏不可錯); a builtin failing is a real bug
            # and must still surface.
            if key in BUILTIN_VI_NAMES:
                raise
            logger.warning("Skipping custom VI '%s': failed to compute.", name, exc_info=True)
    return results


# ---------------------------------------------------------------------------
# Pipeline hook 2: custom-VI-from-CSV loader
# ---------------------------------------------------------------------------


def load_custom_vis_from_csv(csv_path) -> list[str]:
    """Register every CSV row not already in VI_REGISTRY as a custom VI.

    Reads ``indice_list.csv`` (``Index, Description, Formula, Reference``);
    compiles each not-yet-registered ``Index`` via the UI's whitelisted AST
    formula evaluator and registers it under the same ``register_vi`` path
    as a code-defined VI. Idempotent (skips already-registered names) and
    never overwrites a builtin. Invalid rows are skipped with a warning —
    defensive against hand-edited CSVs (formulas saved through the UI have
    already passed validation).
    """
    import csv as _csv
    import sys as _sys
    from pathlib import Path as _Path

    root = _Path(__file__).resolve().parents[2]
    if str(root) not in _sys.path:
        _sys.path.insert(0, str(root))
    from ui.services.formula_eval import FormulaError, compile_formula

    path = _Path(csv_path)
    if not path.exists():
        return []

    registered: list[str] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in _csv.DictReader(f):
            name = (row.get("Index") or "").strip()
            if not name or name.upper() in VI_REGISTRY:
                continue
            try:
                func = compile_formula(row.get("Formula") or "")
            except FormulaError as exc:
                logger.warning("Skipping invalid custom VI '%s': %s", name, exc)
                continue
            register_vi(name)(func)
            registered.append(name.upper())
    return registered

"""T031 [US3] — VI catalog service: load/add/remove/register against a CSV.

TDD red until ui/services/vi_catalog_service.py lands (T033); T034a's runtime
skip-with-warning guard test lives here too (touches indices.py directly).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from pipeline.vi_calculation.indices import VI_REGISTRY, compute_all_vi, compute_vi
from ui.services.formula_eval import FormulaError
from ui.services.vi_catalog_service import (
    add_custom_vi,
    load_catalog,
    register_custom_vis,
    remove_vi,
    update_vi,
)
from ui.state.models import VICatalogEntry

_HEADER = "Index,Description,Formula,Reference\n"


@pytest.fixture
def csv_path(tmp_path: Path) -> Path:
    p = tmp_path / "indice_list.csv"
    p.write_text(
        _HEADER
        + "NDVI,Normalized Difference Vegetation Index,(NIR - Red) / (NIR + Red),"
        "Rouse et al. (1974)\n"
        + "GNDVI,Green NDVI,(NIR - Green) / (NIR + Green),Gitelson et al. (1996)\n",
        encoding="utf-8",
    )
    return p


@pytest.fixture(autouse=True)
def _cleanup_registry():
    before = set(VI_REGISTRY)
    yield
    for name in set(VI_REGISTRY) - before:
        del VI_REGISTRY[name]


def test_load_catalog_marks_builtin_vs_custom(csv_path: Path) -> None:
    entries = load_catalog(csv_path)
    assert {e.name for e in entries} == {"NDVI", "GNDVI"}
    assert all(e.source == "builtin" for e in entries)
    assert all(e.valid for e in entries)


def test_add_custom_vi_appends_and_registers(csv_path: Path) -> None:
    entry = VICatalogEntry(
        name="MYVI", description="My VI", formula="NIR - Red",
        reference="", source="custom", valid=True,
    )
    add_custom_vi(entry, csv_path)

    entries = load_catalog(csv_path)
    myvi = next(e for e in entries if e.name == "MYVI")
    assert myvi.source == "custom"
    assert myvi.valid

    result = compute_vi(
        "MYVI",
        green=np.zeros((2, 2), dtype=np.float32),
        red=np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
        red_edge=np.zeros((2, 2), dtype=np.float32),
        nir=np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float32),
    )
    np.testing.assert_allclose(result, [[4.0, 4.0], [4.0, 4.0]])


def test_add_custom_vi_rejects_name_collision(csv_path: Path) -> None:
    entry = VICatalogEntry(
        name="NDVI", description="dup", formula="NIR - Red",
        reference="", source="custom", valid=True,
    )
    with pytest.raises(FormulaError):
        add_custom_vi(entry, csv_path)


def test_add_custom_vi_rejects_invalid_formula(csv_path: Path) -> None:
    entry = VICatalogEntry(
        name="BADVI", description="bad", formula="NIR - Blue",
        reference="", source="custom", valid=True,
    )
    with pytest.raises(FormulaError):
        add_custom_vi(entry, csv_path)
    assert "BADVI" not in {e.name for e in load_catalog(csv_path)}


def test_update_vi_rewrites_formula_and_reregisters(csv_path: Path) -> None:
    add_custom_vi(
        VICatalogEntry(name="MYVI", description="old", formula="NIR - Red",
                       reference="", source="custom", valid=True),
        csv_path,
    )
    update_vi(
        "MYVI",
        VICatalogEntry(name="MYVI", description="new", formula="NIR - Green",
                       reference="ref", source="custom", valid=True),
        csv_path,
    )
    entries = {e.name: e for e in load_catalog(csv_path)}
    assert entries["MYVI"].formula == "NIR - Green"
    assert entries["MYVI"].description == "new"

    result = compute_vi(
        "MYVI",
        green=np.array([[1.0]], dtype=np.float32),
        red=np.zeros((1, 1), dtype=np.float32),
        red_edge=np.zeros((1, 1), dtype=np.float32),
        nir=np.array([[5.0]], dtype=np.float32),
    )
    np.testing.assert_allclose(result, [[4.0]])  # NIR - Green, not the old NIR - Red


def test_update_vi_can_rename(csv_path: Path) -> None:
    add_custom_vi(
        VICatalogEntry(name="MYVI", description="", formula="NIR - Red",
                       reference="", source="custom", valid=True),
        csv_path,
    )
    update_vi(
        "MYVI",
        VICatalogEntry(name="MYVI2", description="", formula="NIR - Red",
                       reference="", source="custom", valid=True),
        csv_path,
    )
    names = {e.name for e in load_catalog(csv_path)}
    assert names == {"NDVI", "GNDVI", "MYVI2"}
    assert "MYVI2" in VI_REGISTRY
    assert "MYVI" not in VI_REGISTRY


def test_update_vi_rejects_builtin(csv_path: Path) -> None:
    with pytest.raises(FormulaError):
        update_vi(
            "NDVI",
            VICatalogEntry(name="NDVI", description="", formula="NIR - Red",
                           reference="", source="custom", valid=True),
            csv_path,
        )


def test_update_vi_rejects_invalid_formula(csv_path: Path) -> None:
    add_custom_vi(
        VICatalogEntry(name="MYVI", description="", formula="NIR - Red",
                       reference="", source="custom", valid=True),
        csv_path,
    )
    with pytest.raises(FormulaError):
        update_vi(
            "MYVI",
            VICatalogEntry(name="MYVI", description="", formula="NIR - Blue",
                           reference="", source="custom", valid=True),
            csv_path,
        )
    # Original row must survive an invalid edit.
    assert load_catalog(csv_path)[-1].formula == "NIR - Red"


def test_remove_vi_deletes_row(csv_path: Path) -> None:
    remove_vi("GNDVI", csv_path)
    assert {e.name for e in load_catalog(csv_path)} == {"NDVI"}


def test_register_custom_vis_makes_compute_vi_work(csv_path: Path) -> None:
    entry = VICatalogEntry(
        name="MYVI2", description="", formula="NIR - Green",
        reference="", source="custom", valid=True,
    )
    add_custom_vi(entry, csv_path)
    del VI_REGISTRY["MYVI2"]  # simulate a fresh process that hasn't loaded it yet

    register_custom_vis(csv_path)

    assert "MYVI2" in VI_REGISTRY
    result = compute_vi(
        "MYVI2",
        green=np.array([[1.0]], dtype=np.float32),
        red=np.zeros((1, 1), dtype=np.float32),
        red_edge=np.zeros((1, 1), dtype=np.float32),
        nir=np.array([[5.0]], dtype=np.float32),
    )
    np.testing.assert_allclose(result, [[4.0]])


def test_compute_all_vi_skips_custom_vi_that_raises(caplog) -> None:
    from pipeline.vi_calculation.indices import register_vi

    @register_vi("__RAISING_CUSTOM__")
    def _raising(green, red, red_edge, nir):
        raise RuntimeError("boom")

    z = np.zeros((2, 2), dtype=np.float32)
    with caplog.at_level("WARNING"):
        result = compute_all_vi(
            ["NDVI", "__RAISING_CUSTOM__"], green=z, red=z, red_edge=z, nir=z,
        )
    assert "__RAISING_CUSTOM__" not in result
    assert "NDVI" in result


def test_compute_all_vi_reraises_builtin_failure(monkeypatch) -> None:
    def _boom(**kwargs):
        raise RuntimeError("boom")

    monkeypatch.setitem(VI_REGISTRY, "NDVI", _boom)
    z = np.zeros((2, 2), dtype=np.float32)
    with pytest.raises(RuntimeError):
        compute_all_vi(["NDVI"], green=z, red=z, red_edge=z, nir=z)

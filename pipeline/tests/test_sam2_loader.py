"""_load_sam2_point_predictor: None keeps the vanilla decoder, a path replaces it."""
from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT))

from pipeline.canopy_segment.canopy_alignment import strategy4_image_lattice as s4


@pytest.fixture
def fake_sam2(monkeypatch):
    """Stub sam2 + torch.load so no weights are read; record decoder loads."""
    loaded: list = []
    decoder = types.SimpleNamespace(load_state_dict=loaded.append)
    model = types.SimpleNamespace(sam_mask_decoder=decoder, eval=lambda: None)
    build = types.ModuleType("sam2.build_sam")
    build.build_sam2 = lambda cfg, ckpt, device: model
    pred = types.ModuleType("sam2.sam2_image_predictor")
    pred.SAM2ImagePredictor = lambda m: types.SimpleNamespace(model=m)
    monkeypatch.setitem(sys.modules, "sam2", types.ModuleType("sam2"))
    monkeypatch.setitem(sys.modules, "sam2.build_sam", build)
    monkeypatch.setitem(sys.modules, "sam2.sam2_image_predictor", pred)
    import torch
    monkeypatch.setattr(torch, "load", lambda *a, **k: {"w": 1})
    return loaded


def test_none_keeps_vanilla_decoder(fake_sam2, tmp_path):
    base = tmp_path / "base.pt"
    base.touch()
    s4._load_sam2_point_predictor(base_checkpoint=base, point_checkpoint=None)
    assert fake_sam2 == []


def test_checkpoint_replaces_decoder(fake_sam2, tmp_path):
    base, ckpt = tmp_path / "base.pt", tmp_path / "dec.pt"
    base.touch()
    ckpt.touch()
    s4._load_sam2_point_predictor(base_checkpoint=base, point_checkpoint=ckpt)
    assert fake_sam2 == [{"w": 1}]

"""BASELINE series labels (owner 2026-10-28; workspace notes/chicken/presenter_i800_i805/baseline/PLAN_BASELINE.md).

Two backbones at ~600-700K encoder parameters with 512 features in the bind16 env (128x80): CNN-D512P (NatureCNN,
pooled readout) and ViT-P8-666K (CompactViT patch 8, linear stem); their +DVS / +CLTT-Ref / +MAE variations; the G1b
+MASK75 (D512P masked input) and +SC257 (slot_contrast_257) variations; and the ViViT-P8-T2 video twin (early fusion, CLS). Counts are pinned at 128x80 so an unintended change fails here.
"""
import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest

_SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_SRC / "examples"))

import campaign_train as ct  # noqa: E402
from nett_skrl.brain.registry import encoder_mapping  # noqa: E402

H, W = 80, 128


def _count(label, channels):
    spec = ct.MODELS[label]
    cfg = {k: v for k, v in spec["cfg"].items() if k != "trainable"}
    enc = encoder_mapping[spec["encoder"]](gym.spaces.Box(0, 255, (channels, H, W), np.uint8), **cfg)
    return sum(p.numel() for p in enc.parameters())


@pytest.mark.parametrize("label,channels,want", [
    ("CNN-D512P", 3, 666_272),
    ("ViT-P8-666K", 3, 659_704),
    ("CNN-D512P+DVS", 6, 672_416),        # DVS6: NETT_DVS_COLOR=1 -> 6 event channels
    ("CNN-D512P+DVS2F", 12, 684_704),     # add. 351 head-bob: 2-frame DVS6 stack, early fusion (first conv 12 ch)
    ("ViT-P8-666K+DVS", 6, 688_120),
    ("CNN-D512P+CLTT-Ref", 3, 666_272),
    ("ViT-P8-666K+CLTT-Ref", 3, 659_704),
    ("ViT-P8-666K+MAE", 3, 659_704),
    ("CNN-D512P+MASK75", 3, 666_272),     # G1b: aux heads are counted separately (test_baseline_aux.py)
    ("CNN-D512P+SC257", 3, 666_272),
    ("ViT-P8-666K+SC257", 3, 659_704),
    ("ViViT-P8-T2", 6, 688_120),          # 2-frame stack, early fusion
    ("3DCNN", 6, 695_981),                # the existing video twin of D512P
    # owner 2026-11-02, BASELINE wave 2 (binding)
    ("ViViT-P8-T2+CLTT-Ref", 6, 688_120),
    ("CNN-D512P+Fovea+CLTT-Ref", 3, 666_272),
    ("ViT-P8-666K+Fovea+CLTT-Ref", 3, 659_704),
    ("ViT-P8-666K-Mixer", 3, 656_099),    # learned 161x161 token mix per block replaces q/k; embed 156 matches the ViT (S3 method)
    # owner 2026-12-10: the same mixer at the ViT's own width (embed 148), no parameter match
    ("ViT-P8-666K-MixerNM", 3, 605_155),
])
def test_baseline_encoder_counts_at_128x80(label, channels, want):
    assert _count(label, channels) == want
    assert 600_000 <= want <= 700_000


def test_baseline_label_specs():
    m = ct.MODELS
    assert m["CNN-D512P"] == dict(encoder="nature_cnn", framestack=False,
                                  cfg={"trainable": True, "features_dim": 512, "conv_dim": 64, "spatial_pool": True})
    assert m["ViT-P8-666K"]["cfg"] == {**ct.VIT_CFG, "patch_size": 8, "embed_dim": 148}
    assert m["ViT-P8-666K"]["cfg"]["stem"] == "linear" and m["ViT-P8-666K"]["cfg"]["features_dim"] == 512
    for base in ("CNN-D512P", "ViT-P8-666K"):
        assert m[f"{base}+DVS"] == {**m[base], "pre": ("dvs_polarity",)}
        assert m[f"{base}+CLTT-Ref"] == {**m[base], "aux": "cltt_ref", "aux_weight": 1.0}
    assert m["ViT-P8-666K+MAE"] == {**m["ViT-P8-666K"], "aux": "mae", "aux_weight": 1.0}
    assert m["CNN-D512P+MASK75"] == {**m["CNN-D512P"], "aux": "mae", "aux_weight": 1.0}
    for base in ("CNN-D512P", "ViT-P8-666K"):
        assert m[f"{base}+SC257"] == {**m[base], "aux": "slot_contrast_257", "aux_weight": 1.0}
    v = m["ViViT-P8-T2"]
    assert v["encoder"] == "compact_vivit" and v["framestack"] is True
    assert v["cfg"]["patch_size"] == 8 and v["cfg"]["temporal_mode"] == "early" and v["cfg"]["pool"] == "cls"
    assert v["cfg"]["features_dim"] == 512


def test_dvs2f_label_spec():
    """FINDINGS add. 351: the D512P+DVS label with a 2-frame stack, nothing else."""
    m = ct.MODELS
    assert m["CNN-D512P+DVS2F"] == {**m["CNN-D512P+DVS"], "framestack": True}
    assert m["CNN-D512P+DVS2F"]["encoder"] == "nature_cnn" and m["CNN-D512P+DVS2F"]["pre"] == ("dvs_polarity",)
    # events first, then the stack: the policy sees two per-tick event maps, never events of a stacked frame
    assert ct.segmentation_wrappers(m["CNN-D512P+DVS2F"]) == ["dvs_polarity", "framestack"]
    import torch
    spec = m["CNN-D512P+DVS2F"]
    cfg = {k: v for k, v in spec["cfg"].items() if k != "trainable"}
    enc = encoder_mapping[spec["encoder"]](gym.spaces.Box(0, 255, (12, H, W), np.uint8), **cfg)
    assert enc(torch.zeros(2, 12, H, W)).shape == (2, 512)


def test_baseline_wave2_label_specs():
    m = ct.MODELS
    assert m["ViViT-P8-T2+CLTT-Ref"] == {**m["ViViT-P8-T2"], "aux": "cltt_ref", "aux_weight": 1.0}
    for base in ("CNN-D512P", "ViT-P8-666K"):
        assert m[f"{base}+Fovea+CLTT-Ref"] == {**m[base], "pre": ("fovea_mask",), "aux": "cltt_ref", "aux_weight": 1.0}
    mix = m["ViT-P8-666K-Mixer"]
    assert mix == {**m["ViT-P8-666K"], "cfg": {**m["ViT-P8-666K"]["cfg"], "attn_mode": "mixer", "embed_dim": 156}}
    assert abs(_count("ViT-P8-666K-Mixer", 3) - _count("ViT-P8-666K", 3)) / _count("ViT-P8-666K", 3) < 0.02 and "attn_mode" not in m["ViT-P8-666K"]["cfg"]


def test_mixer_no_param_match_label_spec():
    """owner 2026-12-10 (BL2 'ViT-Mixer, no param match'): ViT-P8-666K with attn_mode mixer and NOTHING else changed."""
    m = ct.MODELS
    nm = m["ViT-P8-666K-MixerNM"]
    assert nm == {**m["ViT-P8-666K"], "cfg": {**m["ViT-P8-666K"]["cfg"], "attn_mode": "mixer"}}
    assert nm["cfg"]["embed_dim"] == m["ViT-P8-666K"]["cfg"]["embed_dim"] == 148
    assert {k: v for k, v in nm["cfg"].items() if k != "attn_mode"} == m["ViT-P8-666K"]["cfg"]
    assert "pre" not in nm and "aux" not in nm
    assert _count("ViT-P8-666K-MixerNM", 3) < _count("ViT-P8-666K-Mixer", 3) < _count("ViT-P8-666K", 3)

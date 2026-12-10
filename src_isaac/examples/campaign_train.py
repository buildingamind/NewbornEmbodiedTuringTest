"""Campaign driver: ONE (model x experiment/imprint) training+test+analysis run.

Drives the 9-model x 3-condition sweep requested in the project goal:
  models : CNN, 3DCNN, SimCLR-CLTT, ViT, ViT-CLTT, ViT+VICReg, ViViT,
           ViViT+VICReg, GuessWhatMoves
  conds  : binding/Object1, parsing/fork-1, viewinvariance/Fork_Front

All training hyperparameters are held identical to the VALIDATED SB3/Unity
replication protocol (train_binding_8brain_targets.py): PPO, ent=0.01, lr=3e-4,
rollouts=8000, mini_batches=16, learning_epochs=10, steps=500, 2000 train / 20
test episodes, closeness-only extrinsic reward, FOV=150, 2D action space
(neck flexion + lateral bending OFF), input_resolution=128, hidden_sizes=[],
shared_encoder, clip_actions=False, 7 brains. ONLY the encoder (+ its temporal
framestacking + its self-supervised objective) varies between models.

Self-supervised objectives:
  * CLTT  (SimCLR-CLTT, ViT-CLTT) -> aux="cltt": temporal contrastive AUXILIARY
    LOSS on (obs_t, obs_{t+1}) pairs, folded into the PPO backward so it shapes the
    shared encoder. The extrinsic closeness reward is untouched.
    Until 2026-08-28 these two arms declared reward="CLTT" instead, which routed
    them to an INTRINSIC REWARD adapter constructed per env row -- so the NT-Xent
    saw B=1, had no negatives, and was identically 0.0, while a cosine bonus was
    added to the reward every step. No arm in this campaign uses a custom reward.
  * VICReg (ViT+VICReg, ViViT+VICReg) -> NETT_AUX_LOSS=vicreg aux loss folded into
    the PPO update on the shared encoder (weight 1.0, user directive).

Select via env (a CURATED SUBSET -- see the warning below):
⛔ THIS LIST IS PARTIAL AND ALWAYS WILL BE. It names ~21 of the 143 NETT_* variables the
code reads. It is a getting-started list, NOT an index: a name's ABSENCE FROM HERE MEANS
NOTHING. The authoritative answer to "does this knob exist?" is docs/env_vars.md, which is
GENERATED from the code (scripts/gen_env_index.py) and kept in sync by tests/test_env_index.py.
⚠ Why it matters that absence means nothing: a name the code never reads raises nothing and
warns nothing -- the arm trains, scores, and files under its experimental label while running
the CONTROL. A queue row was written naming `NETT_BODY_WRAPPERS (DOES NOT EXIST)` on exactly that
mistake; body wrappers come from the arm's MODELS entry, never from the environment.

  NETT_MODEL       one of the 9 labels above (required)
  NETT_NAS_CFG     JSON object: the encoder cfg of a NAS label (NAS-CNN, NAS-3DCNN, NAS-ViT,
                   NAS-ViViT), required by those labels and REFUSED by every other. Schema at NAS_LABELS.
  NETT_EXPERIMENT  binding | parsing | viewinvariance (default binding)
  NETT_IMPRINT     imprint condition override (default = goal condition per exp)
  NETT_DEVICE      GPU index (default 0)
  NETT_BRAINS      brains_per_process (default 7 -> 112 envs, a square grid)
  NETT_BRAIN_OFFSET brain/seed index offset (default 0); a single-brain fleet packs
                   offsets 0..N-1 as N processes (folds the former orch_run_single.py)
  NETT_TRAIN_EPS   training episodes (default 2000)
  NETT_MAX_ENVS    max parallel envs, TOTAL across brains (default 112)
  NETT_RES         legacy SQUARE input_resolution (default 128). ⛔ It does NOT reach the
                   camera: repo B ObservationCfg.eye_resolution=(128, 80) wins whenever set,
                   so any value but 128 is refused. Use NETT_EYE_RES.
  NETT_EYE_RES     eye camera WIDTHxHEIGHT (default unset = repo B's 128x80). Must keep
                   16:10: the fisheye is isotropic, so the aspect ratio IS the vertical FOV.
  NETT_EYE_ASPECT_FREE  1 = let NETT_EYE_RES take any aspect ratio (default 0 = 16:10 only). A
                   different aspect is a different VERTICAL field, a new condition: 448x448 at
                   NETT_CAMERA_FOV=150 is Unity rA10's square 150x150 eye (448x280 is 150x~90).
  NETT_ROLLOUTS    per-brain transitions between PPO updates (default 8000)
  NETT_MINIBATCHES minibatches per update (default 16 -> batch 500 = 1 episode)
  NETT_CHECKPOINT_FREQ  timesteps between agent_{step}.pt snapshots (default: unset =
                   NO periodic checkpointing; a crash loses the whole run)
  NETT_CHECKPOINT_INITIAL  1 = also write agent_0.pt (the untrained policy) per brain before
                   training (default unset/0 = off). skrl never saves timestep 0; this is the
                   0% of "0%, 25%, 50%, 75%" (owner 2026-10-30). Never a resume/test fallback.
  NETT_STEPS       steps_per_episode (default 500)
  NETT_LOCOMOTION  wheeled | kinematic (default unset = not passed, Environment's "wheeled").
                   kinematic = Unity rA10's body: position set per step, 3.0/20deg, start (0,-15).
  NETT_OUT_ROOT    campaign root (default ~/nett_campaign)
  NETT_RUN_NAME    pin the run directory name instead of stamping it with the wall
                   clock; REFUSES an existing directory. Only a resume needs this --
                   see examples/gate_a_resume.py.
  NETT_TEST_EPS    REPEATS PER TEST ROW (default 20) -- NOT episodes, NOT
                   episodes/condition. design.py:14 returns {imprint_cond:
                   num_test_ROWS} and brain.py:161 does {k: v * episodes["test"]},
                   so N per test condition = (rows for that condition) x this.
                   DesignSheet_Parsing_mov_MULTIBG has 56 test rows per imprint
                   condition (IOF 12, NF 12, BothFam 6, BothUnfam 24, Rest 2), so
                   the default 20 gives IOF/NF = 240 each, 1120 episodes/brain.
                   Verified against the Unity corpus: 1 repeat reproduces the
                   56-episode logs/ (12,12,6,24) and 5 reproduces the 280-episode
                   _eval/ (60,60,30,120), cell for cell.
  NETT_REWARD_TYPES comma-sep (default closeness); e.g. closeness,completeness
  NETT_DESIGN_SHEET / NETT_MEDIA_ROOT  override the per-experiment sheet/media defaults
  NETT_AUX_WEIGHT  unused for VICReg (driver forces 1.0 per user directive)
  NETT_AUX_WEIGHT_OVERRIDE  diagnostic only: replaces the model spec's aux_weight (default unset)
  NETT_LEARNING_RATE  PPO Adam learning rate (default 3e-4, the campaign value)
"""
from __future__ import annotations
from _paths import VIDEOS_ROOT

import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

VIDEOS = VIDEOS_ROOT
_HERE = Path(__file__).resolve().parent

# Encoder capacity tuned so each model is ~700K total params AT res=128 (measured
# via examples/count_params.py). features_dim is FIXED at 512 for EVERY model so
# the PPO policy/value head (Linear(512->action)) is IDENTICAL across models — a
# fair comparison where only the encoder differs. Encoders scale via internals:
# ViT/ViViT via embed_dim (kept divisible by num_heads); the conv/SimCLR/GWM
# models via conv_dim (final conv channels -> flatten size -> Linear params).
VIT_CFG = {
    "trainable": True, "features_dim": 512, "patch_size": 16,
    "embed_dim": 144, "depth": 3, "num_heads": 4, "mlp_ratio": 2.0,   # 144 -> ~699K
    "pool": "cls", "stem": "linear",
}
# ── The QK-ablation arms (SIDE_LOCK_INVESTIGATION.md Phases 10-12). `attn_mode` swaps the
# token-mixing operator only; embed_dim is re-matched to the ViT arm's 697,184 in each,
# because an ablation that also deletes a third of the parameters proves nothing.
# ══════════════════════════════════════════════════════════════════════════════════════════
# WAVE 15 -- IS THE ViT's WEAKNESS ARCHITECTURAL? Six one-factor variants of VIT_CFG.
#
# ViT-CLTT-Ref is the only ViT arm that has ever cleared the incumbent on BU same-bg, and it
# did so INCONCLUSIVELY (0.5696, band edge 0.5170, n=7). These rows ask whether what is
# limiting it is the SHAPE of the encoder rather than the objective, so the aux, the imprint,
# the offsets and the episode budget are all held at ViT-CLTT-Ref's values and exactly one
# architectural knob moves per row.
#
# ⛔ EVERY embed_dim BELOW WAS SOLVED AGAINST A MEASURED BASELINE, NOT AGAINST THE "~699K"
# COMMENT ON VIT_CFG. That annotation is the THREE-channel figure; ViT-CLTT-Ref runs
# framestack=True, so its encoder takes 6 channels and is 804,320 parameters. Matching to
# 699K would have handed all six rows ~13% less capacity than the arm they are compared to --
# a capacity contrast wearing an architecture label. Each row's parameter count and its
# deviation from 804,320 are recorded on its line; the widest is +2.12%, inside the +1.8% /
# -1.6% this file already accepted for the QK ablations.
#
# ⚠ dim/head is NOT held constant and cannot be: with embed_dim re-solved per row, heads=4
# gives 18-40 dims per head across the set. Where a row moves head count (R1) that is the
# factor under test; elsewhere it is a consequence of the capacity match. Read no row as a
# clean test of dim/head.
VIT_CLTT_H8_CFG    = {**VIT_CFG, "num_heads": 8, "embed_dim": 144}   # ENC 804,320  +0.00%  d/head 18
VIT_CLTT_P8_CFG    = {**VIT_CFG, "patch_size": 8, "embed_dim": 160}  # ENC 789,952  -1.79%  d/head 40; 40 -> 160 tokens
VIT_CLTT_SP_CFG    = {**VIT_CFG, "pool": "spatial", "spatial_grid": (5, 4),
                      "spatial_reduce_dim": 16, "embed_dim": 132}    # ENC 797,704  -0.82%  d/head 33
VIT_CLTT_CONV_CFG  = {**VIT_CFG, "stem": "conv", "embed_dim": 156}   # ENC 821,337  +2.12%  d/head 39
VIT_CLTT_D6_CFG    = {**VIT_CFG, "depth": 6, "embed_dim": 108}       # ENC 793,556  -1.34%  d/head 27
VIT_CLTT_MLP4_CFG  = {**VIT_CFG, "mlp_ratio": 4.0, "embed_dim": 124} # ENC 818,416  +1.75%  d/head 31
# Row 8's encoder. dvs_polarity emits 2 channels and framestack doubles that to 4, against the
# RGB stack's 6, so embed_dim is re-solved for the narrower input: 152 -> 800,336 (-0.50%).
VIT_CLTT_DVS_CFG   = {**VIT_CFG, "embed_dim": 152}                   # ENC 800,336  -0.50%  d/head 38  (4 input channels)

VIT_NOQK_CFG = {**VIT_CFG, "embed_dim": 164, "attn_mode": "uniform"}   # ENCODER 706,368 at 128x80 (+1.8% vs ViT enc 693,728); agent 707,909
VIT_MIXER_CFG = {**VIT_CFG, "embed_dim": 160, "attn_mode": "mixer"}    # ENCODER 682,675 at 128x80 (-1.6% vs ViT enc 693,728); agent 684,216
# ⚠ THOSE TWO ARE CLS-POOLED AND ARE NOT VALID CONTROLS. They are kept because they still
# BUILD and still match on parameters at the current eye -- but note the justification that
# used to be here ("kept to reproduce the 2026-08-01/02 arms") IS NOW VOID: those arms ran at
# a square 128x128, and at 128x80 these are a different model on a different input, so they
# reproduce nothing. Treat any run of them as a new experiment, and do not read binding off
# one: with pool="cls" the readout is ONE token, which under uniform/static
# mixing is a global average, so a sub-patch object is diluted ~64x: both fell to EXACT
# chance on a supervised small-stimulus probe while qk and CNN scored 1.000. Removing QK
# therefore also removed small-object detection -- upstream of every condition, including
# the positive control, which all three RL arms duly failed.
#
# ★ pool="spatial" FIXED IT (probe 2026-08-03: both ablations 0.497 -> 1.000 at sz8/n10, and
# 0.998-1.000 at sz2/n30). It reduces each patch token, folds them back to the patch grid and
# pools to a small map, so per-patch evidence survives the readout via the residual stream.
# Applied to the qk arm TOO, or the comparison confounds pooling with routing. Those were the
# valid ablation arms, and the result of record is that qk - mixer on binding is +0.053 at
# p = 0.163 (n=56), i.e. NOT resolvable at that n. See NEXT_STEPS.md §G3.
#
# ⚠⚠ THE THREE SPATIAL ARMS BELOW ARE SQUARE-EYE ARCHIVE CONFIGS, NOT LAUNCHABLE ARMS.
# Scoped 2026-08-12, when the eye became permanently non-square. They are calibrated for a
# SQUARE 128x128 -> 8x8 tokens -> 4x4 pool, 65 tokens, which is what the 2026-08-03/05 n=56
# arms trained at. The current 128x80 eye gives a 5x8 token grid with no square divisor but 1,
# and `mixer`'s NxN matrix changes size, so 136/152/156 hold nothing at ~697K any more.
#
# ★ THEY ARE KEPT BECAUSE OFFLINE RE-ANALYSIS STILL NEEDS THEM. The n=56 checkpoints are on
# disk (~/nett_vit_sp_20260803, ~/nett_vit_mixer_sp_20260803) and examples/probe_frozen_features.py
# rebuilds each arm's encoder through MODELS[...] at a SQUARE RES=128 to load them. That probe
# is how Phases 14/15 were produced, and re-asking the QK question with the per-agent COUPLING
# as the endpoint -- which separates at p ~ 0.006 on the n already on disk -- runs through it.
# Deleting these would have broken that, and it is the cheapest open experiment there is.
#
# ⚠ DO NOT LAUNCH THEM AS TRAINING ARMS. At 128x80 CompactViT raises at CONSTRUCTION, so the
# failure is immediate and loud rather than a silently incomparable run -- but do not rely on
# that as the guard; the point is that a new spatial arm is a NEW EXPERIMENT that does not pool
# with the n=56 results, because it is a different model on a different input.
#
# TO REVIVE THE LINE at the current eye: CompactViT now accepts a RECTANGULAR spatial_grid,
# so (5, 4) works (20 cells, the closest analogue to the old 4x4 = 16). Re-match embed_dim
# with examples/count_params.py against what the ViT arm costs at THAT resolution, and treat
# the result as a fresh baseline.
# ⛔ ONE SOURCE FOR THE STACK DEPTH. The framestack wrapper's n_stack and every temporal
# encoder's `num_frames` describe THE SAME QUANTITY from two different config surfaces, and
# nothing checked that they agreed. While both were hardwired to 2 they could not disagree;
# NETT_FRAMESTACK_N makes disagreement reachable, and a mismatch silently scrambles time
# into colour WITHOUT changing the parameter count (see encoders/utils/temporal.py).
# Deriving both from this one value is the fix; the encoders still raise if it is defeated.
# ⚠ DEFAULT 2 -- every arm run before 2026-09-02 used 2, and this preserves that exactly.
_FRAMESTACK_N = int(os.environ.get("NETT_FRAMESTACK_N", "2"))


def _vit_dropout() -> float:
    """NETT_VIT_DROPOUT: the rate of the two U35 dropout labels (scope is the LABEL's, never a knob).

    Read for every import but USED only by "ViT-CLTT-Ref-DropAll"/"-DropAux", so every other label
    is unaffected. ⛔ Refuses an unparseable value or one outside (0, 1) -- NaN included -- rather
    than clamping: a rate of 0 is "ViT-CLTT-Ref" filed under a dropout label, and 1 zeroes the trunk.
    """
    raw = os.environ.get("NETT_VIT_DROPOUT", "0.1")
    try:
        p = float(raw)
    except ValueError:
        raise ValueError(f"NETT_VIT_DROPOUT={raw!r} is not a number.") from None
    if not 0.0 < p < 1.0:
        raise ValueError(f"NETT_VIT_DROPOUT={raw!r} must lie strictly inside (0, 1).")
    return p


_VIT_DROPOUT = _vit_dropout()

#: NETT_XSP_POLICY_INPUT values; index 0 is the default (owner ruling "option (b)", 2026-10-09).
XSP_POLICY_INPUTS = ("gated", "map", "both")


def _xsp_policy_input() -> str:
    """NETT_XSP_POLICY_INPUT: what the "XSP" label's policy reads (encoders/xsp.py).

    "gated" (default) = pool(z_t * m_t) -> Linear, m_t the sigmoid figure map; "map" = m_t alone
    -> Linear; "both" = pool(z_t * m_t) and pool(z_t * (1 - m_t)) concatenated -> Linear (figure
    and ground; it does not depend on which side of the sigmoid the object lands, see encoders/xsp.py).
    Resolved INTO the label's encoder cfg (the `_vit_dropout` precedent), because it changes the
    encoder's state_dict: the cfg is what the test phase rebuilds the encoder from and what the
    run config records. Read on every import, USED only by "XSP". ⛔ Anything but the two spellings
    refuses (no case folding, no nearest match): a misspelling that resolved to the default would
    file the default under the row's config.
    """
    raw = os.environ.get("NETT_XSP_POLICY_INPUT", "gated")
    if raw.strip() not in XSP_POLICY_INPUTS:
        raise ValueError(f"NETT_XSP_POLICY_INPUT={raw!r} is not one of {list(XSP_POLICY_INPUTS)}.")
    return raw.strip()


_XSP_POLICY_INPUT = _xsp_policy_input()
#: The "XSP" label's encoder cfg. conv_dim 75 is the "CNN" label's (see encoders/xsp.py for why
#: the readout is then capacity-matched to it). num_frames is _FRAMESTACK_N, the depth the
#: FrameStack wrapper reads from the same env var: the dorsal stream reads all T frames, and the
#: encoder refuses a stack whose channel count disagrees (ONE SOURCE FOR THE STACK DEPTH, below).
XSP_CFG = {"trainable": True, "features_dim": 512, "conv_dim": 75, "policy_input": _XSP_POLICY_INPUT,
           "num_frames": _FRAMESTACK_N}
#: The "XSP2" label's encoder cfg (owner, workspace DECISIONS §87; encoders/xsp2.py). NO readout:
#: the policy features ARE the flattened, detached 10x16 ventral figure map, so features_dim is the
#: map size at the parsing eye, 128x80 (W x H) -> 10x16 = 160; any other eye refuses at
#: construction, naming the value it needs. num_frames is _FRAMESTACK_N; the encoder refuses
#: anything but 2 (its dorsal Conv3d has a depth-2 kernel). Every XSP2 knob is an AUX knob
#: (NETT_XSP2_*, read in brain/aux/xsp2_aux.py), recorded by the launcher's environ capture.
XSP2_CFG = {"trainable": True, "features_dim": 160, "conv_dim": 75, "num_frames": _FRAMESTACK_N}
#: The "STP-E" label's encoder cfg (workspace DECISIONS §170; encoders/stp_e.py, aux brain/aux/stp_aux.py). The
#: policy CNN's last Linear is sized so the encoder is ~0.63M at the 448x280 / FOV 150 eye (the presenter's budget):
#: predictor 201,085 + policy CNN 427,544 = 628,629 (tests/test_stp_e.py pins it). The az/el grid is fixed at 1.5
#: deg per cell, so a wider aperture grows the grid and the Linear: 128x80 / FOV 300 gives 1,370,517. fov_deg is
#: NOT here: main() writes the resolved aperture into the cfg it hands the brain (stp_encoder_cfg). num_frames is
#: _FRAMESTACK_N; the encoder refuses anything but 2.
STP_E_CFG = {"trainable": True, "features_dim": 184, "num_frames": _FRAMESTACK_N, "warp": "affine"}
#: "STP-E-NoWarp": the same modules and parameter count, warps forced to the identity (the plain frame difference).
STP_E_NOWARP_CFG = {**STP_E_CFG, "warp": "identity"}
#: 3DCNN-CLTT-Ref's cfg, spread by its §162 add. 3 ~500K rungs (asserted equal to the label's after MODELS).
MODELS_S162_3DCNN_REF = {"trainable": True, "features_dim": 512, "conv_dim": 77, "num_frames": _FRAMESTACK_N}
#: The "ViT-SlotRecon" label's encoder cfg (owner, workspace DECISIONS §162; encoders/vit_slot_recon.py). The trunk
#: keys are VIT_CFG's (asserted below), on ONE RGB frame; 3 slots x 64 = 192 policy features (no readout, as XSP2).
VIT_SLOT_RECON_CFG = {"trainable": True, "features_dim": 192, "patch_size": 16, "embed_dim": 144, "depth": 3,
                      "num_heads": 4, "mlp_ratio": 2.0, "num_slots": 3, "slot_dim": 64, "slot_iters": 3,
                      "num_frames": _FRAMESTACK_N}
assert all(VIT_SLOT_RECON_CFG[k] == VIT_CFG[k] for k in ("patch_size", "embed_dim", "depth", "num_heads", "mlp_ratio"))
assert (VIT_CFG["pool"], VIT_CFG["stem"]) == ("cls", "linear")      # what ViTSlotRecon builds its CompactViT with
#: The "XSP2-MAP20x32" label (owner, workspace DECISIONS §104): XSP2 with the finer figure map. Trunk
#: stride 4 instead of 8 (phi_e's first conv only: stride 2, padding 3), so 128x80 -> 20x32 = 640
#: policy features; same kernels, same 166,510 encoder parameters. Every other key is XSP2_CFG's.
XSP2_MAP20x32_CFG = {**XSP2_CFG, "features_dim": 640, "map_stride": 4}
#: The "XSP2-WHAT" label (owner, workspace DECISIONS §105/§106): XSP2 whose policy also reads WHAT is under
#: the figure -- cat(flatten(m_t), fg_t), fg_t = softmax(8 * standardised ventral logits)-weighted sum of z_t
#: (75 channels), parameter-free, detached (encoders/xsp2.py policy_input "fg"). 160 + 75 = 235 policy
#: features; same streams, aux, knobs and 166,510 encoder parameters. pool_beta 8: FINDINGS §4dh.44h.150.
XSP2_WHAT_CFG = {**XSP2_CFG, "features_dim": 235, "policy_input": "fg", "pool_beta": 8.0}
#: "XSP2-WHAT-S4": XSP2-WHAT on the 20x32 map (XSP2-MAP20x32's trunk stride 4): 640 + 75 = 715 policy features.
XSP2_WHAT_S4_CFG = {**XSP2_WHAT_CFG, "features_dim": 715, "map_stride": 4}
#: "XSP2-WHAT-S2" (owner, workspace DECISIONS §108: "an even finer map"): XSP2-WHAT on a 40x64 map, trunk stride 2
#: (phi_e's first conv stride 1, padding 4; encoders/xsp2.py MAP_STRIDES). 2560 + 75 = 2635 policy features; same
#: kernels, same 166,510 encoder parameters. Offline (scratch xsp3/offline2.py, recorded parsing frames), stride 2
#: gave object-within-screen 2.51/2.83 against stride 4's 2.11/2.39 (seeds 0/1).
XSP2_WHAT_S2_CFG = {**XSP2_WHAT_CFG, "features_dim": 2635, "map_stride": 2}
#: "XSP2-MAP40x64" (owner, workspace DECISIONS §112: "focus on using the output of the ventral stream only ...
#: difficulties in discerning it would just come from resolution of the map"): the map-only policy on the 40x64 map,
#: trunk stride 2 (XSP2-WHAT-S2's trunk, no WHAT pool). 2560 policy features; same 166,510 encoder parameters.
XSP2_MAP40x64_CFG = {**XSP2_CFG, "features_dim": 2560, "map_stride": 2}
#: "-F3" (workspace DECISIONS §114): the same encoder reading a 3-frame stack (o0, o1, o2) -- the whole window of
#: one NETT_DECISION_LOOP=3 decision. Needs NETT_FRAMESTACK_N=3 (num_frames is _FRAMESTACK_N; the encoder refuses
#: any other depth) and NETT_XSP2_WINDOWS=frames (the aux refuses the cross-row modes at depth 3). The policy reads
#: the map of o2, the newest frame; the aux's dorsal/ventral pair is (o0, o1) and its target o2. Same parameters.
XSP2_MAP20x32_F3_CFG = {**XSP2_MAP20x32_CFG, "stack_frames": 3}
XSP2_MAP40x64_F3_CFG = {**XSP2_MAP40x64_CFG, "stack_frames": 3}
#: "XSP2-MAP35x56" (owner, workspace DECISIONS §117: "the L738 model adapted to this. Using the resolution, FOV, etc of
#: Unity-recipe++"). L738 is the "XSP2" label; this is that encoder, unchanged (trunk stride 8, same kernels, same 166,510
#: encoder parameters), at the Unity-recipe++ eye 448x280 (W x H), whose stride-8 map is 35x56 = 1960 policy features. The
#: encoder refuses a features_dim that is not the map size, so the eye change needs its own label; nothing else differs.
XSP2_MAP35x56_CFG = {**XSP2_CFG, "features_dim": 1960}
#: "XSP2-MAP70x112" / "XSP2-MAP140x224" (owner, workspace DECISIONS §151: "variations of the XSP2-MAP35x56, encoder lr
#: x0.3333 runs ... expand their map size even more than 35x56"): XSP2-MAP35x56 with the trunk stride moved to 4 / 2 at the
#: same 448x280 eye (MAP_STRIDES: only phi_e's first conv changes), so the map is 70x112 = 7840 / 140x224 = 31360 policy
#: features; same kernels, same 166,510 encoder parameters. At this eye the encoder admits exactly these two maps above
#: 35x56 (map_stride in {8, 4, 2}). The encoder lr x0.3333 stays a row env knob (NETT_XSP2_LR_SCALE), as in I670-I674.
XSP2_MAP70x112_CFG = {**XSP2_MAP35x56_CFG, "features_dim": 7840, "map_stride": 4}
XSP2_MAP140x224_CFG = {**XSP2_MAP35x56_CFG, "features_dim": 31360, "map_stride": 2}

#: ── I-JEPA / V-JEPA (owner 2026-10-15: "create an I-JEPA and V-JEPA implementation and run it ... keeping with the
#: standards set by Unity match ++. Try to keep the parameters of the model to 500k ... binding on I-JEPA and parsing on
#: V-JEPA"; answers 1-8 the same day). encoders/jepa.py + aux/jepa_aux.py. ViT trunk, patch 14 at the 448x280 eye = 20x32
#: = 640 tokens per frame, D=96, 4 heads. I-JEPA: one frame, NO decision loop (answer 1), mean-pool + linear readout.
#: V-JEPA: the 2-tick loop's two frames at TUBELET 1 (answer 2) = 1280 tokens, attentive-probe readout (answer 4: each
#: paper's probe). 500k = encoder + probe + predictor, EMA target not counted (answer 3); tests/test_jepa.py pins them:
#:   I-JEPA depth 3: encoder+readout 404,672 + predictor 94,320 = 498,992
#:   V-JEPA depth 2: encoder+probe   404,768 + predictor 94,368 = 499,136
#: Predictor (pred_dim 48, depth 3, 2 heads) and masks from the reference code (facebookresearch/ijepa, /jepa): I-JEPA
#: smooth-L1 over 4 target blocks, EMA 0.996; V-JEPA L1 over (8 x 0.15) and (2 x 0.7) masks, EMA 0.998 (both held constant).
_JEPA_TRUNK = {"trainable": True, "features_dim": 128, "patch_size": 14, "embed_dim": 96, "num_heads": 4, "mlp_ratio": 4.0}
IJEPA_CFG = {**_JEPA_TRUNK, "num_frames": 1, "tubelet": 1, "depth": 3, "probe": "mean_linear",
             "jepa": {"mode": "ijepa", "pred_dim": 48, "pred_depth": 3, "pred_heads": 2, "ema": 0.996, "aux_batch": 128, "loss": "smooth_l1"}}
VJEPA_CFG = {**_JEPA_TRUNK, "num_frames": _FRAMESTACK_N, "tubelet": 1, "depth": 2, "probe": "attentive",
             "jepa": {"mode": "vjepa", "pred_dim": 48, "pred_depth": 3, "pred_heads": 2, "ema": 0.998, "aux_batch": 128, "loss": "l1"}}
#: ~13.2M versions (owner 2026-10-15 answer 3: "Plan a ~13.2M parameter model of I-JEPA and V-JEPA"), sized to CNN-UnityRecipe's
#: measured 13,281,568 at 448x280 by the same rule (encoder + probe + predictor, EMA not counted). ViT-S width (D=384, 6 heads,
#: 64/head); only width, depth and the predictor change, so each is its 500k label scaled:
#:   I-JEPA-13M depth 6: encoder+readout 10,923,008 + predictor (192 x 5, 6 heads) 2,372,928 = 13,295,936
#:   V-JEPA-13M depth 5: encoder+probe   10,923,392 + predictor (192 x 5, 6 heads) 2,373,120 = 13,296,512
_JEPA13M = {"embed_dim": 384, "num_heads": 6}
_JEPA13M_PRED = {"pred_dim": 192, "pred_depth": 5, "pred_heads": 6}
IJEPA13M_CFG = {**IJEPA_CFG, **_JEPA13M, "depth": 6, "jepa": {**IJEPA_CFG["jepa"], **_JEPA13M_PRED}}
VJEPA13M_CFG = {**VJEPA_CFG, **_JEPA13M, "depth": 5, "jepa": {**VJEPA_CFG["jepa"], **_JEPA13M_PRED}}

VIT_SP = {**VIT_CFG, "pool": "spatial", "spatial_grid": 4, "spatial_reduce_dim": 16}
VIT_SP_CFG = {**VIT_SP, "embed_dim": 136}                              # 696,000 at 128x128
VIT_MIXER_SP_CFG = {**VIT_SP, "embed_dim": 152, "attn_mode": "mixer"}  # 693,907 at 128x128
VIT_NOQK_SP_CFG = {**VIT_SP, "embed_dim": 156, "attn_mode": "uniform"} # 706,928 at 128x128

# ⭐ THE SPATIAL LINE AT THE LIVE EYE -- ADDED 2026-09-13, owner-authorised, ADDITIVE ON PURPOSE.
# ⛔ THE THREE CONFIGS ABOVE ARE NOT DEAD AND MUST NOT BE EDITED. They are how
# examples/probe_frozen_features.py rebuilds the archived SQUARE-eye arms at RES=128 to load the
# n=56 checkpoints that are on disk; Phases 14/15 came through that path, and the open QK question
# (per-agent coupling, p ~ 0.006 on the n already saved) still runs through it. Changing them in
# place revives training and silently closes that experiment --
# tests/test_vit_attention_ablation.py::test_square_eye_archive_arms_still_rebuild_for_offline_reanalysis
# exists to catch exactly that, and it caught it. ⇒ New eye, new labels; the archive keeps its own.
#
# WHY BOTH VALUES MOVE, and why either alone is wrong:
#   1. GRID. The pool divides the TOKEN grid, not the image. 80x128 at patch 16 gives 5x8 tokens
#      and `spatial_grid=4` does not divide 5, so construction raises. ⛔ NO SQUARE GRID EXISTS
#      HERE: 5 and 8 are coprime, so the only square divisor is 1 -- a global average, which is
#      exactly the CLS collapse this readout exists to avoid. (5, 4) is forced, and is the nearest
#      analogue to the archive's 4x4: 20 cells against 16.
#   2. WIDTHS. The archive embed_dims were matched to parameter count at 128x128. Carried to
#      80x128 unchanged they give 725,504 / 715,395 / 735,952 against the ViT baseline of 693,728
#      -- +4.58% / +3.12% / +6.09%. ⛔ A GRID-ONLY FIX WOULD RUN AND BE SILENTLY NON-COMPARABLE,
#      which is worse than not running: the matched-parameter design is the whole basis for
#      attributing a difference to the ABLATION rather than to capacity.
# Measured at the live 80x128 eye (insect, reproduced independently before the edit):
VIT_SP_RECT = {**VIT_CFG, "pool": "spatial", "spatial_grid": (5, 4), "spatial_reduce_dim": 16}
VIT_SP_RECT_CFG = {**VIT_SP_RECT, "embed_dim": 132}                             # 696,328 (+0.37%)
VIT_MIXER_SP_RECT_CFG = {**VIT_SP_RECT, "embed_dim": 148, "attn_mode": "mixer"} # 690,371 (-0.48%)
VIT_NOQK_SP_RECT_CFG = {**VIT_SP_RECT, "embed_dim": 148, "attn_mode": "uniform"}# 685,328 (-1.21%)
VIVIT_CFG = {
    "trainable": True, "features_dim": 512, "patch_size": 16,
    "embed_dim": 144, "depth": 3, "num_heads": 3, "mlp_ratio": 2.0,   # 144 -> ~699K
    "num_frames": _FRAMESTACK_N, "temporal_mode": "joint", "pool": "cls",
}

# ── OWNER-REQUESTED DIRECTIONS, 2026-09-03. Queued, NOT launched.
#
# SIZE SERIES on the ViT2F body. ONLY `embed_dim` varies; every other field is ViT2F's and
# framestack stays True, so the arms differ in PARAMETER COUNT ALONE. Counts MEASURED by
# constructing the encoder at the LIVE eye (128x80) with the real channel count:
#     embed_dim 108, 2 frames ->   511,597   (~500K target, +2.32%)
#     embed_dim 144, 2 frames ->   805,861   (ViT2F exactly as it stands)
#     embed_dim 164, 2 frames ->   996,221   (~1M target, -0.38%)
# ⚠ embed_dim must be divisible by num_heads (4) or MultiheadAttention asserts.
# ⚠ ViT2F IS NOT PARAMETER-MATCHED TO ViT: framestack doubles input channels, +110,592
#   params (+15.9%) at identical cfg. This series is matched to ViT2F, not to ViT.
# ⚠ examples/count_params.py will NOT reproduce these: it builds a SQUARE 128x128 obs and
#   hardcodes 2 frames, a second copy of the stack depth that cannot track NETT_FRAMESTACK_N.
#
# ⛔⛔ TWO DEFINITIONS OF "params" LIVE IN THIS FILE. Verified against 4 saved checkpoints
#   (final_agent.pt) on 2026-09-03 -- the built encoder reproduces the SAVED encoder exactly:
#       ENCODER  = the compact_vit tower alone
#       AGENT    = ENCODER + mean_layer(1024+2) + log_std(2) + value_head(512+1)
#                = ENCODER + 1,541   (constant while features_dim=512 and the action dim is 2)
#   The ViT-NoQK / ViT-Mixer / ViT-Sp comments below are ENCODER counts. Every count added
#   for the size and 3F series is written as ENCODER/AGENT so the two are never compared.
VIT_500K_CFG = {**VIT_CFG, "embed_dim": 108}   # enc 510,056 / agent 511,597 @ 128x80, 2 frames
VIT_1M_CFG   = {**VIT_CFG, "embed_dim": 164}   # enc 994,680 / agent 996,221 @ 128x80, 2 frames
# ── ViViT SIZE SERIES, owner-requested 2026-09-06. The 500K/1M ladder existed only on the
#    ViT2F body; ViViT was never given one. Counts MEASURED by constructing CompactViViT at the
#    LIVE eye (128x80) at the DEFAULT _FRAMESTACK_N=2, the same method and the same frame count
#    as the two lines above. Reproduced independently on a second node to the digit.
#    ⚠ embed_dim must stay divisible by num_heads=3 (ViT uses 4, ViViT uses 3).
#        embed_dim 144 ->   694,016   (ViViT exactly as it stands, already run)
#        embed_dim 177 ->   993,128   (-0.69%)  <- chosen
#        embed_dim 180 -> 1,022,912   (+2.29%)
#    ⛔ FRAME COUNT IS PROCESS-GLOBAL AND ENV-OVERRIDABLE HERE. At the default this arm is
#      frame-matched to ViT2F-1M, so the matched-budget contrast falls straight out of the
#      ladder -- but any launch that sets NETT_FRAMESTACK_N=3 for a 3F arm ALSO makes this one
#      3-frame (+embed_dim params, one temporal pos-emb) with no raise. Do not co-launch.
#    ⚠ A PEER NODE HARDCODES num_frames=2 with no _FRAMESTACK_N at all. Same value today, by a
#      DIFFERENT MECHANISM -- so agreement now is not agreement under a launch that sets the var.
VIVIT_1M_CFG = {**VIVIT_CFG, "embed_dim": 177}  # enc 993,128 @ 128x80, 2 frames -- size series
#
# THIRD-FRAME QUESTION. Adding a frame ALSO adds parameters, so "ViT3F" alone confounds the
# two. Both arms are provided and the parameter-matched one is the one that answers it:
#     embed_dim 144, 3 frames -> enc 914,912 / agent 916,453  frames AND +110,592 (CONFOUNDED)
#     embed_dim 132, 3 frames -> enc 800,696 / agent 802,237  frames alone, size at ViT2F -0.45%
VIT_3F_PM_CFG = {**VIT_CFG, "embed_dim": 132}  # enc 800,696 / agent 802,237 @ 128x80, 3 frames
#
# ── ⭐ CAPACITY LADDER, owner-requested 2026-09-21: "is there a sweet spot in parameter counts
#    for performance and learnability?" Pre-registered at NETT_Global_Workspace
#    `notes/commander/capacity-sweep-preregistration.md` BEFORE any row.
#
#    THE EXISTING SIZE SERIES IS NOT AN ANSWER TO IT. ViT2F 500K/800K/1M is a 1.95x span and
#    published a NULL; the `CNNcap*` arms span 12.7%, which is a NON-MEASUREMENT rather than a
#    null. A capacity question needs a span wide enough for capacity to bind, so this ladder is
#    built on the 3DCNN -- the family whose NF readings are near-exchangeable across arms
#    (§4dh.41e), i.e. the one where an arm-level contrast is cheapest to resolve.
#
#    ⚠ ONLY `conv_dim` varies. Every other field is "3DCNN"'s and framestack stays True, so the
#    rungs differ in PARAMETER COUNT ALONE. Counts MEASURED at the LIVE eye (128x80) at
#    _FRAMESTACK_N=2 by constructing the encoder through the arm's real body wrappers -- the
#    same method and the same tool that reproduces the three ViT2F lines above TO THE DIGIT.
#        conv_dim  26 -> enc   248,762 / agent   250,303   LOW
#        conv_dim  77 -> enc   695,981 / agent   697,522   BASE == "3DCNN" exactly as it stands
#        conv_dim 230 -> enc 2,037,638 / agent 2,039,179   HIGH      ⇒ 8.2x span LOW->HIGH
#
#    ⛔ OOM IS ACTIVATION-DRIVEN, NOT PARAMETER-DRIVEN (FINDINGS.md:17280): a 0.24M-param
#    UnityViT once OOM'd a 24 GiB card, and at ~0.79M `depth 6` ran healthy while `patch 8`
#    OOM'd. conv_dim 230 is ~3x BASE's channel width at every 3D conv, so HIGH's activation
#    footprint is NOT predicted by its parameter count. It is FIT-probed with
#    `mem_probe_condition.sh` on the node that will run it, flat across >=2 depths, BEFORE a
#    row leaves `proposed`. A parameter count is not a memory budget.
#
#    ⛔ EVERY CAPACITY ROW LAUNCHES WITH NETT_CHECKPOINT_FREQ=6250. The score-vs-step curve
#    this question really wants was never logged anywhere in the fleet (`eval_freq` is
#    10000000 = off on every arm, and it CHUNKS TRAINING so it must not be switched on here --
#    it would buy the curve at the price of making these arms non-comparable with the corpus
#    they are placed against). The curve therefore comes from OFFLINE retests of retained
#    checkpoints, which touch the training run not at all. Retention costs ~6 MB per
#    checkpoint per brain and CANNOT BE ADDED AFTERWARDS AT ANY PRICE.
_3DCNN_BASE_CFG = {"trainable": True, "features_dim": 512, "conv_dim": 77, "num_frames": _FRAMESTACK_N}
CNN3D_LOW_CFG   = {**_3DCNN_BASE_CFG, "conv_dim":  26}  # enc   248,762 / agent   250,303 @ 128x80, 2 frames
CNN3D_HIGH_CFG  = {**_3DCNN_BASE_CFG, "conv_dim": 230}  # enc 2,037,638 / agent 2,039,179 @ 128x80, 2 frames
#
# ── ⭐ SMALL-3DCNN LADDER, owner 2026-10-11 (workspace DECISIONS §89): "test out ... the 0.25M encoder
#    on 3DCNN ... a 0.1M encoder too. I am suspecting that the conv layers may not need as many
#    number of filters/channels as we suspect. It might just be best to try a 16x16 kernel with
#    fewer number of channels that it outputs."
#    WHY THREE AXES. The base 3DCNN encoder is ~91% ONE linear layer: flatten = conv_dim*16 (4x4
#    pool) -> 512 is 631,296 of 695,981. "3DCNN-250K" moved conv_dim only, i.e. it shrank that
#    head and left the filters alone, so it never tested "fewer filters". These labels move:
#      HEAD    conv_dim 77 / 26 / 12                       (~0.65M / ~0.25M / ~0.1M encoders)
#      FILTERS stem/mid 32/64 (base) vs 8/16 ("N", narrow)
#      KERNEL  stem 3x3 (base) vs 16x16 ("K16"; even kernel = asymmetric pad 7/8, same 40x64 grid)
#    Encoder counts MEASURED at 128x80, 2 frames (tests/test_3dcnn_small_ladder.py pins them):
#      3DCNN-W12     wide filters, head 12          125,996
#      3DCNN-N77     narrow filters, head 77        644,069
#      3DCNN-N12     narrow filters, head 12        102,164
#      3DCNN-K16N77  16x16 stem, narrow, head 77    655,925
#      3DCNN-K16N26  16x16 stem, narrow, head 26    230,738
#      3DCNN-K16N12  16x16 stem, narrow, head 12    114,020
#    ("3DCNN" = wide, head 77, 695,981; "3DCNN-250K" = wide, head 26, 248,762.) agent adds 1,541.
_SZL_NARROW = {"stem_dim": 8, "mid_dim": 16}
CNN3D_W12_CFG    = {**_3DCNN_BASE_CFG, "conv_dim": 12}
CNN3D_N77_CFG    = {**_3DCNN_BASE_CFG, **_SZL_NARROW}
CNN3D_N12_CFG    = {**_3DCNN_BASE_CFG, **_SZL_NARROW, "conv_dim": 12}
CNN3D_K16N77_CFG = {**_3DCNN_BASE_CFG, **_SZL_NARROW, "stem_kernel_hw": 16}
CNN3D_K16N26_CFG = {**_3DCNN_BASE_CFG, **_SZL_NARROW, "stem_kernel_hw": 16, "conv_dim": 26}
CNN3D_K16N12_CFG = {**_3DCNN_BASE_CFG, **_SZL_NARROW, "stem_kernel_hw": 16, "conv_dim": 12}
#    ⭐ THE SAME TOTAL, IN A DIFFERENT PLACE. HIGH above is 92.5% ONE nn.Linear: `conv_dim`
#    scales the last conv AND the flatten->features head together (flatten = conv_dim*16), so
#    it cannot say whether a capacity effect is about the COUNT or about WHERE the parameters
#    are. This rung holds conv_dim at the BASE value, so flatten (1,232) and the head
#    (631,296) are BYTE-IDENTICAL to BASE, and widens the stack instead: conv share 7.5% ->
#    68.5% at a total 1.56% BELOW HIGH. HIGH vs this rung is a matched-parameter 2x2 on
#    placement. Counted from the edited encoder, not from a formula (prereg Amendment 7).
#    ⚠ ITS MEMORY IS NOT HIGH'S: +2,796 MiB vs +526, and 95% activations rather than
#    optimiser state, because mid_dim widens the largest feature map (32x20) while conv_dim
#    only touches the one just before a (4,4) pool. IT NEEDS ITS OWN FIT FLOOR.
CNN3D_CONV2M_CFG = {**_3DCNN_BASE_CFG, "stem_dim": 160, "mid_dim": 640}  # enc 2,005,933 / agent 2,007,474 @ 128x80, 2 frames
#
#    THE CROSS-ARCHITECTURE LEG. The owner asked whether a sweet spot "spans across
#    architectures". ViT2F already has 500K/800K/1M, but those arms are Sep-4-era shas, so
#    pairing a fresh HIGH against them is a sha-confounded contrast -- the exact confound
#    L181/L182 are on lion to separate. ⇒ this entry exists so a ViT2F leg can be run BASE+HIGH
#    AT ONE SHA if the 3DCNN ladder separates. It is NOT a fourth rung of the old ladder.
#    ⚠ embed_dim must stay divisible by num_heads (4).
VIT_2M_CFG   = {**VIT_CFG, "embed_dim": 256}   # enc 2,117,632 / agent 2,119,173 @ 128x80, 2 frames
# ViT-CLTT-Ref size ladder (owner, workspace DECISIONS §82, 2026-10-09): the 0.25M rung, matched to
# 3DCNN-250K (enc 248,762). 68 is the multiple of num_heads (4) nearest 250K; head_dim 17.
VIT_250K_CFG = {**VIT_CFG, "embed_dim": 68}    # enc 256,056 / agent 257,597 @ 128x80, 2 frames
# ══════════════════════════════════════════════════════════════════════════════════════════
# PATCH-14 ViT-CLTT-Ref LABELS AT THE UNITY-RECIPE++ EYE (owner, workspace DECISIONS §124, 2026-10-15).
# 448x280 is not a multiple of patch 16 in height (280 = 17.5 x 16), so CompactViT refuses every patch-16
# label there; §124 rules patch 14 (448x280 -> 32 x 20 = 640 tokens + CLS) and MORE LAYERS for 5M/50M.
# Every other field is VIT_CFG's: linear stem, CLS pool, features_dim 512; the label is ViT-CLTT-Ref's
# 6-channel 2-frame stack + cltt_ref aux. These build ONLY at eyes divisible by 14 (128x80 refuses: 80 % 14 != 0).
# Counts are at 448x280, 2 frames x 3 channels; agent = enc + 1,541; the cltt_ref head adds 329,216 on top.
#   ViT-CLTT-Ref-500K-P14  depth 3,  4 heads, mlp 2: embed_dim 104 (multiple of 4 nearest 500K; 100 -> 477,112
#                          -4.58%, 108 -> 535,976 +7.20%)  enc 506,160 +1.23%  head_dim 26
#   ViT-CLTT-Ref-5M        depth 12, head_dim 64 rule, mlp 4: NO multiple of 64 is within +-10% (128/2 heads ->
#                          2,678,400 -46.43%; 192/3 heads -> 5,786,816 +15.74%, = the DeiT-Ti trunk), so per §124
#                          the head count whose head_dim is nearest 64 at ~5M (3 heads: 59, vs 89 for 2, 44 for 4)
#                          and the multiple of 3 nearest 5.0M: embed_dim 177  enc 4,952,441 -0.95%  head_dim 59
#   ViT-CLTT-Ref-50M       depth 12, head_dim 64, mlp 4: embed_dim 576 (9 heads; 512 -> 38,760,960 -22.48%,
#                          640 -> 60,575,872 +21.15%)  enc 49,209,920 -1.58%
VIT_500K_P14_CFG = {**VIT_CFG, "patch_size": 14, "embed_dim": 104}                                          # enc 506,160 / agent 507,701 @ 448x280, 2 frames
VIT_5M_CFG       = {**VIT_CFG, "patch_size": 14, "depth": 12, "embed_dim": 177, "num_heads": 3, "mlp_ratio": 4.0}   # enc 4,952,441 / agent 4,953,982 @ 448x280, 2 frames
VIT_50M_CFG      = {**VIT_CFG, "patch_size": 14, "depth": 12, "embed_dim": 576, "num_heads": 9, "mlp_ratio": 4.0}   # enc 49,209,920 / agent 49,211,461 @ 448x280, 2 frames
# ViT-CLTT-Ref-Base (owner 2026-10-15: "the ViT-Base from the original ViT paper (~86M parameters, 12 layers, 768
# hidden dimension, 12 attention heads)"; patch 14 per §124). The paper's ViT-B trunk -- depth 12, width 768, 12
# heads, MLP 3072 (ratio 4) -- at patch 14 ("B/14": the paper has H/14 but no B/14), every other field VIT_CFG's.
# NOT sized to a target. At 448x280 (32 x 20 = 640 tokens + CLS):
#   enc 86,846,720 / agent 86,848,261 = pos_embed 492,288 (641 x 768) + patch embed 903,936 + blocks 85,054,464
#   + CLS/norm/readout 396,032.
# vs the paper's ViT-B/16 trunk (224x224 x 3 ch, no classifier) 85,798,656: +1,048,064 = pos_embed +340,992
# (641 vs 197 tokens) + patch embed +313,344 (6 ch at 14x14 vs 3 ch at 16x16) + Linear(768->512) readout +393,728.
# Also differs in: LayerNorm eps 1e-5 (torch default; the paper's reference code uses 1e-6), no dropout.
VIT_BASE_CFG = {**VIT_CFG, "patch_size": 14, "depth": 12, "embed_dim": 768, "num_heads": 12, "mlp_ratio": 4.0}
# PATCH-14 ViT + DVS (owner, workspace DECISIONS §128). The 500K-P14 and 5M labels fed EVENTS, built from them the
# way "ViT-CLTT-Ref-DVS" is built from "ViT-CLTT-Ref": dvs_polarity emits 2 channels per frame, framestack makes 4
# (vs 6), so the patch embedding loses 2 x 14 x 14 x width. Re-sized so the AGENT count is within +-10% of the twin's.
# Counts at 448x280, 4 input channels; agent = enc + 1,541; the cltt_ref head adds 329,216 on top.
#   500K-P14-DVS  depth 3, 4 heads, mlp 2: embed_dim re-solved 104 -> 108 (head_dim 27), agent 495,181 = -2.47% vs
#                 507,701 (104 -> 466,933 -8.03%, also inside +-10%; 112 -> 524,197 +3.25%)
#   5M-DVS        depth 12, 3 heads, mlp 4: embed_dim UNCHANGED at 177 (head_dim 59), agent 4,884,598 = -1.40% vs
#                 4,953,982; 177 is also the nearest multiple of 3 (174 -> -4.59%, 180 -> +1.84%)
# ⛔ ROWS NEED NETT_AUX_CLTT_CHANNELS_PER_FRAME=2 in their env block, exactly as "ViT-CLTT-Ref-DVS" does (4 % 3 != 0
# and the cltt_ref aux dies on its first step otherwise).
VIT_500K_P14_DVS_CFG = {**VIT_500K_P14_CFG, "embed_dim": 108}   # enc 493,640 / agent 495,181 @ 448x280, 2 frames (4 input channels)
VIT_5M_DVS_CFG       = dict(VIT_5M_CFG)                         # enc 4,883,057 / agent 4,884,598 @ 448x280, 2 frames (4 input channels)
# PATCH-28 ViT-CLTT-Ref LABELS (owner, workspace DECISIONS §133, 2026-10-16): the patch-14 labels above at patch 28,
# CURRENT WIDTHS -- patch_size is the only cfg field moved. 448x280 -> 16 x 10 = 160 tokens + CLS (vs 641 at patch 14),
# so attention memory drops ~16x; the patch embed grows 4x (C x 28 x 28 inputs per token) and pos_embed shrinks, so
# the counts no longer match the size in the label's name. Counts at 448x280; agent = enc + 1,541; cltt_ref head +329,216.
#   500K-P28   enc 823,152    (6 ch)     5M-P28    enc 5,491,937  (6 ch)
#   50M-P28    enc 50,965,568 (6 ch)     Base-P28  enc 89,187,584 (6 ch)
#   500K-P28-DVS enc 695,816  (4 ch)     5M-P28-DVS enc 5,214,401 (4 ch)
# NETT_VIT_FUSED_ATTN / NETT_VIT_ACT_CKPT stay ROW env knobs, not label fields: §133 has fused on all four and
# checkpointing only where a FIT needs it, decided per size without a new tree.
VIT_500K_P28_CFG     = {**VIT_500K_P14_CFG, "patch_size": 28}       # enc 823,152 / agent 824,693 @ 448x280, 2 frames
VIT_5M_P28_CFG       = {**VIT_5M_CFG, "patch_size": 28}             # enc 5,491,937 / agent 5,493,478 @ 448x280, 2 frames
VIT_50M_P28_CFG      = {**VIT_50M_CFG, "patch_size": 28}            # enc 50,965,568 / agent 50,967,109 @ 448x280, 2 frames
VIT_BASE_P28_CFG     = {**VIT_BASE_CFG, "patch_size": 28}           # enc 89,187,584 / agent 89,189,125 @ 448x280, 2 frames
VIT_500K_P28_DVS_CFG = {**VIT_500K_P14_DVS_CFG, "patch_size": 28}   # enc 695,816 / agent 697,357 @ 448x280, 2 frames (4 input channels)
VIT_5M_P28_DVS_CFG   = {**VIT_5M_DVS_CFG, "patch_size": 28}         # enc 5,214,401 / agent 5,215,942 @ 448x280, 2 frames (4 input channels)

# The owner's MATCHED BASELINE (workspace DECISIONS §92; spec docs/specs/matched_architectures_owner_2026-10-12.md).
# MATCHED_HEAD is the spec's actor and critic: separate Linear(128,128)-Tanh-Linear(128,128)-Tanh MLPs on the
# shared encoder, then the harness's mean / value Linear. orthogonal_init False keeps PyTorch's default
# U(+-1/sqrt(fan_in)) on every head layer, which is the spec's init -- and so ALSO drops the fleet's 0.01
# policy-output gain and 1.0 value-output orthogonal init (models/utils/init.init_output is a no-op then).
# A "head" key is applied in main(); NETT_HIDDEN_SIZES / NETT_FEATURE_ATTN refuse on these labels.
MATCHED_HEAD = {"hidden_sizes": [128, 128], "activation": "tanh", "orthogonal_init": False}

# model label -> (encoder name, encoder_cfg, framestack?, reward(None|"CLTT"), aux(None|"vicreg"))
MODELS: dict[str, dict] = {
    "CNN":            dict(encoder="nature_cnn",      cfg={"trainable": True, "features_dim": 512, "conv_dim": 75},                  framestack=False),  # ~699K
    "3DCNN":          dict(encoder="compact_3dcnn",   cfg={"trainable": True, "features_dim": 512, "conv_dim": 77, "num_frames": _FRAMESTACK_N}, framestack=True),   # ~698K
    "SimCLR-CLTT":    dict(encoder="simclr_cltt",     cfg={"trainable": True, "features_dim": 512, "conv_dim": 77},                  framestack=True,  aux="cltt", aux_weight=1.0),  # ~702K
    # ⛔ framestack FLIPPED False->True 2026-09-02. CLTT's positive pair IS the temporal
    # pair (obs_t, obs_t+1), and the ONLY place a pair exists is the stacked channel axis --
    # there is no next_observations in the skrl PPO sample tuple. With framestack=False the
    # loss had no second frame to contrast, so the arm was incoherent as declared. It could
    # never have run either way: "cltt" was not registered in AUX_LOSSES until today.
    "ViT":            dict(encoder="compact_vit",     cfg=dict(VIT_CFG),                                                             framestack=False),
    "ViT2F":          dict(encoder="compact_vit",     cfg=dict(VIT_CFG),                                                             framestack=True),   # framestack-matched no-aux CONTROL for ViT-CLTT; same split as CNN/CNN2F
    "ViT-NoQK":       dict(encoder="compact_vit",     cfg=dict(VIT_NOQK_CFG),                                                        framestack=False),  # ENCODER ~706,368 at 128x80
    "ViT-Mixer":      dict(encoder="compact_vit",     cfg=dict(VIT_MIXER_CFG),                                                       framestack=False),  # ENCODER ~682,675 at 128x80
    # ⚠ SQUARE-EYE ARCHIVE ONLY -- for probe_frozen_features.py to rebuild the 2026-08 n=56
    # encoders at RES=128 square. NOT launchable at the 128x80 eye (raises at construction).
    "ViT-Sp":         dict(encoder="compact_vit",     cfg=dict(VIT_SP_CFG),                                                          framestack=False),  # 696K at 128x128
    "ViT-Mixer-Sp":   dict(encoder="compact_vit",     cfg=dict(VIT_MIXER_SP_CFG),                                                    framestack=False),  # 694K at 128x128
    "ViT-NoQK-Sp":    dict(encoder="compact_vit",     cfg=dict(VIT_NOQK_SP_CFG),                                                     framestack=False),  # 707K at 128x128
    # ⚠ THE THREE BELOW ARE THE ONLY -Sp MODELS THAT TRAIN AT THE LIVE 80x128 EYE. The three above
    # are ARCHIVE-ONLY: they exist so the saved square-eye checkpoints keep rebuilding, and they
    # raise at construction on a non-square eye. Do not "fix" them -- see the block above.
    "ViT-Sp-Rect":      dict(encoder="compact_vit", cfg=dict(VIT_SP_RECT_CFG),       framestack=False),  # 696K at 80x128
    "ViT-Mixer-Sp-Rect":dict(encoder="compact_vit", cfg=dict(VIT_MIXER_SP_RECT_CFG), framestack=False),  # 690K at 80x128
    "ViT-NoQK-Sp-Rect": dict(encoder="compact_vit", cfg=dict(VIT_NOQK_SP_RECT_CFG),  framestack=False),  # 685K at 80x128
    "ViT-CLTT":       dict(encoder="compact_vit",     cfg=dict(VIT_CFG),                                                             framestack=True,  aux="cltt", aux_weight=1.0),  # framestack True for the same reason as SimCLR-CLTT
    # Reference-faithful rebuild; cltt is retained unchanged as their paired incumbent.
    "SimCLR-CLTT-Ref": dict(encoder="simclr_cltt", cfg={"trainable": True, "features_dim": 512, "conv_dim": 77}, framestack=True, aux="cltt_ref", aux_weight=1.0),
    "ViT-CLTT-Ref":    dict(encoder="compact_vit", cfg=dict(VIT_CFG),                                            framestack=True, aux="cltt_ref", aux_weight=1.0),

    # ── WAVE 15: eight ViT rows, all holding ViT-CLTT-Ref's aux/imprint/offsets/budget fixed.
    # ⚠ Rows 1-6 move ONE architectural knob each; row 7 swaps the whole encoder for repo A's
    # Unity default; row 8 changes the INPUT rather than the encoder. Read them as one family
    # only for the shared question ("is the shape the limit?"), never as one comparison.
    #
    # R1: more heads at fixed width. Splits the SAME 144 dims into 8 subspaces of 18 instead of
    # 4 of 36. This is the only row whose parameter count is exactly the incumbent's, because
    # MultiheadAttention's projections do not depend on head count. More heads = more
    # simultaneous binding relations at lower per-relation resolution.
    "ViT-CLTT-Ref-H8":   dict(encoder="compact_vit", cfg=dict(VIT_CLTT_H8_CFG),   framestack=True, aux="cltt_ref", aux_weight=1.0),
    # R2: finer patches. 5x8=40 tokens -> 10x16=160. ⭐ THE ROW WITH THE CLEAREST PRIOR: at
    # patch 16 a chick-scale object can sit inside ONE token, so "parsing" has nothing to route
    # between. 4x the tokens is 16x the attention work -- budget wall-clock, not parameters.
    "ViT-CLTT-Ref-P8":   dict(encoder="compact_vit", cfg=dict(VIT_CLTT_P8_CFG),   framestack=True, aux="cltt_ref", aux_weight=1.0),
    # R3: spatial pooling instead of CLS. ⛔ CLS pooling reads ONE token, which is why the
    # ViViT arms scored EXACT chance on a supervised small-stimulus probe: a sub-patch object is
    # averaged ~64x into the global summary. This is the row that tests whether the ViT's
    # weakness is in the READOUT rather than the trunk -- if so, the trunk rows should all fail
    # and this one should not.
    "ViT-CLTT-Ref-Sp":   dict(encoder="compact_vit", cfg=dict(VIT_CLTT_SP_CFG),   framestack=True, aux="cltt_ref", aux_weight=1.0),
    # R4: convolutional stem (Xiao et al. 2021, "Early Convolutions Help Transformers See
    # Better"). A linear patch projection has no local inductive bias at all; the conv stem
    # gives the first layer edges and corners without giving the trunk convolution.
    "ViT-CLTT-Ref-Conv": dict(encoder="compact_vit", cfg=dict(VIT_CLTT_CONV_CFG), framestack=True, aux="cltt_ref", aux_weight=1.0),
    # R5: depth over width -- 6 blocks of 108 instead of 3 of 144. Binding is compositional, so
    # if the limit is the NUMBER of routing steps rather than their width this is the row that
    # moves. ⚠ Its 3-of-4 counterpart is R6: they trade the same budget in opposite directions.
    "ViT-CLTT-Ref-D6":   dict(encoder="compact_vit", cfg=dict(VIT_CLTT_D6_CFG),   framestack=True, aux="cltt_ref", aux_weight=1.0),
    # R6: width over depth -- mlp_ratio 2.0 -> 4.0 (the ViT paper's own ratio) at 3 blocks of
    # 124. Per-token capacity up, routing steps unchanged.
    "ViT-CLTT-Ref-MLP4": dict(encoder="compact_vit", cfg=dict(VIT_CLTT_MLP4_CFG), framestack=True, aux="cltt_ref", aux_weight=1.0),
    # R7: repo A's ORIGINAL Unity ViT -- vit.py -> vit_contrastive.LitClassifier -> SimpleViT --
    # vendored at nett_skrl/brain/encoders/unity_vit.py because vit_pytorch and lightning are
    # not installed and this venv is shared with running arms. Its defaults are kept verbatim,
    # including three upstream quirks that look like bugs (no Xavier init, a no-op fc=Identity,
    # a never-read projection head); see that file's docstring for each and for the two forced
    # deviations. Differs from every row above in FOUR ways at once (patch 4, dim 64, sincos
    # position, mean pooling) plus size.
    # ⛔ THE ONE ROW THAT IS NOT CAPACITY-MATCHED, DELIBERATELY: 237,888 encoder parameters,
    # 30% of the 804,320 the others carry. Matching it would stop it being the default, which
    # is the only thing it is for. A loss here is therefore NOT evidence about architecture --
    # it is confounded with capacity by construction. Only a WIN is interpretable.
    # ⚠ 640 tokens at patch 4 vs 40 at patch 16: ~256x the attention work at 1/3 the params.
    "UnityViT-CLTT-Ref": dict(encoder="unity_vit",   cfg={"trainable": True, "features_dim": 512}, framestack=True, aux="cltt_ref", aux_weight=1.0),
    # R8: the same encoder fed EVENTS instead of pixels. dvs_polarity replaces each frame with
    # a 2-channel (ON, OFF) brightness-change map, so framestack hands the encoder 4 channels
    # rather than 6 and embed_dim is re-solved to 152 to hold capacity.
    # ⛔ `pre=` IS LOAD-BEARING: the wrapper must sit INNERMOST, before framestack. It is itself
    # temporal -- it holds the previous frame -- so it must consume RAW frames and emit events
    # that framestack then stacks. Reversed it would difference two already-stacked tensors.
    # ⛔ THE ENV BLOCK IS NOT OPTIONAL. cltt_ref_aux derives its stack depth as
    # `channels // channels-per-frame`, which defaults to 3 for RGB; at 4 channels that is
    # 4 % 3 != 0 and the arm DIES on its first aux step. NETT_AUX_CLTT_CHANNELS_PER_FRAME=2 is
    # how the arm states the truth. The failure is loud, which is the only reason a default is
    # tolerable here -- see cltt_views.resolve_channels_per_frame for the residual hazard.
    # ⚠ WHAT THIS ARM CANNOT SEE: a stationary object against a stationary agent produces zero
    # events in both channels. Colour is gone by construction -- that is the point, since the
    # backgrounds are cued by brightness and colour while the objects are matched for them --
    # but so is every static cue, and the falsifier must be able to tell "motion is enough" from
    # "the encoder learned nothing".
    "ViT-CLTT-Ref-DVS":  dict(encoder="compact_vit", cfg=dict(VIT_CLTT_DVS_CFG),  framestack=True, pre=["dvs_polarity"], aux="cltt_ref", aux_weight=1.0),
    # OWNER REQUEST 2026-10-05 (researcher2): "the addition of a DVS filter to 3DCNN and
    # ViT-CLTT-Ref might increase performance on NF in parsing". "3DCNN" fed EVENTS: the same
    # dvs_polarity wrapper, innermost, so framestack hands the encoder 2 x 2 = 4 channels.
    # channels_per_frame=2 is checked EXACTLY (temporal.validate_framestack_depth), so an RGB
    # stack reaching this encoder refuses to build rather than reshaping colour into time.
    # Capacity: conv_dim 77 held -> enc 695,405 vs "3DCNN" 695,981 (-0.083%); only the stem's
    # input-channel count changes, so no re-solve is needed. No aux, so no
    # NETT_AUX_CLTT_CHANNELS_PER_FRAME. Same stationary-scene blind spot as the ViT row above.
    "3DCNN-DVS":         dict(encoder="compact_3dcnn", cfg={"trainable": True, "features_dim": 512, "conv_dim": 77, "num_frames": _FRAMESTACK_N, "channels_per_frame": 2}, framestack=True, pre=["dvs_polarity"]),   # enc 695,405
    # owner 2026-10-17 (workspace DECISIONS §134): 3DCNN-DVS on the 6-channel colour event frame (NETT_DVS_COLOR=1).
    # channels_per_frame is checked EXACTLY, so 3DCNN-DVS refuses a colour run; this label states 6.
    "3DCNN-DVS6":        dict(encoder="compact_3dcnn", cfg={"trainable": True, "features_dim": 512, "conv_dim": 77, "num_frames": _FRAMESTACK_N, "channels_per_frame": 6}, framestack=True, pre=["dvs_polarity"]),
    # ══════════════════════════════════════════════════════════════════════════════════════════
    # U35 -- DROPOUT AND NEXT-FRAME PREDICTIVE CODING (owner request 2026-10-05: "dropout
    # everywhere, and dropout only CLTT aux loss ... for ViT-CLTT-Ref"; "Implement your suggested
    # predictive coding model in Isaac").
    #
    # DROPOUT. Both rows are "ViT-CLTT-Ref" plus the two dropout fields, nothing else: same
    # 804,320-parameter encoder (dropout has no parameters; the state_dict is key- and
    # shape-identical), same cltt_ref head. Rate NETT_VIT_DROPOUT (default 0.1); the SCOPE is
    # fixed by the label. Sites: attention weights, attention output, MLP hidden, MLP output
    # (compact_vit._TransformerBlock).
    #   * DropAll: live whenever the trunk is in train mode. ⚠ skrl rolls out in EVAL mode and
    #     updates in TRAIN mode (ppo.py:323), so the update's log_prob(a|s) comes from a
    #     dropped-out network while the rollout's came from the full one: the PPO ratio starts
    #     each epoch away from 1 by the dropout noise, and clipping absorbs part of the step.
    #     That is what "dropout everywhere" means for an on-policy learner; it is the row's
    #     treatment, not a defect.
    #   * DropAux: live ONLY inside cltt_ref's two encoder passes (CompactViT.aux_dropout), so
    #     rollouts and the PPO policy/value forward are deterministic and the ratio is untouched.
    "ViT-CLTT-Ref-DropAll": dict(encoder="compact_vit", cfg={**VIT_CFG, "dropout": _VIT_DROPOUT, "dropout_scope": "all"}, framestack=True, aux="cltt_ref", aux_weight=1.0),
    "ViT-CLTT-Ref-DropAux": dict(encoder="compact_vit", cfg={**VIT_CFG, "dropout": _VIT_DROPOUT, "dropout_scope": "aux"}, framestack=True, aux="cltt_ref", aux_weight=1.0),
    # NEXT-FRAME (brain/aux/nextframe_aux.py): decode the newest frame of obs[t+1] from the
    # trunk's spatial map at t and a_t (FiLM). Encoders are byte-identical to their bases; only
    # the aux differs. 3DCNN-NextFrame reads the 3-D stem + conv map BEFORE the 4x4 pool and is
    # fed the REAL two-frame stack (not cltt_views' repeated current frame, the reason
    # 3DCNN+CLTT is unsound -- see "CNN2F+CLTT-Ref" below). ViT-CLTT-Ref-NextFrame is cltt_ref +
    # nextframe via WithCLTTRef, one term off "ViT-CLTT-Ref", reading the 5x8 patch-token grid.
    "3DCNN-NextFrame":        dict(encoder="compact_3dcnn", cfg={"trainable": True, "features_dim": 512, "conv_dim": 77, "num_frames": _FRAMESTACK_N}, framestack=True, aux="nextframe", aux_weight=1.0),
    "ViT-CLTT-Ref-NextFrame": dict(encoder="compact_vit", cfg=dict(VIT_CFG), framestack=True, aux="nextframe_with_cltt_ref", aux_weight=1.0),

    # ══════════════════════════════════════════════════════════════════════════════════════════
    # WAVE 17 -- OBJECT-CENTRIC PRESSURE ON THE TOKENS (owner request 2026-09-17).
    #
    # ⭐ THE ENCODER IS THE SAME OBJECT IN ALL SIX ROWS. Every entry below is
    # `cfg=dict(VIT_CFG)` -- byte-identical to "ViT-CLTT-Ref", the concurrent control (row 00) --
    # and framestack=True, so all six build the SAME 804,320-parameter encoder at 6 input
    # channels and the same 5x8=40 token grid at patch 16. ⛔ DO NOT RE-SOLVE embed_dim HERE.
    # Wave 15 re-matched embed_dim per row because it MOVED the encoder; this wave does not
    # touch it, and only the aux head differs. Resizing the trunk to "match capacity" would
    # introduce the very confound wave 15 had to work around. Head sizes (examples/count_params.py,
    # measured at the live 128x80 eye, 2-frame stack) are on each line: they are what the aux
    # optimizer group carries ON TOP of the shared encoder, and they are NOT matched to each
    # other -- an aux head is the method, not a capacity knob, and a row's head is as big as its
    # objective needs. cltt_ref's own 329,216-parameter projector is inside every one of them,
    # because each aux here is `cltt_ref + ONE new term` (brain/aux/with_cltt_ref.py).
    #
    # ⚠ ALL FIVE DIFFER FROM ROW 00 BY EXACTLY ONE THING: the `aux` key (and, for ViT-SlotsFG-Ego,
    # one env flag). Same experiment, imprint, offsets, budget, framestack, patch size and
    # aux_weight=1.0.
    #
    # R1 (row 01): CLTT on the PATCH TOKENS instead of only the CLS readout. DenseCL argmax
    # correspondence on a stop-grad EMA teacher, VICRegL top-gamma filter, NT-Xent at tau 0.5 --
    # the same contrastive family as cltt_ref, moved from one pooled vector to the token grid.
    # ⛔ THIS ROW CANNOT RUN UNDER NETT_AUX_STRICT=1: the anchors are selected with `gather`,
    # whose backward is index_add-shaped and has no deterministic CUDA kernel. The shipped path
    # (the relaxed aux backward in ppo_aux) is fine; the strict control is not available for it.
    # ⚠ It holds two extra token-grad views at NETT_AUX_PATCH_BATCH=512 -- the memory row to watch.
    "ViT-CLTT-Patch":    dict(encoder="compact_vit", cfg=dict(VIT_CFG), framestack=True, aux="cltt_patch",     aux_weight=1.0),  # aux head 470,016 (cltt_ref 329,216 + patch projector 140,800)
    # R2 (row 02): a VideoSAUR-style TEMPORAL TOKEN-AFFINITY target. The EMA teacher's
    # softmax(cos(u_i^t, u_j^{t+k})/tau) is the distribution; a per-token MLP on the student's
    # frame-t tokens supplies the log-probabilities. No slots, so nothing forces grouping -- the
    # honest scope is "VideoSAUR's target, not VideoSAUR's bottleneck".
    "ViT-PatchAffinity": dict(encoder="compact_vit", cfg=dict(VIT_CFG), framestack=True, aux="patch_affinity", aux_weight=1.0),  # aux head 382,536 (cltt_ref 329,216 + affinity MLP 53,320)
    # R3 (row 03): C3. An action-conditioned, CONTENT-INDEPENDENT routing A(a_bar) transports the
    # student's tokens; the residual against the EMA teacher's t+k tokens is what a global
    # ego-motion transport cannot explain. Content-independent on purpose: the stimulus video
    # loops deterministically, so a content-aware predictor would learn the object's own motion
    # and drive exactly the residual we want to zero.
    "ViT-EgoResidual":   dict(encoder="compact_vit", cfg=dict(VIT_CFG), framestack=True, aux="ego_residual",   aux_weight=1.0),  # aux head 516,784 (cltt_ref 329,216 + routing 104,192 + predictor 83,376)
    # R4 (row 04): slots over the 40 ViT tokens, SlotContrast's temporal slot contrast, a pixel
    # reconstruction and the separation entropy. ⛔ THE I77 FIX IS IN THIS TERM: the slot init at t
    # is a FIXED LEARNED vector and the init at t+k is predictor(slots_t), so "slot k at t" and
    # "slot k at t+k" are a correspondence by construction rather than two independent draws.
    # ⛔⛔ THE NAME IS "ViT-Slots" AND NOT "ViT-SlotsFG". DO NOT "RESTORE" IT. This row runs NO
    # foreground indicator: `fg_bce` and `stuff` -- Tian et al.'s fg/bg pair, against the ego
    # term's objectness -- sit inside `if self.ego is not None` in slot_fg_aux._core and never
    # execute at NETT_AUX_SLOTFG_EGO=0. Confirmed on the apparatus: 6 sentinels at fire_rate 0
    # across 7/7 brains over 6,720 aux steps. The separation entropy IS active (it is outside
    # that branch), so the row is "slot contrast + pixel reconstruction + separation entropy" --
    # and the model key travels into results/*.csv and the scoreboards, where this comment does
    # not follow it. A name that promises a mechanism the row does not run is a label that
    # survives every later reading of the numbers.
    # ⚠ The MODULE, the knob family and the aux key stay `slot_fg`: they are SHARED with row 05,
    # where the indicator does exist, and renaming them would break the knob-to-row mapping to
    # fix a label. ⚠ C4 (the background never varies) is why no symmetry breaker exists here, so
    # expect fg_centre_corr at chance as the NULL. L_sep's axis is UNVERIFIED against the paper.
    "ViT-Slots":         dict(encoder="compact_vit", cfg=dict(VIT_CFG), framestack=True, aux="slot_fg",        aux_weight=1.0),  # aux head 675,012 (cltt_ref 329,216 + slot_fg 345,796 at the screened convsbd/pixels/scale-2 default)
    # R5 (row 05): the composition -- the ego residual's per-token objectness as the FOREGROUND
    # TARGET for row 04's slots. This is the symmetry breaker C4 denies row 04.
    # ⛔⛔ THIS ENTRY IS BYTE-IDENTICAL TO "ViT-Slots" AND THAT IS NOT A MISTAKE -- IT IS ALSO
    # NOT SELF-SUFFICIENT. The composition is selected by NETT_AUX_SLOTFG_EGO=1, an ENV knob, and
    # MODELS has no per-model env field (nothing in this file reads one; see `spec.get` uses
    # around agent_factory). Exactly the ViT3F hazard documented below: launching this entry
    # WITHOUT NETT_AUX_SLOTFG_EGO=1 trains row 04 wearing row 05's label, and nothing raises.
    # The queue row carries the knob and the launcher must verify it in-band (the term emits
    # `slot_fg_used_ego` = 1.0 exactly when the ego branch is live -- read that, do not trust
    # the label). The name exists so the two rows are distinguishable in results/*.csv, which
    # keys on the model string.
    # ⚠ Its head is LARGER than row 04's (the ego routing + predictor live inside slot_fg's head
    # so they reach the optimizer), which is a property of the composition, not a capacity knob.
    # ⚠ THIS ONE KEEPS THE "FG": with the knob on, the indicator really runs, and the FG is the
    # whole difference between the two rows.
    "ViT-SlotsFG-Ego":   dict(encoder="compact_vit", cfg=dict(VIT_CFG), framestack=True, aux="slot_fg",        aux_weight=1.0),  # aux head 862,580 WITH NETT_AUX_SLOTFG_EGO=1 (= row 04's 675,012 + ego 187,568); 675,012 WITHOUT IT, i.e. row 04 wearing this label
    # ══════════════════════════════════════════════════════════════════════════════════════════

    # ⭐ 3DCNN-CLTT-Ref: the ONE-FACTOR cross of the two arms that currently top the two
    # chick-referenced parsing conditions. cfg is BYTE-IDENTICAL to "3DCNN" above -- the only
    # difference from that row is aux="cltt_ref", exactly as "ViT-CLTT-Ref" differs from "ViT".
    # ⛔ THE FRAMESTACK QUESTION IS ALREADY ANSWERED IN cltt_ref_aux AND NEEDS NO NEW MECHANISM.
    # The aux is encoder-agnostic: it needs only features_dim, _prepare_image and encode_prepared,
    # and Compact3DCNN inherits the last two from HWCFeatureExtractor -> NETTFeatureExtractor.
    # _prepare_image returns (B, C*T, H, W), so the aux's own `T = shape[1] // 3` discovers T=2
    # correctly, and its guard REFUSES offsets that are not multiples of T -- the default "2,4"
    # are, so the two positive views hold DISJOINT frame sets and no shared-frame shortcut exists.
    # ⚠ WHAT IS GENUINELY DIFFERENT AND MUST NOT BE GLOSSED: Compact3DCNN's first Conv3d has
    # kernel depth = num_frames and then .squeeze(2), so it COLLAPSES time inside the encoder.
    # The contrast therefore pulls together two disjoint MOTION SEGMENTS, [f(t-1),f(t)] against
    # [f(t+1),f(t+2)], where ViT-CLTT-Ref's pulls together two channel-stacked frame pairs through
    # a spatial backbone. Same objective, different quantity being made invariant. That is the
    # hypothesis under test, not an implementation detail -- do not report it as "CLTT on 3DCNN".
    "3DCNN-CLTT-Ref":  dict(encoder="compact_3dcnn",  cfg={"trainable": True, "features_dim": 512, "conv_dim": 77, "num_frames": _FRAMESTACK_N}, framestack=True, aux="cltt_ref", aux_weight=1.0),
    # ⭐ The MOTION half of the pair. Identical to 3DCNN-CLTT-Ref in every field but `aux`: the
    # views are whole temporally-offset stacks instead of a repeated still frame, so the Conv3d
    # gets real temporal gradient. Run BOTH -- one arm cannot separate "a contrastive objective
    # helps this encoder" from "a contrastive objective OVER MOTION helps this encoder".
    "3DCNN-CLTT-Stack": dict(encoder="compact_3dcnn",  cfg={"trainable": True, "features_dim": 512, "conv_dim": 77, "num_frames": _FRAMESTACK_N}, framestack=True, aux="cltt_ref_stack", aux_weight=1.0),
    # ⭐ TEMPORAL KERNEL DEPTH 1 (owner, workspace DECISIONS §162). 3DCNN-CLTT-Ref in every field but
    # temporal_kernel_depth: the Conv3d kernel is (1,3,3), SHARED across the 2 frames, and the two
    # per-frame stem maps are concatenated T-major along channels, so the first Conv2d takes 2 x 32.
    # Time is mixed by that Conv2d, not by the stem. Same features_dim 512 / conv_dim 77, NOT
    # re-matched: enc 713,549 / agent 715,090 @ 128x80 against 3DCNN-CLTT-Ref's 695,981 / 697,522
    # (+17,568, +2.52%: Conv3d -864, first Conv2d +18,432). cltt_ref head 329,216 either way.
    "3DCNN-CLTT-Ref-T1": dict(encoder="compact_3dcnn", cfg={"trainable": True, "features_dim": 512, "conv_dim": 77, "num_frames": _FRAMESTACK_N, "temporal_kernel_depth": 1}, framestack=True, aux="cltt_ref", aux_weight=1.0),
    # Schneider's single-frame temporal positives come from attached rollout memory.
    "SimCLR-CLTT-Schneider": dict(encoder="simclr_cltt", cfg={"trainable": True, "features_dim": 512, "conv_dim": 77}, framestack=False, aux="cltt_schneider", aux_weight=1.0),
    "ViT-CLTT-Schneider":    dict(encoder="compact_vit", cfg=dict(VIT_CFG), framestack=False, aux="cltt_schneider", aux_weight=1.0),
    "ViT+VICReg":     dict(encoder="compact_vit",     cfg=dict(VIT_CFG),                                                             framestack=False, aux="vicreg"),
    # Temporal-pair VICReg: identical objective and expander to `vicreg`; only the
    # view construction differs (aug(t) vs aug(t+k), not two augs of one frame).
    "ViT-VICReg-TT":   dict(encoder="compact_vit", cfg=dict(VIT_CFG), framestack=False, aux="vicreg_tt", aux_weight=1.0),
    # ── owner-requested, 2026-09-03. Queued, NOT launched. See the block above the MODELS table.
    "ViT2F-500K":     dict(encoder="compact_vit",     cfg=dict(VIT_500K_CFG),                                                        framestack=True),   # enc 510,056 / agent 511,597 -- size series
    "ViT2F-1M":       dict(encoder="compact_vit",     cfg=dict(VIT_1M_CFG),                                                          framestack=True),   # enc 994,680 / agent 996,221 -- size series
    # ⭐ CAPACITY LADDER 2026-09-21 -- see the CAPACITY LADDER block above. LOW/HIGH only: the
    # BASE rung is "3DCNN" itself, unchanged, so the reference needs no entry and cannot drift
    # from it. Comparisons are ENCODER counts; `agent` adds a constant 1,541.
    "3DCNN-250K":     dict(encoder="compact_3dcnn",   cfg=dict(CNN3D_LOW_CFG),                                                       framestack=True),   # enc   248,762 / agent   250,303 -- capacity LOW
    "3DCNN-2M":       dict(encoder="compact_3dcnn",   cfg=dict(CNN3D_HIGH_CFG),                                                      framestack=True),   # enc 2,037,638 / agent 2,039,179 -- capacity HIGH ⛔ FIT-PROBE BEFORE LAUNCH
    "3DCNN-2M-conv":  dict(encoder="compact_3dcnn",   cfg=dict(CNN3D_CONV2M_CFG),                                                    framestack=True),   # enc 2,005,933 / agent 2,007,474 -- capacity HIGH, CONV-wide at a matched total ⛔ FIT-PROBE SEPARATELY FROM 3DCNN-2M
    # ⭐ PRESENTER STEM ABLATIONS (owner-confirmed, workspace DECISIONS §63; presenter request
    # 2026-10-02): separate the 3DCNN's temporal input from its spatial stem. Every field is
    # "3DCNN"'s (via _3DCNN_BASE_CFG) except the one named.
    #   3DCNN-1F : framestack=False, ONE frame duplicated into both temporal slots of the SAME
    #              (2,3,3) Conv3d (duplicate_frame). Same layer, same init, same count; no time.
    #              num_frames is pinned to 2 (the kernel depth), not _FRAMESTACK_N: no stack runs.
    #   3DCNN-Sp1: stem kernel (2,1,1), stride (1,2,2) -- the temporal kernel without the spatial one.
    #   3DCNN-Sp5: stem kernel (2,5,5), padding 2 -- the other direction.
    # The encoder asserts the Sp stems' output grid equals the 3x3 stem's. Encoder counts MEASURED
    # at 128x80 (and 256x160, identical): 1F 695,981 (== 3DCNN); Sp1 694,445; Sp5 699,053.
    "3DCNN-1F":       dict(encoder="compact_3dcnn",   cfg={**_3DCNN_BASE_CFG, "num_frames": 2, "duplicate_frame": True},             framestack=False),
    "3DCNN-Sp1":      dict(encoder="compact_3dcnn",   cfg={**_3DCNN_BASE_CFG, "stem_kernel_hw": 1},                                  framestack=True),
    "3DCNN-Sp5":      dict(encoder="compact_3dcnn",   cfg={**_3DCNN_BASE_CFG, "stem_kernel_hw": 5},                                  framestack=True),
    # ⭐ SMALL-3DCNN LADDER (DECISIONS §89) -- see the block above _SZL_NARROW. Encoder counts.
    "3DCNN-W12":      dict(encoder="compact_3dcnn",   cfg=dict(CNN3D_W12_CFG),    framestack=True),   # enc 125,996
    "3DCNN-N77":      dict(encoder="compact_3dcnn",   cfg=dict(CNN3D_N77_CFG),    framestack=True),   # enc 644,069
    "3DCNN-N12":      dict(encoder="compact_3dcnn",   cfg=dict(CNN3D_N12_CFG),    framestack=True),   # enc 102,164
    "3DCNN-K16N77":   dict(encoder="compact_3dcnn",   cfg=dict(CNN3D_K16N77_CFG), framestack=True),   # enc 655,925
    "3DCNN-K16N26":   dict(encoder="compact_3dcnn",   cfg=dict(CNN3D_K16N26_CFG), framestack=True),   # enc 230,738
    "3DCNN-K16N12":   dict(encoder="compact_3dcnn",   cfg=dict(CNN3D_K16N12_CFG), framestack=True),   # enc 114,020
    "ViT2F-2M":       dict(encoder="compact_vit",     cfg=dict(VIT_2M_CFG),                                                          framestack=True),   # enc 2,117,632 / agent 2,119,173 -- capacity HIGH, cross-arch leg
    # ⛔⛔ THE 3F ARMS ARE NOT SELF-SUFFICIENT. Stack depth is GLOBAL: _FRAMESTACK_N reads
    # NETT_FRAMESTACK_N (default 2) and there is NO per-model field for it. Launching either
    # entry without NETT_FRAMESTACK_N=3 silently yields a 2-FRAME run wearing a 3F label --
    # compact_vit takes frames as CHANNELS and declares no num_frames, so nothing raises.
    # The launcher must set it AND verify the resolved channel count in-band.
    # ⚠ It is process-global: any other framestacked arm in the same launch also becomes 3F.
    "ViT3F":          dict(encoder="compact_vit",     cfg=dict(VIT_CFG),                                                             framestack=True),   # enc 914,912 / agent 916,453 @3F -- CONFOUNDED with size
    "ViT3F-PM":       dict(encoder="compact_vit",     cfg=dict(VIT_3F_PM_CFG),                                                       framestack=True),   # enc 800,696 / agent 802,237 @3F -- param-matched to ViT2F
    "ViViT":          dict(encoder="compact_vivit",   cfg=dict(VIVIT_CFG),                                                           framestack=True),
    "ViViT+VICReg":   dict(encoder="compact_vivit",   cfg=dict(VIVIT_CFG),                                                           framestack=True,  aux="vicreg"),
    "ViViT-VICReg-TT": dict(encoder="compact_vivit", cfg=dict(VIVIT_CFG), framestack=True, aux="vicreg_tt", aux_weight=1.0),
    "ViViT-1M":       dict(encoder="compact_vivit",   cfg=dict(VIVIT_1M_CFG),                                                     framestack=True),   # enc 993,128 -- size series
    # ⭐ SPATIAL-POOLED ViViT ON A WIDE GRID (owner direct, workspace DECISIONS §173, 2026-10-20): "test
    # ViViT with joint fusion + spatial pooling at a 1x4 grid and at a 2x8 grid" (rows x cols; horizontal
    # information matters more than vertical) BEFORE any default changes. Each is plain "ViViT" (VIVIT_CFG:
    # temporal_mode "joint", no aux) with pool "spatial", spatial_grid (rows, cols), reduce 16, NOTHING
    # ELSE; the defaults (VIVIT_CFG pool "cls", CompactViViT spatial_grid 4) are untouched.
    # The grid must DIVIDE the patch-16 token grid (H/16, W/16) per axis, refused at construction:
    #     eye 128x80  ->  5x8 tokens:  1x4 valid | 2x8 INVALID (5 % 2) -> ViViT-SP2x8 refuses here
    #     eye 256x160 -> 10x16:        1x4 valid | 2x8 valid
    #     eye 448x280 -> no grid at all: 280 % 16 = 8, so CompactViViT's patch assert refuses ANY
    #                    patch-16 ViViT there (17.5 rows), cls included -- neither label builds.
    # Not re-matched (as ViViT-CLTT-Ref-T2). enc, MEASURED (tests/test_vivit_spatial_rect.py pins them):
    #     128x80:  ViViT 694,016 | SP1x4 655,088 (-5.61%) | SP2x8 refused
    #     256x160: ViViT 711,296 | SP1x4 672,368 (-5.47%) | SP2x8 770,672 (+8.35%)
    "ViViT-SP1x4":    dict(encoder="compact_vivit",   cfg={**VIVIT_CFG, "pool": "spatial", "spatial_grid": (1, 4), "spatial_reduce_dim": 16}, framestack=True),
    "ViViT-SP2x8":    dict(encoder="compact_vivit",   cfg={**VIVIT_CFG, "pool": "spatial", "spatial_grid": (2, 8), "spatial_reduce_dim": 16}, framestack=True),
    # ── U35 MAE (owner request 2026-10-05, DECISIONS §71 follow-up). Each label is its base
    # verbatim except `aux` (brain/aux/mae_aux.py chooses the masking scheme from the encoder):
    #   ViT-CLTT-Ref-MAE   = ViT-CLTT-Ref   + token MAE (75%; a token spans BOTH stacked frames,
    #                        so this is tube masking by construction)
    #   3DCNN-CLTT-Ref-MAE = 3DCNN-CLTT-Ref + masked-input reconstruction, each frame of the stack
    #                        masked INDEPENDENTLY (NETT_AUX_MAE_TUBE=0 default here): the owner's
    #                        "partial masking of a stacked observation space"
    #   VideoMAE           = ViViT          + VideoMAE alone (tube masking, 90%)
    #   VideoMAE-CLTT-Ref  = ViViT          + cltt_ref + VideoMAE
    # Both CLTT rows compose through WithCLTTRef, so each differs from its cltt_ref control by the
    # MAE term only. ViViT-CLTT-Ref (below) is VideoMAE-CLTT-Ref's one-term control: the same
    # encoder and cltt_ref with no MAE term (added at U35 integration).
    "ViT-CLTT-Ref-MAE":   dict(encoder="compact_vit", cfg=dict(VIT_CFG), framestack=True, aux="mae_with_cltt_ref", aux_weight=1.0),
    "3DCNN-CLTT-Ref-MAE": dict(encoder="compact_3dcnn", cfg={"trainable": True, "features_dim": 512, "conv_dim": 77, "num_frames": _FRAMESTACK_N}, framestack=True, aux="mae_with_cltt_ref", aux_weight=1.0),
    "VideoMAE":           dict(encoder="compact_vivit", cfg=dict(VIVIT_CFG), framestack=True, aux="mae", aux_weight=1.0),
    "VideoMAE-CLTT-Ref":  dict(encoder="compact_vivit", cfg=dict(VIVIT_CFG), framestack=True, aux="mae_with_cltt_ref", aux_weight=1.0),
    "ViViT-CLTT-Ref":     dict(encoder="compact_vivit", cfg=dict(VIVIT_CFG), framestack=True, aux="cltt_ref", aux_weight=1.0),
    # ⭐ A 2-FRAME-DEEP PATCH (owner, workspace DECISIONS §162). ViViT-CLTT-Ref in every field but
    # temporal_mode: "early" concatenates both frames' 16x16 patches at each location (T-major,
    # 2*3*16*16 = 1,536) into ONE Linear token -- a (2,16,16) tubelet, 40 tokens, spatial pos only --
    # where "joint" embeds each frame's patch separately (80 tokens + temporal pos). Not re-matched:
    # enc 804,320 / agent 805,861 @ 128x80 against ViViT-CLTT-Ref's 694,016 / 695,557 (+110,304,
    # +15.9%: patch embed +110,592, temporal pos -288). cltt_ref head 329,216 either way.
    "ViViT-CLTT-Ref-T2":  dict(encoder="compact_vivit", cfg={**VIVIT_CFG, "temporal_mode": "early"}, framestack=True, aux="cltt_ref", aux_weight=1.0),
    # ⭐ COLOUR-DVS TWINS (owner, workspace DECISIONS §162 add. 1): each is its twin + pre=["dvs_polarity"]
    # + channels_per_frame 6, NOTHING ELSE (asserted after MODELS), as "3DCNN-DVS6" is "3DCNN-DVS" + 6.
    # The event frame of one RGB difference is 6 channels (R+,R-,G+,G-,B+,B-; dvs_polarity._events), and
    # framestack 2 makes 12, T-major: [dvs(t-1,t-2), dvs(t,t-1)]. channels_per_frame is checked EXACTLY,
    # so an RGB stack (6) refuses these and a colour stack (12) refuses the twins. Not re-matched.
    # ⛔ MODELS HAS NO ENV FIELD: rows set NETT_DVS_COLOR=1, NETT_AUX_CLTT_CHANNELS_PER_FRAME=6,
    # NETT_DVS_THRESHOLD=24 and NETT_DVS_BLUR_KERNEL=5 (the 5x5 blur) themselves.
    # enc @ 128x80, 12 channels: 3DCNN-CLTT-Ref-DVS6 697,709 / -T1-DVS6 714,413 / ViViT-CLTT-Ref-DVS6
    # 804,608 / -T2-DVS6 1,025,504 (the early patch embed is 2*6*16*16 = 3,072 wide).
    "3DCNN-CLTT-Ref-DVS6":    dict(encoder="compact_3dcnn", cfg={"trainable": True, "features_dim": 512, "conv_dim": 77, "num_frames": _FRAMESTACK_N, "channels_per_frame": 6}, framestack=True, pre=["dvs_polarity"], aux="cltt_ref", aux_weight=1.0),
    "3DCNN-CLTT-Ref-T1-DVS6": dict(encoder="compact_3dcnn", cfg={"trainable": True, "features_dim": 512, "conv_dim": 77, "num_frames": _FRAMESTACK_N, "temporal_kernel_depth": 1, "channels_per_frame": 6}, framestack=True, pre=["dvs_polarity"], aux="cltt_ref", aux_weight=1.0),
    "ViViT-CLTT-Ref-DVS6":    dict(encoder="compact_vivit", cfg={**VIVIT_CFG, "channels_per_frame": 6}, framestack=True, pre=["dvs_polarity"], aux="cltt_ref", aux_weight=1.0),
    "ViViT-CLTT-Ref-T2-DVS6": dict(encoder="compact_vivit", cfg={**VIVIT_CFG, "temporal_mode": "early", "channels_per_frame": 6}, framestack=True, pre=["dvs_polarity"], aux="cltt_ref", aux_weight=1.0),
    # ⭐ ~500K RUNGS OF THE §162 LABELS (owner, workspace DECISIONS §162 add. 3: "~500K versions" = ~500K
    # PARAMETERS, trained 500K steps). None of the eight labels above is within +-10% of 500K, so each gets a
    # sized twin, scaled the way the existing ladders were:
    #   3DCNN: conv_dim ONLY (the 3DCNN-250K / -2M recipe, _RUNG_AXIS): 55 is the conv_dim nearest 500K.
    #   ViViT: embed_dim ONLY (the ViT-CLTT-Ref-500K / ViViT-1M recipe), a multiple of num_heads (3).
    #          ViT-CLTT-Ref-500K's own 108 is 427,328 on the joint ViViT (-14.5%, outside +-10%), so the
    #          joint rung takes the multiple of 3 nearest 500K (120); 108 is where the T2 and DVS6 rungs land.
    #   T1 / T2 / DVS6: their sibling's sized value when that stays within +-10% of the sibling (T1: +3.5%,
    #   3DCNN DVS6: +0.3%, the 1-frame kernel and 6-channel stem cost ~17.6K / ~1.7K); otherwise ONLY the
    #   recipe's axis moves, to the value nearest the sibling (ViViT T2 at 120: +18.0% -> 108; DVS6 at 120:
    #   +18.1% -> 108; T2-DVS6: nearest 500K, 87). Each rung is asserted after MODELS.
    # enc @ 128x80 (6 ch; 12 for -DVS6), +1,541 policy/value heads, +329,216 cltt_ref head
    # (tests/test_s162_500k.py pins every number):
    #   3DCNN-500K-CLTT-Ref          conv_dim 55          503,063 (+0.61%)
    #   3DCNN-500K-CLTT-Ref-T1       conv_dim 55, T1      520,631 (+4.13%; +3.49% vs its sibling)
    #   3DCNN-500K-CLTT-Ref-DVS6     conv_dim 55          504,791 (+0.96%)
    #   3DCNN-500K-CLTT-Ref-T1-DVS6  conv_dim 55, T1      521,495 (+4.30%)
    #   ViViT-500K-CLTT-Ref          embed_dim 120        509,312 (+1.86%)
    #   ViViT-500K-CLTT-Ref-T2       embed_dim 108, early 510,056 (+2.01%; +0.15% vs its sibling; = ViT-CLTT-Ref-500K's
    #                                                     encoder to the digit: a (2,16,16) tubelet IS a 6-channel patch)
    #   ViViT-500K-CLTT-Ref-DVS6     embed_dim 108        510,272 (+2.05%)
    #   ViViT-500K-CLTT-Ref-T2-DVS6  embed_dim 87, early  500,762 (+0.15%)
    "3DCNN-500K-CLTT-Ref":         dict(encoder="compact_3dcnn", cfg={**MODELS_S162_3DCNN_REF, "conv_dim": 55}, framestack=True, aux="cltt_ref", aux_weight=1.0),
    "3DCNN-500K-CLTT-Ref-T1":      dict(encoder="compact_3dcnn", cfg={**MODELS_S162_3DCNN_REF, "conv_dim": 55, "temporal_kernel_depth": 1}, framestack=True, aux="cltt_ref", aux_weight=1.0),
    "3DCNN-500K-CLTT-Ref-DVS6":    dict(encoder="compact_3dcnn", cfg={**MODELS_S162_3DCNN_REF, "conv_dim": 55, "channels_per_frame": 6}, framestack=True, pre=["dvs_polarity"], aux="cltt_ref", aux_weight=1.0),
    "3DCNN-500K-CLTT-Ref-T1-DVS6": dict(encoder="compact_3dcnn", cfg={**MODELS_S162_3DCNN_REF, "conv_dim": 55, "temporal_kernel_depth": 1, "channels_per_frame": 6}, framestack=True, pre=["dvs_polarity"], aux="cltt_ref", aux_weight=1.0),
    "ViViT-500K-CLTT-Ref":         dict(encoder="compact_vivit", cfg={**VIVIT_CFG, "embed_dim": 120}, framestack=True, aux="cltt_ref", aux_weight=1.0),
    "ViViT-500K-CLTT-Ref-T2":      dict(encoder="compact_vivit", cfg={**VIVIT_CFG, "embed_dim": 108, "temporal_mode": "early"}, framestack=True, aux="cltt_ref", aux_weight=1.0),
    "ViViT-500K-CLTT-Ref-DVS6":    dict(encoder="compact_vivit", cfg={**VIVIT_CFG, "embed_dim": 108, "channels_per_frame": 6}, framestack=True, pre=["dvs_polarity"], aux="cltt_ref", aux_weight=1.0),
    "ViViT-500K-CLTT-Ref-T2-DVS6": dict(encoder="compact_vivit", cfg={**VIVIT_CFG, "embed_dim": 87, "temporal_mode": "early", "channels_per_frame": 6}, framestack=True, pre=["dvs_polarity"], aux="cltt_ref", aux_weight=1.0),
    "GuessWhatMoves": dict(encoder="guess_what_moves", cfg={"trainable": True, "features_dim": 512, "conv_dim": 75, "num_frames": _FRAMESTACK_N}, framestack=True),  # ~698K

    # ── MOTION-LOSS ARMS (added 2026-08-28 under the owner's (encoder, aux loss)
    # framing). Every one declares framestack=True: EoO and GWM need a temporal
    # pair, and there is NO next_observations in the PPO sample tuple, so the pair
    # comes from the stacked channel axis or it does not exist. Both losses RAISE
    # on a non-framestacked observation rather than silently comparing a frame with
    # itself -- which would make the objective identically zero while the run
    # logged aux=eoo.
    #
    # ★ The LOSS is the variable, so each is crossed with more than one encoder.
    # nature_cnn with framestack sees 6 channels; its first conv grows by ~6K params,
    # which is inside the band the campaign already runs (0.89x-1.12x).
    # ⛔ THE CONTROL FOR THE CNN2F FAMILY, added 2026-08-28. Without it the only available
    # contrast is `CNN2F+EoO - CNN`, which differs in TWO things at once: the auxiliary loss AND
    # framestacking (CNN is single-frame). Any gap then credits the loss with what may be the
    # extra frame. This is CNN2F+EoO with the aux removed and NOTHING else changed, so
    # `CNN2F+EoO - CNN2F` isolates the loss. Uses only pieces already proven in this campaign.
    "CNN2F":          dict(encoder="nature_cnn",      cfg={"trainable": True, "features_dim": 512, "conv_dim": 75}, framestack=True),
    "CNN2F+EoO":      dict(encoder="nature_cnn",      cfg={"trainable": True, "features_dim": 512, "conv_dim": 75},                  framestack=True,  aux="eoo", aux_weight=1.0),
    "CNN2F+GWM":      dict(encoder="nature_cnn",      cfg={"trainable": True, "features_dim": 512, "conv_dim": 75},                  framestack=True,  aux="gwm", aux_weight=1.0),
    "3DCNN+EoO":      dict(encoder="compact_3dcnn",   cfg={"trainable": True, "features_dim": 512, "conv_dim": 77, "num_frames": _FRAMESTACK_N}, framestack=True,  aux="eoo", aux_weight=1.0),
    "3DCNN+GWM":      dict(encoder="compact_3dcnn",   cfg={"trainable": True, "features_dim": 512, "conv_dim": 77, "num_frames": _FRAMESTACK_N}, framestack=True,  aux="gwm", aux_weight=1.0),
    "GWM+EoO":        dict(encoder="guess_what_moves", cfg={"trainable": True, "features_dim": 512, "conv_dim": 75, "num_frames": _FRAMESTACK_N}, framestack=True,  aux="eoo", aux_weight=1.0),
    "GWM+GWM":        dict(encoder="guess_what_moves", cfg={"trainable": True, "features_dim": 512, "conv_dim": 75, "num_frames": _FRAMESTACK_N}, framestack=True,  aux="gwm", aux_weight=1.0),

    # Policy sees the last RGB frame; the stack supplies the aux-only video pair.
    # Objectness shapes the host encoder, so CNN is the single-frame control.
    # Combined budget exceeds ~700K at the real eye; see docs/dual_stream_aux.md.
    "CNN+EoO-Dual": dict(encoder="nature_cnn", cfg={"trainable": True, "features_dim": 512, "conv_dim": 75, "input_frames": 1}, framestack=True, aux="eoo_dual", aux_weight=1.0),
    "CNN+GWM-Dual": dict(encoder="nature_cnn", cfg={"trainable": True, "features_dim": 512, "conv_dim": 75, "input_frames": 1}, framestack=True, aux="gwm_dual", aux_weight=1.0),

    # ── THE FAITHFUL MoTok ARM. ⛔ NOT an (encoder, aux) arm and it cannot be made
    # into one. In Unity MoTok holds its OWN model and OWN AdamW and its mask
    # MULTIPLIES THE OBSERVATION (seg_wrappers.py:213) -- it hands the policy a
    # SEGMENTED IMAGE rather than shaping the policy's representation. Those are
    # different hypotheses, and the 8 chick-level Unity brains in
    # /data/zlaborde/_gwm_train_rA10_parsing_motok are evidence for THIS one.
    # ⚠ NO aux= KEY ON PURPOSE. Routing MoTok through the aux interface would train a
    # parallel network while the policy encoder received nothing -- a silent no-op
    # that would log aux=motok and score like a scientific negative.
    # ⚠ framestack=False: MoTok is SINGLE-FRAME (get_masks ignores frame_next), and
    # its 55.5%-of-params dorsal stream is untrained. That dead pathway is the
    # physical form of the owner's "MoTok still needs a loss to train its motion
    # pathway" -- it is the finding, not a gap to paper over.
    # ⛔ SCORE THIS ARM PERMUTATION-INVARIANTLY. Nothing in a recon+VQ objective binds
    # slot 1 to the object, so with 2 slots and a symmetric init WHICH SLOT LANDS ON
    # THE OBJECT IS A PER-SEED COIN FLIP. A metric assuming slot 1 measures the coin
    # flip and returns a plausible mean over noise.
    "MoTok-Seg":      dict(encoder="nature_cnn",      cfg={"trainable": True, "features_dim": 512, "conv_dim": 75},                  framestack=False, seg="motok_seg"),
    "MoTok-Seg2F":    dict(encoder="nature_cnn",      cfg={"trainable": True, "features_dim": 512, "conv_dim": 75},                  framestack=True,  seg="motok_seg"),
    # Separate perception optimizer; mask multiplies the observation, no aux.
    # The honest control is CNN2F, which sees the same two-frame stack.
    # ★ THE SLOT-COUNT SERIES. The imprinting scene has 2 regions (chamber + object)
    # but the PARSING TEST has 3 (chamber + two monitors), so a segmenter frozen on a
    # binary habit cannot represent the scene it is tested on. Motion also separates
    # more than 2 groups even during imprinting, since parallax moves near and far
    # surfaces at different rates. At K>2 the mask rule switches to suppressing only
    # the background slot -- keeping ONE slot could delete one of the two test
    # alternatives outright. Read on Novel Familiar and Both Unfamiliar.
    "CNN2F+GWM-Seg":    dict(encoder="nature_cnn", cfg={"trainable": True, "features_dim": 512, "conv_dim": 75}, framestack=True, seg="gwm_seg", seg_after=True, seg_queries=2),
    "CNN2F+GWM-Seg-Q3": dict(encoder="nature_cnn", cfg={"trainable": True, "features_dim": 512, "conv_dim": 75}, framestack=True, seg="gwm_seg", seg_after=True, seg_queries=3),
    "CNN2F+GWM-Seg-Q5": dict(encoder="nature_cnn", cfg={"trainable": True, "features_dim": 512, "conv_dim": 75}, framestack=True, seg="gwm_seg", seg_after=True, seg_queries=5),
    # U35 (owner 2026-10-05): GWM-Seg with K=4 regions merged to figure/ground by a spectral
    # normalized cut over the segmenter's own ventral-CNN features (gwm_spectral.py). `seg_flow`
    # is exported to NETT_GWM_FLOW: expert = ExpertBlockFlow; raft_scratch = RAFT-S, no checkpoint,
    # trained in the wrapper on an unsupervised photometric loss (raft_small.py); raft_pretrained =
    # FROZEN torchvision raft_large C_T_V2 as the flow target only (raft_pretrained.py) -- the owner's
    # scoped exception to the no-pretrained-weights rule, DECISIONS §73. ⛔ -RAFTPT is NOT a compliant
    # solution; it asks whether the approach works at all. -RAFTS stays buildable but is not placed.
    "CNN2F+GWM-Seg-K4-Spectral":         dict(encoder="nature_cnn", cfg={"trainable": True, "features_dim": 512, "conv_dim": 75}, framestack=True, seg="gwm_seg_spectral", seg_after=True, seg_queries=4, seg_flow="expert"),
    "CNN2F+GWM-Seg-K4-Spectral-RAFTPT": dict(encoder="nature_cnn", cfg={"trainable": True, "features_dim": 512, "conv_dim": 75}, framestack=True, seg="gwm_seg_spectral", seg_after=True, seg_queries=4, seg_flow="raft_pretrained"),
    "CNN2F+GWM-Seg-K4-Spectral-RAFTS":  dict(encoder="nature_cnn", cfg={"trainable": True, "features_dim": 512, "conv_dim": 75}, framestack=True, seg="gwm_seg_spectral", seg_after=True, seg_queries=4, seg_flow="raft_scratch"),
    # ⛔ ORACLE = A DIAGNOSTIC CONTROL, NEVER A CANDIDATE MODEL. Same policy, encoder, framestack and
    # seg position as CNN2F+GWM-Seg, but the mask is a fixed red-object colour rule (object AUC 0.983
    # on real test frames). It asks what a PERFECT segmenter buys: NF/BU above 0.5 => the bottleneck
    # is the segmenter; still a background chooser or at chance => it is downstream (FINDINGS §4dh.43).
    "CNN2F+ORACLE-RedSeg": dict(encoder="nature_cnn", cfg={"trainable": True, "features_dim": 512, "conv_dim": 75}, framestack=True, seg="oracle_seg", seg_after=True),
    # ⛔ DIAGNOSTIC CONTROL, NEVER A CANDIDATE. CNN2F+ORACLE-RedSeg with each red component scaled by
    # its global-shape (solidity) familiarity to the train-phase template (oracle_shape.py). Asks whether
    # a view-invariant familiarity code, handed to the policy as "familiar mass", turns the oracle's
    # geometry chooser (FINDINGS §4dh.43j) into a familiar-object chooser. Only the seg entry differs.
    "CNN2F+ORACLE-ShapeGate": dict(encoder="nature_cnn", cfg={"trainable": True, "features_dim": 512, "conv_dim": 75}, framestack=True, seg="oracle_shape", seg_after=True),
    # ── UNITY-RECIPE REPLICA (FINDINGS §4dh.44). The owner's Unity reference arm (rA10
    # motok_recon_10k) was effectively SB3 CnnPolicy on raw RGB: its MoTok mask is bounded to
    # [.39, .61], so the segmenter did nothing usable. This entry is that POLICY: SB3-legacy
    # NatureCNN (32-64-64 convs, NO pooling, full flatten) -> Linear(., 128), one frame, linear
    # head (NETT_HIDDEN_SIZES unset). The rest of the recipe is ENV, set by the row:
    #   NETT_LEARNING_RATE=7.5e-4 NETT_DIAG_LR_ANNEAL=linear   (SB3 progress_remaining * 7.5e-4)
    #   NETT_DIAG_ENT_START=0.15 NETT_ENTROPY=0                (entropy .15 -> 0 linear)
    #   NETT_ROLLOUTS=4000 NETT_MINIBATCHES=10                 (n_steps 4000, batch 400)
    #   NETT_EVAL_STOCHASTIC=0                                 (deterministic test)
    # Kept Isaac-side, stated: value standardisation ON (agent_factory: OFF broke learning
    # here), kl_threshold 0.5. At 128x80 the flatten is 64x6x12 = 4608 -> 128.
    "CNN-UnityRecipe": dict(encoder="nature_cnn", cfg={"trainable": True, "features_dim": 128, "conv_dim": 64, "spatial_pool": False}, framestack=False),
    # ── TEMPORAL-INPUT SCREEN (2026-09-27, researcher2). CNN-UnityRecipe's policy with framestack=True:
    # the current and previous frame, channel-stacked (6 channels), and NOTHING else changed -- no aux
    # loss, no segmenter. Unity's rA10 policy saw one frame; this asks whether two-frame motion, handed
    # to the recipe policy as input, moves NF. Only the first conv should grow: +8*8*3*32 = 6,144 weights
    # at _FRAMESTACK_N=2 (COMPUTED from the 8x8/32 first conv, not measured).
    # The framestack scrub on episode boundaries is exercised on CUDA done flags (test_wrappers.py).
    "CNN2F-UnityRecipe": dict(encoder="nature_cnn", cfg={"trainable": True, "features_dim": 128, "conv_dim": 64, "spatial_pool": False}, framestack=True),
    # ── ACUITY CURRICULUM (2026-09-28, researcher2; FINDINGS §4dh.44h.24). CNN-UnityRecipe's policy, one
    # frame, with the visual-acuity curriculum of rajankita/Visual_Acuity_Curriculum @ 79772b08b0 on the
    # policy frame during TRAINING only (test/record sharp): blur sigma [1/16, 1/32, 0] x width over stages
    # of 13/27/160 parts. +VAC = replay (the published method), +VACnoRep = monotone (its ablation),
    # +VACrev = VAC time-reversed (same exposure, reversed order). The final-stage-only control is plain
    # CNN-UnityRecipe. Nothing else changes: no aux loss, no segmenter. See body/wrappers/acuity.py.
    "CNN-UnityRecipe+VAC": dict(encoder="nature_cnn", cfg={"trainable": True, "features_dim": 128, "conv_dim": 64, "spatial_pool": False}, framestack=False, pre=("acuity_vac",)),
    "CNN-UnityRecipe+VACnoRep": dict(encoder="nature_cnn", cfg={"trainable": True, "features_dim": 128, "conv_dim": 64, "spatial_pool": False}, framestack=False, pre=("acuity_norep",)),
    "CNN-UnityRecipe+VACrev": dict(encoder="nature_cnn", cfg={"trainable": True, "features_dim": 128, "conv_dim": 64, "spatial_pool": False}, framestack=False, pre=("acuity_rev",)),
    # ── COLOUR vs BRIGHTNESS SCREEN (2026-09-28, researcher2; owner: "is this because of the texture
    # of the background or its color? A B&W vision filter ..."). CNN-UnityRecipe plus ONE innermost
    # wrapper and nothing else: +Gray hands the policy one BT.601 luminance channel (the first
    # conv is built with in_channels=1 from the space); +LumNorm standardises each frame's
    # brightness and contrast and keeps colour. No segmenter, so neither filter reshapes a mask's data.
    "CNN-UnityRecipe+Gray": dict(encoder="nature_cnn", cfg={"trainable": True, "features_dim": 128, "conv_dim": 64, "spatial_pool": False}, framestack=False, pre=("grayscale",)),
    "CNN-UnityRecipe+LumNorm": dict(encoder="nature_cnn", cfg={"trainable": True, "features_dim": 128, "conv_dim": 64, "spatial_pool": False}, framestack=False, pre=("lumnorm",)),
    # ── UNITY-RECIPE++ EYES (owner 2026-10-15, workspace DECISIONS §117). CNN-UnityRecipe's encoder with ONE
    # innermost wrapper and nothing else. +Fovea: crisp centre, small colour spot, slightly blurred BT.601
    # grey x3 surround (3 channels; sizes from NETT_FOVEA_*, required). +DVS: the 2-channel ON/OFF event
    # frame of dvs_polarity and nothing else, no framestack (in_channels=2 from the space). Run under
    # NETT_DECISION_LOOP=2 the agent sees only the last tick, i.e. the change between the loop's two
    # ticks (with NETT_VIDEO_FRAMES_PER_STEP=5: clip frames 0 and 5).
    "CNN-UnityRecipe+Fovea": dict(encoder="nature_cnn", cfg={"trainable": True, "features_dim": 128, "conv_dim": 64, "spatial_pool": False}, framestack=False, pre=("fovea",)),
    "CNN-UnityRecipe+DVS": dict(encoder="nature_cnn", cfg={"trainable": True, "features_dim": 128, "conv_dim": 64, "spatial_pool": False}, framestack=False, pre=("dvs_polarity",)),
    # ⛔ ORACLE = A DIAGNOSTIC CONTROL, NEVER A CANDIDATE MODEL (2026-09-29, researcher2; owner, DECISIONS §53.1).
    # CNN-UnityRecipe's policy, one frame, behind the fixed red-object mask of CNN2F+ORACLE-RedSeg, and
    # nothing else changed. The earlier oracle arms ran a 128x80/300 deg eye where the objects are 7 and
    # 4.5 px when the choice is made (FINDINGS §4dh.43j); at 448x280/150 deg they are ~27-37 x 41-49 px.
    # It asks what a PERFECT mask buys once the objects are resolvable: a familiar-object chooser under
    # both the fork-2 and ship-2 imprints puts the bottleneck at the background/boundary.
    "CNN-UnityRecipe+ORACLE-RedSeg": dict(encoder="nature_cnn", cfg={"trainable": True, "features_dim": 128, "conv_dim": 64, "spatial_pool": False}, framestack=False, seg="oracle_seg"),
    # ⚠ The "segmenter did nothing usable" reading above is WITHDRAWN (FINDINGS §4dh.44a): the owner's
    # plain-CNN Unity run never reached rA10's NF, so the bounded mask is not assumed inert. This is
    # the rA10 arm itself: CNN-UnityRecipe's policy behind MoTokSeg, one frame. The parity schedule is
    # ENV, set by the row: NETT_SEG_FG_SLOT=1 NETT_SEG_CADENCE=rollout NETT_SEG_TRAIN_ON=masked
    # NETT_SEG_QUANTIZE=floor (MoTokNet itself matches the reference weight-for-weight).
    "MoTok-Seg-UnityRecipe": dict(encoder="nature_cnn", cfg={"trainable": True, "features_dim": 128, "conv_dim": 64, "spatial_pool": False}, framestack=False, seg="motok_seg"),
    # ── SLOTS FROM MOTION (U35, owner 2026-10-05: "try out the slots-from-motion MoToK you suggested on
    # a card ... For slot attention ... https://arxiv.org/pdf/2006.15055"). MoTok-Seg-UnityRecipe in
    # EVERY field but the segmenter; the row env is the MoTok row's. Same policy, one frame, mask
    # multiplies the observation, no aux. The segmenters keep their own previous frame (motion_seg.py).
    #   MoTokFlow: MoTokNet unchanged + NETT_SEG_MOTION_WEIGHT x GWM flow-reconstruction loss on its
    #              own masks vs expert block flow prev->curr. Read against MoTok-Seg-UnityRecipe.
    #   SA:        Locatello 2020 Slot Attention AE from scratch, reconstruction only (the control).
    #   SAFlow:    SA + the same motion term on the decoder alphas. Read against SA.
    # ⛔ Masks are chosen per frame by area for SA/SAFlow (slot indices carry no identity); score
    # any slot-level readout permutation-invariantly.
    "MoTokFlow-Seg-UnityRecipe": dict(encoder="nature_cnn", cfg={"trainable": True, "features_dim": 128, "conv_dim": 64, "spatial_pool": False}, framestack=False, seg="motokflow_seg"),
    "SA-Seg-UnityRecipe": dict(encoder="nature_cnn", cfg={"trainable": True, "features_dim": 128, "conv_dim": 64, "spatial_pool": False}, framestack=False, seg="sa_seg"),
    "SAFlow-Seg-UnityRecipe": dict(encoder="nature_cnn", cfg={"trainable": True, "features_dim": 128, "conv_dim": 64, "spatial_pool": False}, framestack=False, seg="saflow_seg"),

    # ── THE 14-CONDITION WAVE (2026-09-15). Both entries hold the encoder at nature_cnn
    # and framestack=True so every arm in that wave differs from `CNN2F` in the AUX LOSS
    # ALONE. The gradient-routing arm is NOT a separate model: NETT_DECOUPLE_ENCODER is an
    # environment flag on these same entries, so "standard" and "decoupled" are byte-identical
    # architectures and the contrast cannot be confounded with a construction difference.
    #
    # ⛔ CNN2F+CLTT-Ref IS THE FIRST CLTT ARM ON A CNN TRUNK. Every existing CLTT entry rides
    # compact_vit or simclr_cltt, so `cltt_ref - CNN2F` did not exist and the family could
    # only ever be compared across a trunk change. cltt_ref's views are the CURRENT RGB frame
    # repeated across the stack slots (cltt_views.current_frame_stack), which is benign for a
    # 2-D CNN over the channel stack and would be degenerate for a motion encoder -- nature_cnn
    # is the former, so this pairing is sound where 3DCNN+CLTT would not be.
    "CNN2F+CLTT-Ref":  dict(encoder="nature_cnn", cfg={"trainable": True, "features_dim": 512, "conv_dim": 75}, framestack=True, aux="cltt_ref", aux_weight=1.0),
    # DECISIONS §135 (owner, confirmed 2026-10-17): CNN2F+CLTT-Ref plus 1/2/3 extra 3x3 conv layers at width 75 after conv3.
    "CNN2F+CLTT-Ref-X1": dict(encoder="nature_cnn", cfg={"trainable": True, "features_dim": 512, "conv_dim": 75, "extra_convs": 1}, framestack=True, aux="cltt_ref", aux_weight=1.0),
    "CNN2F+CLTT-Ref-X2": dict(encoder="nature_cnn", cfg={"trainable": True, "features_dim": 512, "conv_dim": 75, "extra_convs": 2}, framestack=True, aux="cltt_ref", aux_weight=1.0),
    "CNN2F+CLTT-Ref-X3": dict(encoder="nature_cnn", cfg={"trainable": True, "features_dim": 512, "conv_dim": 75, "extra_convs": 3}, framestack=True, aux="cltt_ref", aux_weight=1.0),
    # DECISIONS §138 (owner, confirmed 2026-10-17): CNN2F+CLTT-Ref plus 1/2/3/4 Linear 512->512 + ReLU after the projection.
    "CNN2F+CLTT-Ref-M1": dict(encoder="nature_cnn", cfg={"trainable": True, "features_dim": 512, "conv_dim": 75, "extra_mlp": 1}, framestack=True, aux="cltt_ref", aux_weight=1.0),
    "CNN2F+CLTT-Ref-M2": dict(encoder="nature_cnn", cfg={"trainable": True, "features_dim": 512, "conv_dim": 75, "extra_mlp": 2}, framestack=True, aux="cltt_ref", aux_weight=1.0),
    "CNN2F+CLTT-Ref-M3": dict(encoder="nature_cnn", cfg={"trainable": True, "features_dim": 512, "conv_dim": 75, "extra_mlp": 3}, framestack=True, aux="cltt_ref", aux_weight=1.0),
    "CNN2F+CLTT-Ref-M4": dict(encoder="nature_cnn", cfg={"trainable": True, "features_dim": 512, "conv_dim": 75, "extra_mlp": 4}, framestack=True, aux="cltt_ref", aux_weight=1.0),
    # DECISIONS §142 (owner, confirmed 2026-10-17): the same line extended to 5/6/7/8 extra Linear 512->512 + ReLU.
    "CNN2F+CLTT-Ref-M5": dict(encoder="nature_cnn", cfg={"trainable": True, "features_dim": 512, "conv_dim": 75, "extra_mlp": 5}, framestack=True, aux="cltt_ref", aux_weight=1.0),
    "CNN2F+CLTT-Ref-M6": dict(encoder="nature_cnn", cfg={"trainable": True, "features_dim": 512, "conv_dim": 75, "extra_mlp": 6}, framestack=True, aux="cltt_ref", aux_weight=1.0),
    "CNN2F+CLTT-Ref-M7": dict(encoder="nature_cnn", cfg={"trainable": True, "features_dim": 512, "conv_dim": 75, "extra_mlp": 7}, framestack=True, aux="cltt_ref", aux_weight=1.0),
    "CNN2F+CLTT-Ref-M8": dict(encoder="nature_cnn", cfg={"trainable": True, "features_dim": 512, "conv_dim": 75, "extra_mlp": 8}, framestack=True, aux="cltt_ref", aux_weight=1.0),
    # ⚠ ~803K with the SlotContrast head on nature_cnn (trunk 666,272 + 137,025), against a
    # ~700K SOFT budget, and the EMA target doubles trunk ACTIVATION memory on top. Declared
    # here rather than discovered at launch: this arm is the wave's memory outlier and the
    # reason the memory probe exists.
    # Luminance-standardised control. `pre` puts lumnorm INNERMOST -- before framestack --
    # so the policy stacks standardised frames rather than standardising a stack.
    "CNN2F+LumNorm":   dict(encoder="nature_cnn", cfg={"trainable": True, "features_dim": 512, "conv_dim": 75}, framestack=True, pre=("lumnorm",)),
    "CNN2F+SlotContrast": dict(encoder="nature_cnn", cfg={"trainable": True, "features_dim": 512, "conv_dim": 75}, framestack=True, aux="slot_contrast", aux_weight=1.0),

    # ── ViT-CLTT-Ref SIZE LADDER (owner, workspace DECISIONS §82, 2026-10-09: "test the effect of
    # parameter count on the various test conditions of binding for 3DCNN and ViT-CLTT"). Each rung
    # is "ViT-CLTT-Ref" with embed_dim moved and NOTHING else (asserted below). Counts are ENCODER /
    # AGENT; the cltt_ref projection head is built on features_dim (512), so it adds a constant
    # 329,216 at every rung. Base "ViT-CLTT-Ref" = enc 804,320.
    "ViT-CLTT-Ref-250K": dict(encoder="compact_vit", cfg=dict(VIT_250K_CFG), framestack=True, aux="cltt_ref", aux_weight=1.0),  # enc 256,056 / agent 257,597
    "ViT-CLTT-Ref-500K": dict(encoder="compact_vit", cfg=dict(VIT_500K_CFG), framestack=True, aux="cltt_ref", aux_weight=1.0),  # enc 510,056 / agent 511,597
    "ViT-CLTT-Ref-1M":   dict(encoder="compact_vit", cfg=dict(VIT_1M_CFG),   framestack=True, aux="cltt_ref", aux_weight=1.0),  # enc 994,680 / agent 996,221
    "ViT-CLTT-Ref-2M":   dict(encoder="compact_vit", cfg=dict(VIT_2M_CFG),   framestack=True, aux="cltt_ref", aux_weight=1.0),  # enc 2,117,632 / agent 2,119,173
    # Patch-14 labels for the 448x280 eye (DECISIONS §124; VIT_*_P14/5M/50M/BASE_CFG above). Not rungs of the §82
    # ladder above (patch 16, 128x80): 5M/50M/Base also move depth/heads/MLP. They refuse 128x80 (80 % 14 != 0).
    "ViT-CLTT-Ref-500K-P14": dict(encoder="compact_vit", cfg=dict(VIT_500K_P14_CFG), framestack=True, aux="cltt_ref", aux_weight=1.0),  # enc 506,160 / agent 507,701 @ 448x280
    "ViT-CLTT-Ref-5M":       dict(encoder="compact_vit", cfg=dict(VIT_5M_CFG),       framestack=True, aux="cltt_ref", aux_weight=1.0),  # enc 4,952,441 / agent 4,953,982 @ 448x280
    "ViT-CLTT-Ref-50M":      dict(encoder="compact_vit", cfg=dict(VIT_50M_CFG),      framestack=True, aux="cltt_ref", aux_weight=1.0),  # enc 49,209,920 / agent 49,211,461 @ 448x280
    # The paper's ViT-Base trunk (owner 2026-10-15) at patch 14 (§124): depth/width/heads/MLP moved together, not a rung.
    "ViT-CLTT-Ref-Base":     dict(encoder="compact_vit", cfg=dict(VIT_BASE_CFG),     framestack=True, aux="cltt_ref", aux_weight=1.0),  # enc 86,846,720 / agent 86,848,261 @ 448x280
    # Patch-14 ViT + DVS (DECISIONS §128; VIT_*_DVS_CFG above): the twin plus pre=["dvs_polarity"] (innermost, before
    # framestack), width re-sized for 4 input channels. ⛔ Rows set NETT_AUX_CLTT_CHANNELS_PER_FRAME=2 (see ViT-CLTT-Ref-DVS).
    "ViT-CLTT-Ref-500K-P14-DVS": dict(encoder="compact_vit", cfg=dict(VIT_500K_P14_DVS_CFG), framestack=True, pre=["dvs_polarity"], aux="cltt_ref", aux_weight=1.0),  # enc 493,640 / agent 495,181 @ 448x280
    "ViT-CLTT-Ref-5M-DVS":       dict(encoder="compact_vit", cfg=dict(VIT_5M_DVS_CFG),       framestack=True, pre=["dvs_polarity"], aux="cltt_ref", aux_weight=1.0),  # enc 4,883,057 / agent 4,884,598 @ 448x280
    # Patch-28 labels (DECISIONS §133; VIT_*_P28*_CFG above): the patch-14 label with patch_size 28, nothing else moved.
    # Counts no longer match the size in the name (patch embed x4, pos_embed /4). ⛔ -DVS rows set NETT_AUX_CLTT_CHANNELS_PER_FRAME=2.
    "ViT-CLTT-Ref-500K-P28":     dict(encoder="compact_vit", cfg=dict(VIT_500K_P28_CFG),     framestack=True, aux="cltt_ref", aux_weight=1.0),  # enc 823,152 / agent 824,693 @ 448x280
    "ViT-CLTT-Ref-5M-P28":       dict(encoder="compact_vit", cfg=dict(VIT_5M_P28_CFG),       framestack=True, aux="cltt_ref", aux_weight=1.0),  # enc 5,491,937 / agent 5,493,478 @ 448x280
    "ViT-CLTT-Ref-50M-P28":      dict(encoder="compact_vit", cfg=dict(VIT_50M_P28_CFG),      framestack=True, aux="cltt_ref", aux_weight=1.0),  # enc 50,965,568 / agent 50,967,109 @ 448x280
    "ViT-CLTT-Ref-Base-P28":     dict(encoder="compact_vit", cfg=dict(VIT_BASE_P28_CFG),     framestack=True, aux="cltt_ref", aux_weight=1.0),  # enc 89,187,584 / agent 89,189,125 @ 448x280
    "ViT-CLTT-Ref-500K-P28-DVS": dict(encoder="compact_vit", cfg=dict(VIT_500K_P28_DVS_CFG), framestack=True, pre=["dvs_polarity"], aux="cltt_ref", aux_weight=1.0),  # enc 695,816 / agent 697,357 @ 448x280
    "ViT-CLTT-Ref-5M-P28-DVS":   dict(encoder="compact_vit", cfg=dict(VIT_5M_P28_DVS_CFG),   framestack=True, pre=["dvs_polarity"], aux="cltt_ref", aux_weight=1.0),  # enc 5,214,401 / agent 5,215,942 @ 448x280
    # ══════════════════════════════════════════════════════════════════════════════════════════
    # XSP -- CROSS-STREAM PREDICTIVE LEARNING (owner 2026-10-09; experiment = PARSING; standard
    # MLP-head PPO; aligned with the paper's Methods and the owner's figure the same day). ONE
    # shared conv trunk z = phi_e(x) applied to every frame (siamese). VENTRAL: the current frame
    # only, m_t = sigmoid(phi_v(z_t)), i.e. the Methods' two-way softmax v_t = [m_t, 1 - m_t]
    # (sigmoid(l) = softmax([l, 0])_0). DORSAL: d_t = phi_d(z_{t-T+1}, .., z_t), oldest .. newest,
    # T = NETT_FRAMESTACK_N >= 2 (T=2 is the Methods' "successive feature maps"; T=3 the figure's
    # stack). PREDICTOR (Methods): x^_{t+1} = g(x_t, v_t (.) d_t) = g(x_t, [m_t*d_t, (1-m_t)*d_t]);
    # ONE loss, ||x^ - x_{t+1}||^2. The policy reads the ventral output (owner ruling "option (b)"):
    # pool(z_t * m_t) -> 512, from x_t alone. ⚠ Under the default combine nothing in the loss
    # decides which side of m is the object; NETT_XSP_POLICY_INPUT=both reads either side.
    # Encoder: brain/encoders/xsp.py; aux: brain/aux/xsp_aux.py.
    # ⚠ ONE LABEL, A CONFIG SEARCH OVER KNOBS (owner: "find an implementation/config that works on
    # parsing"). Unset knob == default, so the bare label IS the default config:
    #   NETT_XSP_POLICY_INPUT gated|map|both (encoder cfg, resolved above)
    #   NETT_XSP_COMBINE      outer|fg    NETT_XSP_ACTION none|film   (first value = default)
    #   NETT_XSP_G_MAP        0|1 (0 = Methods: g reads x_t and v_t (.) d_t only; 1 = g also reads m_t)
    #   NETT_XSP_DOWNSAMPLE   1|2|4|8 (4) NETT_XSP_HIDDEN >0 (64)
    #   NETT_XSP_BATCH        >=2 (64)    NETT_XSP_TRANSIT_FRAC [0,1] (0.5)
    #   NETT_AUX_WEIGHT_OVERRIDE (the existing aux-weight override; spec weight 1.0)
    #   NETT_FRAMESTACK_N     the stack depth T (global, default 2; the dorsal input widens with it)
    # A NETT_XSP_* knob on any other label is REFUSED in main() (nothing else reads it).
    # Sizes at the 128x80 eye, default knobs (tests/test_xsp.py pins them):
    #   T=2: encoder 852,020 (trunk 82,283 + ventral 30,913 + dorsal 123,912 + readout 614,912)
    #   T=3: encoder 895,220 (dorsal 167,112; everything else unchanged)
    # trunk+ventral+readout, the part the policy reads, is 728,108 at any T vs "CNN"'s 773,995
    # single-frame encoder. Decoder (aux head) 78,403 at the default (outer, G_MAP=0); +64 with
    # NETT_XSP_G_MAP=1; -512 under NETT_XSP_COMBINE=fg; independent of T. The 256x160 eye builds
    # the same counts (pooled readout).
    "XSP": dict(encoder="xsp", cfg=dict(XSP_CFG), framestack=True, aux="xsp", aux_weight=1.0),
    # ══════════════════════════════════════════════════════════════════════════════════════════
    # XSP2 -- owner spec, workspace DECISIONS §87 (2026-10-10), with its spec changes 1-3. Same
    # figure as XSP (siamese padded NatureCNN trunk phi_e; ventral m_t = sigmoid(phi_v(z_t)); dorsal
    # d_t = phi_d(z_{t-1}, z_t), here a Conv3d over the 2-frame stack + 2 Conv2d, linear 2-channel
    # pixel-unit flow) with three owner rulings that make it a different model:
    #   * the POLICY READS THE MAP: flatten(m_t), 10x16 = 160, DETACHED -> the standard MLP. No
    #     readout; no RL gradient reaches phi_e/phi_v/phi_d.
    #   * the streams are trained ONLY by next-frame prediction, with the aux's OWN Adam (lr = PPO's
    #     current lr x NETT_XSP2_LR_SCALE), excluded from PPO's optimizer, no grad clipping.
    #   * predictor at the full 80x128 eye on c_t = up8(m_t * d_t): NETT_XSP2_PREDICTOR=warp (default:
    #     gather-based bilinear backward warp of x_t by c_t + a 3-layer conv refiner) | conv (4-layer
    #     conv on cat(c_t, x_t)); loss = SUM of squares against the newest frame of obs_{t+1}.
    #   * init: Kaiming trunk, PyTorch-default streams/predictor; exempt from the fleet's orthogonal
    #     init (encoder_owns_init). The policy/value MLP keeps the fleet's init.
    # Knobs (aux side; first value = default): NETT_XSP2_PREDICTOR warp|conv, NETT_XSP2_REFINE_HIDDEN
    # >0 (32, warp only), NETT_XSP2_HIDDEN >0 (64, conv only), NETT_XSP2_BATCH >=4 (64),
    # NETT_XSP2_LR_SCALE >0 (1.0). A NETT_XSP2_* knob on any other label is REFUSED in main().
    # NETT_XSP2_SURPRISE >0 (unset = off; DECISIONS §105/§106): the figure map ALSO learns where the predictor
    # fails, BCE(m, per-frame-max-normalised per-cell prediction error, detached), scaled to e's summed units.
    # Sizes at the 128x80 eye (tests/test_xsp2.py pins them): encoder 166,510 = trunk 82,283 +
    # ventral 31,169 + dorsal 53,058, all aux-trained; predictor 12,451 (warp, R=32) | 78,531 (conv,
    # H=64). Policy input 160 (no readout).
    "XSP2": dict(encoder="xsp2", cfg=dict(XSP2_CFG), framestack=True, aux="xsp2", aux_weight=1.0),
    # ⭐ ViT-SlotRecon (owner, workspace DECISIONS §162, item 4 as the owner changed it: "the encoder [should]
    # receive frame t and the loss calculated against frame t+1 ... similar to ... the XSP2 loss"). Built on the
    # XSP2 machinery (brain/aux/slot_recon_aux.py):
    #   * encoder: VIT_CFG's CompactViT trunk on the NEWEST frame of obs = [x_(t-1), x_t] -> 40 tokens ->
    #     LayerNorm + MLP 144->64->64 -> Slot Attention, 3 slots x 64, 3 iterations. Policy input = the 192
    #     flattened slots of x_t, under no_grad (detached by construction) with the FIXED slot noise.
    #   * aux slot_recon ONLY (no CLTT): a spatial-broadcast decoder (RGB + alpha per slot, softmax over slots)
    #     predicts x_(t+1), the NEWEST frame of obs_(t+1), from the slots of x_t; e = SUM of squares. Windows
    #     from rollout memory (xsp2's slab draw; none crosses a done). Every encoder parameter is removed from
    #     PPO's optimizer; the term's own Adam (PPO's current lr x NETT_SLOTRECON_LR_SCALE, no clip) steps once
    #     per PPO minibatch and returns a detached zero. Refuses an unshared encoder and aux_weight != 1.
    # Knobs (aux side): NETT_SLOTRECON_BATCH >=4 (64), NETT_SLOTRECON_LR_SCALE >0 (1.0); REFUSED on other labels.
    # Sizes at the 128x80 eye (tests/test_vit_slot_recon.py pins them): encoder 687,552 = ViT trunk 619,488 +
    # slot MLP 13,728 + Slot Attention 54,336; decoder (aux-side, not in the policy) 514,948. Policy input 192.
    # Experiment: viewinvariance.
    "ViT-SlotRecon": dict(encoder="vit_slot_recon", cfg=dict(VIT_SLOT_RECON_CFG), framestack=True, aux="slot_recon",
                          aux_weight=1.0),
    # XSP2 with a 20x32 figure map (owner, workspace DECISIONS §104): trunk stride 4 via phi_e's first
    # conv (stride 2, padding 3); policy input 640; c_t upsampled x4. Same aux, knobs and parameters.
    "XSP2-MAP20x32": dict(encoder="xsp2", cfg=dict(XSP2_MAP20x32_CFG), framestack=True, aux="xsp2",
                          aux_weight=1.0),
    # XSP2 + what-under-the-figure (owner, workspace DECISIONS §105/§106): policy input 235 = the 160-cell map
    # + a 75-channel figure-attention pool of z_t (parameter-free, detached). Same aux, knobs and parameters.
    "XSP2-WHAT": dict(encoder="xsp2", cfg=dict(XSP2_WHAT_CFG), framestack=True, aux="xsp2", aux_weight=1.0),
    "XSP2-WHAT-S4": dict(encoder="xsp2", cfg=dict(XSP2_WHAT_S4_CFG), framestack=True, aux="xsp2", aux_weight=1.0),
    "XSP2-WHAT-S2": dict(encoder="xsp2", cfg=dict(XSP2_WHAT_S2_CFG), framestack=True, aux="xsp2", aux_weight=1.0),
    # Map-only resolution ladder + the decision loop's 3-frame window (owner, workspace DECISIONS §112/§114).
    "XSP2-MAP40x64": dict(encoder="xsp2", cfg=dict(XSP2_MAP40x64_CFG), framestack=True, aux="xsp2", aux_weight=1.0),
    "XSP2-MAP20x32-F3": dict(encoder="xsp2", cfg=dict(XSP2_MAP20x32_F3_CFG), framestack=True, aux="xsp2",
                             aux_weight=1.0),
    "XSP2-MAP40x64-F3": dict(encoder="xsp2", cfg=dict(XSP2_MAP40x64_F3_CFG), framestack=True, aux="xsp2",
                             aux_weight=1.0),
    # L738's XSP2 at the Unity-recipe++ 448x280 eye (owner, workspace DECISIONS §117).
    "XSP2-MAP35x56": dict(encoder="xsp2", cfg=dict(XSP2_MAP35x56_CFG), framestack=True, aux="xsp2", aux_weight=1.0),
    "XSP2-MAP70x112": dict(encoder="xsp2", cfg=dict(XSP2_MAP70x112_CFG), framestack=True, aux="xsp2", aux_weight=1.0),
    "XSP2-MAP140x224": dict(encoder="xsp2", cfg=dict(XSP2_MAP140x224_CFG), framestack=True, aux="xsp2", aux_weight=1.0),
    # ══════════════════════════════════════════════════════════════════════════════════════════
    # MATCHED BASELINE -- owner spec, workspace DECISIONS §92 (2026-10-12): six encoders that differ
    # ONLY in the token mixer (Conv2d / attention / Conv3d) and how many frames it sees (1 / 2 per
    # frame / 2 jointly). encoders/matched.py; spec copied verbatim to
    # docs/specs/matched_architectures_owner_2026-10-12.md. EYE 256x160 ONLY (the encoder refuses any
    # other: NETT_EYE_RES=256x160). Two-frame labels need NETT_FRAMESTACK_N 2 (strict check).
    # "M-" because CNN / ViT / CNN2F / ViT2F / 3DCNN / ViViT are already registered, different models.
    # ENCODER params (tests/test_matched_encoders.py pins them):
    #   M-CNN 644,640  M-ViT 507,264  M-CNN2F 634,336  M-ViT2F 496,960  M-3DCNN 1,132,192  M-ViViT 497,152
    # ⚠ M-3DCNN is 2.3x M-ViViT by the spec's own Conv3d mixer; a capacity confound, reported.
    # M-3DCNN-G6 510,112: the owner's COMPACT 3DCNN (DECISIONS §92 answer 2), groups=6 in the three
    # backbone Conv3d mixers and nothing else. Both 3DCNN flavours run (7 models, 14 arms).
    # "-CLTT-Ref" adds aux="cltt_ref" and NOTHING else. The DETACHED arm is that label with
    # NETT_DECOUPLE_ENCODER=1 in the row env (the 14-condition-wave rule above: standard and
    # decoupled are byte-identical architectures). ⚠ cltt_ref's views repeat the CURRENT frame
    # across T slots (cltt_views.current_frame_stack), so the two-frame encoders' aux sees no motion.
    # Single-frame labels run framestack=False: cltt_ref takes t, t+1, t+2 from the rollout, not
    # from a stack.
    "M-CNN":            dict(encoder="matched", cfg={"trainable": True, "features_dim": 128, "variant": "cnn"}, framestack=False, head=dict(MATCHED_HEAD)),
    "M-ViT":            dict(encoder="matched", cfg={"trainable": True, "features_dim": 128, "variant": "vit"}, framestack=False, head=dict(MATCHED_HEAD)),
    "M-CNN2F":          dict(encoder="matched", cfg={"trainable": True, "features_dim": 128, "variant": "cnn2f"}, framestack=True, head=dict(MATCHED_HEAD)),
    "M-ViT2F":          dict(encoder="matched", cfg={"trainable": True, "features_dim": 128, "variant": "vit2f"}, framestack=True, head=dict(MATCHED_HEAD)),
    "M-3DCNN":          dict(encoder="matched", cfg={"trainable": True, "features_dim": 128, "variant": "3dcnn"}, framestack=True, head=dict(MATCHED_HEAD)),
    "M-ViViT":          dict(encoder="matched", cfg={"trainable": True, "features_dim": 128, "variant": "vivit"}, framestack=True, head=dict(MATCHED_HEAD)),
    "M-3DCNN-G6":       dict(encoder="matched", cfg={"trainable": True, "features_dim": 128, "variant": "3dcnn_g6"}, framestack=True, head=dict(MATCHED_HEAD)),
    "M-CNN-CLTT-Ref":   dict(encoder="matched", cfg={"trainable": True, "features_dim": 128, "variant": "cnn"}, framestack=False, head=dict(MATCHED_HEAD), aux="cltt_ref", aux_weight=1.0),
    "M-ViT-CLTT-Ref":   dict(encoder="matched", cfg={"trainable": True, "features_dim": 128, "variant": "vit"}, framestack=False, head=dict(MATCHED_HEAD), aux="cltt_ref", aux_weight=1.0),
    "M-CNN2F-CLTT-Ref": dict(encoder="matched", cfg={"trainable": True, "features_dim": 128, "variant": "cnn2f"}, framestack=True, head=dict(MATCHED_HEAD), aux="cltt_ref", aux_weight=1.0),
    "M-ViT2F-CLTT-Ref": dict(encoder="matched", cfg={"trainable": True, "features_dim": 128, "variant": "vit2f"}, framestack=True, head=dict(MATCHED_HEAD), aux="cltt_ref", aux_weight=1.0),
    "M-3DCNN-CLTT-Ref": dict(encoder="matched", cfg={"trainable": True, "features_dim": 128, "variant": "3dcnn"}, framestack=True, head=dict(MATCHED_HEAD), aux="cltt_ref", aux_weight=1.0),
    "M-ViViT-CLTT-Ref": dict(encoder="matched", cfg={"trainable": True, "features_dim": 128, "variant": "vivit"}, framestack=True, head=dict(MATCHED_HEAD), aux="cltt_ref", aux_weight=1.0),
    "M-3DCNN-G6-CLTT-Ref": dict(encoder="matched", cfg={"trainable": True, "features_dim": 128, "variant": "3dcnn_g6"}, framestack=True, head=dict(MATCHED_HEAD), aux="cltt_ref", aux_weight=1.0),
    # ── I-JEPA / V-JEPA (owner 2026-10-15). Default head, like CNN-UnityRecipe. Cfgs above (IJEPA_CFG / VJEPA_CFG).
    "I-JEPA": dict(encoder="jepa", cfg=IJEPA_CFG, framestack=False, aux="ijepa", aux_weight=1.0),
    "V-JEPA": dict(encoder="jepa", cfg=VJEPA_CFG, framestack=True, aux="vjepa", aux_weight=1.0),
    "I-JEPA-13M": dict(encoder="jepa", cfg=IJEPA13M_CFG, framestack=False, aux="ijepa", aux_weight=1.0),
    "V-JEPA-13M": dict(encoder="jepa", cfg=VJEPA13M_CFG, framestack=True, aux="vjepa", aux_weight=1.0),
    # ══════════════════════════════════════════════════════════════════════════════════════════
    # STP-E -- the presenter's ego-STP, approved for parsing at eye 448x280 (workspace DECISIONS §170). The
    # policy reads [residual x_t - xhat_t, x_t] on a fixed az/el grid, where xhat_t is x_{t-1} warped by the
    # pose change between the two frames (encoders/stp_e.py). The predictor is trained ONLY by its own Adam
    # (aux "stp", brain/aux/stp_aux.py: Charbonnier, never across a reset); no RL gradient reaches it.
    # The pose change rides in one extra image row per frame (body/wrappers/stp_pose.py), so the wrapper is
    # `pre` (innermost) and these are the only labels that declare it. Default head, like CNN2F.
    #   STP-E         EXECUTED pose change (motor pose after physics), body frame of the previous pose
    #   STP-E-NoWarp  the same model, warps forced to the identity: the residual is the plain frame difference
    #   STP-E-Cmd     the COMMANDED [turn, move] in the same physical units (lat = 0)
    # ENCODER params at 448x280 / FOV 150: 628,629 each (predictor 201,085 + policy CNN 427,544).
    "STP-E":        dict(encoder="stp_e", cfg=dict(STP_E_CFG), framestack=True, pre=("stp_pose_exec",), aux="stp", aux_weight=1.0),
    "STP-E-NoWarp": dict(encoder="stp_e", cfg=dict(STP_E_NOWARP_CFG), framestack=True, pre=("stp_pose_exec",), aux="stp", aux_weight=1.0),
    "STP-E-Cmd":    dict(encoder="stp_e", cfg=dict(STP_E_CFG), framestack=True, pre=("stp_pose_cmd",), aux="stp", aux_weight=1.0),
    # The size-matched plain-CNN control: "CNN2F" with features_dim moved 512 -> 553, NOTHING else, so the encoder
    # is 628,155 at 448x280 (STP-E 628,629; CNN2F itself is 588,139 there, 6.4% short). 128x80: 835,530.
    "CNN2F-630K":   dict(encoder="nature_cnn", cfg={"trainable": True, "features_dim": 553, "conv_dim": 75}, framestack=True),
}

# ⛔ `_3DCNN_BASE_CFG` above is a SECOND COPY of "3DCNN"'s cfg literal, and a second copy is a
# drift hazard wearing a convenience's clothes: edit one, and the capacity ladder quietly stops
# being one-factor while every comment still says it is. This fails the IMPORT -- on every arm,
# before a card is touched -- the moment the two disagree. A comment asserting they match is not
# a check; this is.
assert MODELS["3DCNN"]["cfg"] == _3DCNN_BASE_CFG, (
    "capacity ladder is no longer one-factor: 3DCNN's cfg and _3DCNN_BASE_CFG have drifted.\n"
    f"  MODELS['3DCNN']['cfg'] = {MODELS['3DCNN']['cfg']}\n"
    f"  _3DCNN_BASE_CFG        = {_3DCNN_BASE_CFG}")
# ⛔ EACH RUNG DECLARES THE ONE AXIS IT IS ALLOWED TO MOVE, and the assertion is per-rung
# rather than a single shared set. A shared set would let a HEAD rung silently acquire a CONV
# key (or the reverse) and still pass -- which is the whole point of the 2x2 gone.
_RUNG_AXIS = {
    "3DCNN-250K":    ({"conv_dim"},            CNN3D_LOW_CFG),
    "3DCNN-2M":      ({"conv_dim"},            CNN3D_HIGH_CFG),
    "3DCNN-2M-conv": ({"stem_dim", "mid_dim"}, CNN3D_CONV2M_CFG),
    # small-3DCNN ladder (§89): each declares exactly the axes it moves
    "3DCNN-W12":     ({"conv_dim"},                                         CNN3D_W12_CFG),
    "3DCNN-N77":     ({"stem_dim", "mid_dim"},                              CNN3D_N77_CFG),
    "3DCNN-N12":     ({"stem_dim", "mid_dim", "conv_dim"},                  CNN3D_N12_CFG),
    "3DCNN-K16N77":  ({"stem_dim", "mid_dim", "stem_kernel_hw"},            CNN3D_K16N77_CFG),
    "3DCNN-K16N26":  ({"stem_dim", "mid_dim", "stem_kernel_hw", "conv_dim"}, CNN3D_K16N26_CFG),
    "3DCNN-K16N12":  ({"stem_dim", "mid_dim", "stem_kernel_hw", "conv_dim"}, CNN3D_K16N12_CFG),
}
for _lbl, (_axis, _cfg) in _RUNG_AXIS.items():
    _diff = {k for k in set(_cfg) | set(_3DCNN_BASE_CFG)
             if _cfg.get(k) != _3DCNN_BASE_CFG.get(k)}
    assert _diff == _axis, (
        f"{_lbl} differs from the 3DCNN base in {sorted(_diff)}, not in {sorted(_axis)} alone -- "
        "the capacity rung would confound width with whatever else changed.")
    assert MODELS[_lbl]["cfg"] == _cfg, (
        f"MODELS[{_lbl!r}] does not carry the cfg its rung declares -- the label and the\n"
        "  arithmetic in the comment above would describe different models.")
# ⛔ A CONV RUNG MUST NOT MOVE THE HEAD. flatten = conv_dim*16, so an equal conv_dim is an
# equal head; asserted rather than trusted, because it is the claim the 2x2 rests on.
assert CNN3D_CONV2M_CFG["conv_dim"] == _3DCNN_BASE_CFG["conv_dim"], (
    "3DCNN-2M-conv moved conv_dim, so its head is NOT byte-identical to BASE and it is no "
    "longer a matched-parameter placement contrast.")
del _lbl, _axis, _cfg, _diff
# ⛔ U35 ROWS ARE ONE FACTOR OFF THEIR BASES. Asserted at import, like the ladder above.
assert MODELS["3DCNN-NextFrame"]["cfg"] == MODELS["3DCNN"]["cfg"]
for _lbl in ("ViT-CLTT-Ref-DropAll", "ViT-CLTT-Ref-DropAux"):
    assert {k: v for k, v in MODELS[_lbl]["cfg"].items() if k not in ("dropout", "dropout_scope")} \
        == MODELS["ViT-CLTT-Ref"]["cfg"], _lbl
assert MODELS["ViT-CLTT-Ref-NextFrame"]["cfg"] == MODELS["ViT-CLTT-Ref"]["cfg"]
del _lbl
# ⛔ THE XSP LABEL IS ITS DECLARED CFG AND NOTHING ELSE (the knob reaches it only via XSP_CFG).
assert MODELS["XSP"] == dict(encoder="xsp", cfg=XSP_CFG, framestack=True, aux="xsp", aux_weight=1.0)
assert set(XSP_CFG) == {"trainable", "features_dim", "conv_dim", "policy_input", "num_frames"}, sorted(XSP_CFG)
assert XSP_CFG["num_frames"] == _FRAMESTACK_N
# ⛔ THE XSP2 LABEL IS ITS DECLARED CFG AND NOTHING ELSE (no encoder knob; every knob is aux-side).
assert MODELS["XSP2"] == dict(encoder="xsp2", cfg=XSP2_CFG, framestack=True, aux="xsp2", aux_weight=1.0)
assert set(XSP2_CFG) == {"trainable", "features_dim", "conv_dim", "num_frames"}, sorted(XSP2_CFG)
assert XSP2_CFG["num_frames"] == _FRAMESTACK_N
# ⛔ XSP2-MAP20x32 IS XSP2 WITH THE MAP STRIDE (AND SO THE POLICY WIDTH) MOVED, NOTHING ELSE (DECISIONS §104).
assert MODELS["XSP2-MAP20x32"] == {**MODELS["XSP2"], "cfg": XSP2_MAP20x32_CFG}
assert {k: v for k, v in XSP2_MAP20x32_CFG.items() if k != "map_stride"} == {**XSP2_CFG, "features_dim": 640}
assert (XSP2_MAP20x32_CFG["features_dim"], XSP2_MAP20x32_CFG["map_stride"]) == (640, 4)
# ⛔ XSP2-WHAT IS XSP2 WITH THE POLICY INPUT (AND SO ITS WIDTH) MOVED, NOTHING ELSE (DECISIONS §105/§106).
assert MODELS["XSP2-WHAT"] == {**MODELS["XSP2"], "cfg": XSP2_WHAT_CFG}
assert {k: v for k, v in XSP2_WHAT_CFG.items() if k not in ("policy_input", "pool_beta")} == {**XSP2_CFG, "features_dim": 235}
assert MODELS["XSP2-WHAT-S4"] == {**MODELS["XSP2"], "cfg": XSP2_WHAT_S4_CFG}
assert XSP2_WHAT_S4_CFG == {**XSP2_MAP20x32_CFG, "features_dim": 715, "policy_input": "fg", "pool_beta": 8.0}
assert MODELS["XSP2-WHAT-S2"] == {**MODELS["XSP2"], "cfg": XSP2_WHAT_S2_CFG}
assert XSP2_WHAT_S2_CFG == {**XSP2_WHAT_S4_CFG, "features_dim": 2635, "map_stride": 2}
# ⛔ XSP2-MAP40x64 IS XSP2 WITH THE MAP STRIDE MOVED TO 2, NOTHING ELSE; -F3 ADDS ONLY THE STACK DEPTH (§112/§114).
assert MODELS["XSP2-MAP40x64"] == {**MODELS["XSP2"], "cfg": XSP2_MAP40x64_CFG}
assert XSP2_MAP40x64_CFG == {**XSP2_CFG, "features_dim": 2560, "map_stride": 2}
for _lbl, _base in (("XSP2-MAP20x32-F3", XSP2_MAP20x32_CFG), ("XSP2-MAP40x64-F3", XSP2_MAP40x64_CFG)):
    assert MODELS[_lbl] == {**MODELS["XSP2"], "cfg": {**_base, "stack_frames": 3}}, _lbl
# ⛔ XSP2-MAP35x56 IS XSP2 WITH features_dim SET TO THE 448x280 EYE'S STRIDE-8 MAP, NOTHING ELSE (§117).
assert MODELS["XSP2-MAP35x56"] == {**MODELS["XSP2"], "cfg": XSP2_MAP35x56_CFG}
assert XSP2_MAP35x56_CFG == {**XSP2_CFG, "features_dim": 1960}
# ⛔ XSP2-MAP70x112 / -MAP140x224 ARE XSP2-MAP35x56 WITH THE MAP STRIDE (AND SO THE POLICY WIDTH) MOVED, NOTHING ELSE (§151).
for _lbl, _cfg, _n, _st in (("XSP2-MAP70x112", XSP2_MAP70x112_CFG, 7840, 4), ("XSP2-MAP140x224", XSP2_MAP140x224_CFG, 31360, 2)):
    assert MODELS[_lbl] == {**MODELS["XSP2-MAP35x56"], "cfg": _cfg}, _lbl
    assert _cfg == {**XSP2_MAP35x56_CFG, "features_dim": _n, "map_stride": _st}, _lbl
    assert _n == (448 // _st) * (280 // _st), _lbl
del _lbl, _cfg, _n, _st
# ⛔ THE STP-E LABELS ARE THEIR DECLARED CFGS (DECISIONS §170): the three differ ONLY in the warp mode and in which
# pose wrapper writes the row; the control is CNN2F with features_dim moved, nothing else.
assert MODELS["STP-E"] == dict(encoder="stp_e", cfg=STP_E_CFG, framestack=True, pre=("stp_pose_exec",), aux="stp",
                               aux_weight=1.0)
assert MODELS["STP-E-NoWarp"] == {**MODELS["STP-E"], "cfg": STP_E_NOWARP_CFG}
assert MODELS["STP-E-Cmd"] == {**MODELS["STP-E"], "pre": ("stp_pose_cmd",)}
assert set(STP_E_CFG) == {"trainable", "features_dim", "num_frames", "warp"}, sorted(STP_E_CFG)
assert STP_E_CFG["num_frames"] == _FRAMESTACK_N and STP_E_CFG["warp"] == "affine"
assert {k: v for k, v in STP_E_NOWARP_CFG.items() if k != "warp"} == {k: v for k, v in STP_E_CFG.items() if k != "warp"}
assert MODELS["CNN2F-630K"] == {**MODELS["CNN2F"], "cfg": {**MODELS["CNN2F"]["cfg"], "features_dim": 553}}
# ⛔ THE POSE ROW REACHES NO OTHER MODEL: only the STP-E encoder strips it, so only its labels may declare it.
assert {k for k, v in MODELS.items() if {"stp_pose_exec", "stp_pose_cmd"} & set(v.get("pre", ()))} \
    == {k for k, v in MODELS.items() if v["encoder"] == "stp_e"} == {"STP-E", "STP-E-NoWarp", "STP-E-Cmd"}
assert {k for k, v in MODELS.items() if v.get("aux") == "stp"} == {"STP-E", "STP-E-NoWarp", "STP-E-Cmd"}
# ⛔ A ViT-CLTT-Ref SIZE RUNG IS ViT-CLTT-Ref WITH embed_dim MOVED, NOTHING ELSE (DECISIONS §82).
for _lbl in ("ViT-CLTT-Ref-250K", "ViT-CLTT-Ref-500K", "ViT-CLTT-Ref-1M", "ViT-CLTT-Ref-2M"):
    _r, _b = MODELS[_lbl], MODELS["ViT-CLTT-Ref"]
    assert {k: v for k, v in _r.items() if k != "cfg"} == {k: v for k, v in _b.items() if k != "cfg"}, _lbl
    assert {k: v for k, v in _r["cfg"].items() if k != "embed_dim"} == {k: v for k, v in _b["cfg"].items() if k != "embed_dim"}, _lbl
    assert _r["cfg"]["embed_dim"] != _b["cfg"]["embed_dim"] and _r["cfg"]["embed_dim"] % _r["cfg"]["num_heads"] == 0, _lbl
del _lbl, _r, _b
# ⛔ THE JEPA LABELS ARE THEIR DECLARED CFGS; I and V share the trunk width and differ in frames, depth, probe and objective.
assert MODELS["I-JEPA"] == dict(encoder="jepa", cfg=IJEPA_CFG, framestack=False, aux="ijepa", aux_weight=1.0)
assert MODELS["V-JEPA"] == dict(encoder="jepa", cfg=VJEPA_CFG, framestack=True, aux="vjepa", aux_weight=1.0)
assert VJEPA_CFG["num_frames"] == _FRAMESTACK_N and IJEPA_CFG["num_frames"] == 1
assert {k: v for k, v in IJEPA_CFG.items() if k not in ("num_frames", "tubelet", "depth", "probe", "jepa")} == _JEPA_TRUNK
assert {k: v for k, v in VJEPA_CFG.items() if k not in ("num_frames", "tubelet", "depth", "probe", "jepa")} == _JEPA_TRUNK
for _lbl, _base in (("I-JEPA-13M", "I-JEPA"), ("V-JEPA-13M", "V-JEPA")):
    _r, _b = MODELS[_lbl], MODELS[_base]
    assert {k: v for k, v in _r.items() if k != "cfg"} == {k: v for k, v in _b.items() if k != "cfg"}, _lbl
    assert {k for k in _r["cfg"] if _r["cfg"][k] != _b["cfg"][k]} == {"embed_dim", "num_heads", "depth", "jepa"}, _lbl
    assert {k for k in _r["cfg"]["jepa"] if _r["cfg"]["jepa"][k] != _b["cfg"]["jepa"][k]} == set(_JEPA13M_PRED), _lbl
del _lbl, _r, _b
# ⛔ THE PATCH-14 LABELS (DECISIONS §124) ARE ViT-CLTT-Ref WITH EXACTLY THESE cfg FIELDS MOVED, NOTHING ELSE.
# Base is the paper's ViT-B trunk (depth 12, width 768, 12 heads, MLP ratio 4) at patch 14.
for _lbl, _diff in (("ViT-CLTT-Ref-500K-P14", {"patch_size": 14, "embed_dim": 104}),
                    ("ViT-CLTT-Ref-5M",       {"patch_size": 14, "depth": 12, "embed_dim": 177, "num_heads": 3, "mlp_ratio": 4.0}),
                    ("ViT-CLTT-Ref-50M",      {"patch_size": 14, "depth": 12, "embed_dim": 576, "num_heads": 9, "mlp_ratio": 4.0}),
                    ("ViT-CLTT-Ref-Base",     {"patch_size": 14, "depth": 12, "embed_dim": 768, "num_heads": 12, "mlp_ratio": 4.0})):
    assert {k: v for k, v in MODELS[_lbl].items() if k != "cfg"} == {k: v for k, v in MODELS["ViT-CLTT-Ref"].items() if k != "cfg"}, _lbl
    assert MODELS[_lbl]["cfg"] == {**MODELS["ViT-CLTT-Ref"]["cfg"], **_diff}, _lbl
    assert _diff["embed_dim"] % _diff.get("num_heads", MODELS["ViT-CLTT-Ref"]["cfg"]["num_heads"]) == 0, _lbl
del _lbl, _diff
# ⛔ A COLOUR-DVS LABEL (DECISIONS §162 add. 1) IS ITS TWIN + pre=["dvs_polarity"] + channels_per_frame 6, NOTHING ELSE.
for _twin in ("3DCNN-CLTT-Ref", "3DCNN-CLTT-Ref-T1", "ViViT-CLTT-Ref", "ViViT-CLTT-Ref-T2"):
    _lbl = _twin + "-DVS6"
    assert "pre" not in MODELS[_twin] and MODELS[_lbl]["pre"] == ["dvs_polarity"], _lbl
    assert MODELS[_lbl]["cfg"] == {**MODELS[_twin]["cfg"], "channels_per_frame": 6}, _lbl
    assert {k: v for k, v in MODELS[_lbl].items() if k not in ("cfg", "pre")} == \
        {k: v for k, v in MODELS[_twin].items() if k != "cfg"}, _lbl
# ⛔ A §162 ~500K RUNG (DECISIONS §162 add. 3) IS ITS FULL-SIZE LABEL WITH ONLY THE LADDER AXIS MOVED (3DCNN:
# conv_dim, the _RUNG_AXIS recipe; ViViT: embed_dim, the ViT-CLTT-Ref-500K recipe), NOTHING ELSE.
assert MODELS["3DCNN-CLTT-Ref"]["cfg"] == MODELS_S162_3DCNN_REF
for _lbl, _full, _diff in (("3DCNN-500K-CLTT-Ref",         "3DCNN-CLTT-Ref",         {"conv_dim": 55}),
                           ("3DCNN-500K-CLTT-Ref-T1",      "3DCNN-CLTT-Ref-T1",      {"conv_dim": 55}),
                           ("3DCNN-500K-CLTT-Ref-DVS6",    "3DCNN-CLTT-Ref-DVS6",    {"conv_dim": 55}),
                           ("3DCNN-500K-CLTT-Ref-T1-DVS6", "3DCNN-CLTT-Ref-T1-DVS6", {"conv_dim": 55}),
                           ("ViViT-500K-CLTT-Ref",         "ViViT-CLTT-Ref",         {"embed_dim": 120}),
                           ("ViViT-500K-CLTT-Ref-T2",      "ViViT-CLTT-Ref-T2",      {"embed_dim": 108}),
                           ("ViViT-500K-CLTT-Ref-DVS6",    "ViViT-CLTT-Ref-DVS6",    {"embed_dim": 108}),
                           ("ViViT-500K-CLTT-Ref-T2-DVS6", "ViViT-CLTT-Ref-T2-DVS6", {"embed_dim": 87})):
    assert _lbl.replace("-500K", "") == _full, _lbl
    assert {k: v for k, v in MODELS[_lbl].items() if k != "cfg"} == {k: v for k, v in MODELS[_full].items() if k != "cfg"}, _lbl
    assert MODELS[_lbl]["cfg"] == {**MODELS[_full]["cfg"], **_diff}, _lbl
    assert all(MODELS[_lbl]["cfg"][k] != MODELS[_full]["cfg"][k] for k in _diff), _lbl
    if "embed_dim" in _diff:
        assert _diff["embed_dim"] % MODELS[_lbl]["cfg"]["num_heads"] == 0, _lbl
del _lbl, _full, _diff
# ⛔ A PATCH-14 DVS LABEL (DECISIONS §128) IS ITS TWIN + pre=["dvs_polarity"], WITH embed_dim RE-SIZED FOR 4 CHANNELS, NOTHING ELSE.
for _lbl, _twin, _diff in (("ViT-CLTT-Ref-500K-P14-DVS", "ViT-CLTT-Ref-500K-P14", {"embed_dim": 108}),
                           ("ViT-CLTT-Ref-5M-DVS",       "ViT-CLTT-Ref-5M",       {})):
    assert {k: v for k, v in MODELS[_lbl].items() if k not in ("cfg", "pre")} == {k: v for k, v in MODELS[_twin].items() if k != "cfg"}, _lbl
    assert "pre" not in MODELS[_twin] and MODELS[_lbl]["pre"] == ["dvs_polarity"], _lbl
    assert MODELS[_lbl]["cfg"] == {**MODELS[_twin]["cfg"], **_diff}, _lbl
    assert MODELS[_lbl]["cfg"]["embed_dim"] % MODELS[_lbl]["cfg"]["num_heads"] == 0, _lbl
del _lbl, _twin, _diff
# ⛔ A PATCH-28 LABEL (DECISIONS §133) IS ITS PATCH-14 LABEL WITH patch_size 28 AND NOTHING ELSE (current widths).
for _lbl, _p14 in (("ViT-CLTT-Ref-500K-P28", "ViT-CLTT-Ref-500K-P14"), ("ViT-CLTT-Ref-5M-P28", "ViT-CLTT-Ref-5M"),
                   ("ViT-CLTT-Ref-50M-P28", "ViT-CLTT-Ref-50M"), ("ViT-CLTT-Ref-Base-P28", "ViT-CLTT-Ref-Base"),
                   ("ViT-CLTT-Ref-500K-P28-DVS", "ViT-CLTT-Ref-500K-P14-DVS"), ("ViT-CLTT-Ref-5M-P28-DVS", "ViT-CLTT-Ref-5M-DVS")):
    assert {k: v for k, v in MODELS[_lbl].items() if k != "cfg"} == {k: v for k, v in MODELS[_p14].items() if k != "cfg"}, _lbl
    assert MODELS[_p14]["cfg"]["patch_size"] == 14 and MODELS[_lbl]["cfg"] == {**MODELS[_p14]["cfg"], "patch_size": 28}, _lbl
del _lbl, _p14

# ══════════════════════════════════════════════════════════════════════════════════════════
# ⭐ NAS LABELS (owner, workspace DECISIONS §80 item 2, 2026-10-08). One label per searched
# family; the encoder cfg comes from the queue row's env, NETT_NAS_CFG (a JSON object), which
# `nas_spec` validates against that family's searched knobs and nothing else.
#
# ⛔ DELIBERATELY OUTSIDE MODELS. MODELS is the registry of FIXED models: one label, one cfg.
# A NAS label is one label over many cfgs, so it is resolved by `resolve_spec`, the one place a
# label becomes a spec. MODELS is not touched, so every registered label resolves exactly as
# before -- and NETT_NAS_CFG beside a registered label is REFUSED, not ignored: nothing would
# read it, and the row would file its search point under the label's fixed model.
# ⚠ ONE KEY, MANY MODELS. Every screen of a family files under the same label in results/*.csv
# (the ViT-Slots hazard above, by design here). The cfg that RAN is the `[NETT NAS]` line
# (brain/models/builder.py, printed at every encoder build with the exact parameter count) and
# `nas_cfg` in campaign_timing.json. Read those, never the label.
#
# SCHEMA: every key below is REQUIRED and no other key is allowed. Types are exact JSON types: a
# bool is not an int, and mlp_ratio must be a JSON float (json.dumps of a Python float always
# writes the decimal point). Ranges are inclusive. "framestack" is part of the object.
#   NAS-CNN   features_dim {128,256,512}; conv_dim 16..256; spatial_pool bool; framestack bool.
#             ⚠ framestack=true is "CNN2F"'s construction: NO input_frames key, so nature_cnn
#             takes the whole stack as channels (3 x NETT_FRAMESTACK_N), exactly as CNN2F does.
#   NAS-3DCNN features_dim {256,512}; conv_dim 16..256; stem_dim 16..160; mid_dim 32..640;
#             stem_kernel_hw {3,5}; framestack MUST be true. num_frames = _FRAMESTACK_N.
#   NAS-ViT   features_dim 512; patch_size {8,16}; embed_dim int; num_heads {2,3,4,6,8} with
#             embed_dim % num_heads == 0 and embed_dim/num_heads in 16..64; depth 1..8;
#             mlp_ratio float 1.0..4.0; pool {"cls","spatial"}; stem {"linear","conv"};
#             framestack bool; spatial_grid [5,4] REQUIRED with pool "spatial", REFUSED with "cls".
#             Every other field is VIT_CFG's (VIT_SP_RECT's for pool "spatial", which fixes
#             spatial_reduce_dim 16 as the live spatial line does). NETT_VIT_DROPOUT is NOT
#             applied: its scope is the two U35 dropout labels, and "ViT"/"ViT2F" do not take it.
#   NAS-ViViT the ViT trunk keys (features_dim .. mlp_ratio); temporal_mode {"joint","early",
#             "factored","late"}; pool MUST be "cls"; framestack MUST be true. Every other field
#             is VIVIT_CFG's, so num_frames = _FRAMESTACK_N.
#             ⛔ pool "spatial" is refused: CompactViViT's spatial head pools with adaptive
#             pooling, whose CUDA backward compact_vit.py rejects as nondeterministic.



# ViT-P8CONV-682K (workspace PROGRAM_BIND16 VITCONV / F12, presenter, owner 2026-10-26): CompactViT with patch 8,
# embed 140 and the CONV stem (stem="conv", already in compact_vit), no aux; encoder 681,612 params at 128x80.
# The offline-CLTT-pretrained frozen version of this encoder gave binders in 15/27 fresh-head seeds (F12).
MODELS["ViT-P8CONV-682K"] = dict(encoder="compact_vit", framestack=False, cfg={**VIT_CFG, "patch_size": 8, "embed_dim": 140, "stem": "conv"})

# ══ BASELINE series (owner 2026-10-28; workspace notes/chicken/presenter_i800_i805/baseline/PLAN_BASELINE.md) ══════
# Two backbones at ~600-700K, 512 features, in the bind16 env (128x80 eye, 300 deg); counts at 128x80, encoder only:
#   D512P  NatureCNN, features 512, conv 64, spatially POOLED (666,272; 3 ch) -- CNN-UnityRecipe's trunk at 512 features
#          with the pooled readout, so the count stays at the 128-feature flatten's size.
#   ViT-P8 CompactViT patch 8, LINEAR stem, embed 148, depth 3, 4 heads, CLS (659,704; 3 ch).
# Variations: +DVS (dvs_polarity; rows set NETT_DVS_COLOR=1 for DVS6: 6 ch -> D512P 672,416, ViT-P8 688,120),
# +CLTT-Ref (cltt_ref aux from the replay buffer, 1 frame; "detached" = the row's NETT_DECOUPLE_ENCODER=1),
# +MAE (ViT token MAE; rows set NETT_AUX_MAE_RATIO=0.75), and the video twins 3DCNN (exists, 695,981) and ViViT-P8-T2
# (CompactViViT patch 8, embed 148, 4 heads as the ViT-P8, EARLY fusion = both frames in one token per location,
# CLS; 688,120).
BASELINE_D512P_CFG = {"trainable": True, "features_dim": 512, "conv_dim": 64, "spatial_pool": True}
BASELINE_VITP8_CFG = {**VIT_CFG, "patch_size": 8, "embed_dim": 148}
MODELS["CNN-D512P"] = dict(encoder="nature_cnn", cfg=dict(BASELINE_D512P_CFG), framestack=False)
MODELS["ViT-P8-666K"] = dict(encoder="compact_vit", cfg=dict(BASELINE_VITP8_CFG), framestack=False)
MODELS["CNN-D512P+DVS"] = {**MODELS["CNN-D512P"], "pre": ("dvs_polarity",)}
# RETINA program (owner 2026-11-17): the D512P trunk on a retina_temporal front-end (mode = NETT_RETINA; 3, 5, 6 or 9 ch),
# plus the ViT-P8 twin. No framestack: the filter carries its own temporal state across ticks.
MODELS["CNN-D512P+RET"] = {**MODELS["CNN-D512P"], "pre": ("retina_temporal",)}
MODELS["ViT-P8-666K+RET"] = {**MODELS["ViT-P8-666K"], "pre": ("retina_temporal",)}
# FINDINGS add. 351 (owner 2026-11-06, egomotion DVS pilot head-bob; "all CNNs we are running should be the D512P variety"):
# the D512P trunk on a 2-frame DVS stack, early fusion as CNN2F (dvs_polarity, then framestack: 2 x 6 = 12 channels under
# NETT_DVS_COLOR=1). With NETT_DECISION_LOOP=2 + NETT_DECISION_PHASE=last the stack is [hold events, move events].
MODELS["CNN-D512P+DVS2F"] = {**MODELS["CNN-D512P+DVS"], "framestack": True}
MODELS["ViT-P8-666K+DVS"] = {**MODELS["ViT-P8-666K"], "pre": ("dvs_polarity",)}
MODELS["CNN-D512P+CLTT-Ref"] = {**MODELS["CNN-D512P"], "aux": "cltt_ref", "aux_weight": 1.0}
MODELS["ViT-P8-666K+CLTT-Ref"] = {**MODELS["ViT-P8-666K"], "aux": "cltt_ref", "aux_weight": 1.0}
MODELS["ViT-P8-666K+MAE"] = {**MODELS["ViT-P8-666K"], "aux": "mae", "aux_weight": 1.0}
# G1b (owner-confirmed 2026-10-28): "Masking (75%)" on D512P = the mae aux's NatureCNN masked-input (SimMIM-style) path
# (8x8 patches, ratio default .75); "Slot Contrast (the 257 version)" = slot_contrast_257 (K=5 learnable queries, BO-QSA,
# fg-weighted RGB reconstruction x11; brain/aux/slot_contrast_257_aux.py), joint with the encoder.
MODELS["CNN-D512P+MASK75"] = {**MODELS["CNN-D512P"], "aux": "mae", "aux_weight": 1.0}
MODELS["CNN-D512P+SC257"] = {**MODELS["CNN-D512P"], "aux": "slot_contrast_257", "aux_weight": 1.0}
MODELS["ViT-P8-666K+SC257"] = {**MODELS["ViT-P8-666K"], "aux": "slot_contrast_257", "aux_weight": 1.0}
MODELS["ViViT-P8-T2"] = dict(encoder="compact_vivit", cfg={**VIVIT_CFG, "patch_size": 8, "embed_dim": 148, "num_heads": 4, "temporal_mode": "early"}, framestack=True)

# ══ BASELINE + FOVEA (owner 2026-10-30, presenter chat) ═══════════════════════════════════════════════════════════════
# "a 3 pixel radius foveated retina on the current series' CNN, ViT, 3DCNN, and ViViT early fusion ... I would like this
# to be the default foveated retina setup". Each label is its BASELINE series twin verbatim plus the soft-mask fovea
# (body/wrappers/fovea_mask.py: radius 3, mask blur sigma 1, BT.601 grey surround) as the innermost `pre`, so the video
# encoders stack foveated frames. Written out per label: tools/launch_arm.sh checks for the literal entry.
MODELS["CNN-D512P+Fovea"] = {**MODELS["CNN-D512P"], "pre": ("fovea_mask",)}
MODELS["ViT-P8-666K+Fovea"] = {**MODELS["ViT-P8-666K"], "pre": ("fovea_mask",)}
MODELS["3DCNN+Fovea"] = {**MODELS["3DCNN"], "pre": ("fovea_mask",)}
MODELS["ViViT-P8-T2+Fovea"] = {**MODELS["ViViT-P8-T2"], "pre": ("fovea_mask",)}
# FOVEA-4CH pilot (owner 2026-11-09, via the planning session; descriptive, n=3, Binding Object1): the same fovea window as
# fovea_mask, but colour and grey in SEPARATE channels -- ch0-2 = mask x RGB (0 outside), ch3 = BT.601 grey of the whole
# frame (body/wrappers/fovea_4ch.py). Each label is its twin verbatim plus fovea_4ch as the innermost `pre`; the first
# conv grows to 4 input channels (8 for the 2-frame 3DCNN stack). ⛔ Rows of the CLTT label set
# NETT_AUX_CLTT_CHANNELS_PER_FRAME=4 (an 8-channel stack at the default 3 fails loudly: 8 % 3 != 0).
MODELS["CNN-D512P+Fovea4ch"] = {**MODELS["CNN-D512P"], "pre": ("fovea_4ch",)}
MODELS["3DCNN-CLTT-Ref+Fovea4ch"] = {**MODELS["3DCNN-CLTT-Ref"], "pre": ("fovea_4ch",)}
for _twin in ("CNN-D512P", "ViT-P8-666K", "3DCNN", "ViViT-P8-T2"):
    assert "pre" not in MODELS[_twin], _twin
del _twin
# owner 2026-11-02, BASELINE wave 2, binding: video / fovea CLTT-Ref twins (detached or attached is the launcher's NETT_DECOUPLE_ENCODER) and the ViT-P8 token-mixer ablation.
MODELS["ViViT-P8-T2+CLTT-Ref"] = {**MODELS["ViViT-P8-T2"], "aux": "cltt_ref", "aux_weight": 1.0}
# CLTT-WINDOW program (owner 2026-11-17): each +CLTT-Win label = its +CLTT-Ref twin with aux "cltt_win" (positive window =
# NETT_AUX_CLTT_WIN), nothing else.
MODELS["ViViT-P8-T2+CLTT-Win"] = {**MODELS["ViViT-P8-T2+CLTT-Ref"], "aux": "cltt_win"}
MODELS["ViT-P8-666K+CLTT-Win"] = {**MODELS["ViT-P8-666K+CLTT-Ref"], "aux": "cltt_win"}
MODELS["CNN-D512P+CLTT-Win"] = {**MODELS["CNN-D512P+CLTT-Ref"], "aux": "cltt_win"}
MODELS["3DCNN-CLTT-Win"] = {**MODELS["3DCNN-CLTT-Ref"], "aux": "cltt_win"}
# owner 2026-11-08 (workspace FINDINGS add. 379 / 379b, DVS settings pilot; label approved): the ViT-P8 video twin with
# attached CLTT-Ref on COLOUR DVS events = "ViViT-P8-T2+CLTT-Ref" + pre=["dvs_polarity"] + channels_per_frame 6, NOTHING
# ELSE (asserted below), as the §162 "-DVS6" twins are built. ⛔ MODELS HAS NO ENV FIELD: rows set NETT_DVS_COLOR=1,
# NETT_AUX_CLTT_CHANNELS_PER_FRAME=6, NETT_DVS_THRESHOLD and NETT_DVS_BLUR / NETT_DVS_BLUR_KERNEL themselves.
# enc @ 128x80, 12 channels (CPU-built 2026-11-08): 744,952 vs 688,120 for the RGB twin (+8.3%, the 6-channel patch embed).
MODELS["ViViT-P8-T2+CLTT-Ref-DVS6"] = {**MODELS["ViViT-P8-T2+CLTT-Ref"], "cfg": {**MODELS["ViViT-P8-T2+CLTT-Ref"]["cfg"], "channels_per_frame": 6}, "pre": ["dvs_polarity"]}
assert "pre" not in MODELS["ViViT-P8-T2+CLTT-Ref"] and MODELS["ViViT-P8-T2+CLTT-Ref-DVS6"]["pre"] == ["dvs_polarity"]
assert MODELS["ViViT-P8-T2+CLTT-Ref-DVS6"]["cfg"] == {**MODELS["ViViT-P8-T2+CLTT-Ref"]["cfg"], "channels_per_frame": 6}
assert {k: v for k, v in MODELS["ViViT-P8-T2+CLTT-Ref-DVS6"].items() if k not in ("cfg", "pre")} == \
    {k: v for k, v in MODELS["ViViT-P8-T2+CLTT-Ref"].items() if k != "cfg"}
MODELS["CNN-D512P+Fovea+CLTT-Ref"] = {**MODELS["CNN-D512P+Fovea"], "aux": "cltt_ref", "aux_weight": 1.0}
MODELS["ViT-P8-666K+Fovea+CLTT-Ref"] = {**MODELS["ViT-P8-666K+Fovea"], "aux": "cltt_ref", "aux_weight": 1.0}
MODELS["ViT-P8-666K-Mixer"] = {**MODELS["ViT-P8-666K"], "cfg": {**MODELS["ViT-P8-666K"]["cfg"], "attn_mode": "mixer", "embed_dim": 156}}   # S3 ViT-Mixer method: embed widened to match the ViT (656,099 vs 659,704, -0.55%)
# owner 2026-12-10 (first-hand, BL2 "ViT-Mixer, no param match"): the token-mixer ablation WITHOUT the width match. The ViT-P8
# twin verbatim (embed 148) with attention replaced by the learned token mix; it has fewer parameters than the ViT (605,155 vs
# 659,704 at 128x80) because the q/k/v/out projections are gone and nothing widens to replace them.
MODELS["ViT-P8-666K-MixerNM"] = {**MODELS["ViT-P8-666K"], "cfg": {**MODELS["ViT-P8-666K"]["cfg"], "attn_mode": "mixer"}}
# owner 2026-11-09, BL2 binding pilot (presenter relay): the original fovea (fovea_mask, radius 3 / sigma 1) feeding colour DVS
# on the ViT-P8 twin, without and with attached CLTT-Ref. `pre` is innermost first (body.py), so the events are computed on
# the FOVEATED frame: grey surround, so outside the disk R+/G+/B+ (and R-/G-/B-) fire together on luminance change only.
# One frame is 6 channels (NETT_DVS_COLOR=1); the CLTT-Ref arm needs NETT_AUX_CLTT_CHANNELS_PER_FRAME=6 (cltt_views.py refuses
# colour DVS without it). Neither twin carries `pre`, checked above.
MODELS["ViT-P8-666K+Fovea+DVS"] = {**MODELS["ViT-P8-666K"], "pre": ("fovea_mask", "dvs_polarity")}
MODELS["ViT-P8-666K+Fovea+DVS+CLTT-Ref"] = {**MODELS["ViT-P8-666K+Fovea+DVS"], "aux": "cltt_ref", "aux_weight": 1.0}
# owner 2026-11-09 ("Option 1", presenter relay): the FOVEA-4CH eye feeding colour DVS on the attached-CLTT-Ref ViT-P8. dvs_polarity
# on fovea_4ch runs its per-plane rule on all four planes -> (R+, R-, G+, G-, B+, B-, L+, L-), 8 channels per frame: the colour
# pairs fire only inside the fovea (mask x RGB is 0 outside), the luma pair over the whole frame. Rows set
# NETT_DVS_COLOR=1 and NETT_AUX_CLTT_CHANNELS_PER_FRAME=8 (dvs_polarity refuses any other stated value under colour).
MODELS["ViT-P8-666K+Fovea4ch+DVS+CLTT-Ref"] = {**MODELS["ViT-P8-666K"], "pre": ("fovea_4ch", "dvs_polarity"), "aux": "cltt_ref", "aux_weight": 1.0}
# owner 2026-11-09 (presenter relay), BL2 full rows on binding, Object1 + Object2: the original 3-channel fovea (fovea_mask,
# radius 3 / sigma 1) on three attached-CLTT-Ref arms. Each label is its BL2 twin verbatim plus fovea_mask as the only `pre`,
# so the video encoders stack foveated frames and CLTT-Ref views them at the default 3 channels per frame (no knob).
#   ViT-P8-666K-Mixer+Fovea+CLTT-Ref   the token-mixer ablation + fovea + attached CLTT-Ref (BL2 ViT-P8:MixerFoveaCLTTA)
#   3DCNN-CLTT-Ref+Fovea               the 3-channel sibling of 3DCNN-CLTT-Ref+Fovea4ch (BL2 D512P:VideoCLTTAFovea)
#   ViViT-P8-T2+CLTT-Ref+Fovea         (BL2 ViT-P8:VideoCLTTAFovea)
for _twin in ("ViT-P8-666K-Mixer", "3DCNN-CLTT-Ref", "ViViT-P8-T2+CLTT-Ref"):
    assert "pre" not in MODELS[_twin], _twin
del _twin
MODELS["ViT-P8-666K-Mixer+Fovea+CLTT-Ref"] = {**MODELS["ViT-P8-666K-Mixer"], "pre": ("fovea_mask",), "aux": "cltt_ref", "aux_weight": 1.0}
MODELS["3DCNN-CLTT-Ref+Fovea"] = {**MODELS["3DCNN-CLTT-Ref"], "pre": ("fovea_mask",)}
MODELS["ViViT-P8-T2+CLTT-Ref+Fovea"] = {**MODELS["ViViT-P8-T2+CLTT-Ref"], "pre": ("fovea_mask",)}
# owner 2026-11-09 (presenter relay), BL2 full rows. Parsing (i) "CNN/ViT + DVS + CLTTA without video first": the single-frame
# colour-DVS twins with attached CLTT-Ref; rows set NETT_DVS_COLOR=1 and NETT_AUX_CLTT_CHANNELS_PER_FRAME=6 (cltt_views refuses
# colour DVS without it). (Parsing (ii), with video, uses 3DCNN-CLTT-Ref-DVS6 and ViViT-P8-T2+CLTT-Ref-DVS6.) Binding
# "CNN/ViT + DVS + Fovea (+ CLTTA)": the D512P side of ViT-P8-666K+Fovea+DVS(+CLTT-Ref), built the same way (fovea_mask then
# dvs_polarity, so the events are computed on the foveated frame).
for _twin in ("CNN-D512P", "ViT-P8-666K"):
    assert "aux" not in MODELS[_twin + "+DVS"] and MODELS[_twin + "+DVS"]["pre"] == ("dvs_polarity",), _twin
del _twin
MODELS["CNN-D512P+DVS+CLTT-Ref"] = {**MODELS["CNN-D512P+DVS"], "aux": "cltt_ref", "aux_weight": 1.0}
MODELS["ViT-P8-666K+DVS+CLTT-Ref"] = {**MODELS["ViT-P8-666K+DVS"], "aux": "cltt_ref", "aux_weight": 1.0}
MODELS["CNN-D512P+Fovea+DVS"] = {**MODELS["CNN-D512P"], "pre": ("fovea_mask", "dvs_polarity")}
MODELS["CNN-D512P+Fovea+DVS+CLTT-Ref"] = {**MODELS["CNN-D512P+Fovea+DVS"], "aux": "cltt_ref", "aux_weight": 1.0}
# owner 2026-11-12 (presenter relay; workspace FINDINGS add. 417, BL2 FILL phase 2 "any combination of DVS and/or CLTTA" on
# the four core models): the ViT-P8 video twin on COLOUR DVS events without CLTT = "ViViT-P8-T2" + channels_per_frame 6 +
# pre=["dvs_polarity"], NOTHING ELSE (asserted), the ViViT analogue of "3DCNN-DVS6"; ViViT-P8-T2+CLTT-Ref-DVS6 is exactly this
# plus the attached cltt_ref. ⛔ MODELS HAS NO ENV FIELD: rows set NETT_DVS_COLOR=1 and NETT_DVS_THRESHOLD / NETT_DVS_BLUR.
MODELS["ViViT-P8-T2+DVS6"] = {**MODELS["ViViT-P8-T2"], "cfg": {**MODELS["ViViT-P8-T2"]["cfg"], "channels_per_frame": 6}, "pre": ["dvs_polarity"]}
assert "pre" not in MODELS["ViViT-P8-T2"] and "aux" not in MODELS["ViViT-P8-T2+DVS6"]
assert MODELS["ViViT-P8-T2+CLTT-Ref-DVS6"] == {**MODELS["ViViT-P8-T2+DVS6"], "aux": "cltt_ref", "aux_weight": 1.0}
# owner 2026-11-13 (presenter relay; workspace FINDINGS add. 421, CHICK-CONE step 2): "just do it for the core four without
# CLTT, DVS, or Fovea". Each label is its BL2 core-four twin verbatim plus the chick-cone colour input
# (body/wrappers/chick_cone.py) as the only `pre`, so the video encoders stack cone frames. Written out per label:
# tools/launch_arm.sh checks for the literal entry.
for _twin in ("CNN-D512P", "3DCNN", "ViT-P8-666K", "ViViT-P8-T2"):
    assert "pre" not in MODELS[_twin] and "aux" not in MODELS[_twin], _twin
del _twin
MODELS["CNN-D512P+Cone"] = {**MODELS["CNN-D512P"], "pre": ("chick_cone",)}
MODELS["3DCNN+Cone"] = {**MODELS["3DCNN"], "pre": ("chick_cone",)}
MODELS["ViT-P8-666K+Cone"] = {**MODELS["ViT-P8-666K"], "pre": ("chick_cone",)}
MODELS["ViViT-P8-T2+Cone"] = {**MODELS["ViViT-P8-T2"], "pre": ("chick_cone",)}
# owner 2026-11-14 (presenter relay; workspace FINDINGS add. 423, 3DCNN-K8): "(a) First layer only. 3DCNN first layer goes
# to 8x8. CNN Base is left as is, since its first layer is already 8x8." "3DCNN" verbatim with the stem's SPATIAL kernel 8:
# Conv3d (T, 8, 8), the same (1, 2, 2) stride, and the even-k asymmetric zero pad of DECISIONS §89 (3 before, 4 after on H and
# W), so the stem grid and every later shape equal "3DCNN"'s (asserted in the encoder). Nothing else moves (asserted).
MODELS["3DCNN-K8"] = {**MODELS["3DCNN"], "cfg": {**MODELS["3DCNN"]["cfg"], "stem_kernel_hw": 8}}
assert "stem_kernel_hw" not in MODELS["3DCNN"]["cfg"] and "pre" not in MODELS["3DCNN"] and "aux" not in MODELS["3DCNN"]
# owner 2026-11-14 (first-hand to researcher2; workspace FINDINGS add. 426): "We would need to have the 3DCNN use a 2x8x8
# kernel for it to be a proper comparison" -> the exact video twin of CNN-D512P ("keep 4x4 = exact D512P twin"), and "test a
# 3x3 first layer kernel for CNN+CLTTA" -> the 3DCNN trunk on one frame with a real Conv2d. Every other field is the twin's:
#   D512P-T2  "CNN-D512P" with conv1 alone a Conv3d (T, 8, 8), stride (1, 4, 4) over the T-frame stack (nature_cnn
#             temporal_frames); conv2 4x4/2, conv3 3x3, the 3x6 pool and Linear(1152, 512) unchanged. 672,416 at 128x80.
#   CNN-K3    "3DCNN" on ONE frame: stem Conv2d 3x3, stride 2, padding 1 (compact_3dcnn stem_2d), then 3DCNN's cnn2d and
#             head unchanged. 695,117 at 128x80.
# +CLTT-Ref = the attached cltt_ref, as 3DCNN-CLTT-Ref / CNN-D512P+CLTT-Ref. Counts pinned in tests/test_d512p_t2_cnn_k3.py.
MODELS["D512P-T2"] = dict(encoder="nature_cnn", cfg={**BASELINE_D512P_CFG, "temporal_frames": _FRAMESTACK_N}, framestack=True)
MODELS["D512P-T2+CLTT-Ref"] = {**MODELS["D512P-T2"], "aux": "cltt_ref", "aux_weight": 1.0}
MODELS["CNN-K3"] = dict(encoder="compact_3dcnn", cfg={**_3DCNN_BASE_CFG, "num_frames": 1, "stem_2d": True}, framestack=False)
MODELS["CNN-K3+CLTT-Ref"] = {**MODELS["CNN-K3"], "aux": "cltt_ref", "aux_weight": 1.0}
assert MODELS["CNN-D512P"] == dict(encoder="nature_cnn", cfg=dict(BASELINE_D512P_CFG), framestack=False)
assert MODELS["3DCNN"]["cfg"] == _3DCNN_BASE_CFG and MODELS["3DCNN-CLTT-Ref"]["cfg"] == _3DCNN_BASE_CFG
# owner 2026-11-14 ~18:10Z (first-hand to researcher2; workspace FINDINGS add. 426a): "when we run the new 3DCNN runs, we
# will also need to run the full rows ... for the CLTT, DVS, and CLTT+DVS runs across experiments as well as the Fovea,
# Fovea+CLTT, Fovea+DVS, and Fovea+DVS+CLTT runs across binding." Each label is D512P-T2 (+CLTT-Ref) plus exactly the
# fields of the BL2 "3DCNN" cell it replaces: colour DVS = pre dvs_polarity + channels_per_frame 6 (as "3DCNN-DVS6" /
# "3DCNN-CLTT-Ref-DVS6"; rows set NETT_DVS_* and NETT_AUX_CLTT_CHANNELS_PER_FRAME=6), Fovea = pre fovea_mask (as
# "3DCNN+Fovea" / "3DCNN-CLTT-Ref+Fovea"), Fovea+DVS = pre (fovea_mask, dvs_polarity) (as "CNN-D512P+Fovea+DVS").
_T2_DVS6_CFG = {**MODELS["D512P-T2"]["cfg"], "channels_per_frame": 6}
MODELS["D512P-T2+DVS6"] = {**MODELS["D512P-T2"], "cfg": _T2_DVS6_CFG, "pre": ("dvs_polarity",)}
MODELS["D512P-T2+CLTT-Ref-DVS6"] = {**MODELS["D512P-T2+DVS6"], "aux": "cltt_ref", "aux_weight": 1.0}
MODELS["D512P-T2+Fovea"] = {**MODELS["D512P-T2"], "pre": ("fovea_mask",)}
MODELS["D512P-T2+CLTT-Ref+Fovea"] = {**MODELS["D512P-T2+CLTT-Ref"], "pre": ("fovea_mask",)}
MODELS["D512P-T2+Fovea+DVS6"] = {**MODELS["D512P-T2"], "cfg": _T2_DVS6_CFG, "pre": ("fovea_mask", "dvs_polarity")}
MODELS["D512P-T2+Fovea+DVS6+CLTT-Ref"] = {**MODELS["D512P-T2+Fovea+DVS6"], "aux": "cltt_ref", "aux_weight": 1.0}
del _T2_DVS6_CFG
assert "channels_per_frame" not in MODELS["D512P-T2"]["cfg"] and "pre" not in MODELS["D512P-T2+CLTT-Ref"]
assert MODELS["CNN-D512P+Fovea+DVS"]["pre"] == MODELS["D512P-T2+Fovea+DVS6"]["pre"]
# owner 2026-11-15 ~03:30Z (workspace FINDINGS add. 430): "Schedule ViViT Fovea+DVS and ViViT Fovea+DVS+CLTT full rows for
# binding." Each label is "ViViT-P8-T2+DVS6" (channels_per_frame 6) with the fovea added innermost, pre (fovea_mask,
# dvs_polarity) as "ViT-P8-666K+Fovea+DVS" / "D512P-T2+Fovea+DVS6" (the events are computed on the foveated frame); the
# +CLTT-Ref label adds the attached cltt_ref. Rows set NETT_DVS_* and, on +CLTT-Ref, NETT_AUX_CLTT_CHANNELS_PER_FRAME=6.
MODELS["ViViT-P8-T2+Fovea+DVS6"] = {**MODELS["ViViT-P8-T2+DVS6"], "pre": ("fovea_mask", "dvs_polarity")}
MODELS["ViViT-P8-T2+Fovea+DVS6+CLTT-Ref"] = {**MODELS["ViViT-P8-T2+Fovea+DVS6"], "aux": "cltt_ref", "aux_weight": 1.0}
assert MODELS["ViViT-P8-T2+DVS6"]["pre"] == ["dvs_polarity"] and "aux" not in MODELS["ViViT-P8-T2+DVS6"]
assert MODELS["ViViT-P8-T2+DVS6"]["cfg"] == {**MODELS["ViViT-P8-T2"]["cfg"], "channels_per_frame": 6}
assert MODELS["CNN-D512P+Fovea+DVS"]["pre"] == MODELS["ViViT-P8-T2+Fovea+DVS6"]["pre"] == MODELS["ViT-P8-666K+Fovea+DVS"]["pre"]

# ══ SLIDE-3 n=7 WAVE (owner 2026-10-30; workspace FINDINGS §4dh.44h.211 add. 219) ════════════════════════════════════
# "I would like to run the following encoders (n=7) using the standard for those runs": the slide-3 BACKBONES (CNN =
# NatureCNN conv 75 flatten, ViT = VIT_CFG patch 16, 3DCNN, ViViT patch 16), each + ONE variation, auxes ATTACHED
# (joint with the encoder; no NETT_DECOUPLE_*), as the owner chose. Every label is its base verbatim plus that one field:
#   ViViT-T2          ViViT-CLTT-Ref-T2 without the aux (early fusion: both frames' 16x16 patches in one token).
#                     ViViT early fusion - CLTT-Ref is the existing "ViViT-CLTT-Ref-T2".
#   CNN+DVS / ViT+DVS + dvs_polarity; rows set NETT_DVS_COLOR=1 (DVS6: 6 ch) and their threshold / blur.
#   *+MASK75          + the mae aux: NatureCNN / 3DCNN masked input, ViT token MAE, ViViT-T2 early-fusion token MAE
#                     (mae_aux.py mode vivit_early); rows set NETT_AUX_MAE_RATIO=0.75.
#   *+SC257           + slot_contrast_257 (single RGB frame; refuses DVS / stacks).
# Counts at 128x80 are pinned in tests/test_slide3_wave_labels.py.
MODELS["ViViT-T2"] = dict(encoder="compact_vivit", cfg={**VIVIT_CFG, "temporal_mode": "early"}, framestack=True)
MODELS["CNN+DVS"] = {**MODELS["CNN"], "pre": ("dvs_polarity",)}
MODELS["ViT+DVS"] = {**MODELS["ViT"], "pre": ("dvs_polarity",)}
MODELS["CNN+MASK75"] = {**MODELS["CNN"], "aux": "mae", "aux_weight": 1.0}
MODELS["ViT+MASK75"] = {**MODELS["ViT"], "aux": "mae", "aux_weight": 1.0}
MODELS["3DCNN+MASK75"] = {**MODELS["3DCNN"], "aux": "mae", "aux_weight": 1.0}
MODELS["ViViT-T2+MASK75"] = {**MODELS["ViViT-T2"], "aux": "mae", "aux_weight": 1.0}
MODELS["CNN+SC257"] = {**MODELS["CNN"], "aux": "slot_contrast_257", "aux_weight": 1.0}
MODELS["ViT+SC257"] = {**MODELS["ViT"], "aux": "slot_contrast_257", "aux_weight": 1.0}
# owner 2026-10-31 (presenter chat): the fovea series must use "the same settings as the entire S3 series" -- the slide-3
# models CNN, ViT, 3DCNN, ViViT-T2 (early fusion), each + the soft-mask fovea (fovea_mask, innermost `pre`). 3DCNN+Fovea
# (above) already is MODELS["3DCNN"] + fovea_mask, the same label the slide-3 wave uses.
MODELS["CNN+Fovea"] = {**MODELS["CNN"], "pre": ("fovea_mask",)}
MODELS["ViT+Fovea"] = {**MODELS["ViT"], "pre": ("fovea_mask",)}
MODELS["ViViT-T2+Fovea"] = {**MODELS["ViViT-T2"], "pre": ("fovea_mask",)}
# owner 2026-11-02 (binding controls, Object1 + Object2, n=7): the "Global-Context" control. CNN+GAP = the slide-3 CNN with its
# final conv map (75 x 6 x 12 at 128x80) average-pooled to an explicit (1, 3) grid -- global over height, left / centre /
# right thirds over width ("a 1x3 output instead of a single value") -- before the unchanged Linear(., 512) projection, so
# the policy / value heads are identical to every arm. NOT parameter-matched: the flatten falls from 18 cells (1,350) to 3
# (225), so the encoder is 198K against CNN's 774K (tests/test_binding_controls.py pins both).
# The "Static-Mixer" control is the existing ViT-Mixer (VIT_MIXER_CFG: learned input-independent token mixing).
MODELS["CNN+GAP"] = {**MODELS["CNN"], "cfg": {**MODELS["CNN"]["cfg"], "pool_grid": (1, 3)}}

# ══ EMBDIV (owner 2026-11-01, presenter chat) ═════════════════════════════════════════════════════════════════════════
# Two "push apart in embedding space" regularizers on the S3 "ViT" (VIT_CFG patch 16, one frame), on the ENCODER OUTPUT
# the policy and value heads read (owner: "(b) encoder output"), no projector (brain/aux/embdiv_aux.py):
#   ViT+UNIF  aux embdiv_unif  L = log mean_{i!=j} exp(-2 ||zh_i - zh_j||^2)   (Wang & Isola 2020, t = 2)
#   ViT+COS2  aux embdiv_cos2  L = mean_{i!=j} cos(z_i, z_j)^2
# The aux KEY carries the form, so the label names it. aux_weight (lambda) = 0.01 here; the owner's lambda = 0.05 arms
# run the SAME label with NETT_AUX_WEIGHT_OVERRIDE=0.05 in the row env (the in-tree dose mechanism, main() below), and
# need their own queue-row variant so the two doses do not share a cell. Batch: NETT_AUX_EMBDIV_BATCH (64) frames of
# each PPO minibatch. Collapse diagnostics go to <experiment dir>/embdiv_diag.csv every NETT_AUX_EMBDIV_DIAG_EVERY
# (1) updates. A NETT_AUX_EMBDIV_* knob on any other label refuses in main().
MODELS["ViT+UNIF"] = {**MODELS["ViT"], "aux": "embdiv_unif", "aux_weight": 0.01}
MODELS["ViT+COS2"] = {**MODELS["ViT"], "aux": "embdiv_cos2", "aux_weight": 0.01}
# BASELINE wave 2 EMBDIV (owner 2026-11-03: "Both losses. Both λ. Both BL2 backbones on both Base and Video"): the same
# two terms on the four BL2 trunks -- Base = CNN-D512P / ViT-P8-666K, Video = 3DCNN / ViViT-P8-T2 -- each spec its
# BL2 twin's plus the aux, nothing else. Dose as above: aux_weight 0.01, NETT_AUX_WEIGHT_OVERRIDE in the row env.
# Spelled out (not a loop): tools/mem_probe_condition.sh finds a label by its quoted literal in this file.
MODELS["CNN-D512P+UNIF"] = {**MODELS["CNN-D512P"], "aux": "embdiv_unif", "aux_weight": 0.01}
MODELS["CNN-D512P+COS2"] = {**MODELS["CNN-D512P"], "aux": "embdiv_cos2", "aux_weight": 0.01}
MODELS["ViT-P8-666K+UNIF"] = {**MODELS["ViT-P8-666K"], "aux": "embdiv_unif", "aux_weight": 0.01}
MODELS["ViT-P8-666K+COS2"] = {**MODELS["ViT-P8-666K"], "aux": "embdiv_cos2", "aux_weight": 0.01}
MODELS["3DCNN+UNIF"] = {**MODELS["3DCNN"], "aux": "embdiv_unif", "aux_weight": 0.01}
MODELS["3DCNN+COS2"] = {**MODELS["3DCNN"], "aux": "embdiv_cos2", "aux_weight": 0.01}
MODELS["ViViT-P8-T2+UNIF"] = {**MODELS["ViViT-P8-T2"], "aux": "embdiv_unif", "aux_weight": 0.01}
MODELS["ViViT-P8-T2+COS2"] = {**MODELS["ViViT-P8-T2"], "aux": "embdiv_cos2", "aux_weight": 0.01}
# BL2 CLTT-Ref + UNIF (owner 2026-11-09): each BL2 attached-CLTT-Ref arm (CLTTA) with the EMBDIV uniformity term ADDED on
# the same encoder, aux "cltt_ref+embdiv_unif" (brain/aux/cltt_unif_aux.py): total = PPO + 1.0 x L_cltt_ref + lambda x
# L_unif. aux_weight stays 1.0 (CLTT's; the term and main() refuse anything else, so NETT_AUX_WEIGHT_OVERRIDE is REFUSED on
# these labels); lambda is the row's NETT_AUX_EMBDIV_WEIGHT (default 0.01), a knob refused on every other label. Each spec
# is its CLTT-Ref parent's with the aux key alone changed. Spelled out (not a loop): tools/mem_probe_condition.sh finds a
# label by its quoted literal in this file.
CLTT_UNIF_KEY = "cltt_ref+embdiv_unif"
MODELS["ViT-P8-666K+CLTT-Ref+UNIF"] = {**MODELS["ViT-P8-666K+CLTT-Ref"], "aux": "cltt_ref+embdiv_unif"}
MODELS["ViViT-P8-T2+CLTT-Ref+UNIF"] = {**MODELS["ViViT-P8-T2+CLTT-Ref"], "aux": "cltt_ref+embdiv_unif"}
MODELS["CNN-D512P+CLTT-Ref+UNIF"] = {**MODELS["CNN-D512P+CLTT-Ref"], "aux": "cltt_ref+embdiv_unif"}
MODELS["3DCNN-CLTT-Ref+UNIF"] = {**MODELS["3DCNN-CLTT-Ref"], "aux": "cltt_ref+embdiv_unif"}
CLTT_UNIF_PARENTS = {"ViT-P8-666K+CLTT-Ref+UNIF": "ViT-P8-666K+CLTT-Ref", "ViViT-P8-T2+CLTT-Ref+UNIF": "ViViT-P8-T2+CLTT-Ref",
                     "CNN-D512P+CLTT-Ref+UNIF": "CNN-D512P+CLTT-Ref", "3DCNN-CLTT-Ref+UNIF": "3DCNN-CLTT-Ref"}
for _lab, _parent in CLTT_UNIF_PARENTS.items():
    assert MODELS[_parent]["aux"] == "cltt_ref" and MODELS[_parent]["aux_weight"] == 1.0, _parent
    assert {k: v for k, v in MODELS[_lab].items() if k != "aux"} == {k: v for k, v in MODELS[_parent].items() if k != "aux"}, _lab
    assert MODELS[_lab]["aux"] == CLTT_UNIF_KEY, _lab
del _lab, _parent
assert {k for k, v in MODELS.items() if v.get("aux") == CLTT_UNIF_KEY} == set(CLTT_UNIF_PARENTS)
# BL2 RANDOM BRIGHTNESS / FIRST-LAYER LAYERNORM (owner 2026-11-04: "For binding, I'd like to train 6 brains of object 1
# on Random Brightness and 6 brains on 1st layer LayerNorm for 3DCNN + CLTT (attached)"). Each is BL2's attached
# VideoCLTTA arm, 3DCNN-CLTT-Ref, with ONE change:
#   +RB  = the `random_brightness` pre wrapper: one factor ~ U[0.7, 1.3] per env per TRAINING episode on every pixel,
#          clamped, before framestack (both stacked frames share it); test unaugmented (body/wrappers/brightness.py).
#   +LN1 = cfg stem_layernorm=True: a per-sample LayerNorm over the Conv3d stem map's C x H' x W', elementwise affine,
#          before cnn2d's first ReLU, at train and test (brain/encoders/compact_3dcnn.py).
# Spelled out (not a loop): tools/mem_probe_condition.sh finds a label by its quoted literal in this file.
MODELS["3DCNN-CLTT-Ref+RB"] = {**MODELS["3DCNN-CLTT-Ref"], "pre": ("random_brightness",)}
MODELS["3DCNN-CLTT-Ref+LN1"] = {**MODELS["3DCNN-CLTT-Ref"], "cfg": {**MODELS["3DCNN-CLTT-Ref"]["cfg"], "stem_layernorm": True}}
assert "pre" not in MODELS["3DCNN-CLTT-Ref"] and "stem_layernorm" not in MODELS["3DCNN-CLTT-Ref"]["cfg"]
assert MODELS["3DCNN-CLTT-Ref"]["cfg"] == MODELS_S162_3DCNN_REF

def _nas_int(lo: int, hi: int):
    return ("int", lambda v: lo <= v <= hi, f"an integer in {lo}..{hi}")


def _nas_float(lo: float, hi: float):
    return ("float", lambda v: lo <= v <= hi, f"a JSON float in {lo}..{hi}")


def _nas_one_of(kind: str, *vals):
    return (kind, lambda v: v in vals, f"one of {list(vals)}")


_NAS_BOOL = ("bool", lambda v: True, "a JSON bool")
_NAS_TRUE = ("bool", lambda v: v is True, "true (this family always stacks frames)")
_NAS_TYPES = {"int": int, "float": float, "bool": bool, "str": str, "list": list}
_NAS_VIT_TRUNK = {
    "features_dim": _nas_one_of("int", 512),
    "patch_size":   _nas_one_of("int", 8, 16),
    "embed_dim":    ("int", lambda v: True, "an integer (checked against num_heads)"),
    "num_heads":    _nas_one_of("int", 2, 3, 4, 6, 8),
    "depth":        _nas_int(1, 8),
    "mlp_ratio":    _nas_float(1.0, 4.0),
}
_NAS_VIT_KEYS = ("features_dim", "patch_size", "embed_dim", "num_heads", "depth", "mlp_ratio")

# label -> encoder, the registered label its BASE config reproduces, that base config (as the
# JSON a row would carry), and the schema. The bases are asserted below at import.
NAS_LABELS: dict[str, dict] = {
    "NAS-CNN": dict(
        encoder="nature_cnn", base_label="CNN2F",
        base={"features_dim": 512, "conv_dim": 75, "spatial_pool": True, "framestack": True},
        schema={"features_dim": _nas_one_of("int", 128, 256, 512), "conv_dim": _nas_int(16, 256),
                "spatial_pool": _NAS_BOOL, "framestack": _NAS_BOOL}),
    "NAS-3DCNN": dict(
        encoder="compact_3dcnn", base_label="3DCNN",
        base={"features_dim": 512, "conv_dim": 77, "stem_dim": 32, "mid_dim": 64,
              "stem_kernel_hw": 3, "framestack": True},
        schema={"features_dim": _nas_one_of("int", 256, 512), "conv_dim": _nas_int(16, 256),
                "stem_dim": _nas_int(16, 160), "mid_dim": _nas_int(32, 640),
                "stem_kernel_hw": _nas_one_of("int", 3, 5), "framestack": _NAS_TRUE}),
    "NAS-ViT": dict(
        encoder="compact_vit", base_label="ViT2F",
        base={"features_dim": 512, "patch_size": 16, "embed_dim": 144, "num_heads": 4, "depth": 3,
              "mlp_ratio": 2.0, "pool": "cls", "stem": "linear", "framestack": True},
        schema={**_NAS_VIT_TRUNK, "pool": _nas_one_of("str", "cls", "spatial"),
                "stem": _nas_one_of("str", "linear", "conv"), "framestack": _NAS_BOOL}),
    "NAS-ViViT": dict(
        encoder="compact_vivit", base_label="ViViT",
        base={"features_dim": 512, "patch_size": 16, "embed_dim": 144, "num_heads": 3, "depth": 3,
              "mlp_ratio": 2.0, "temporal_mode": "joint", "pool": "cls", "framestack": True},
        schema={**_NAS_VIT_TRUNK,
                "temporal_mode": _nas_one_of("str", "joint", "early", "factored", "late"),
                "pool": _nas_one_of("str", "cls"), "framestack": _NAS_TRUE}),
}
_NAS_SPATIAL_GRID = ("list", lambda v: v == [5, 4] and all(type(x) is int for x in v), "[5, 4] (the only grid dividing the 5x8 and "
                     "10x16 token grids at the 128x80 eye)")


def _nas_load(raw: str) -> dict:
    """Parse NETT_NAS_CFG. ⛔ A duplicated key is REFUSED: json.loads keeps the last one silently."""
    def _pairs(pairs):
        seen = [k for k, _ in pairs]
        dup = sorted({k for k in seen if seen.count(k) > 1})
        if dup:
            raise ValueError(f"NETT_NAS_CFG repeats key(s) {dup}; json would keep the last silently.")
        return dict(pairs)
    try:
        obj = json.loads(raw, object_pairs_hook=_pairs)
    except json.JSONDecodeError as e:
        raise ValueError(f"NETT_NAS_CFG is not valid JSON ({e}): {raw!r}") from None
    if type(obj) is not dict:
        raise ValueError(f"NETT_NAS_CFG must be a JSON object, got {type(obj).__name__}: {raw!r}")
    return obj


def nas_canonical(raw: str) -> str:
    """The row's cfg as ONE token: sorted keys, no spaces. Same rule as the `[NETT NAS]` line."""
    return json.dumps(_nas_load(raw), sort_keys=True, separators=(",", ":"))


def nas_spec(label: str, raw: str) -> dict:
    """NETT_NAS_CFG -> a MODELS-shaped spec (encoder, cfg, framestack) for a NAS label.

    Refuses (ValueError) a missing key, an unknown key, a wrong JSON type and an out-of-range
    value -- never clamps, never fills a default: a search point the encoder did not run is
    worse than no search point.
    """
    fam = NAS_LABELS[label]
    c = _nas_load(raw)
    schema = dict(fam["schema"])
    if label == "NAS-ViT" and c.get("pool") == "spatial":
        schema["spatial_grid"] = _NAS_SPATIAL_GRID
    # ⚠ STALE REASON, KEPT REFUSAL (workspace DECISIONS §173): CompactViViT's spatial head now pools
    # deterministically (DeterministicAvgPool2d, refusing a non-dividing grid at construction), so the
    # message below no longer describes the code. The refusal stays because the NAS-ViViT search space
    # was not reopened -- its schema samples no spatial_grid -- and reopening it is an owner call.
    # tests/test_nas_labels.py pins the message text.
    if label == "NAS-ViViT" and c.get("pool") == "spatial":
        raise ValueError("NAS-ViViT: pool 'spatial' is refused -- CompactViViT's spatial head uses "
                         "adaptive pooling, whose CUDA backward is nondeterministic. Use 'cls'.")
    unknown, missing = sorted(set(c) - set(schema)), sorted(set(schema) - set(c))
    if unknown or missing:
        raise ValueError(f"{label}: NETT_NAS_CFG keys wrong -- unknown {unknown}, missing {missing}. "
                         f"Allowed and required: {sorted(schema)}.")
    for k, (kind, ok, want) in schema.items():
        v = c[k]
        if type(v) is not _NAS_TYPES[kind] or not ok(v):
            raise ValueError(f"{label}: NETT_NAS_CFG {k}={json.dumps(v)} -- must be {want}.")
    if label in ("NAS-ViT", "NAS-ViViT"):
        e, h = c["embed_dim"], c["num_heads"]
        if e % h:
            raise ValueError(f"{label}: embed_dim={e} is not divisible by num_heads={h}.")
        if not 16 <= e // h <= 64:
            raise ValueError(f"{label}: embed_dim/num_heads={e // h} -- must be in 16..64.")

    if label == "NAS-CNN":
        cfg = {"trainable": True, "features_dim": c["features_dim"], "conv_dim": c["conv_dim"],
               "spatial_pool": c["spatial_pool"]}
    elif label == "NAS-3DCNN":
        cfg = {**_3DCNN_BASE_CFG, **{k: c[k] for k in
                                     ("features_dim", "conv_dim", "stem_dim", "mid_dim", "stem_kernel_hw")}}
    elif label == "NAS-ViT":
        cfg = {**(VIT_SP_RECT if c["pool"] == "spatial" else VIT_CFG),
               **{k: c[k] for k in (*_NAS_VIT_KEYS, "pool", "stem")}}
    else:
        cfg = {**VIVIT_CFG, **{k: c[k] for k in (*_NAS_VIT_KEYS, "temporal_mode", "pool")}}
    return dict(encoder=fam["encoder"], cfg=cfg, framestack=c["framestack"])


def resolve_spec(model: str) -> dict:
    """The spec `main` runs: MODELS[model] for a registered label, `nas_spec` for a NAS label.

    ⛔ NETT_NAS_CFG is REFUSED on any registered label, empty value included: nothing would read
    it, and the row's search point would file under that label's fixed model.
    """
    raw = os.environ.get("NETT_NAS_CFG")
    if model in NAS_LABELS:
        if raw is None:
            raise ValueError(f"{model} takes its encoder from NETT_NAS_CFG (a JSON object), which is "
                             "unset. A NAS label has no default model.")
        return nas_spec(model, raw)
    if raw is not None:
        raise ValueError(f"NETT_NAS_CFG is set but {model!r} is not a NAS label {sorted(NAS_LABELS)}; "
                         "nothing would read it. Unset it, or use a NAS label.")
    return MODELS[model]


# ⛔ A NAS LABEL MUST NOT SHADOW A REGISTERED ONE, and each family's BASE must be its registered
# label's model: same encoder, same framestack, and every registered cfg key at the registered
# value. The keys the base ADDS are encoder defaults (stem_dim, spatial_pool, ...); that they are
# the constructor's defaults -- and the parameter counts -- is pinned in tests/test_nas_labels.py,
# which can import the encoders. This file does not, at import.
assert not set(NAS_LABELS) & set(MODELS), sorted(set(NAS_LABELS) & set(MODELS))
for _lbl, _fam in NAS_LABELS.items():
    _s, _r = nas_spec(_lbl, json.dumps(_fam["base"])), MODELS[_fam["base_label"]]
    assert (_s["encoder"], _s["framestack"]) == (_r["encoder"], _r["framestack"]), _lbl
    assert {k: _s["cfg"].get(k) for k in _r["cfg"]} == _r["cfg"], (
        f"{_lbl}'s base no longer reproduces {_fam['base_label']!r}:\n"
        f"  nas  {_s['cfg']}\n  reg  {_r['cfg']}")
del _lbl, _fam, _s, _r

# experiment -> (design sheet, media dir, default imprint per goal). parsing and
# viewinvariance use the .mov sheet variants: the base .webm sheets reference clips
# that DO NOT EXIST on disk, so the env disables video (blank monitors) and the
# imprinting stimulus is destroyed (root cause of the June campaign's ~chance
# parsing/viewinvariance scores). viewinvariance's .mov sheet lives under
# examples/orch_sheets/ (generated to reference the on-disk .mov clips), not the media root.
EXPERIMENTS: dict[str, tuple[str, str, str]] = {
    "binding":        (f"{VIDEOS}/binding/DesignSheet_Binding.csv",     f"{VIDEOS}/binding/videos",        "Object1"),
    "parsing":        (f"{VIDEOS}/parsing/DesignSheet_Parsing_mov.csv", f"{VIDEOS}/parsing/videos",        "fork-1"),
    "viewinvariance": (f"{_HERE}/orch_sheets/DesignSheet_ViewInvariance_mov.csv",
                       f"{VIDEOS}/viewinvariance/videos", "Fork_Front"),
}


def segmentation_wrappers(spec: dict) -> list[str]:
    """Body order is innermost first; only pair-based segmenters go last.

    ⛔ THIS IS THE ONLY PLACE BODY WRAPPERS ARE CHOSEN, AND THERE IS NO ENVIRONMENT HOOK.
    `NETT_BODY_WRAPPERS` does not exist and never has -- a queue row naming it would launch
    happily, log the experimental label, and run the CONTROL, which is a difference with no
    symptom. A wrapper reaches an arm by being declared in that arm's MODELS entry, so the
    model NAME always says which wrappers ran.

    `pre` holds wrappers that must sit INNERMOST, before framestack and before any
    segmenter -- `lumnorm` is one: it standardises each raw frame, and every downstream
    consumer (segmenters included) must see the standardised version, not the raw one.
    """
    pre = list(spec.get("pre", ()))
    seg = [spec["seg"]] if spec.get("seg") else []
    stack = ["framestack"] if spec["framestack"] else []
    body = stack + seg if spec.get("seg_after") else seg + stack
    return pre + body


def export_seg_flow(model: str, spec: dict) -> None:
    """Export the arm's U35 flow source (`seg_flow`) to NETT_GWM_FLOW, the only place it is set.

    Same contract as `seg_queries`: the arm's spec decides, never a shell. A row setting
    NETT_GWM_FLOW to anything else, or on an arm with no `seg_flow`, is REFUSED rather than popped
    -- either would run a different flow source under this label.
    """
    row = os.environ.get("NETT_GWM_FLOW")
    if spec.get("seg_flow") is not None:
        if row is not None and row.strip().lower() != spec["seg_flow"]:
            raise ValueError(f"arm {model!r} fixes seg_flow={spec['seg_flow']!r}; NETT_GWM_FLOW={row!r} "
                             "contradicts it. The model NAME carries the flow source -- unset the knob.")
        os.environ["NETT_GWM_FLOW"] = str(spec["seg_flow"])
    elif row is not None:
        raise ValueError(f"NETT_GWM_FLOW={row!r} is set but arm {model!r} has no seg_flow; nothing "
                         "would read it and the arm would run under a flow label it does not have.")


def refuse_stray_xsp_knobs(model: str, spec: dict) -> None:
    """A NETT_XSP_* knob on a label whose encoder is not "xsp" is read by NOTHING: the arm would
    train its own model under a row that names an XSP config. Refuse it (the NETT_GWM_FLOW rule)."""
    if spec.get("encoder") == "xsp":
        return
    stray = sorted(k for k in os.environ if k.startswith("NETT_XSP_"))
    if stray:
        raise ValueError(f"{stray} set but arm {model!r} is not an XSP arm (encoder "
                         f"{spec.get('encoder')!r}); nothing would read them. Unset them.")


def refuse_stray_xsp2_knobs(model: str, spec: dict) -> None:
    """A NETT_XSP2_* knob on a label whose encoder is not "xsp2" is read by NOTHING (the
    refuse_stray_xsp_knobs rule; that function already refuses NETT_XSP_* on an XSP2 arm)."""
    if spec.get("encoder") == "xsp2":
        return
    stray = sorted(k for k in os.environ if k.startswith("NETT_XSP2_"))
    if stray:
        raise ValueError(f"{stray} set but arm {model!r} is not an XSP2 arm (encoder "
                         f"{spec.get('encoder')!r}); nothing would read them. Unset them.")


def refuse_stray_slot_recon_knobs(model: str, spec: dict) -> None:
    """A NETT_SLOTRECON_* knob on a label whose aux is not "slot_recon" is read by NOTHING (the xsp2 rule)."""
    if spec.get("aux") == "slot_recon":
        return
    stray = sorted(k for k in os.environ if k.startswith("NETT_SLOTRECON_"))
    if stray:
        raise ValueError(f"{stray} set but arm {model!r} is not a slot_recon arm (aux "
                         f"{spec.get('aux')!r}); nothing would read them. Unset them.")


def refuse_stray_stp_knobs(model: str, spec: dict) -> None:
    """A NETT_STP_* knob on a label whose aux is not "stp" is read by NOTHING (the xsp2 rule)."""
    if spec.get("aux") == "stp":
        return
    stray = sorted(k for k in os.environ if k.startswith("NETT_STP_"))
    if stray:
        raise ValueError(f"{stray} set but arm {model!r} is not an STP-E arm (aux "
                         f"{spec.get('aux')!r}); nothing would read them. Unset them.")


def refuse_stray_embdiv_knobs(model: str, spec: dict) -> None:
    """A NETT_AUX_EMBDIV_* knob on a label whose aux is not embdiv_unif / embdiv_cos2 is read by NOTHING (the xsp2 rule)."""
    if spec.get("aux") == CLTT_UNIF_KEY:     # the "+CLTT-Ref+UNIF" labels' uniformity term reads them too
        return
    if spec.get("aux") in ("embdiv_unif", "embdiv_cos2"):
        return
    stray = sorted(k for k in os.environ if k.startswith("NETT_AUX_EMBDIV_"))
    if stray:
        raise ValueError(f"{stray} set but arm {model!r} is not an embdiv arm (aux "
                         f"{spec.get('aux')!r}); nothing would read them. Unset them.")


def refuse_embdiv_weight_knob(model: str, spec: dict) -> None:
    """NETT_AUX_EMBDIV_WEIGHT is lambda inside the "+CLTT-Ref+UNIF" aux (cltt_unif_aux.py) and nothing else reads it: on any
    other label -- a plain "+UNIF" arm included, whose lambda is NETT_AUX_WEIGHT_OVERRIDE -- the arm would run at a weight
    its row does not name. Refuse it (the xsp2 rule). On a "+CLTT-Ref+UNIF" label it is REQUIRED: unset would run at the
    term's 0.01 default, a lambda no row names (the term's default exists only for the registry sweep)."""
    if spec.get("aux") == CLTT_UNIF_KEY:
        if not os.environ.get("NETT_AUX_EMBDIV_WEIGHT", "").strip():
            raise ValueError(f"NETT_AUX_EMBDIV_WEIGHT unset on {model!r}: a +CLTT-Ref+UNIF arm must name its uniformity "
                             "weight lambda (the term's 0.01 default is for the registry sweep only). Set it.")
        return
    if os.environ.get("NETT_AUX_EMBDIV_WEIGHT") is not None:
        raise ValueError(f"NETT_AUX_EMBDIV_WEIGHT set but arm {model!r} is not a +CLTT-Ref+UNIF arm (aux {spec.get('aux')!r}); "
                         "nothing would read it (a +UNIF arm's lambda is NETT_AUX_WEIGHT_OVERRIDE). Unset it.")


def refuse_cltt_unif_weight_override(model: str, spec: dict) -> None:
    """On a "+CLTT-Ref+UNIF" label the aux weight is CLTT's and must stay 1.0: NETT_AUX_WEIGHT_OVERRIDE would silently rescale
    CLTT (lambda is NETT_AUX_EMBDIV_WEIGHT). Refuse it. Empty = unset, as main() reads it (`or`)."""
    if spec.get("aux") == CLTT_UNIF_KEY and os.environ.get("NETT_AUX_WEIGHT_OVERRIDE"):
        raise ValueError(f"NETT_AUX_WEIGHT_OVERRIDE set on {model!r}: its aux weight is CLTT-Ref's 1.0 and must not move. "
                         "Set the uniformity weight lambda with NETT_AUX_EMBDIV_WEIGHT instead.")


def stp_encoder_cfg(spec: dict, fov_deg: float) -> dict:
    """The encoder cfg the brain gets: ``spec["cfg"]`` itself (the same object) for every encoder but "stp_e";
    for "stp_e", a copy with the RESOLVED aperture as ``fov_deg``, because its az/el grid -- and so the policy
    CNN's Linear -- is a function of the field of view (encoders/stp_e.py). Resolved here, never typed: the
    encoder refuses a missing value, and a cfg that already names one refuses rather than being overwritten."""
    if spec.get("encoder") != "stp_e":
        return spec["cfg"]
    if "fov_deg" in spec["cfg"]:
        raise ValueError("an stp_e cfg must not carry fov_deg; main() writes the resolved camera aperture.")
    return {**spec["cfg"], "fov_deg": float(fov_deg)}


def _slug(s: str) -> str:
    return s.replace("+", "").replace("-", "").replace(" ", "")



def _camera_fov_override() -> float | None:
    """The DELIBERATE aperture override, or ``None`` to defer.

    ``None`` is the normal answer. It means the aperture comes from its single
    declaration, ``nett_isaac.nett_env_cfg.ObservationCfg.fov`` (300.0 deg), rather than
    from a number typed into this driver. See the note in ``main`` for why a literal here
    is a trap rather than a convenience.
    """
    raw = os.environ.get("NETT_CAMERA_FOV", "").strip()
    return float(raw) if raw else None


def _resolved_camera_fov() -> float:
    """The aperture that will ACTUALLY run, for labelling and provenance.

    Resolved rather than assumed: an override wins, otherwise the value is read back from
    the one declaration. Never hardcode this into a tag -- a tag carrying the number
    someone typed instead of the number that ran is precisely how a 150 deg corpus came to
    be reported as 300 deg.
    """
    override = _camera_fov_override()
    if override is not None:
        return override

    # KIT-FREE ON PURPOSE. ``nett_env_cfg`` imports ``isaaclab``, which cannot be imported
    # before ``SimulationApp`` exists -- and this runs while the wandb tags are being
    # built, long before the boot. That import barrier is *why* the aperture was hardcoded
    # here in the first place. So read the declaration from its source text instead.
    #
    # It FAILS LOUDLY if the declaration moves. It must never fall back to a literal: a
    # silent fallback is exactly the failure being fixed.
    import re
    from nett_isaac import lens as _lens
    cfg_src = Path(_lens.__file__).with_name("nett_env_cfg.py")
    text = cfg_src.read_text(encoding="utf-8")
    cls = re.search(r"^class ObservationCfg\b.*?(?=^class |\Z)", text, re.S | re.M)
    if cls is None:
        raise SystemExit(f"cannot locate class ObservationCfg in {cfg_src}: the aperture "
                         f"declaration moved. Refusing to guess the field of view.")
    m = re.search(r"^\s*fov\s*:\s*float\s*=\s*([0-9.]+)", cls.group(0), re.M)
    if m is None:
        raise SystemExit(f"cannot read ObservationCfg.fov from {cfg_src}: the aperture "
                         f"declaration changed shape. Refusing to guess the field of view.")
    declared = float(m.group(1))

    # ``lens.DEFAULT_FOV_H_DEG`` is an INDEPENDENT literal -- nett_env_cfg does not import
    # it -- so the two can drift, which is the documented failure mode.
    if float(_lens.DEFAULT_FOV_H_DEG) != declared:
        # ⛔ NOT ``log``: that name is a LOCAL of main(), so this line raised NameError -- and it
        # raised on the ONE path the warning exists to report. Found by seat:insect, who forced the
        # drift rather than trusting a clean default run. The safety check crashed exactly when it
        # was the only thing standing between us and a second silent aperture divergence.
        logging.getLogger("nett.campaign").warning(
            "APERTURE DECLARATIONS DISAGREE: nett_env_cfg.ObservationCfg.fov=%g but "
            "lens.DEFAULT_FOV_H_DEG=%g. These are independent literals; LensSpec uses the "
            "cfg value when present and lens's only as a fallback. Using %g.",
            declared, float(_lens.DEFAULT_FOV_H_DEG), declared)
    return declared



_ENV_TRUE = frozenset(("1", "true", "yes", "on"))
_ENV_FALSE = frozenset(("", "0", "false", "no", "off"))


def _train_decision_period() -> int:
    """NETT_TRAIN_DECISION_PERIOD as an integer >= 1; anything else REFUSES (never ignored)."""
    raw = os.environ.get("NETT_TRAIN_DECISION_PERIOD", "")
    try:
        value = int(raw)
    except ValueError:
        raise ValueError(f"NETT_TRAIN_DECISION_PERIOD={raw!r}: expected an integer >= 1") from None
    if value < 1 or str(value) != raw.strip():
        raise ValueError(f"NETT_TRAIN_DECISION_PERIOD={raw!r}: expected an integer >= 1")
    return value


def _decision_loop_env_kwargs() -> dict:
    """NETT_DECISION_LOOP=P -> {"decision_period": P} for EVERY phase (workspace DECISIONS §114). Unset -> {}.

    The agent-side loop (brain.env_wrappers.DecisionLoopEnvWrapper) and the env must run the same P, train
    and test alike ("1. Same 3-step loop"), so this sets the all-phase ``decision_period`` -- not the
    train-only §108 override. Both at once would be two periods in one row: refused.
    """
    from nett_skrl.brain.env_wrappers import decision_loop_period

    period = decision_loop_period()
    if period is None:
        return {}
    if os.environ.get("NETT_TRAIN_DECISION_PERIOD", "").strip():
        raise ValueError(
            "NETT_DECISION_LOOP and NETT_TRAIN_DECISION_PERIOD are both set: the loop runs the same period "
            "in train and test (DECISIONS §114); the train-only period (§108) is a different design. Pick one.")
    return {"decision_period": period}


def _env_flag(name: str, default: bool = False) -> bool:
    """Boolean env var that FAILS LOUD on anything it does not recognise.

    ⛔ THE FIRST VERSION OF THIS WAS FAIL-OPEN -- ``not in ("", "0", "false", "no", "off")``
    -- so ``0.0``, ``disabled``, ``none``, ``O``, ``2`` and the typo ``flase`` all read as
    TRUE. seat:lion caught it in review. A deny-list makes every misspelling mean "on",
    which is the silent-wrong-default failure this fleet has now hit three times in one
    night from one side or the other.
    ⭐ A bare allow-list would only move the silence to the other side: ``flase`` would
    then silently mean OFF. So this raises instead. The variable is new, nothing legacy
    sets it, and a typo'd flag should stop a launch rather than quietly pick either answer.
    """
    raw = os.environ.get(name)
    if raw is None:
        return default
    v = raw.strip().lower()
    if v in _ENV_TRUE:
        return True
    if v in _ENV_FALSE:
        return False
    raise ValueError(
        f"{name}={raw!r} is not a recognised boolean. "
        f"Use one of {sorted(_ENV_TRUE)} or {sorted(_ENV_FALSE)}."
    )


def eye_resolution_override(res: int):
    """The eye camera ``(width, height)`` from ``NETT_EYE_RES``, or ``None`` = repo B's default.

    ⛔ WHY THIS EXISTS: ``NETT_RES`` is copied to ``observation.input_resolution`` only. Repo B's
    ``ObservationCfg.eye_resolution`` defaults to ``(128, 80)`` and ``lens.eye_resolution`` returns it
    whenever it is set, so ``input_resolution`` never reaches the camera. A ``NETT_RES=256`` run
    rendered 128x80 while its manifest and log said ``res=256`` -- so any value but 128 is refused.
    """
    raw = os.environ.get("NETT_EYE_RES", "").strip()
    if not raw:
        if res != 128:
            raise SystemExit(
                f"NETT_RES={res} does not reach the camera: repo B's ObservationCfg.eye_resolution "
                "(128x80) wins over input_resolution. Set NETT_EYE_RES=WIDTHxHEIGHT (16:10) instead.")
        return None
    try:
        w, h = (int(v) for v in raw.lower().split("x"))
    except ValueError:
        raise SystemExit(f"NETT_EYE_RES={raw!r}: expected WIDTHxHEIGHT, e.g. 256x160") from None
    if w <= 0 or h <= 0:
        raise SystemExit(f"NETT_EYE_RES={raw!r}: must be positive and 16:10 (e.g. 256x160, 448x280).")
    if w * 10 != h * 16:
        if not _env_flag("NETT_EYE_ASPECT_FREE"):
            raise SystemExit(
                f"NETT_EYE_RES={raw!r}: must be positive and 16:10 (e.g. 256x160, 448x280). The fisheye "
                "is isotropic, so another aspect ratio changes the vertical field of view, not only "
                "the pixel count. Set NETT_EYE_ASPECT_FREE=1 to ask for that on purpose.")
        logging.getLogger("nett.campaign").warning("NETT_EYE_ASPECT_FREE=1: eye %dx%d is not 16:10, so its VERTICAL field of view "
                    "differs from every 16:10 arm (the fisheye is isotropic)", w, h)
    return (w, h)

def log_std_model_cfg_from_env() -> dict:
    """NETT_MAX_LOG_STD -> extra ``model`` cfg keys. Unset = {} (skrl clamps log-std at 2);
    "none" = no clamp (SB3 parity); a float = clamp there."""
    v = os.environ.get("NETT_MAX_LOG_STD", "").strip().lower()
    if not v:
        return {}
    if v == "none":
        return {"clip_log_std": False}
    return {"max_log_std": float(v)}


def learning_epochs_from_env() -> int:
    """NETT_LEARNING_EPOCHS -> PPO passes over each rollout. Unset = 10, the campaign value.

    Exists for the owner's envs-per-brain probe (2026-09-28, FINDINGS §4dh.44h.33): doubling
    envs per brain doubles the rollout and halves the number of updates, and doubling the
    epochs restores the gradient-step count, at twice the update compute."""
    raw = os.environ.get("NETT_LEARNING_EPOCHS", "").strip()
    if not raw:
        return 10
    try:
        n = int(raw)
    except ValueError:
        raise ValueError(f"NETT_LEARNING_EPOCHS={raw!r}: expected a positive integer") from None
    if n < 1:
        raise ValueError(f"NETT_LEARNING_EPOCHS={raw!r}: expected a positive integer")
    return n


def feature_attn_from_env(hidden_sizes: list[int]) -> dict | None:
    """NETT_FEATURE_ATTN -> the model cfg's ``feature_attn`` dict, fully resolved; unset = None.

    "1" takes every default; "dim=64,heads=4,blocks=1,group=1,mlp_ratio=2" sets any subset. The
    RESOLVED dict is returned (defaults filled) so the log and campaign_timing.json name every
    value the arm ran with. Refuses alongside a non-empty NETT_HIDDEN_SIZES: the attention trunk
    replaces the MLP trunk, so the pair would be ambiguous."""
    raw = os.environ.get("NETT_FEATURE_ATTN", "").strip()
    if not raw:
        return None
    from nett_skrl.brain.models.utils.feature_attn import resolve_feature_attn
    if hidden_sizes:
        raise ValueError(f"NETT_FEATURE_ATTN={raw!r} with NETT_HIDDEN_SIZES={hidden_sizes}: the attention "
                         "head replaces the MLP trunk; unset NETT_HIDDEN_SIZES")
    cfg: dict = {}
    if raw != "1":
        for part in raw.split(","):
            k, sep, v = part.partition("=")
            k, v = k.strip(), v.strip()
            if not sep or not k or not v:
                raise ValueError(f"NETT_FEATURE_ATTN={raw!r}: expected '1' or key=value pairs, e.g. "
                                 "'dim=64,heads=4,blocks=1,group=1'")
            if k in cfg:
                raise ValueError(f"NETT_FEATURE_ATTN={raw!r}: {k} given twice")
            try:
                cfg[k] = float(v) if k == "mlp_ratio" else int(v)
            except ValueError:
                raise ValueError(f"NETT_FEATURE_ATTN={raw!r}: {k}={v!r} is not a number") from None
    return resolve_feature_attn(cfg)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="[%(name)s] %(levelname)s: %(message)s")
    log = logging.getLogger("nett.campaign")

    model = os.environ.get("NETT_MODEL", "")
    if model not in MODELS and model not in NAS_LABELS:
        log.error("NETT_MODEL=%r invalid; choose from %s", model, list(MODELS) + list(NAS_LABELS))
        return 2
    exp = os.environ.get("NETT_EXPERIMENT", "binding")
    if exp not in EXPERIMENTS:
        log.error("NETT_EXPERIMENT=%r invalid; choose from %s", exp, list(EXPERIMENTS))
        return 2

    # MODELS[model] for every registered label (and NETT_NAS_CFG refused); the validated
    # NETT_NAS_CFG for a NAS label. See NAS LABELS above.
    spec = resolve_spec(model)
    nas_cfg = nas_canonical(os.environ["NETT_NAS_CFG"]) if model in NAS_LABELS else None
    if nas_cfg is not None:
        log.info("NAS %s cfg=%s -> encoder=%s cfg=%s framestack=%s", model, nas_cfg,
                 spec["encoder"], spec["cfg"], spec["framestack"])
    # NETT_FRAMESTACK_SHUFFLE is read by the FrameStack wrapper; an arm without one would log the
    # shuffle label and run the CONTROL. Refuse it (DECISIONS §63).
    if os.environ.get("NETT_FRAMESTACK_SHUFFLE", "").strip() and not spec["framestack"]:
        raise ValueError(f"NETT_FRAMESTACK_SHUFFLE is set but {model} has no frame stack (framestack=False).")
    sheet, media, default_imprint = EXPERIMENTS[exp]
    imprint = os.environ.get("NETT_IMPRINT", default_imprint)
    # `brains_per_process` (NETT_BRAINS) brains run as skrl agents inside ONE process on
    # ONE GPU, sharing one env (disjoint slices — no crossover). NETT_BRAIN_OFFSET shifts
    # the brain/seed index, so a SINGLE-BRAIN topology (NETT_BRAINS=1 with offsets 0..N-1
    # across N processes) reproduces the N-brain run, and campaign_run.py can PACK several
    # such processes per GPU. This folds the former orch_run_single.py.
    # NOTE brain_id_offset hash-mixes the whole task seed (runtime/task.py), so a
    # single-brain-offset-b run is NOT yet bit-identical to brain b of a multi-brain run;
    # the unified global-brain-id seeding is the determinism-plan's job (do it there).
    device = int(os.environ.get("NETT_DEVICE", "0"))
    # 7, not 8: 7 x 16 envs = 112 = an 11x11 SQUARE tile grid. 8 x 16 = 128
    # tiles 12x11 and distorts the fisheye (Isaac Sim #488).
    brains = int(os.environ.get("NETT_BRAINS", "7"))
    offset = int(os.environ.get("NETT_BRAIN_OFFSET", "0"))
    # ⛔ The Unity-parity segmenter schedule (segmentation.py) counts frames through ONE wrapper,
    # which sees every brain's envs: at brains > 1 it would fire num_brains x per PPO update, and
    # the reference trained one segmenter per brain besides. One brain per process, refused else.
    if os.environ.get("NETT_SEG_CADENCE", "online").strip().lower() == "rollout" and brains != 1:
        raise ValueError(f"NETT_SEG_CADENCE=rollout needs NETT_BRAINS=1 (got {brains}).")
    train_eps = int(os.environ.get("NETT_TRAIN_EPS", "2000"))
    max_envs = int(os.environ.get("NETT_MAX_ENVS", "112"))
    # 128 stands by decision (see nett_env_cfg.ObservationCfg.input_resolution).
    res = int(os.environ.get("NETT_RES", "128"))
    eye_res = eye_resolution_override(res)
    # Overridable (defaults preserve the existing campaign behavior; single-brain runs
    # that reproduce orch_run_single set these). reward_types default = closeness only.
    reward_types = [r.strip() for r in
                    os.environ.get("NETT_REWARD_TYPES", "closeness").split(",") if r.strip()]

    # ── Arm knobs. campaign/launch_arm.sh sets these per arm; without them the launcher
    # would set an env var this driver silently ignores, which is strictly worse than one
    # it never sets -- the name says one thing and the data is another. (That exact class
    # of bug ran Object1 into a directory named `object2` on 2026-07-31.)
    #
    # NETT_HIDDEN_SIZES: comma-separated policy-head MLP trunk (value trunk too), e.g. "64,64" or "[64,64]".
    # ⭐ DEFAULT [64, 64] (owner 2026-10-27, workspace PROGRAM_BIND16 HEADRL): unset or "" = [64, 64];
    # "[]" = LINEAR (the previous campaign default). On frozen offline-CLTT encoders the linear head
    # gave 0 / 6 binders under RL and any hidden layer 15 / 18 ([64, 64] 6 / 6, Fisher p = .002).
    # History: [64,64] was defaulted 2026-07-30 and reverted the same day (Unity head effect did not
    # transfer at n=8, Welch p = 0.51; NEXT_STEPS.md §G5). NETT_FEATURE_ATTN set with NETT_HIDDEN_SIZES
    # unset keeps the attention head alone (no trunk), as before.
    _hs = os.environ.get("NETT_HIDDEN_SIZES", "").strip()
    if not _hs:
        hidden_sizes = [] if os.environ.get("NETT_FEATURE_ATTN", "").strip() else [64, 64]
    else:
        _inner = _hs[1:-1] if (_hs.startswith("[") and _hs.endswith("]")) else _hs
        hidden_sizes = [int(x) for x in _inner.split(",") if x.strip()]
    # A label that carries its own head (MATCHED_HEAD, DECISIONS §92) owns the trunk outright: a
    # NETT_HIDDEN_SIZES or NETT_FEATURE_ATTN beside it would be read by nothing, so it refuses.
    head = spec.get("head")
    if head is not None:
        stray = sorted(k for k in ("NETT_HIDDEN_SIZES", "NETT_FEATURE_ATTN") if os.environ.get(k, "").strip())
        if stray:
            raise ValueError(f"{stray} set but {model!r} carries its own head {head}; nothing would read them. Unset them.")
        hidden_sizes = list(head["hidden_sizes"])
    # NETT_FEATURE_ATTN (owner request 2026-10-04): unset = no key in the model cfg at all, so the
    # MLP trunk above is byte-identical. "1" = the defaults in feature_attn.FEATURE_ATTN_DEFAULTS;
    # "dim=64,heads=4,blocks=1,group=1,mlp_ratio=2" sets any of them. Replaces the trunk with
    # self-attention across the encoder feature's coordinates; refuses with NETT_HIDDEN_SIZES set.
    feature_attn = feature_attn_from_env(hidden_sizes)
    if feature_attn is not None and int(spec["cfg"].get("features_dim", 0)) % feature_attn["group"]:
        # Fail here, before Kit boots, not inside the spawn child at model construction.
        raise ValueError(f"NETT_FEATURE_ATTN group={feature_attn['group']} does not divide {model}'s "
                         f"features_dim={spec['cfg'].get('features_dim')}")
    # NETT_ENTROPY: PPO entropy_loss_scale. 0.01 is the validated SB3/Unity value.
    # ⚠ 0.03 was tested at n=56: it moves the LOCK but not binding (`learn_frac` 12/56 in
    # both arms, p = 1.00), loosening |sp| exactly where the cue is unusable. A lever on the
    # measurability of the shape conditions, not on binding. SIDE_LOCK Phase 8.
    entropy = float(os.environ.get("NETT_ENTROPY", "0.01"))
    # UNITY-PARITY KNOBS (2026-09-24, FINDINGS 4dh.44a; replica audit). Unset = unchanged.
    # NETT_MAX_LOG_STD: policy log-std clamp. A float caps it there; "none" removes the clamp
    # (SB3 has none: the Unity rA10 policies ended at log_std 4.4-5.3). Unset keeps skrl's 2.0.
    # NETT_KL_THRESHOLD: skrl's KL early stop; "0" disables it (SB3 target_kl=None). Default 0.5.
    log_std_model_cfg = log_std_model_cfg_from_env()
    kl_threshold = float(os.environ.get("NETT_KL_THRESHOLD", "0.5"))
    # ★ RECORD THE EVALUATION ACTION MODE WITH THE RUN. NETT_EVAL_STOCHASTIC (read in
    # brain/trainer.py) decides whether test-time actions are the Gaussian policy's MEAN or
    # a SAMPLE, and with a fixed test start pose the mean makes every episode of a condition
    # a bit-identical replay -- a binary readout instead of a graded preference. So it
    # changes what the scores MEAN, not just their noise. On 2026-07-29 a stochastic retest
    # was compared against a deterministic summary with nothing on disk saying which
    # protocol produced which number; this driver must never leave that ambiguity again.
    from nett_skrl.brain.trainer import eval_stochastic_enabled
    eval_stochastic = eval_stochastic_enabled()

    _rollouts_for_budget = int(os.environ.get("NETT_ROLLOUTS", "8000"))

    # The aux loss is read from the environment by agent_factory; set it here so the
    # whole process tree (incl. brain subprocesses) inherits it.
    #
    # This dispatch was `== "vicreg"` until 2026-08-28, which meant an arm declared
    # with any other aux fell to the else branch and had NETT_AUX_LOSS popped -- so
    # every aux except vicreg was unreachable through this launcher, and `export
    # NETT_AUX_LOSS=...` could not fix it because defeating a shell-set value is the
    # pop's whole purpose. Generalised so `"aux": <kind>` in a MODELS spec works for
    # any kind agent_factory/ppo_aux know about (simclr, vicreg, cltt, ...).
    #
    # aux_weight defaults to 1.0, preserving the standing VICReg directive; declare
    # `"aux_weight": <float>` in the spec to override per arm. Forced here so an
    # inherited campaign-wide default cannot override the arm's own setting.
    # This line of work tests ENCODERS AND LOSSES, never rewards. Every arm runs the
    # environment's own extrinsic reward, unmodified. A `reward` key in a MODELS spec
    # would route the arm through IntrinsicRewardAdapter and add a per-step bonus to
    # that extrinsic signal, which would make its scores incomparable with every other
    # arm's. Refuse it here rather than let it be discovered in a scoreboard.
    if spec.get("reward"):
        raise ValueError(
            f"arm {model!r} declares reward={spec['reward']!r}. Custom rewards are not "
            f"used in this campaign -- express the objective as an auxiliary loss "
            f'(\'"aux": <kind>\') so it shapes the encoder instead of the reward.'
        )

    # The seg wrapper reads its slot count from the environment, and the launcher
    # builds body wrappers with the env ALONE -- so the arm's choice has to be
    # exported here or every arm silently runs the default. POP when unset: a stale
    # NETT_SEG_QUERIES from a shared shell would otherwise decide the arm.
    if spec.get("seg_queries") is not None:
        os.environ["NETT_SEG_QUERIES"] = str(spec["seg_queries"])
    else:
        os.environ.pop("NETT_SEG_QUERIES", None)
    export_seg_flow(model, spec)
    refuse_stray_xsp_knobs(model, spec)
    refuse_stray_xsp2_knobs(model, spec)
    refuse_stray_slot_recon_knobs(model, spec)
    refuse_stray_stp_knobs(model, spec)
    refuse_stray_embdiv_knobs(model, spec)
    refuse_embdiv_weight_knob(model, spec)
    refuse_cltt_unif_weight_override(model, spec)

    aux_kind = spec.get("aux")
    if aux_kind:
        os.environ["NETT_AUX_LOSS"] = str(aux_kind)
        # NETT_AUX_WEIGHT_OVERRIDE: replaces the spec's aux_weight for a DIAGNOSTIC arm (2026-09-21
        # owner diagnostic: aux-weight dose on a fixed model). Unset = the spec's value, unchanged.
        # The spec stays the record of the model; the override is recorded by the launcher's environ
        # capture and must be named in the queue row.
        os.environ["NETT_AUX_WEIGHT"] = os.environ.get("NETT_AUX_WEIGHT_OVERRIDE") or str(spec.get("aux_weight", 1.0))
    else:
        # ensure no stray aux leaks in from a shared shell. BOTH keys: popping the
        # kind alone leaves a stale weight behind, which is inert (kind gates first
        # in agent_factory) but makes "weight set, kind absent" indistinguishable
        # from a real misconfiguration for anything that tries to warn about it.
        os.environ.pop("NETT_AUX_LOSS", None)
        os.environ.pop("NETT_AUX_WEIGHT", None)

    # Rollout-buffer placement (read by agent_factory). Single-frame models keep
    # the buffer ON GPU as uint8 (~6 GB) to eliminate per-step obs GPU->CPU copies
    # and per-update CPU->GPU minibatch copies -> ~60% less CPU. Framestack models
    # carry a 2-frame buffer (~13 GB) that cannot share 23 GB VRAM with the
    # renderer (OOMs even at 32 envs), so they keep the buffer on CPU.
    # An explicit NETT_MEMORY_DEVICE (e.g. for A/B benchmarks) overrides the
    # per-model default below.
    # ★ ROLLOUT-AWARE (2026-07-28). The on-GPU buffer is rollouts x obs PER BRAIN, so
    # doubling rollouts to 16000 (for whole-episode rollouts at 32 envs/brain) doubled
    # it to 8 x 16000 x 128x128x3 = 6.3 GB. Added to the ~14.5 GB the renderer needs at
    # 256 envs that exceeds the A10's 23 GB: MEASURED as a hard Vulkan
    # ERROR_OUT_OF_DEVICE_MEMORY on the camera projection texture, with the card pinned
    # at 22.4 GB. The old policy ("single-frame -> GPU buffer") was written when the
    # buffer was 3.2 GB and is no longer safe on size alone, so size is now what decides.
    # res*res*3 over-counts the 128x80 eye (kept as-is: it decides the buffer device for every
    # existing arm). An explicit NETT_EYE_RES is sized by what it renders.
    _obs_bytes = eye_res[0] * eye_res[1] * 3 if eye_res else res * res * 3
    _buf_gb = brains * _rollouts_for_budget * _obs_bytes / 1e9
    _budget_gb = float(os.environ.get("NETT_GPU_BUFFER_BUDGET_GB", "4.0"))
    # ⚠ SIZE IS NECESSARY BUT NOT SUFFICIENT. The buffer fitting says nothing about the
    # ENCODER's activation peak. Measured previously: the on-GPU buffer is reliable only
    # for the lean nature_cnn; ViT/ViViT attention creeps to ~22 GB and OOMs LATE -- about
    # 72% through training, i.e. after hours of compute. So the GPU buffer is opt-IN by
    # model, and every other encoder keeps it on the host.
    _GPU_BUFFER_MODELS = {"nature_cnn"}
    _lean = spec["encoder"] in _GPU_BUFFER_MODELS
    if "NETT_MEMORY_DEVICE" not in os.environ:
        if spec["framestack"] or _buf_gb > _budget_gb or not _lean:
            os.environ["NETT_MEMORY_DEVICE"] = "cpu"
            # NETT_UINT8_BUFFER is NOT popped any more: since DECISIONS §103 it governs the CPU buffer
            # too (default on), so a declared "0" must survive the move to the host.
            why = ("framestack" if spec["framestack"]
                   else f"> {_budget_gb:.1f} GB GPU budget" if _buf_gb > _budget_gb
                   else f"encoder {spec['encoder']} not in the GPU-buffer allowlist "
                        "(attention peak OOMs late)")
            log.info("rollout buffer -> CPU (est %.1f GB; %s)", _buf_gb, why)
        # Single-frame: leave NETT_MEMORY_DEVICE UNSET so the buffer follows the
        # compute device (resolve_memory_device), which is already the default.
        #
        # BUG FIXED 2026-07-21: this used to set the literal "cuda". agent_factory
        # compares torch.device(mem_device) != torch.device(device), and
        # torch.device("cuda") != torch.device("cuda:0") is TRUE -- so setting a bare
        # "cuda" selected the CPU hybrid path, the exact opposite of the intent, and
        # silently disabled the uint8 on-GPU buffer this branch was written to enable.
        # Never name a CUDA device without its index in a value that gets compared.

    # Import AFTER setting aux/buffer env so any import-time reads see it.
    from nett_skrl import NETT
    from nett_skrl.analysis import analyze, log_analysis_to_wandb

    # off{offset} keeps single-brain-packed runs (same model/exp, different offsets on the
    # same GPU/out dir) from colliding; off0 for the multi-brain case is harmless.
    name = f"{_slug(model)}_{exp}_{imprint}_off{offset}_{datetime.now():%m%d_%H%M%S}"[:63]
    # ★ SEPARATE ROOT PER BASELINE. The June runs live under ~/nett_campaign; nothing
    # produced before 2026-07-28 is poolable with anything after (dt 1/60->1/24,
    # FXAA->DLAA, 256->500 step episodes, and the 128-env non-square render). Writing
    # the new baseline into the same tree would make the two trivially confusable by
    # any glob that walks it. NETT_OUT_ROOT keeps them apart.
    _out_root = os.environ.get("NETT_OUT_ROOT", "~/nett_campaign")
    out = Path(f"{_out_root}/{exp}_{_slug(model)}").expanduser()

    # NETT_RUN_NAME: pin the run directory instead of stamping it with the wall clock.
    # ⛔ EXISTS FOR ONE REASON: a resume has to place checkpoints under
    # <out>/<name>/<imprint>/wandb_runs/brain_i/checkpoints BEFORE training starts, and
    # brain.py reads them there. With the name minted from datetime.now() inside this
    # process, the only way to seed them is to guess the second or race the mkdir --
    # and a resume that silently loses the race trains from RANDOM WEIGHTS while
    # reporting success (load_latest_checkpoints logs and continues; nothing raises).
    # See examples/gate_a_resume.py, its only caller.
    # ⚠ Inert unless set, and it REFUSES an existing directory: run_dir.mkdir uses
    # exist_ok=True, so a reused name would merge two runs' logs into one tree with no
    # error and no way to tell them apart afterwards.
    _forced_name = os.environ.get("NETT_RUN_NAME", "").strip()
    if _forced_name:
        name = _forced_name[:63]
        # ⛔ THE PREDICATE IS "HOLDS RUN OUTPUT", NOT "EXISTS", AND THE DIFFERENCE IS THE
        # WHOLE POINT. The first version refused on mere existence and so refused the ONLY
        # caller this knob has: gate_a_resume.py must create this directory to seed
        # checkpoints into it before the run starts, so the guard fired on its own client
        # 2 seconds in. Existence is not the hazard -- merging two runs' LOGS is -- and a
        # guard whose predicate is not the thing it protects both blocks the legitimate case
        # and leaves the illegitimate one reachable by any other route.
        _existing = out / name
        _output = [p for p in (_existing / "campaign_timing.json", *_existing.glob("*/logs"),
                               *_existing.glob("logs")) if p.exists()]
        if _output:
            raise SystemExit(
                f"NETT_RUN_NAME={name!r} already holds run output under {out}: "
                f"{[str(p.relative_to(_existing)) for p in _output]}. Refusing: the run "
                f"directory is created with exist_ok=True, so continuing would merge this "
                f"run's logs into that one silently. Choose another name or move it aside."
            )
        log.warning("NETT_RUN_NAME pins the run directory to %s (no wall-clock stamp)", name)

    # Resolved once: the tag list below cannot reference `brain` while `brain` is
    # still being constructed (self-reference -> UnboundLocalError).
    _rollouts = int(os.environ.get("NETT_ROLLOUTS", "8000"))
    # Resolved BEFORE the wandb tags, which consume camera_fov_resolved.
    camera_fov_override = _camera_fov_override()
    camera_fov_resolved = _resolved_camera_fov()

    brain: dict = {
        "algorithm": "PPO",
        "encoder": spec["encoder"],
        "encoder_cfg": spec["cfg"],
        # ⛔ WITHOUT THIS KEY THERE IS NO PERIODIC CHECKPOINTING AT ALL. Brain.checkpoint_freq
        # defaults to None (schema.json, brain.py:87); experiment.py:49 turns that into
        # checkpoint_interval=0; and skrl gates its in-loop save on `> 0` twice
        # (agents/torch/base.py:233 and :469), so agent_{timestep}.pt is NEVER written.
        # run_recorder.py:97 then becomes the ONLY write, at the very end of training, and a
        # run that dies before it loses 100% of its training. Measured 2026-08-31 on
        # host:chicken: 0 agent_*.pt and 0 best_agent.pt against 35 final_agent.pt, and three
        # truncated arms across two nodes lost ~38.5k+ units for exactly this reason.
        # ⚠ Unit is TIMESTEPS, not episodes. skrl's own "auto" rule is timesteps//10
        # (base.py:232), which gives ~10 snapshots.
        # ⚠ SAFE AS OF 2026-07-31: this does NOT re-introduce the 33-subprocess split, because
        # _training_boundaries(total, *, eval_freq) does not take checkpoint_freq at all
        # (task_runner.py:503-524). Structural, not a promise.
        # ⚠ DEGRADES SILENTLY IF THE RUN IS CHUNKED (seat:lion, verified here 2026-08-31).
        # skrl restarts its timestep at 0 in every chunk (sequential.py:84) and names the file
        # agent_{timestep}.pt into an experiment_dir with NO chunk component, so chunk 2
        # OVERWRITES chunk 1 and you get fewer snapshots than requested, with no error.
        # Chunking comes from eval_freq alone. campaign_train.py:482 pins eval_freq=10_000_000
        # against a 62,500-timestep run, so _training_boundaries returns ONE boundary and the
        # run is a single chunk -- executed, not read: (62500, 1e7)->1, (125000, 1e7)->1,
        # while (62500, 6250)->10 and (62500, 20000)->4 prove the function can chunk.
        # ⛔ If you ever lower eval_freq below the run length, this knob under-delivers.
        # Default None = inert; existing behaviour is unchanged unless the knob is set.
        "checkpoint_freq": (int(os.environ["NETT_CHECKPOINT_FREQ"])
                            if os.environ.get("NETT_CHECKPOINT_FREQ") else None),
        "algorithm_cfg": {
            # ★ 8000 over 16 envs/brain -> EXACTLY 1 FULL EPISODE per env per rollout
            # (user directive: "envs should always record only full episodes"), with
            # 7 BRAINS x 16 = 112 envs, which tiles 11x11 -- SQUARE, so the fisheye is
            # undistorted. This is why the brain count is 7 and not 8: at 8 brains the
            # same shape gives 128 envs, which tiles 12x11 and hits the NON-SQUARE
            # distortion of Isaac Sim #488. Several jobs of the June campaign trained
            # through exactly that. 256 envs was tried and OOMs the A10 outright at
            # res128 (Vulkan ERROR_OUT_OF_DEVICE_MEMORY at 22.4/23 GB, renderer alone).
            "rollouts": _rollouts,
            # batch = rollouts / mini_batches = 8000 / 16 = 500 = ONE EPISODE.
            "mini_batches": int(os.environ.get("NETT_MINIBATCHES", "16")),
            # NETT_LEARNING_RATE: PPO Adam learning rate. Default 3e-4 is the campaign value and is
            # unchanged; the knob exists for the 2026-09-21 owner diagnostic (ViT-family policies show
            # 2-4x the KL and clip fraction of the CNNs at the shared 3e-4). Unset = campaign default.
            "learning_rate": float(os.environ.get("NETT_LEARNING_RATE", "3e-4")),
            # NETT_LEARNING_EPOCHS (learning_epochs_from_env): unset = 10, unchanged.
            "learning_epochs": learning_epochs_from_env(),
            "value_loss_scale": 0.5,
            "grad_norm_clip": 0.5,
            "entropy_loss_scale": entropy,
            "kl_threshold": kl_threshold,
            "value_clip": 0,
        },
        "model": {
            "value_bound": None,
            "shared_encoder": True,
            "hidden_sizes": hidden_sizes,
            "clip_actions": False,
            **({k: head[k] for k in ("activation", "orthogonal_init")} if head is not None else {}),
            **log_std_model_cfg,
            **({"feature_attn": feature_attn} if feature_attn is not None else {}),
        },
        "wandb": {
            # ⛔ WAS HARDCODED "online". skrl calls wandb.init() unconditionally when
            # experiment.wandb is truthy, and nett_skrl/brain/experiment.py:97 passes this
            # `mode` straight into wandb_kwargs -- which OVERRIDES the WANDB_MODE env var.
            # On a box with no API key that raises UsageError AFTER Kit has booted and the
            # env is built, and the driver surfaces it as the unrelated-looking
            # "RuntimeError: Mode train subprocess failed with exit code 1", with the real
            # cause ~100 lines earlier in the log. Same env hook and same name as
            # campaign_retest.py:71; the DEFAULT is unchanged, so nothing silently moves.
            "mode": os.environ.get("NETT_WANDB_MODE", "online"),
            "project": f"nett-{exp}-replication",
            "tags": [model, spec["encoder"], "ppo", f"{brains}brain", exp, imprint,
                     f"rollouts={_rollouts}", f"steps={os.environ.get('NETT_STEPS', '500')}",
                     f"{train_eps}ep",
                     # ⚠ DERIVED, never a literal. A hardcoded "fov=150" tag is what hid the
                     # override for 19 days: the run announced the number someone typed.
                     "closeness-only", f"fov={camera_fov_resolved:g}", "2d-action", f"res={res}",
                     # Provenance on the run itself, not only in campaign_timing.json:
                     # scores under the two protocols do not pool, and a wandb view that
                     # mixes them silently averages two different measurements.
                     f"eval={'stochastic' if eval_stochastic else 'mean'}",
                     # Tag the actual aux kind, not just vicreg -- otherwise the run
                     # name cannot record WHICH aux ran, and two arms differing only
                     # in their aux loss are indistinguishable in wandb.
                     *( [str(spec["aux"])] if spec.get("aux") else [] ),
                     # Derived from the same flag that sets the env key, never typed.
                     *( ["random-first-frame"] if _env_flag("NETT_RANDOM_FIRST_FRAME") else [] )],
        },
    }
    # STP-E (DECISIONS §170): the stp_e encoder's az/el grid depends on the aperture, so it gets the RESOLVED one in
    # its cfg; every other encoder keeps spec["cfg"] itself (stp_encoder_cfg returns the same object).
    brain["encoder_cfg"] = stp_encoder_cfg(spec, camera_fov_resolved)

    config: dict = {
        "name": name,
        "environment": {
            "design_sheet": os.environ.get("NETT_DESIGN_SHEET", sheet),
            "media_root": os.environ.get("NETT_MEDIA_ROOT", media),
            "conditions": [imprint],
            "headless": True,
            "input_resolution": res,
            # ⛔ camera_fov is DELIBERATELY ABSENT. ``Environment``'s signature carries the
            # reason (environment.py: "None MEANS USE REPO A'S NETTEnvCfg.observation.fov.
            # DO NOT PUT A NUMBER HERE"), because ``_ENV_CFG_FIELDS`` copies any non-None
            # value straight over repo A. A literal 150.0 sat here from d1446a8 (2026-06-16)
            # until 2026-08-31 and silently halved the aperture of every arm this driver ran,
            # while the wandb tag below said "fov=150" because it too was typed rather than
            # derived. A deliberate override now goes through NETT_CAMERA_FOV and is
            # INJECTED AFTER construction, so "absent" keeps meaning "deferred".
            "reward_types": reward_types,
            "enable_neck_flexion": False,
            "enable_lateral_bending": False,
            # TRAIN-PHASE TRAJECTORY LOGGING. repoA gates the per-step CSV on
            # nett_env_cfg.train_step_logging (default False) because _log_step_batch is a
            # per-step GPU->CPU handover; the result is that every train_*.csv on this fleet
            # is HEADER-ONLY (measured: 34 of 34 on chicken, 38 of 40 on lion). That makes
            # the agent's self-generated viewing geometry during imprinting UNMEASURABLE,
            # which is currently the leading hypothesis for the cross-node pose difference:
            # identical media, identical lens coefficients and flat acuity, but each node
            # discriminates the objects at a different pose.
            # ⛔ DEFAULT UNCHANGED. Absent the env var this is False, exactly as before, so
            # no in-flight arm and no existing launcher changes behaviour. Opt in per launch.
            "train_step_logging": _env_flag("NETT_TRAIN_STEP_LOGGING"),
            # UNITY-PARITY BODY (researcher2, 2026-09-27). Unity rA10's body is kinematic: the
            # position is SET each step (move 3.0, turn 20 deg), clamped at x +-30.15 / y +-18,
            # test start (0,-15). Isaac's "kinematic" mode is exactly that (motor_system.py
            # MotorCfg defaults and clamp; reset_deterministic puts y at -15 because the
            # wheeled +0.25 radius is absent), where "wheeled" gives 1.5/step, a PhysX wall and
            # start (0,-14.5). ⛔ OPT-IN ONLY: unset, the key is NOT PASSED and Environment's
            # own default ("wheeled") governs, so no existing arm or launcher changes. Kinematic
            # disables NETT_MOVE_LIMIT / NETT_TURN_LIMIT / NETT_WHEELED_KEEPOUT (wheeled-only)
            # and is the mode environment.py calls UNVALIDATED -- a row using it must show its
            # probe ran the ROW before any read.
            **({"locomotion": os.environ["NETT_LOCOMOTION"]}
               if os.environ.get("NETT_LOCOMOTION") else {}),
            # RANDOM START FRAME (owner request 2026-10-05, researcher2): "starting on a random
            # frame for training and testing". The private screens subsystem already draws one
            # per-episode offset for BOTH monitors (video/subsystem.load_episode), keyed by
            # episode_seed (train: per brain; test: one stream shared across brains). ⛔ OPT-IN
            # ONLY: unset/0, the key is NOT PASSED and Environment's default (False) governs, so
            # no existing arm or launcher changes. ⚠ COST: it desynchronises the monitor cursors
            # (2 -> 2 x num_envs distinct textures per step; measured 3.35x slower at 32 envs).
            # Environment prints "[NETT screens] random_first_frame=... phase=..." per phase.
            **({"random_first_frame": True}
               if _env_flag("NETT_RANDOM_FIRST_FRAME") else {}),
            # TRAIN-ONLY DECISION PERIOD (owner, workspace DECISIONS §108, 2026-10-14: "having actions
            # every other step, meaning that the agent does not move or request an action for one step
            # and then the next step is the action step"). NETT_TRAIN_DECISION_PERIOD=P (integer >= 1):
            # the TRAIN env applies the policy's action only when step % P == 0 and HOLDS pose on the
            # other steps (repo B _apply_motor_actions; wheeled commands zero velocity), so the frames
            # alternate moving and held. TEST is untouched (decision_period stays 1). ⚠ BUDGET: the
            # training budget is TIMESTEPS (train_eps x NETT_STEPS), unchanged, and an episode lasts
            # NETT_STEPS x P sim steps, so P = 2 completes HALF the episodes on the same frames, PPO
            # updates and aux steps. ⚠ The rollout's stored action is the COMMANDED sample on held
            # steps (action_windows.py caveat). ⛔ OPT-IN ONLY: unset, the key is NOT PASSED.
            **({"train_decision_period": _train_decision_period()}
               if os.environ.get("NETT_TRAIN_DECISION_PERIOD") else {}),
            # AGENT-SIDE DECISION LOOP (owner, workspace DECISIONS §114): NETT_DECISION_LOOP=P sets the env's
            # decision_period to P in EVERY phase, and brain._wrapped_env makes one agent step P env ticks
            # (the agent sees no observation and returns no action on the held ticks; the video plays on
            # all P). ⚠ BUDGET: timesteps count DECISIONS, so train/test complete the same episodes as at
            # P = 1 at ~P x the ticks. ⛔ OPT-IN ONLY: unset, the key is NOT PASSED.
            **_decision_loop_env_kwargs(),
        },
        "brain": brain,
        # ⚠ ORDER IS LOAD-BEARING. body.py:53 applies these in list order, each
        # wrapping the previous, so index 0 is INNERMOST and sees the raw frame.
        # MoTok masks BEFORE framestack; GWM needs the raw pair AFTER framestack.
        "body": {"wrappers": segmentation_wrappers(spec)},
        "num_brains": brains,
        "brain_id_offset": offset,
        "episodes": {"train": train_eps, "test": int(os.environ.get("NETT_TEST_EPS", "20"))},
        "steps_per_episode": int(os.environ.get("NETT_STEPS", "500")),
        "eval_freq": 10_000_000,
        "task_memory": float(os.environ.get("NETT_TASK_MEMORY", "1")),
        "max_parallel_envs": max_envs,
    }

    # ★ REFUSE A DISTORTED RENDER. max_parallel_envs is passed through verbatim (an
    # explicit value is deliberately never overridden -- the recipe's num_envs is
    # load-bearing for learning), so nothing downstream re-checks it. The June campaign
    # ran many jobs at 128 envs, which tiles 12x11: Isaac Sim #488 applies the fisheye
    # lens distortion over the full non-square canvas, so every training frame was
    # rendered at the wrong aspect. Fitting in VRAM says nothing about whether the
    # render is correct. Fail loudly rather than train a whole job through it.
    from nett_skrl.runtime.parallel_envs import is_valid_num_envs, largest_valid_num_envs
    _envs = config["max_parallel_envs"]
    if not is_valid_num_envs(_envs, brains):
        _alt = largest_valid_num_envs(_envs, brains)
        raise SystemExit(
            f"NETT_MAX_ENVS={_envs} is not a valid env count for {brains} brains: it "
            f"must be a multiple of num_brains AND tile into a SQUARE camera grid "
            f"(Isaac Sim #488 -- a non-square grid distorts the fisheye). "
            f"Largest valid value at or below it: {_alt}."
        )
    # And the rollout must cover WHOLE episodes per env (user directive): every env
    # records only complete episodes, so rollouts/scope must be a multiple of steps.
    _scope = _envs // brains
    _roll = brain["algorithm_cfg"]["rollouts"]
    _steps = config["steps_per_episode"]
    if (_roll // _scope) % _steps != 0:
        raise SystemExit(
            f"rollouts={_roll} over scope={_scope} envs/brain gives {_roll // _scope} "
            f"steps/env, which is not a whole number of {_steps}-step episodes. "
            f"Envs must record only full episodes."
        )

    # ⚠ The old `ssl=%s` field logged spec["reward"], the CUSTOM intrinsic reward. Since
    # the guard above raises on any reward key, that field could only ever print None --
    # next to `rewards=`, which reads as "this run has no reward". IT DOES: the extrinsic
    # closeness reward is what the policy is trained on and always was. The custom reward
    # was only ever an ADDITION to it. A field that prints None forever, beside a field
    # that carries the real answer, is worse than no field.
    # aux/aux_weight are read back from the ENVIRONMENT, not from `spec`, because the env
    # is what agent_factory.py actually reads. Logging the spec would report the intent;
    # this reports the effect, and the two differ exactly when something silently disables.
    log.info("MODEL=%s EXP=%s IMPRINT=%s device=%d brains=%d off=%d res=%d envs=%d mb=%s "
             "rewards=%s aux=%s aux_weight=%s -> %s",
             model, exp, imprint, device, brains, offset, res, max_envs,
             os.environ.get("NETT_MINIBATCHES", "16"), reward_types,
             os.environ.get("NETT_AUX_LOSS", "none"),
             os.environ.get("NETT_AUX_WEIGHT", "0"), out)
    log.info("ppo: rollouts=%d mini_batches=%d learning_epochs=%d",
             brain["algorithm_cfg"]["rollouts"], brain["algorithm_cfg"]["mini_batches"],
             brain["algorithm_cfg"]["learning_epochs"])
    log.info("hidden_sizes=%s entropy=%s eval=%s", hidden_sizes, entropy,
             "stochastic" if eval_stochastic else "mean")
    if feature_attn is not None:
        log.info("feature_attn=%s (attention trunk replaces the MLP head)", feature_attn)
    log.info("unity_parity: log_std_cfg=%s kl_threshold=%g value_std=%s adam_eps=%s adv_norm=%s peb=%s",
             log_std_model_cfg or "skrl-default(clip at 2)", kl_threshold,
             os.environ.get("NETT_VALUE_STD", "on"), os.environ.get("NETT_ADAM_EPS", "skrl-default"),
             os.environ.get("NETT_ADV_NORM", "rollout"), os.environ.get("NETT_DIAG_PEB", "off"))
    t0 = time.time()
    if eye_res is not None:
        config["environment"]["eye_resolution"] = list(eye_res)
    log.info("eye_resolution=%s (%s)", "x".join(map(str, eye_res)) if eye_res else "128x80",
             "explicit NETT_EYE_RES" if eye_res else "deferred to nett_env_cfg.ObservationCfg.eye_resolution")
    if camera_fov_override is not None:
        config["environment"]["camera_fov"] = camera_fov_override
        log.warning("camera_fov OVERRIDDEN to %g deg, away from the declared aperture "
                    "(nett_env_cfg.ObservationCfg.fov). This is a deliberate control arm "
                    "and does NOT pool with runs at the declared aperture.", camera_fov_override)
    log.info("camera_fov=%g (%s)", camera_fov_resolved,
             "explicit NETT_CAMERA_FOV override" if camera_fov_override is not None
             else "deferred to nett_env_cfg.ObservationCfg.fov")

    NETT(config).run(output_path=str(out), devices=[device], verbose=True)
    train_secs = time.time() - t0
    log.info("training complete in %.1fs", train_secs)

    run_dir = out / name
    run_dir.mkdir(parents=True, exist_ok=True)
    # Per-run timing for campaign_score.py's wall-time aggregation.
    (run_dir / "campaign_timing.json").write_text(json.dumps(
        {"name": name, "model": model, "experiment": exp, "imprint": imprint,
         "brain_offset": offset, "num_brains": brains, "device": device,
         "num_envs": max_envs, "res": res, "train_eps": train_eps,
         "eye_resolution": list(eye_res) if eye_res else None,
         # ★ The three arm knobs, recorded so a score is never ambiguous about the protocol
         # that produced it. eval_stochastic especially: nothing evaluated under one value
         # pools with anything under the other.
         "hidden_sizes": hidden_sizes, "entropy_loss_scale": entropy,
         **({"feature_attn": feature_attn} if feature_attn is not None else {}),
         # Labels that carry their own head (MATCHED_HEAD): the activation and init it ran with.
         **({"head": head} if head is not None else {}),
         "eval_stochastic": eval_stochastic,
         # NAS labels only: the cfg that ran (the label alone names a family, not a model).
         **({"nas_cfg": nas_cfg} if nas_cfg is not None else {}),
         "unity_parity": {"log_std_cfg": log_std_model_cfg, "kl_threshold": kl_threshold,
                          "value_std": os.environ.get("NETT_VALUE_STD", "on"),
                          "adam_eps": os.environ.get("NETT_ADAM_EPS"),
                          "adv_norm": os.environ.get("NETT_ADV_NORM", "rollout"),
                          "peb": os.environ.get("NETT_DIAG_PEB", "off")},
         "train_secs": round(train_secs, 1), "finished": datetime.now().isoformat()}, indent=2))
    log.info("analyzing: %s", run_dir)
    result = analyze(run_dir)
    log_analysis_to_wandb(run_dir, result)
    log.info("DONE %s -> %s", name, result)
    return 0


if __name__ == "__main__":
    sys.exit(main())

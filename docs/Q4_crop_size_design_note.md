# Q4 — Justifying the 96×96 agent crop size

**Supervisor question 4:** justify the `96×96` crop.

**Short answer:** `AGENT_CROP_SIZE: [96, 96]` is the crop hyperparameter of the
**agent-centric** video branch (`AgentVideoEncoder`). It is **inert in the Q1–Q7
experiments this suite produces** — `USE_AGENT_VIDEO: False` and
`USE_TRI_MODAL_FUSION: False` in the shipped `cfg/sdd/cor_fm.yml`, and the SDD
dataloader returns a `torch.zeros(1)` placeholder for `agent_crops` on every
sample (`data/dataloader_sdd.py`). Every reported number is produced by the
**global scene-video** branch (mean-pooled ResNet-18 scene features), which does
no spatial cropping. The knob is live only in the agent-centric variant, where
96×96 was selected from the zero-training geometry audit below.

## Where the knob lives

```yaml
# cfg/sdd/cor_fm.yml  (also cfg/eth_ucy/cor_fm.yml)
MODEL:
  CONTEXT_ENCODER:
    USE_AGENT_VIDEO: False       # agent branch off by default
    USE_TRI_MODAL_FUSION: False  # cascaded cross-attention OFF
    AGENT_CROP_SIZE: [96, 96]    # [height, width] px, consumed by AgentVideoEncoder
    AGENT_ENCODER_CHUNK_SIZE: 32 # micro-batch guard for the backbone forward
    AGENT_ENCODER_TYPE: resnet18
    VIDEO_DIM_RAW: 512           # ResNet-18 feature dim (global + agent)
    VIDEO_DIM: 32                # projected video dim
```

The agent branch is activated by `fm_sdd_agent.py` (SDD) and by setting
`USE_AGENT_VIDEO: True` for `fm_eth.py` (ETH/UCY). Both accept `--crop_size N`
to override the config, so the `64` vs `96` ablation is a flag, not a code
change:

```bash
# ETH/UCY
python fm_eth.py --cfg cfg/eth_ucy/cor_fm.yml --subset eth --crop_size 64
python fm_eth.py --cfg cfg/eth_ucy/cor_fm.yml --subset eth --crop_size 96
# SDD (default now follows AGENT_CROP_SIZE; pass --crop_size to ablate)
python fm_sdd_agent.py --cfg cfg/sdd/cor_fm.yml --held_out_scene <SCENE> --crop_size 64
```

## Empirical evidence (zero-training geometry audit)

Source: `tools/audit_agent_crops.py --dataset ethucy --out-dir results_crop_audit`
(manifest `results_crop_audit/crop_audit_manifest.csv`). Neighbour coverage is
computed over every canonical 20-frame window per scene (522–1033 anchor frames
per scene); padding is the mean padded-fraction over the three deterministic
audit samples × 8 observed frames.

### Social-neighbour coverage

A crop "covers" a neighbour when another annotated pedestrian at the anchor
frame projects inside the crop rectangle. Share of anchors with ≥1 neighbour
(and mean neighbour count):

| Scene | 64 px | 96 px | 128 px |
|-------|-------|-------|--------|
| eth   | 64.8 % (1.10) | 76.1 % (1.96) | 83.6 % (2.81) |
| hotel | 16.5 % (0.17) | 40.9 % (0.45) | 55.8 % (0.69) |
| univ  | 58.6 % (0.79) | 79.8 % (1.61) | 88.1 % (2.54) |
| zara1 | 35.4 % (0.39) | 68.0 % (0.87) | 75.8 % (1.23) |
| zara2 | 56.7 % (0.73) | 75.9 % (1.34) | 81.6 % (1.71) |
| **mean** | **46.4 %** | **68.1 %** | **77.0 %** |

Doubling the side from 64 to 96 nearly doubles the chance that a neighbour is
visible (hotel 16.5 → 40.9 %, zara1 35.4 → 68.0 %), which is the signal the
tri-modal fusion is meant to use. Moving on to 128 px buys only +9 percentage
points for 1.8× the pixels.

### Physical footprint and padding

Local metres-per-pixel is measured at the anchor via the projection Jacobian
(`world_to_pixel`). Padding is the fraction of each crop that falls outside the
video frame and is zero-filled.

| Scene | px/m | 64 px footprint | 96 px footprint | 128 px footprint | pad @64 | pad @96 | pad @128 |
|-------|------|-----------------|-----------------|------------------|---------|---------|----------|
| eth   | 22.9 | 2.8 m | 4.2 m | 5.6 m | 0.6 % | 1.1 % | 1.4 % |
| hotel | 52.3 | 1.2 m | 1.8 m | 2.4 m | 2.3 % | 2.9 % | 3.8 % |
| univ  | 44.7 | 1.4 m | 2.1 m | 2.9 m | 6.4 % | 7.9 % | 9.5 % |
| zara1 | 44.7 | 1.4 m | 2.1 m | 2.9 m | 4.4 % | 4.6 % | 5.0 % |
| zara2 | 44.7 | 1.4 m | 2.1 m | 2.9 m | 3.5 % | 3.7 % | 4.1 % |
| **mean** | | | | | **3.4 %** | **4.0 %** | **4.8 %** |

96 px keeps mean padding at ≈4 %, still negligible, while 128 px starts to
clip real pedestrians at the frame edges.

### zara1 calibration (why the audit was needed)

The upstream OpenTraj/TU-Clausthal `UCY/zara01/H.txt` does not match the
released `zara1.avi` or the benchmark trajectories. Projecting annotation
centres through it leaves them ~41 px from the nearest moving pedestrian, i.e. a
64 or 96 px crop was centred on background; parsing `annotation.vsp` with it
leaves a 2.4475 m median / 10.6501 m p95 world error against
`crowds_zara01.txt`. The `zara2`/`univ` calibration is the same fixed camera and
is applied consistently to **both** directions:

| zara1 calibration | world → video px (median / mean) | annotation.vsp → world (median / p95, n=4,986) |
|-------------------|----------------------------------|-----------------------------------------------|
| shipped `zara1_H.txt` (upstream) | 40.82 px / 40.79 px | 2.4475 m / 10.6501 m |
| `zara2_H.txt` / `SCENE_VIDEO_H_OVERRIDES` | 1.62 px / 3.21 px | 0.0001 m / 0.0001 m |

The upstream `H.txt` is preserved unchanged as the record of the upstream
calibration, but it is not used in production:
`utils/eth_ucy_geometry.video_homography` substitutes the verified matrix in
both `world_to_pixel` (agent crops) and
`data/tu_clausthal_eth_ucy_parser._parse_vsp_to_world` (benchmark trajectory
parsing). Regression: `tests/test_eth_ucy_crop_alignment.py` (motion-mask median
< 5 px on all five scenes, plus guards that zara1 uses the override in both
directions and that the raw matrix stays wrong for video).
Verification on a machine with `annotation.vsp`:
`python tools/verify_vsp_zara1.py --data-root <tu_clausthal_root>`.

## Why 96×96 (design rationale for the branch that uses it)

1. **Backbone spatial budget.** ResNet-18 downsamples by 16×. `96×96` collapses
   to a `6×6` feature grid before global average pooling — still comfortably
   above the `1×1` floor, and double the `4×4` grid of a 64 px crop. The extra
   spatial support is what lets the 512-d token encode neighbours, not just the
   target agent.
2. **Social context.** See the coverage table: 96 px is the smallest size that
   makes a neighbour visible for a majority of anchors in every scene except
   sparse hotel (40.9 %), and it more than doubles the mean neighbour count
   versus 64 px (0.64 → 1.25).
3. **Actor occupancy.** The actor is on the order of tens of pixels in these
   bird's-eye videos, so at 64 px it occupies a large part of the window and the
   pooled token is dominated by the agent itself. 96 px keeps the actor at a
   similar pixel scale while adding surrounding pedestrians and scene context.
4. **Compute / memory.** The agent branch runs the backbone once per agent per
   observation step. 96² is 2.25× the pixels of 64², which is materially cheaper
   than 128² (4×) while already capturing most of the social signal;
   `AGENT_ENCODER_CHUNK_SIZE: 32` bounds peak memory.
5. **Edge handling.** Crops that exceed the frame boundary are zero-padded
   (`dataloader_eth_ucy.py::_extract_agent_crops`, SDD
   `data/agent_crop_sdd.py`). Mean padding stays ≤ 4 % at 96 px, so the zero
   region does not dominate the token.

## Status in the Q1–Q7 report

| Fact | Evidence |
|------|----------|
| Agent branch inactive | `cfg/sdd/cor_fm.yml` `USE_AGENT_VIDEO: False` |
| No crops are emitted | `data/dataloader_sdd.py` returns a `torch.zeros(1)` placeholder for `agent_crops`; the SDD collate drops them |
| Active conditioning channel | **global scene video**: per-window mean-pooled ResNet-18 frame features, `video_proj` → 32-d, gated with the trajectory stream |
| Conclusion | the 96×96 crop contributes **zero** to any q1…q7 number |

`build_supervisor_layout` snapshots this note plus the two shipped configs into
`{RESEARCH_ROOT}/q4/` (`Q4_crop_size_design_note.md`,
`Q4_hyperparameter_config_cor_fm.yml`, `Q4_hyperparameter_config_eth_ucy_cor_fm.yml`).

## When the crop size would matter (and how to revisit it)

If the reviewer asks for an **agent-centric** follow-up, the knob becomes live
and is then a real hyperparameter requiring an LOSO-style ablation at 64 vs 96
(optionally 48/128):

```bash
for cs in 64 96; do
  python fm_sdd_agent.py --cfg cfg/sdd/cor_fm.yml \
      --held_out_scene <SCENE> --crop_size $cs ...
  python fm_eth.py --cfg cfg/eth_ucy/cor_fm.yml --subset <SCENE> \
      --crop_size $cs ...
done
```

and re-running `02_zvid_attribution.sh` per crop size to check whether the
agent-crop channel shows the same attribution signature the global channel
shows in Q1. Until then, the honest statement is: *the 96×96 crop is a dormant
hyperparameter of a disabled branch; the reported video conditioning is the
global scene-video channel.*

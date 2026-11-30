# SE(3) observer

Estimates the rigid-body state of the marked ball from a window `T` RGB frames.

```text
frames [B,T,3,H,W]
  └─ CoordinateAwareFrameEncoder ── feature maps F [B,T,C,h,w]
       ├─ SpatialKeypointEncoder (float32) ── frame descriptor ── pose_head ──> pose per frame       [B,T]
       └─ IntervalMotionEncoder: (F[k], F[k+1], standardised (F[k+1]-F[k])/dt) ──> motion per interval [B,T-1,D]
            └─ IntervalTemporalMixer (1-D convs over intervals)
                 ├─ twist_head        ──> mean twist per interval         [B,T-1,6]
                 └─ acceleration_head ──> mean acceleration per interval  [B,T-1,6]
current state at t_last = (pose[T-1], twist[last] + ½·dt·acceleration[last], acceleration[last])

```

## Why interval means

Two frames reveal the *mean* motion between them, not the instantaneous motion at either frame.
The mean makes one SE(3) step exact:
```text
p[k+1] = p[k] + dt · v_mean            R[k+1] = exp(dt · ω_mean) R[k]
```

The targets (`training/targets.py`) are computed from the simulator states without approximation:
`v_mean = Δp/dt`, `ω_mean = log(R[k+1] R[k]ᵀ)/dt`, `a_mean = Δv/dt`, `α_mean = Δω/dt`. No accelerations have to be stored in the dataset.

## Losses (`training/losses.py`)
| term | definition | scale |
|---|---|---|
| position | per frame | training std of position |
| orientation | per frame, chordal ≈ angle² | `orientation_scale_deg` |
| linear / angular velocity | per interval mean | training std |
| linear / angular acceleration | per interval mean | training std (floored at 1e-3) |
| rollout position / orientation | current state propagated with constant acceleration to `rollout_steps` future frames | same as pose terms |

Every term is dimensionless, so the weights in `training.yaml` are directly comparable.

## Notes

- Use `precision: 32-true`. Frame differences are smaller than bfloat16 resolution.
- If the trajectories have no gravity, drag or Magnus effect, acceleration is identically zero. Training prints this, and the evaluator reports R² as undefined for those components.
- Carrier points (`geometry/se3.py: carrier_state/velocity/acceleration`) are kept as tested geometry utilities for the contact stage; they are no longer trained, since they are exact functions of pose and twist.
## Object read-out and background invariance

The object pose relative to the camera should depend only on the object's pixels, so that the
background does not move it. Two settings in `model:` reduce the ways the background can enter
(defaults reproduce earlier checkpoints). They do not guarantee invariance, which has to be
learned from the training data and measured with `compare-backgrounds`.

| setting | `image` / `group` (earlier) | `glimpse` / `channel` |
|---|---|---|
| `normalisation` (frame encoder) | GroupNorm: whole-image statistics, distant background shifts the features at the object | LayerNorm over the channels of each pixel: a feature depends only on its receptive field (91 px) |
| `object_readout` | soft keypoints over the whole image; uniform keypoints act as background pools | `glimpse.py`: locator heatmap -> 12 x 12 cells of the shared stride-8 features around the located centre -> layout descriptor; object motion pooled in a window around the object |

```text
maps F[k] (stride 16) ── locator (1x1 conv, softmax) ── centre c[k]      loss.locator: KL to a
                                                                          heatmap at the projected origin
maps E[k] (stride 8) ── 12 x 12 cells around sg(c[k]) ── layout descriptor (+ sg(c[k])) ── pose_head
F[k], F[k+1] ── object IntervalMotionEncoder, pooled in a Gaussian window around sg(c[k]), sg(c[k+1])
```

- The locator needs its own target (`loss.locator`, a heatmap around the projected object origin;
  `focal_length_px` comes from the dataset's rendering.yaml). Without it the crop rarely contains
  the ball, no pose gradient reaches the crop, and the locator does not learn. A regressed
  soft-argmax centre does not learn either; the heatmap does.
- `c[k]` is detached everywhere except in the locator loss. Attached, the pose loss uses it as
  a free bias and drags the crop off the object (seen in a 75-epoch run: 1.5 px after epoch 0,
  40-80 px from epoch 4 on).
- The crop is taken from the shared encoder, not encoded by a separate crop CNN: a separate
  glimpse CNN trained only by the pose loss never learned the absolute orientation (chance level
  after 22 epochs, with keypoints or a layout read-out inside the crop). With per-pixel
  normalisation and a fixed `c[k]`, only pixels in the receptive field (43 px per cell) of the
  cropped cells reach the pose.
- Background can still enter in these ways: the locator looks at the whole image, and `c[k]`
  places the crop, is an input of the pose head and places the motion window; the object motion
  encoder uses GroupNorm, whose statistics cover the whole map even though only a window is
  pooled; the object motion heads also read the camera motion features (whole image, by design:
  ego-motion); and the crop contains the background next to the object.
- Diagnostics: `evaluate-kinematic` writes `attention/`; `compare-backgrounds` measures how far
  the predictions move between two renders of the same windows with different backgrounds.

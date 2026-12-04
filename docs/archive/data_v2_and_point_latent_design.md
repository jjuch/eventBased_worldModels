# Design note: a second version of the free-flight shape data, and body-frame points

> **Archived 4 December 2026.** Part 1 (data version 2) was rendered and is in use (`free_<shape>`
> datasets, `runs/v2_batch_probed`); its pilot results are also in
> `docs/experiments/symmetric_orientation_plan.md`. Part 2 (body-frame points) is replaced by
> `docs/observer_architecture.md`. Kept for history; not current.

Status: **design, 2 December 2026; to be agreed before any code.** Branch `recursive-observer`.

Two decisions belong together: the data decides which features an object offers, and the body
latent with learned points decides which features the model looks for.

## Why

On the first version of the free-flight shape data, no observer learned the object's orientation
or spin (spin R^2 about 0, against 0.8-0.9 with markers), and the locator is within 10 px of the
object in only 62 % of windows (`symmetric_orientation_plan.md`). Three properties of the
renders work against the features we want the model to use:

- **The background is full of object-like features.** Checkers with cells of 0.1-0.5 m (the
  objects are 0.1 m) and contrast up to 0.4 give hundreds of high-contrast corners and edges at
  object scale; a moving camera makes them dominate the feature changes around the object.
- **Faces turned towards the camera and away from both lights render black** (10-20 % of frames,
  most for the tetrahedron). Two fixed lights, both on the far side of the object, cause this.
- **Every trajectory has the same shading pattern** (two fixed lights), a shortcut a network can
  learn instead of geometry.

The model also has no way to follow a body-fixed feature from frame to frame: markers made that
trivial, unmarked objects do not.

## Part 1: data version 2

Unchanged: trajectories, camera paths, shapes and sizes, object colours (with their distance to
the room colours), splits. Only the rendering changes, so the two versions differ in appearance
alone and the same windows can be compared.

### Background: texture for the camera, not for the object

The camera's motion is estimated from the static scene, so the walls need texture. That texture
should not look like the object's features.

- Each wall draws one of several procedural textures per trajectory: smooth noise (blotches
  without corners), fine grain, a wavy or fibrous pattern (wood, fabric), and as one option a
  checker with low contrast (at most 0.12) and cells of at least 0.3 m.
- Contrast is moderate (0.05-0.25 for the noise-like textures): enough gradient for ego-motion,
  less than the shading difference between an object's faces.
- Scales are drawn so that most of the texture energy lies below or above the object's scale:
  fine grain (1-3 cm) or large blotches (0.3-1 m), little at 5-15 cm.
- Open walls (the dark world background) stay, as before.

### Lighting: several lights, at least one on the camera's side

- 2-4 area lights per trajectory, positions drawn on the ceiling and the walls, inside the room.
- One key light (strongest), from above and in front of the object as seen from the camera.
- At least one fill light on the camera's side, low or lateral (the pilot's 120 W at
  (-2.5, -1.5, 0.2) removed all black faces while keeping faces differently shaded); a light
  straight from the camera's direction is avoided (pilot: it flattens the faces and washes them
  out).
- Key-to-fill energy ratio drawn in 2-6, so neighbouring faces always differ in brightness.
- Optional rim or back lights for variety.
- Code: lights drawn per trajectory outside Blender (as the room appearance is) and applied by the
  Blender script; the room must be sized to the drawn light positions (it now uses two fixed
  ones). The screen-space indirect light tested in the pilot is dropped: it did not reach faces
  turned towards the camera.

### The object

- Plain surfaces in 20 % of the polyhedra (now 30 %): plain faces have nothing to follow but edges
  and corners, textured ones offer more trackable points; both remain.
- Surface texture contrast stays mild, so edges between faces stay the strongest features.
- To test in the pilot, not decided: slightly rounded edges (2-3 mm, render only), which catch a
  highlight as real edges do. The simulation keeps sharp edges; the difference in silhouette is
  below a pixel at these distances.

### Masks

Render the object's segmentation mask (the renderer can already). It costs little and serves
visibility checks now and a silhouette scaffold later.

### Acceptance checks on a pilot (before the full render)

On 12 trajectories per shape, with the object mask:

| check | limit |
|---|---|
| frames with at least 5 % near-black object pixels | below 2 % |
| frames where object and surroundings differ by less than 0.05 in luminance | below 5 % |
| median luminance difference between the object's two brightest visible faces | at least 0.08 |
| ratio of corner response (Harris) per pixel, object to background | at least 2 |
| background gradient energy (texture for the camera) | at least half of version 1 |

The limits are proposals; they are fixed when this note is agreed. The full render takes about
2-3 h for the five shapes.

## Part 2: body-frame points with appearance descriptors

### The latent

The body latent keeps its SE(3) state (pose, twist, acceleration) and replaces the shape code by
K body-frame points:

- each point i belongs to a fixed body-frame direction n_i (a set covering the sphere, as the
  support directions do); its position x_i is the body's point furthest along n_i (the support
  point), its distance h_i = n_i . x_i the extent in that direction;
- each point carries an appearance descriptor a_i (what it looks like) and a confidence;
- one shared scale s multiplies all positions, so size, depth and spin stay coupled: a point moves
  in the image at v + w x R s x_i.

A cube's corner is the support point of a whole cone of directions; a face is one direction. The
gap to a surface with normal m stays n . p - offset - h(-R^T m), so contact geometry carries over.

### Finding the points in a frame

- A keypoint head reads the object crop at higher resolution than now (stride 4, or the raw
  pixels of the crop through a small CNN): a corner is now about one cell of the stride-8
  features, too coarse to localise.
- It outputs K heatmaps (one per point, soft-argmax image position plus confidence) and the local
  descriptor at each position.
- The pose follows from the points by a universal law: their image positions must equal the
  projection of R s x_i + p. In the batch observer this is a few differentiable Gauss-Newton
  steps; in the recursive observer it becomes the measurement model of the Kalman update
  (each point an image measurement with its own uncertainty, larger along an edge than across
  it).

### Training signals

| signal | what it gives | kind |
|---|---|---|
| projected mesh vertices of the training shapes, matched as a set (Chamfer) to the predicted keypoints | corners found; no identity, so symmetric shapes are not ambiguous | scaffold (held-out box tests transfer) |
| object mask | keypoints and extent inside the silhouette | scaffold from rendering |
| body-frame consistency: each point's image positions over a window agree with one fixed x_i | the same feature followed from frame to frame; highlights and shadows rejected | structural, no labels |
| descriptor agreement of a point across frames | identity of a point by its appearance | structural |
| pose, twist from the points against the true state | the existing targets | scaffold |
| future frames: points projected after the rollout | prediction | no labels |

Orientation scored through the point sets is symmetry-aware without a symmetry group.

### Stages

1. **Corners first:** the batch observer with the high-resolution keypoint head and the vertex
   scaffold; pose still from the existing heads. Tests whether corners are found and followed.
2. **Pose from points:** the pose fitted from the keypoints; the body-frame points with their
   consistency and descriptors; the shape code as the baseline.
3. **Into the filter:** point projections as the recursive observer's measurements; the
   symmetric-orientation problem of the filter disappears, because points are matched as sets.

Pass limits per stage are fixed before its run.

## Order and dependencies

1. The sphere diagnosis (running) decides whether training learns at all on these renders; its
   outcome may change part 2.
2. Pilot of data version 2 with the acceptance checks, then the full render.
3. Stage 1 of part 2 on data version 2, with the batch observer of version 1 settings as baseline
   on the same data.

## Open points to decide

- The acceptance limits above.
- Number of points K (proposal: 26, the face, edge and corner directions of a cube) and the
  resolution of the keypoint head (stride 4 or raw pixels).
- Rounded edges: test in the pilot or not.

## Pilot calibration, 2 December 2026

The first pilot (12 trajectories per shape) failed two checks: scenes 4.6 times darker than
version 1 (the object-centred lights leave the walls dim) and a background gradient 150 times
lower. Over several short pilots (cube, then all shapes) the following was learned:

- **Room light.** A soft light under the ceiling aimed at the floor fixes the room's brightness.
  4,000 W saturates the room (background luminance 0.95, no contrast left); 100-200 W with a
  5-6 m disc gives 0.36-0.42. Energy scales roughly with brightness, so the calibration is
  narrow: one order of magnitude spans dark to white.
- **Texture.** Smooth noise values cluster around 0.5, so the mapping to shades needs a narrow
  ramp (0.4-0.6); with texture contrast 0.25-0.55 the background gradient energy is 0.05-0.06
  (limit 0.047). Grain and fibre stay at 2-4 cm, blotches at 0.3-1 m.
- **Dark objects.** The object colour keeps an RGB distance of 0.3 from every wall. Against bright
  walls this pushes objects towards dark colours, whose faces (and the sphere's pattern) render
  near-black (15 % of cube frames, 38 % of sphere frames). Bright objects (value 0.6-0.95)
  against mid-tone walls (0.3-0.55) fix it. A luminance-distance rule was tried and removed: it
  made objects darker.
- **Texture against corners.** The fine texture that gives the camera gradient also gives corner
  responses; with texture contrast 0.3-0.7 the object-to-background corner ratio fell to 0.8-1.5
  (limit 2), with 0.25-0.55 and bright objects it is 2.6.
- **Not met as designed:** near-black pixels on the object (2.4 % against 2 %) and the share of
  frames where object and surroundings differ by under 0.05 in luminance (5.9 % against 5 %),
  both marginal in the last pilot; the near-black background (15 %) was addressed by raising the
  walls' brightness range (0.2-0.5 to 0.3-0.55), result below.

# Semi-automated offside detection from six fixed cameras

Course project for **Computer Vision** at **ENIS** (École Nationale d'Ingénieurs de Sfax), Tunisia, by **Ibrahim Ammar**, 2026.

From the six synchronized videos of the ISSIA-CNR soccer dataset, the system calibrates the cameras, tracks the players and the
ball, fuses the six views on the pitch, detects passes from the ball alone as a live system would, tests offside at the kick
instant, and measures close cases on 3D skeletons to draw the offside plane.

<p align="center">
  <img src="docs/images/close_pass_P004.png" width="720" alt="Pass P004 on the pitch: the pass arrow to receiver 19, circled in red, almost on the dashed orange offside line, flagged CLOSE and sent to the 3D stage (margin -0.99 m)">
</p>

## Results

| | |
|---|---|
| Calibration (one shared lens, six poses, bundle adjustment) | held-out error 0.18–0.24 m on the ground, 0.23–0.30 m at the goal-post tops |
| Pass P006 | receiver 9 is 5.04 m behind the line, in his own half: **onside** |
| Pass P004 | receiver 19 is 0.99 m behind the line, inside the 1 m band: **close, sent to 3D** |
| Event M001224 (3D) | the attacker's knee is 0.49 m ahead of the defender's left toe: **offside** |

<p align="center">
  <img src="docs/images/offside_plane_3d_M001224.png" width="720" alt="3D reconstruction of event M001224: player body meshes on the pitch lines, the translucent offside plane through defender 85, a cyan marker on his foot and a red marker on attacker 109's knee">
  <br><em>Event M001224 in 3D: the offside plane at defender 85, with the decisive points marked: defender 85's foot (cyan) and attacker 109's knee (red).</em>
</p>

## How it works

```
calibration 2D ─► calibration 3D ─► Step 1 tracking ─► Step 2 fusion ─► live offside ─► 3D decision
calibrate-2d       calibrate-3d       track              fuse             detect          recon3d
```

| stage | what it does | main methods |
|---|---|---|
| 0. Calibration | clicked pitch markings → one homography per camera → one shared lens and six poses | homographies, bundle adjustment with goal-post tops |
| 1. Tracking (per camera) | detect, track and classify players; ball candidates | YOLO11x, BoT-SORT, CIELAB + K-means teams, OSNet ReID, fine-tuned YOLO ball detector |
| 2. Fusion (all cameras) | one set of players and one ball on the pitch | ground-plane covariances, Mahalanobis gating, Kalman tracking, ball triangulation + RTS smoother |
| 3. Live offside | passes from the ball only, offside test at the kick, close cases flagged | fixed-lag Viterbi possession, kick-instant estimation, short-lag Kalman smoother |
| 4. 3D decision | 3D skeletons of the key players, offside plane, broadcast-style replay | ViTPose++, RTMW (toes/heels), two-view triangulation, Monte-Carlo uncertainty, Multi-HMR 2 meshes (display only) |

## Repository layout

| path | content |
|---|---|
| `notebooks/` | the original Kaggle / local notebooks (the reference implementation) |
| `src/offside/` | the same code as a Python package with one command per stage |
| `configs/` | all settings (`pipeline.yaml`; `kaggle.yaml` for Kaggle paths) |
| `data/calibration_3d_v3/` | our calibration result (`calib3d_camX.json`), the input of stages 1–4 |
| `tools/` | the checks that the package matches the notebooks (see *Checks*) |
| `NOTES.md` | every notebook cell mapped to its function, with the deliberate changes |

| notebook | stage | package |
|---|---|---|
| `notebooks/calibration01.ipynb` | 0a · 2D calibration | `offside.calibration.calib2d` |
| `notebooks/calibration02.ipynb` | 0b · 3D calibration | `offside.calibration.calib3d` |
| `notebooks/detection-tracking-fusion2d.ipynb` | 1 · tracking, 2 · fusion | `offside.tracking`, `offside.fusion` |
| `notebooks/pass-frames.ipynb` | 3 · live offside | `offside.live` |
| `notebooks/3d-reconstruction.ipynb` | 4 · 3D decision | `offside.recon3d` |

The package does exactly what the notebooks do: same algorithms, thresholds, defaults, processing order and file formats. Each
stage reads the previous stage's output folder, like the notebooks did with "Add Input → Notebook Output".

## Data

The videos come from the **ISSIA-CNR Soccer Dataset** and are **not included** in this repository: request them from the dataset
authors and put them in `videos/cam1.mp4` … `videos/cam6.mp4`. Please cite the dataset if you use this work:

> T. D'Orazio, M. Leo, N. Mosca, P. Spagnolo, P. L. Mazzeo, "A Semi-Automatic System for Ground Truth Generation of Soccer Video
> Sequences", *6th IEEE International Conference on Advanced Video and Signal Based Surveillance (AVSS)*, 2009.

## Install

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt                          # calibration, fusion, offside (CPU)
pip install -r requirements-gpu.txt                      # tracking and 3D: install torch for your CUDA first
pip install -e .
bash scripts/setup_multihmr2.sh third_party/multi-hmr2  # 3D body meshes (optional: without it, tube mannequins are drawn)
```

- **Calibration click windows** need OpenCV's GUI build (`opencv-python`; uninstall `opencv-python-headless` if both are
  installed). Without a screen, calibration runs in `json` mode.
- **GPU** is optional wherever the notebooks allowed CPU. Step 1 uses every GPU it finds (one camera per GPU) and falls back to
  CPU, slowly.

### Model weights

| file | used by | setting | where to get it |
|---|---|---|---|
| `yolo11x.pt` | Step 1 players | `tracking.PLAYER_MODEL_NAME` | downloaded by Ultralytics on first use (to the given path) |
| `best.pt` | Step 1 ball (fine-tuned YOLOv11m) | `tracking.BALL_MODEL_PATH` (default `DATASET_DIR/best.pt`) | your own model, as on Kaggle |
| `osnet_x1_0_msmt17.pt` | Step 1 ReID | `tracking.REID_WEIGHTS_PATH` (default `DATASET_DIR/osnet_x1_0_msmt17.pt`) | torchreid model zoo / BoxMOT release weights; if missing, ReID is switched off (as in the notebook) |
| `yolo11x.pt`, `yolo11x-pose.pt` | 3D person detection / YOLO pose backend | `recon3d.DET_MODEL`, `recon3d.POSE_MODEL`, in `recon3d.WEIGHTS_DIR` | downloaded by Ultralytics on first use |
| ViTPose++ (`usyd-community/vitpose-plus-huge`) | 3D 2D-pose (17 joints) | `recon3d.VITPOSE_MODEL` | downloaded from Hugging Face into `WEIGHTS_DIR` |
| RTMW (rtmw-x 384×288, ONNX) | 3D toes / heels | `recon3d.RTMW_MODE` / `RTMW_MODEL` | downloaded by rtmlib (fallback URL in the code) |
| `multihmr2.pt` | 3D body meshes (appearance only) | `recon3d.MHMR_CHECKPOINT` | downloaded by the `multihmr2` CLI to that path if missing |

`configs/pipeline.yaml` expects the weights in `weights/`. Every model except `best.pt` is either downloaded on first use (as in the
notebooks) or fetched up front with:

```bash
python scripts/download_weights.py              # yolo11x(-pose).pt, osnet_x1_0_msmt17.pt, ViTPose++ (several GB), RTMW, multihmr2.pt
python scripts/download_weights.py --check      # only test that every source answers
python scripts/download_weights.py --only yolo osnet
```

`best.pt` is your own fine-tuned ball model: copy it to `weights/best.pt` (on Kaggle: into the dataset). The OSNet file comes from the
Google Drive link of BoxMOT's model catalog (the torchreid model-zoo checkpoint); `multihmr2.pt` needs Multi-HMR 2 installed first
(`scripts/setup_multihmr2.sh`). For RTMW the script prints two settings (`recon3d.RTMW_MODEL`, `RTMW_INPUT_SIZE`) that point the 3D stage
at the downloaded file; it is the same model rtmlib's `performance` preset downloads, so results do not change.

## Configuration

Every stage has a dataclass with the notebook's settings: same UPPER_CASE names, same defaults and the notebooks' comments
(`src/offside/<stage>/config.py`). You can set them in two ways:
- in a YAML file with one section per stage (`configs/pipeline.yaml` is set up for this project folder);
- on the command line with `--set`.

```bash
offside track-fuse --config configs/pipeline.yaml --set tracking.END_FRAME=599 --set fusion.BALL_PASSES=2
```

- **`--set`:** `KEY=VALUE` parses VALUE as YAML. In multi-stage commands, use `SECTION.KEY=VALUE`; a plain `KEY` goes to every
  stage that has that setting. An unknown key is an error.
- **Figures:** they are saved as the notebooks saved them; `--show` also displays them.
- **Kaggle paths:** they are settings now (`DATASET_DIR`, `OUTPUT_DIR`, `STEP1_TRACKS_DIR`, `SEARCH_DIR`, ...; see NOTES.md).

## Stage 0: calibration

The finished calibration of this match is in `calibration_3d_v3/`. You only need stage 0 again if a camera moves.

### `offside calibrate-2d` (`calibration01.ipynb`)

It builds a median image per camera, collects pixel clicks of the pitch markings, and fits one homography per camera (raw pixels →
pitch metres). The clicks are named landmarks, centre-circle points and touchline points.
- **cv2 mode** (local, with a screen): click windows. The keys are shown in the window header: click = place, SPACE = skip,
  b = back, wheel = zoom, right-drag = pan, ENTER = save + next camera, ESC = save + stop.
- **json mode**: put the pixels in `MANUAL` / `MANUAL_CIRCLE` (config), and the touchline points in `sideline_pixels.json`.

Output in `calib2d.OUT_DIR`:

| file | content |
|---|---|
| `frames/camX.jpg` | calibration image (the clicked pixels refer to it; reused on later runs) |
| `landmarks_pixels.json` | `{cam: {landmark_name: [u, v]}}` |
| `circle_pixels.json` | `{cam: [[u, v], ...]}` points on the centre-circle outline |
| `sideline_pixels.json` | `{cam: {"A": [[u, v], ...], "B": [...]}}` points on the touchlines y = 0 (A) and y = 68 (B) |
| `H_camX.npy` | 3×3 homography, raw (distorted) pixels → pitch metres |
| `calib_camX.json` | per-camera PnP model (in practice never written for this pitch frame, see NOTES) |
| `calibration_report.csv`, `validation/*.jpg` | quality table, overlays, top-down warps |

### `offside calibrate-3d` (`calibration02.ipynb`)

It reads `calibrate-2d`'s folder (`IN_DIR`) and lets you click the goal-post tops. It then solves one shared lens (f, k1) and six
camera poses together, and runs held-out triangulation tests. These are the files every later stage reads:

| file | content |
|---|---|
| `calib3d_camX.json` | `cam`, `image_size` [w, h], `K` 3×3, `dist` [k1, k2, 0, 0, 0], `rvec`, `tvec`, `R` 3×3 (det −1: left-handed pitch frame, use as saved), `camera_center_m`, `camera_center_std_m`, `P` = K[R\|t], `intrinsics`, `note` |
| `calib3d_all.json` | `lenses` [{cams, f_px, f_std_px, k1, k2}], `dropped` observations, `planar_f_px` |
| `goal_tops_pixels.json` | `{cam: {post_X_Y_top: [u, v]}}` |
| `overlays/overlay3d_camX.jpg` | 3D pitch and goals drawn into each frame |

The world frame is X 0-105 m along the pitch, Y 0-68 m across, Z up, in metres. Pixels are raw (distorted), and X_cam = R·X + t.
`offside calibrate` runs both stages; `calibrate-3d` then reads `calibrate-2d`'s `OUT_DIR`.

## Stage 1: `offside track` (fusion notebook, Part 1, GPU)

Per camera, Step 1 runs:
- YOLO person detection and BoTSORT tracking;
- ball candidates (tiled pass, top-K, no tracker);
- jersey-colour team classification (CIELAB, per-camera re-centring, K-means, referee by red ratio, goalkeepers as outliers);
- OSNet ReID embeddings;
- projection to the pitch with ground-position covariance;
- ball rays and triangulation.

Input in `DATASET_DIR`: `VIDEO_NAMES` (cam1..6.mp4; cam2 and cam6 mirrored, 25 fps), `CALIB_NAMES` (calib3d_cam*.json) and the
weights. Output in `OUTPUT_DIR`:

| file | content |
|---|---|
| `tracks/camN_tracks.csv` | one row per detection: `camera_id, frame_idx, track_id, role` (team_a / team_b / goalkeeper / referee / ball / unknown / off_pitch), `x1, y1, x2, y2, cx, cy, foot_x, foot_y, confidence, truncated, on_pitch, world_x, world_y, world_z, cov_xx, cov_xy, cov_yy, ray_ox, ray_oy, ray_oz, ray_dx, ray_dy, ray_dz, time_s, emb_idx, ball_rank` |
| `tracks/camN_embeddings.npy` | float16 (n, 512) L2-normalised ReID vectors; row r ↔ rows with `emb_idx == r` |
| `tracks/all_cameras_tracks.csv` | all cameras together |
| `tracks/ball_3d.csv` | `sync_frame, X, Y, Z, residual, n_cams, cams` (triangulated ball, fallback for Step 2) |
| `tracks/tracking_data.pkl`, `tracks/classification_reference.json` | dataframes, classification, calibrations, colours |
| `videos/camN_annotated.mp4`, `videos/grid_6cam.mp4` | with `STEP1_VIDEOS = True` |
| `botsort_football.yaml`, `bytetrack_ball.yaml` | tracker settings |

## Stage 2: `offside fuse` (fusion notebook, Part 2, CPU)

Step 2 fuses the cameras into pitch-level players with unique ids:
- per-camera team alignment, with an appearance check and track splitting;
- covariance-weighted cross-camera fusion;
- Kalman tracking;
- stitching, duplicate merges and role limits;
- Kalman + RTS smoothing.

It also builds the ball: candidate selection passes, 3D triangulation, a ballistic fill, Kalman + RTS, and optional motion
candidates from background subtraction on the videos.

Input: `STEP1_TRACKS_DIR` (Step 1's `tracks/` folder); for the motion candidates, also the videos and calibrations
(`BALL_BGS_VIDEO_DIR`, `BALL_BGS_CALIB_DIR`, or Step 1's `DATASET_DIR`). Output in `OUTPUT_DIR`:

| file | content |
|---|---|
| `fused_players.csv` | `frame_idx, time_s, uid, world_x, world_y, n_cams, avg_confidence, cam_mask, meas_cxx, meas_cxy, meas_cyy, members, role, interpolated, world_x_smooth, world_y_smooth, vx, vy, speed_ms` (`members` = `cam:track;...`, `cam_mask` bit k = camera k) |
| `fused_ball.csv` | `frame_idx, time_s, role, uid, world_x, world_y, world_x_smooth, world_y_smooth, speed_ms, ball_z, airborne, source, n_cams, gated, kf_rejected, interpolated, conf, bgs` |
| `fused_all.csv` | players + ball: `frame_idx, time_s, uid, role, world_x, world_y, world_x_smooth, world_y_smooth, vx, vy, speed_ms, n_cams, avg_confidence` |
| `fused_members.csv` | the camera box behind every fused row: `frame_idx, uid, camera_id, track_id, x1, y1, x2, y2, confidence, truncated, video_frame, track_id_step1` |
| `ball_bgs_candidates.csv`, `ball_bgs_meta.json` | motion-candidate cache (reused while the frame range and `BALL_BGS_*` settings are unchanged) |
| `pitch_check.png`, `frame0_snapshot.png`, `match_2d_animation.mp4` (or `.gif`) | pictures |

`frame_idx` is the synchronised frame index, and `video_frame` is the frame number in that camera's file.

`offside track-fuse` runs Step 1 and then Step 2. Step 2 then reads Step 1's `tracks/` folder, `DATASET_DIR` and `FRAME_OFFSETS`,
as the notebook did when both parts ran in one kernel.

## Stage 3: `offside detect` (live offside notebook, CPU)

The recorded match is replayed frame by frame, and each step only uses what a live system would have at that moment:
- player state from a short-lag Kalman + RTS filter;
- ball touches from the ball's velocity changes;
- passes from a fixed-lag possession model, with the kick instant measured between frames;
- restarts without offside (goal kick, corner, throw-in);
- the offside check at the kick instant;
- the decision latency.

Settings are read as `cfg.NAME`, as in the notebook (`src/offside/live/config.py`).

Input: `FUSION_DIR` (`fused_players.csv`, `fused_ball.csv`, `fused_members.csv`). The videos (`VIDEO_DIR`) are only needed for the
event frames and contact sheets. Output in `OUT_DIR`:

| file | content |
|---|---|
| `offside_events.json` | `{version, fps, pitch, attack, events, fusion_dir, created_by, mode}`; each event: `id, source, note, kick_method, restart, decided_at_frame, latency_s, kick_frame, kick_time_s, kick_subframe, kick_exact, kick_time_sigma_s, attack_team, direction, passer, receiver, ball{x, y}, tracking{status, margin_m, line_x, line_source, line_uid, close_m, warnings}, all_defenders[{uid, x, y}], camera_pair, pair_source, pair_score, kick_cams[{cam, video_frame, why, score}], frames{cam: {video_frame, video, file, files}}, players[{uid, team, role, role_in_event, weight, x, y, vx, vy, boxes{cam: {box, conf, frame_used, video_frame}}, in_pair}]` |
| `offside_checks.csv` | one row per checked pass: `id, source, kick_frame, tau, kick_method, kick_sigma_ms, passer, receiver, status, margin, close_m, latency_s, line_source, line_uid, others_near, note, warnings` |
| `event_<id>/cam<c>_frame_<n>.jpg` | the camera pair's frames at the kick (`WRITE_FRAMES`); stage 4 reads them instead of the videos |
| `<id>_tracking.png`, `<id>_kick_sheet_cam<c>.jpg`, `possession_timeline.png` | pictures; the contact sheet shows the kick frame, to correct with `KICK_OVERRIDE` |

`EXPORT` chooses which checks become events: `"close"`, `"flagged"` (close + offside, the default) or `"all"`.

## Stage 4: `offside recon3d` (3D notebook, GPU)

For one event (`EVENT_ID`; `null` = the first event the tracking flagged CLOSE / OFFSIDE) or any tracking frame in manual mode
(`MANUAL_FRAME`), the two cameras of the event's facing pair are used:
- 2D pose with ViTPose++ and flip / box-jitter TTA, triangulation, and a constrained skeleton fit with Monte-Carlo uncertainty;
- every player of the frame pair, giving the measured skeleton `X_ref`;
- RTMW toes and heels and a multi-frame fit around the kick, giving the skeleton at the exact sub-frame kick instant and the boot tips;
- Multi-HMR 2 body meshes, for appearance only;
- the offside wall at the second-last defender and the decision with its uncertainty;
- a broadcast-style clip.

Settings are read as `cfg.NAME`, as in the notebook (`src/offside/recon3d/config.py`, 257 settings).

Input:
- `OFFSIDE_EVENTS` (stage 3's `offside_events.json` and its `event_<id>/` frames);
- `DATASET_DIR` (`calib3d_cam*.json`);
- `VIDEO_DIR` (frames around the kick);
- `MEMBERS_FILE` / `TRACKS_FILE` (`fused_members.csv` / `fused_players.csv`; manual mode).

Output in `OUT_DIR`:

| file | content |
|---|---|
| `event_<id>_offside_wall.json` | the decision: line player, receiver, their forward-most legal points along the pitch with uncertainty, margin, decision, wall position, players |
| `figures/event_<id>_offside_wall_cam<c>.jpg`, `figures/event_<id>_offside_wall_frames.png` | both camera frames with the wall |
| `event_<id>_broadcast_cam<c>.mp4`, `..._start_3d.jpg`, `..._line_view.jpg` | broadcast clip and two stills (`BROADCAST_CLIP`) |
| `players_3d.json`, `players_3d.csv` | every reconstructed player of the frame pair |
| `bone_models.json`, `manual_event_M<frame>.json`, `figures/*.png` | per-player bone lengths, the built manual event, intermediate pictures |

## The whole chain: `offside run-all`

```bash
offside run-all --config configs/pipeline.yaml               # track -> fuse -> detect -> recon3d
offside run-all --config configs/pipeline.yaml --calibrate   # calibrate-2d -> calibrate-3d first (interactive)
```

Each stage reads the previous one's output, as the notebooks did with "Add Input":
- `fuse` reads `track`'s `tracks/` folder, `DATASET_DIR` and `FRAME_OFFSETS`;
- `detect` reads `fuse`'s output folder;
- `recon3d` reads `detect`'s `offside_events.json` and `fuse`'s `fused_members.csv` / `fused_players.csv`.

## Kaggle

The notebooks in `notebooks/` run on Kaggle as they are. To run the package there instead, upload this repository as a dataset
(`offside-code`), `pip install` it in a notebook, and call the command line with `configs/kaggle.yaml`. Inputs that are not set are
searched under `/kaggle/input` exactly as the notebooks did, so attaching the previous notebook's output is enough.
The calibration notebooks run locally, for the click windows.

## Checks (no GPU needed)

```bash
python tools/check_all.py            # everything (~5 min); --quick = static checks + imports only
```

The static checks need only this repository. The equivalence checks use the calibration in `data/calibration_3d_v3/`, and the
stage 3 and stage 4 ones also cut a few frames from `videos/` (see *Data*).

| check | what it proves |
|---|---|
| `tools/roundtrip_check.py <stage>` | undoing the mechanical rewrite (`ctx.X` → `X`, the `ctx` argument removed, ...) gives the notebook's syntax tree, statement by statement; the only differences are the deliberate edits listed in the spec and in NOTES.md |
| `tools/check_config.py <stage> <Config>` | every notebook setting exists with the same default (differences: the documented paths) |
| `tools/static_check.py calib2d calib3d` | stage 0: names, constants per function, config defaults |
| `tools/import_check.py` | every module imports (GPU libraries replaced by stand-ins) |
| `tools/equivalence_check_*.py` | the notebook cells (run from the .ipynb) and the package give identical results on synthetic data: calibration (synthetic clicks), fusion (synthetic Step-1 output), live offside (synthetic match with passes, incl. event frames), 3D sections 0-3 (chained on the live test) |

Stage 1 and stage 4 sections 4-17 need GPU models and were checked statically only.

`tools/nb2pkg.py` (conversion tool), `tools/specs/` (one spec per notebook part: cell → module, deliberate edits), `tools/cell_map.py`
(the cell tables of NOTES.md) and `tools/ns2dataclass.py` (config dataclass from a `SimpleNamespace` cell) document how the code was
produced.

## Credits

This project builds on [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) (AGPL-3.0),
[BoT-SORT](https://github.com/NirAharon/BoT-SORT) / [BoxMOT](https://github.com/mikel-brostrom/boxmot),
[OSNet / torchreid](https://github.com/KaiyangZhou/deep-person-reid), [ViTPose++](https://github.com/ViTAE-Transformer/ViTPose),
[RTMW / rtmlib](https://github.com/Tau-J/rtmlib) and [Multi-HMR](https://github.com/naver/multi-hmr). Each keeps its own licence;
the model weights are downloaded from their authors and are not part of this repository.

## License

The code in this repository is released under the [MIT License](LICENSE). The ISSIA-CNR videos and the third-party models keep
their own terms.

# NOTES: where every notebook cell went, and oddities found (not fixed)

The refactor moves code; it does not change algorithms, thresholds, defaults or processing order. Notebook globals became
fields of a per-stage context object (`ctx`) or arguments; settings became dataclass fields with the notebooks' names and
defaults. Anything that looked wrong is listed under *Oddities* and left as it was.

Checks run after each stage (no pipeline run):
`python tools/static_check.py <stage>` (names, constants per function, config defaults) and, for stage 0,
`python tools/equivalence_check_calibration.py` (notebook cells exec'd vs the package on synthetic clicks: bitwise identical).

---

## Stage 0a: `calibration01.ipynb` → `offside.calibration.calib2d`

| cell | content | now in |
|---|---|---|
| 2 | `%pip install` | `requirements.txt` |
| 4 | imports, `CFG`, config.json / offsets.json, output folders, `CAMS` | `calib2d/config.py`: `CFG`, `Calib2DContext`, `setup()` |
| 6 | pitch constants, `LANDMARKS`, `add`, `add_side`, `pitch_polylines`, `goal_frames`, `show_template` | `calibration/pitch.py`: `PitchModel` (shared with 04); `calib2d/config.py: build_pitch()` |
| 8 | `INFO`, `FRAME_PATH`, `build_calib_image`, frame grid | `calib2d/frames.py`: `read_video_info`, `build_calib_image`, `prepare_frames` |
| 10 | `make_minimap`, `fit_ellipse_poly`, `click_landmarks`, `show_grid` | `calibration/ui_common.py: make_minimap`; `calib2d/clicking.py` (others) |
| 11 | `MANUAL`, `MANUAL_CIRCLE`, `gui_available`, `MODE`, `PIX` / `CIRC` / `SIDES` + json files, click loops | `CFG.MANUAL`, `CFG.MANUAL_CIRCLE`; `ui_common.gui_available`; `clicking.collect_landmarks`, `collect_circle_points`, `collect_sideline_points` (`collect_pixels` = the cell) |
| 13 | `MIN_KEEP`, `apply_H`, `circ_resid_m`, `fit_H`, `robust_H`, `loo_errors_m`, `K_of`, `pnp_pose`, `scan_focal`, `refine_K`, `calibrate`, the camera loop (`RES`, `H_camX.npy`, `calib_camX.json`) | `calib2d/solve.py` (loop = `solve_all`) |
| 15 | report table, `densify`, `make_proj_H`, `make_proj_cam`, `draw_polys`, overlays | `calib2d/validation.py`: `report`, `overlays` (+ the helpers) |
| 16 | top-down warps | `validation.topdown` |
| 17 | camera-position plot, focal-length curves | `validation.camera_plots` |
| — | run order | `calib2d/run.py: run()` |

Settings moved: `CAMERAS` and `OUT_DIR` pointed at absolute paths on the author's PC; now `videos/camX.mp4` and
`data/calibration_with_sidelines` (relative, set them in `configs/calibration.yaml`). All other defaults are unchanged.

## Stage 0b: `calibration02.ipynb` → `offside.calibration.calib3d`

| cell | content | now in |
|---|---|---|
| 2 | imports, `CFG`, config.json, `IN` / `OUT` / `OVL` | `calib3d/config.py`: `CFG`, `Calib3DContext`, `setup()` |
| 4 | pitch model (same code as 03 cell 6) | `calibration/pitch.py`; `calib3d/config.py: build_pitch()` |
| 6 | `_load`, `PIX`, `CIRC`, `SIDES`, `HOMO`, `OLD`, `CAMS`, `SIZE`, `n_side`, table `rows` | `calib3d/load2d.py: load_2d`, `n_side` (`rows` → `ctx.ROWS_2D`) |
| 8 | `TOP_NAMES`, `FRAME_PATH`, `MANUAL_TOPS`, `gui_available`, `make_minimap`, `click_tops`, `show_grid`, `goal_tops_pixels.json`, merge into `PIX` | `CFG.MANUAL_TOPS`; `ui_common`; `calib3d/tops.py: click_tops`, `show_grid`, `collect_tops` |
| 10 | `ZS`, `Rmat`, `project_pts`, `undistort_norm`, `Kmat`, `planar_cost`, `_camera_above_sign`, `F_PLANAR`, figure | `calib3d/geometry.py` (`ZS` → `ctx.ZS`; procedural part = `planar_selfcalibration`) |
| 12 | `KNOWN`, `GROUPS`, `G_OF`, `NB`, `NI`, `POSE0`, `NPAR`, `intr`, `pose`, `centre`, `ground_from_pixels_p`, `m_per_px`, `CIRC_C`, `hull_pixels`, `h_grid`, `apply_H`, `build_data`, `make_scales`, `residual_parts`, `residual_vec`, `bounds`, `solve_ba`, `init_pose`, `init_params`, multi-start, outlier loop, uncertainty, `CAL3D`, `calib3d_camX.json`, `calib3d_all.json` | `calib3d/solve.py` (`setup_parameters` = the first lines, `joint_solve` = the procedure; `CIRC_C` → `circ_C(ctx)`) |
| 14 | `rms`, `project`, `ground_from_pixels`, check table | `calib3d/checks.py: rms`, `project`, `ground_from_pixels`, `reprojection_checks` |
| 15 | `triangulate`, `triangulate_landmark_check`, in-sample table | `checks.triangulate`, `triangulate_landmark_check`, `in_sample_triangulation` |
| 16 | `holdout_test`, held-out tables | `checks.holdout_test`, `holdout_tests` |
| 17 | `draw_poly`, `densify`, `overlays/overlay3d_camX.jpg` | `calib3d/overlays.py: draw_poly`, `densify`, `overlay_frames` |
| 18 | 3D scene figure | `overlays.scene_3d` |
| — | run order | `calib3d/run.py: run()` |

Settings moved: `IN_DIR` / `OUT_DIR` (author's PC paths) → `data/calibration_with_sidelines` / `data/calibration_3d_v3`.
`offside calibrate` sets `calib3d.IN_DIR = calib2d.OUT_DIR` (the notebooks' chain).

Functions that are the same code in both notebooks are kept once: `PitchModel` (03 cell 6 = 04 cell 4), `gui_available`
and `make_minimap` (03 cells 10-11 = 04 cell 8). `click_landmarks` / `click_tops`, `show_grid` (two versions) and `densify`
(two versions) differ between the notebooks and are kept separately.

Display: `plt.show()` → `offside.common.plotting.show()` (displays with `--show` or in a notebook, closes the figure
otherwise). Every file the notebooks save is still saved. `warnings.filterwarnings("ignore")` of the import cells is done at the
start of each `run()`.

### Oddities (stage 0, not fixed)

1. **03 cell 13: the camera model fails for every camera.** `pnp_pose` uses `cv2.solvePnP`, which returns a proper rotation
   (det +1); the pitch frame (x along, y across, z up) is left-handed, so every pose has the camera below the ground and is
   rejected (`C[2] <= 0`). The saved run prints "camera model failed" for all six cameras, and the synthetic test
   reproduces it. No `calib_camX.json` is written, so 04's `OLD` is empty (its `old_f_px` / `old_height_m` columns are `None`).
   Harmless for the chain: 04 uses only 03's homographies and clicks, and fixes the handedness itself (`ZS = -1`).
2. **03 `CFG.RECLICK = True` by default**, unlike `RECLICK_CIRCLE` / `RECLICK_SIDELINES` (False): every run reopens the
   landmark click windows in cv2 mode (the saved run did: "12 landmarks saved").
3. **03 cell 13** guards the circle points with `if "CIRC" in globals()`; `CIRC` always exists after cell 11, so the
   package always takes that branch (`ctx.CIRC`).
4. **04 cell 14 reuses the name `rows`** for its check table, overwriting cell 6's dict that cell 12 reads
   (`rows[c]["old_height_m"]`). Run top to bottom this is harmless; re-running cell 12 after cell 14 in the notebook would fail.
   In the package the two are separate (`ctx.ROWS_2D` and a local list).
5. **04 `undistort_norm` iterates a fixed 15 times**, while the later notebooks undistort the same calibrations with their own
   code (100 iterations with tolerance / 60 / 40, see the later stages). With f ≈ 4807 px and k1 ≈ 0.27 all of them converge,
   but they are separate implementations.
6. **cam1 is 1920×1088** (the other videos and calibrations are 1920×1080); its principal point is (960, 544). Consistent with the
   cam1 video; the later stages handle the size difference (see their notes).
7. **Local copies of cam2 / cam6** in `videos/` are 30 fps re-encodes (every 6th frame duplicated). The calibration is not affected
   (median of still frames). The Kaggle dataset has the correct 25 fps files; use those for stages 1-4.

### Checked: the calibration files in `calibration_3d_v3/`

04 reads 03's output folder and writes exactly this folder. The files match 04's saved run (f = 4807 px, k1 = +0.2738, planar
f = 4874 px, same 8 dropped observations, same camera centres) and are internally consistent for all six cameras: det R = −1,
P = K[R|t], −Rᵀt = `camera_center_m`, R = Rodrigues(rvec)·diag(1, 1, −1), shared f / k1, principal point at the image centre.
Held-out accuracy (04 cell 16): goal tops 0.23-0.30 m, ground 0.18-0.24 m.

---

## How stages 1-4 were converted (large notebooks)

The fusion, offside and 3D notebooks keep hundreds of settings and computed values as module globals shared by ~70 cells.
They were converted with a mechanical tool (`tools/nb2pkg.py`, one spec per notebook part in `tools/specs/`) and then reviewed:

* exact scope analysis of every name (functions, classes, comprehensions, `global`); a module-level name of the notebook that is
  shared between cells or read inside a function becomes `ctx.NAME`. `ctx` is the stage's run state
  (`offside.common.context.StageContext`): `ctx.NAME` is the value a cell assigned, else the setting NAME of the config dataclass,
  exactly as notebook settings and computed values lived in one namespace. Names used only inside one cell stay local variables;
* every top-level def / class is a module-level function / class; those that read ctx get `ctx` as first parameter and every call
  passes it (`functools.partial(f, ctx)` where a function is passed as a value, e.g. to a thread pool or FuncAnimation);
* a default argument that was a global (bound when the cell ran) is `NB_DEFAULT` and is read from ctx at the start of the function;
* the top-level code of each cell is one function `<name>(ctx)`; `run.py` calls them in the notebook's order;
* `globals()` -> `ctx.globals()` (same `get` / `in` / `items` / `pop` behaviour); `plt.show()` -> `common.plotting.show()`;
* the settings of the config cells are the config dataclass (same names, defaults, comments);
* deliberate edits are listed in the spec (`post_edits`) and below; nothing else differs.

Checks (all pass): `tools/roundtrip_check.py` undoes the mechanical rewrite and compares the syntax tree with the notebook, statement
by statement (identical except the listed deliberate edits); `pyflakes` (no undefined names); `tools/import_check.py` (every
module imports); `tools/check_config.py` (every setting present, defaults equal except the listed paths);
`tools/equivalence_check_fusion.py` (Step 2: the notebook cells and the package on synthetic Step-1 output give identical
`fused_players.csv`, `fused_ball.csv`, `fused_all.csv`, `fused_members.csv`).

## Stage 1: `detection-tracking-fusion2d.ipynb` PART 1 → `offside.tracking`

| cell | top-level code | definitions | settings |
|---|---|---|---|
| 2 | — (pip installs → requirements-gpu.txt) | | |
| 3 | `setup.print_environment(ctx)` |  |  |
| 4 | `setup.check_run_settings(ctx)` |  | 5 → `config.py` |
| 5 | — | `setup`: frame_range | 80 → `config.py` |
| 6 | `setup.verify_inputs(ctx)` |  |  |
| 7 | `models.load_models(ctx)` | `models`: _load_worker |  |
| 8 | `models.write_tracker_configs(ctx)` |  |  |
| 9 | — | `helpers`: extract_torso, dominant_color_hsv, red_pixel_ratio, hsv_to_cart, hsv_to_lab, hsv_mean_to_hex, color_clean_gate, cart_to_hex, foot_point, touches_border |  |
| 10 | — | `calib3d`: _norm, _find, _as_mat, Calib3D, load_calib3d, validate_calib |  |
| 11 | `calib3d.load_calibrations(ctx)` |  |  |
| 13 | `reid.load_reid(ctx)` | `reid`: ReIDExtractor, reid_gate, reid_feet_on_pitch |  |
| 14 | `detect.init_ball_tile_cache(ctx)` | `detect`: select_ball_candidate, ball_shape_masks, ball_tiles, merge_ball_boxes, detect_ball_candidates, process_camera |  |
| 15 | `ball_check.ball_recall_check(ctx)` |  |  |
| 16 | `runner.run_all_cameras(ctx)` | `runner`: _worker_loop |  |
| 17 | — | `covariance`: ground_covariance |  |
| 18 | `project.project_to_world(ctx)` | `project`: _in_pitch |  |
| 19 | `colours.classify_jersey_colours(ctx)` |  |  |
| 20 | `colours.build_dataframes(ctx)` |  |  |
| 21 | `save.save_results(ctx)` |  |  |
| 22 | `ball_tri.triangulate_ball(ctx)` | `ball_tri`: triangulate_rays |  |
| 23 | `videos.annotated_videos(ctx)` |  |  |
| 24 | `videos.grid_video(ctx)` |  |  |
| 25 | `summary.print_summary(ctx)` |  |  |
| 26 | `summary.hand_over(ctx)` |  |  |

Settings: `tracking/config.py: TrackingConfig` (cells 4 + 5). `run.py: run()` = cells 3-26 in order. Context: `TrackingContext`.

Deliberate differences (`tools/check_config.py tracking ...` lists exactly these):
* `DATASET_DIR` `/kaggle/input/your-dataset-name` → `"dataset"`; `OUTPUT_DIR` `/kaggle/working/output` → `"output"`.
* `BALL_MODEL_PATH`, `REID_WEIGHTS_PATH` default `None` = the notebook's `DATASET_DIR / "best.pt"`, `DATASET_DIR / "osnet_x1_0_msmt17.pt"`
  (resolved in `config.finalize`); a path keeps the weights elsewhere.
* `USE_HALF` default `None` = the notebook's `torch.cuda.is_available()` (resolved in `config.finalize`).
* `REID_INPUT_H, REID_INPUT_W = 256, 128` → two fields.
* The notebook frees memory in cell 26 with `globals().pop(...)`; here `ctx.globals().pop(...)` removes the same values from ctx.

## Stage 2: `detection-tracking-fusion2d.ipynb` PART 2 → `offside.fusion`

| cell | top-level code | definitions | settings |
|---|---|---|---|
| 28 | `load.print_imports_ok(ctx)` |  |  |
| 30 | `load.find_inputs(ctx)` | `load`: find_all | 142 → `config.py` |
| 32 | `load.load_data(ctx)` |  |  |
| 34 | `load.sync_and_filter(ctx)` |  |  |
| 36 | `ball_bgs.ball_motion_candidates(ctx)` | `ball_bgs`: _BgsCam, _bgs_find, _bgs_maps, _bgs_lookup, bgs_blobs_camera, bgs_tracklets, bgs_rows, run_ball_bgs, bgs_report | 29 → `config.py` |
| 38 | `embeddings.appearance_per_detection(ctx)` | `embeddings`: build_local_embeddings |  |
| 40 | `covariance.measurement_covariance(ctx)` | `covariance`: _eig_max |  |
| 42 | `team_align.camera_track_roles(ctx)` | `team_align`: smooth_camera_track_roles, camera_pair_stats, solve_flips |  |
| 43 | `team_align.appearance_team_check(ctx)` | `team_align`: xcam_partner_votes, _team_axis, _best_cut |  |
| 45 | `fuse_frame.select_fusion(ctx)` | `fuse_frame`: _team_of, _unit, _fuse_frame_euclid, _fuse_frame_cov |  |
| 47 | `tracker.temporal_tracking(ctx)` | `tracker`: kf_F, kf_Q, kf_predict, kf_update, _update |  |
| 49 | `stitch_roles.stitch_and_roles(ctx)` | `stitch_roles`: stable_role, uid_edge_embeddings, uid_mean_embeddings, _resolve, apply_merges, stitch_round, find_concurrent_duplicates, _roles_compatible, find_xcam_duplicates, role_cardinality, _team_by_votes, enforce_role_limits, position_roles, margin, fill_gaps |  |
| 51 | `reid_report.reid_self_consistency(ctx)` |  |  |
| 53 | — | `ball`: ball_box_masks, _ray_lsq, triangulate_ball, fill_short_gaps, long_gap_mask, _consensus, kalman_rts, ballistic_fill, build_ball_candidates, run_ball_v2, ball_sync_scan, select_ball_candidates, ball_static_mask |  |
| 54 | `ball.run_ball(ctx)` |  |  |
| 55 | `ball.ball_quality_report(ctx)` |  |  |
| 56 | `ball.ball_fallback(ctx)` |  |  |
| 58 | `smoothing.smooth_players(ctx)` | `smoothing`: smooth_segments, _rts_segment, rts_smooth_players, jitter_report |  |
| 60 | `export.save_outputs(ctx)` |  |  |
| 62 | `viz.pitch_layout(ctx)` | `viz`: draw_pitch |  |
| 64 | `viz.frame_snapshot(ctx)` |  |  |
| 66 | `viz.animation(ctx)` | `viz`: init, update |  |
| 67 | `viz.show_animation(ctx)` |  |  |
| 69 | `summary.print_summary(ctx)` |  |  |

Settings: `fusion/config.py: FusionConfig` (cell 30 + the `BALL_BGS_*` block of cell 36). `run.py: run()` = cells 28-69 in order.
Context: `FusionContext`.

Deliberate differences:
* `STEP1_TRACKS_DIR` (notebook: `globals().get("STEP1_TRACKS_DIR", "/kaggle/working/output/tracks")`) → setting, default
  `"output/tracks"`; `offside track-fuse` sets it to Step 1's folder as the hand-over cell did. `OUTPUT_DIR` → `"fusion_output"`.
* Part 2 read two Part-1 globals through `globals()`: `DATASET_DIR` (B1 video / calibration search) and `FRAME_OFFSETS` (a check
  in section J). They are settings of Step 2 now; `None` = "Part 1 did not run in this kernel" (`"FRAME_OFFSETS" in ctx.globals()`
  is then False, as in a Part-2-only notebook run); `offside track-fuse` fills both from Step 1.
* B1 `_bgs_find`: the hard-coded search root `"/kaggle/input"` → setting `SEARCH_DIR` (default `"/kaggle/input"`, same search on Kaggle).
* Cell 67: `display(Video(...))` / `display(HTML(...))` → `common.plotting.show_video` / `show_html` (display only in a notebook;
  the mp4 / gif files are written either way).
* `BALL_MIN_PX, BALL_MAX_PX = 2, 85` and `BALL_MIN_AR, BALL_MAX_AR = 0.35, 2.8` → four fields.
* `BALL_BGS_DONE` is set in cell 36 and read in cell 54 only through `globals().get("BALL_BGS_DONE")`: kept as shared state
  (`force_shared` in the spec). The `ball_bgs_candidates.csv` cache key (`globals().items()` filtered on `BALL_BGS_*`) therefore sees the
  same names as in the notebook (the settings + `BALL_BGS_DONE`).

### Oddities (stages 1-2, not fixed)

1. **Part 2 depends on Part 1 through `globals()`** (`DATASET_DIR`, `FRAME_OFFSETS`, `STEP1_TRACKS_DIR`, and `BALL_BGS_DONE` within Part 2):
   run alone, Part 2 silently skips those inputs. Made explicit as settings (above).
2. **The B1 cache key is built from `globals()`** filtered on the `BALL_BGS_` prefix, so it also contains `BALL_BGS_DONE`
   (always False when the key is built). Harmless, kept.
3. **Cell 21 `classification_reference.json` → `cluster_centers_cart`**: with `COLOR_FEATURE = "lab"` (default) the centres are in the
   (per-camera normalised) Lab feature space, not the HSV-cartesian space the key name says.
4. **Cell 24 (grid video)**: when one camera's annotated video ends early, the inner loop `break`s but the partly filled grid frame
   is still written.
5. **Cell 15 / `select_ball_candidate`, `BALL_TRACK_BUFFER`, `bytetrack_ball.yaml`** are only used by the STEP 10b recall check
   (the v3 ball path uses no tracker).
6. **Cell 49 F3b**: `enforce_role_limits` returns a demotion target role per UID, but the loop that applies it only zeroes the
   goalkeeper / referee votes and ignores the target (the role is re-derived from the remaining votes, so a demoted referee with no team
   votes becomes `unknown`).
7. **Cell 49 `apply_merges`** averages `meas_c**` of merged rows as `mean / count` (variance of the mean of equal-variance rows).
   Kept; noted because it is easy to misread.
8. **Cell 60** hard-codes `% 100000` for `track_id_step1` instead of `TRACK_ID_SPLIT_BASE` (same value).
9. **Cell 54 / 56**: the ball is computed on `frames`, the frames that have at least one player detection (cell 47); ball rows of frames
   without any player detection are not used.
10. **Cell 30 `find_all(pattern, root=INPUT_ROOT)`** binds its default when the cell runs; the package reads it from ctx at call time
    (same value in a run).
11. Unused locals in the notebook (left as they are): `_n` in cell 54, `e` in cell 67, `_t` / `_cid` style temporaries.

## Stage 3: `pass-frames.ipynb` → `offside.live`

| cell | top-level code | definitions | settings |
|---|---|---|---|
| 1 | `data.find_inputs(ctx)` | `data`: find_file, find_video | 1 → `config.py` |
| 3 | `data.load_fusion_output(ctx)` | `data`: cam_offsets |  |
| 5 | `player_state.init_attack(ctx)` | `player_state`: _cv_smooth, state_at, role_at, attack_dir, team_at, players_at |  |
| 7 | `touches.init_touches(ctx)` | `touches`: kink_at, is_touch, assign_toucher, check_pass |  |
| 8 | `possession.init_possession(ctx)` | `possession`: _dense_positions, poss_emission, poss_transition, FixedLagViterbi, kick_from_flight, kick_from_kink, restart_before |  |
| 9 | `replay.replay(ctx)` | `replay`: _new_pass, _commit |  |
| 10 | `replay.possession_timeline(ctx)` |  |  |
| 12 | `compare.compare_offline(ctx)` |  |  |
| 14 | `events.write_events(ctx)` | `events`: want_export, boxes_at, choose_pair, _vf, kick_cameras, write_frames, make_event |  |
| 16 | `figures.event_pictures(ctx)` | `figures`: draw_pitch |  |
| 18 | `figures.contact_sheets(ctx)` | `figures`: contact_sheet, sheet_cams |  |

Settings: `live/config.py: LiveConfig` = the notebook's `cfg = SimpleNamespace(...)`; the code reads them as `ctx.cfg.NAME` (the notebook's
`cfg.NAME`), and changes them the same way (`cfg.FUSION_DIR = ...` in cell 1, on the per-run copy). `run.py: run()` = cells 1-18 in
order. Context: `LiveContext`. Checks: `tools/roundtrip_check.py live` (identical except the 2 edits below),
`tools/check_config.py live offside.live.config:LiveConfig` (all 64 settings equal), `tools/equivalence_check_live.py` (notebook
cells vs package on a synthetic fusion output with passes: identical `offside_events.json`, `offside_checks.csv`, event frames,
pictures and console output).

Deliberate differences:
* `OUT_DIR`: notebook `"/kaggle/working/offside"` on Kaggle, else `"./offside_out"` → `"./offside_out"` (set it on Kaggle).
* `find_file` searched `["/kaggle/input", "/kaggle/working", "."]` after `FUSION_DIR`, `find_video` preferred `"/kaggle/input"`:
  setting `SEARCH_ROOTS` (default = that list; `find_video` prefers its first entry). `find_file` takes `ctx` for it.

### Oddities (stage 3, not fixed)

1. **`KICK_OVERRIDE` (cell 9)** rebuilds the pass from a fixed list of keys that leaves out `restart`, `restart_offside`, `kick_method`
   and `kick_sigma_s`: an operator-corrected restart (goal kick, corner, throw-in) is then checked as a normal pass, and the corrected
   pass is reported as `kick_method = "ball kink"` with `EXACT_TIME_SIGMA`.
2. **Attacking direction on short clips**: with `ATTACK_DIR = None`, `attack_dir(now)` re-estimates the direction from all frames up to
   `now` until `LIVE_WARMUP_S` (60 s) have passed; a clip shorter than 60 s never fixes it, so early passes may use a different estimate
   than later ones.
3. **`team_at`** (a goalkeeper's team from his position) calls `state_at(uid, tau, tau + 1)`: one frame after `tau`, i.e. slightly ahead
   of the "frames ≤ now" rule when it is called at `now = tau`.
4. **`kick_cameras` (cell 14)** tests "cut by the image border" with a hard-coded 1920×1072 frame (`x2 > 1912 or y2 > 1072`), whatever the
   camera's size (cam1 is 1920×1088).
5. **`restart_before`**: goal-area size (5.5 m + 0.5, ±9.16 m) and the penalty-box numbers are hard-coded, not taken from `PITCH_L/W`.
6. **`_new_pass`** appends the pass to `PASSES` before testing `DROP_PASSES`, so dropped passes still take an id (`P00n` numbering
   continues across them).
7. **`contact_sheet`** reads every frame from the start of the video with `grab()` to reach the kick (exact frame numbers, but slow for
   late events).
8. Unused local in the notebook: `last` in `_dense_positions`.

## Stage 4: `3d-reconstruction.ipynb` → `offside.recon3d`

| cell | top-level code | definitions | settings |
|---|---|---|---|
| 2 | `event.load_event(ctx)` | `event`: _find_events, _find_video, _extract_frame, _kit_of_box, build_manual_event, gx, xr, find_dataset_dir, cam_file, _view_x | 1 → `config.py` |
| 4 | `setup.setup(ctx)` | `setup`: savefig, _skip, check, _show |  |
| 6 | `calib.load_pair_calibrations(ctx)` | `calib`: Calib3D, pad_to |  |
| 7 | `calib.verify_calibrations(ctx)` |  |  |
| 9 | `pitch.pitch_overlay(ctx)` | `pitch`: seg, pitch_polylines, p16, draw_poly, overlay_pitch, pitch_mask |  |
| 11 | `detect.detect_target(ctx)` | `detect`: load_yolo, yellow_mask, yellow_fraction, detect_goalkeeper |  |
| 13 | `pose2d.pose_target(ctx)` | `pose2d`: crop_for_pose, load_vitpose, pose_on_vit, pose_on, align_flip_pass, _one_pass, estimate_pose, draw_skeleton_px |  |
| 15 | `triangulate.triangulate_target(ctx)` | `triangulate`: midpoint_batch, triangulate_joint, fix_lr_swaps, triangulate_skeleton |  |
| 17 | `skeleton.fit_target(ctx)` | `skeleton`: bone_model, head_ref, joint_sigma, stance_height, body_stature, body_height, planted_ankles, _hdir, leg_facing, hinge_res, leg_terms, refine_skeleton, reproj_errors |  |
| 19 | `uncertainty.target_uncertainty(ctx)` | `uncertainty`: mc_uncertainty |  |
| 21 | `disagree.target_disagreement(ctx)` | `disagree`: _foot_xy, box_ground, one_view_fit, event_ref_xy, pick_camera, disagree_split, kit_from_boxes |  |
| 23 | — | `mesh`: ref_pos, plot_pitch_2d |  |
| 24 | `mesh.init_mesh_constants(ctx)` | `mesh`: unit, tube, sphere, limb, complete_skeleton, lift_missing_joints, foot_forward, _sample_colour, sample_kit, build_mannequin, mesh_to_obj, render_mesh_on_image, mannequin_plotly |  |
| 25 | — | `mesh`: nn, write_obj |  |
| 27 | `players.init_player_constants(ctx)` | `players`: shirt_label, detect_people, add_ground, match_people, _no_pose, _seen, reconstruct_partial, reconstruct_person, sample_rgb, player_palette |  |
| 28 | `players.detect_and_match_players(ctx)` |  |  |
| 29 | `players.reconstruct_players(ctx)` |  |  |
| 30 | `players.player_mannequins(ctx)` |  |  |
| 31 | `players.player_checks_and_export(ctx)` |  |  |
| 33 | `kick_helpers.init_kick_helpers(ctx)` | `kick_helpers`: _search, find_events_file, load_cam, event_image, fit_calib_to_image, camera_pair, facing_dir, boot_dirs, legal_parts, extreme_part, person_at_kick, decide_event, var_line_px, var_image, top_view, _json_player |  |
| 34 | `multiview.init_multiview(ctx)` | `multiview`: gid23, _acc_sigma, get_rtmw, _rtmw_pass, _align23, estimate_pose23, seen23, sigma23, _find, load_members, load_tracks, FrameSource, tri_nview, lr_fix_views, lr_fix_time, _wmedian, BoneModel, bone_samples, fit_player_temporal, guarded_fit, state_at, x_options, legal_parts23, person_v9, collect_event, anchors_for, finish_decision, decide_event_v9, _json_player |  |
| 36 | `kick_instant.kick_instant(ctx)` | `kick_instant`: _pad, _iou_, _follow, _read_frames, _obs |  |
| 38 | `natural.init_natural(ctx)` | `natural`: _view_score, _lift, player_heading, natural_skeleton |  |
| 39 | `multihmr.body_meshes(ctx)` | `multihmr`: mhmr_setup, _U, _np_, mhmr_crop, mhmr_body, _rot_a_b, mhmr_to_world, mhmr_facing, _rotz, _silhouette_iou, mhmr_parts, _player_fg, _vertex_normals, mesh_colors, _skin_weights, anny_vertex_parts, kit_vertex_colors, _legal_ext |  |
| 41 | `kits.team_kits(ctx)` | `kits`: _lab, _band_lab, _event_uid_of, assign_kit |  |
| 43 | `tube.tube_mannequins(ctx)` |  |  |
| 45 | `wall.offside_wall(ctx)` | `wall`: wall_parts, _iou, event_match, deciding, offside_line, wall_quad, draw_wall_on_frame, scene_mesh, wall_scene_plotly, s_dir |  |
| 47 | `broadcast.broadcast(ctx)` | `broadcast`: _look_at, _pitch_texture, _VCam, _cam_from_calib, _render_background, _scene_tris, _draw_tris, _clip_near, _poly, _goals, render_frame, _ease, broadcast_clip |  |

Settings: `recon3d/config.py: Recon3DConfig` = the notebook's `cfg = SimpleNamespace(...)` (257 settings, same order / defaults / comments,
generated by `tools/ns2dataclass.py`), read as `ctx.cfg.NAME`. The notebook changes several settings while it runs (`CAM_PAIR`,
`CAM_A_FILE`, `CAM_B_FILE`, `FRAME_ID`, `TEMPORAL`, `DATASET_DIR`, `GK_SELECT`, `TARGET_XY`, `WEIGHTS_DIR`, `OFFSIDE_BALL_LINE` in manual
mode); that happens on the per-run copy. `run.py: run()` = cells 2-47 in order. Context: `Recon3DContext`.

Checks: `tools/roundtrip_check.py recon3d` (195 statement groups identical, 15 deliberate edits below, 0 unexpected);
`tools/check_config.py recon3d offside.recon3d.config:Recon3DConfig` (all 257 settings equal); pyflakes (only the notebook's own
undefined `ctr` / `OFF_DOC` and unused locals, see oddities); `tools/equivalence_check_recon3d.py` (sections 0-3, chained on the stage-3
synthetic test: identical event, settings after cell 2, camera pair, calibrations, frames, the 14 calibration checks of cell 7, pitch model,
figure and console output). Sections 4-17 need the GPU models (YOLO, ViTPose++, RTMW, Multi-HMR 2) and were not run.

Deliberate differences:
* Search folders: the notebook globbed `/kaggle/input`, `/kaggle/working` and `/mnt/user-data/uploads` in 13 functions
  (`_find_events`, `_find_video`, `build_manual_event`, `find_dataset_dir`, `_view_x`, `find_events_file`, `load_cam`, `event_image`,
  `_find`, `FrameSource`, `mhmr_setup`, ...) → settings `KAGGLE_INPUT`, `KAGGLE_WORKING`, `UPLOADS_DIR` with those values as defaults
  (same search on Kaggle; the folders do not exist elsewhere). `_find` takes `ctx` for it.
* `OUT_DIR` / `MHMR_REPO`: the notebook chose `/kaggle/working...` when that folder exists, else `./outputs` / `./multi-hmr2` → the
  non-Kaggle values (set `OUT_DIR` on Kaggle).
* Runtime installs → `requirements-gpu.txt` / `scripts/setup_multihmr2.sh`; where the notebook installed, the package raises an
  `ImportError` / `FileNotFoundError` naming the command instead: setup cell (missing ultralytics / plotly / scipy / opencv / pandas /
  matplotlib / transformers), `get_rtmw` (rtmlib, onnxruntime), `mhmr_setup` (`git clone` + `pip install -e` of multi-hmr2),
  `scene_mesh` (fast-simplification). The errors are raised inside the notebook's own `try` blocks, so the fallbacks are the notebook's
  (no RTMW feet, tube mannequins instead of body meshes, full mesh in the scene). Model downloads are kept (Ultralytics, Hugging Face
  ViTPose++, RTMW ONNX URL, the multihmr2 CLI checkpoint download).
* Cell 47: `display(Video(...))` → `common.plotting.show_video` (the mp4 is written either way). In the notebook a failing
  `from IPython.display import ...` outside Jupyter made the cell print "broadcast clip failed" after writing the clip; not any more.
* `BoneModel` takes `ctx` (its methods read settings); its classmethod `from_json(cls, d)` → `from_json(cls, ctx, d)`.
* Cell 34 rebinds a function name at run time (`decide_event = decide_event_v9`): the new binding is `ctx.decide_event`.
* `_json_player` is defined in cell 33 and again in cell 34; only the cell-34 version is in effect in the notebook, so only that one is in
  the package (`multiview.py`; a comment in `kick_helpers.py` points to it).
* `globals()` writes (`g['H'], g['W'] = ...` in `estimate_pose23`; the `camera_pair` context manager that swaps `cal5 / cal6 / img5 /
  img6 / H / W` with `globals().update(...)`) go through `ctx.globals()`, which sets the same names on ctx.

### Oddities (stage 4, not fixed)

1. **`mannequin_plotly` (cell 24) uses an undefined name `ctr`** (the close-up centre of the old goalkeeper 3D plot, removed in v18):
   calling it would raise `NameError`. Nothing calls it in v32.
2. **`decide_event` (cell 33) and `decide_event_v9` (cell 34) read `OFF_DOC`**, which only the removed section-18 run defined: they would
   raise `NameError` if called; they only run with `EVENT_RUN_SECTION18 = True` (default False).
3. **`_json_player` is defined twice (cells 33, 34) and never called**; `decide_event` is rebound to `decide_event_v9` and never called
   afterwards (both leftovers of section 18).
4. **`fused_members.csv` is only loaded when `RUN_OFFSIDE` is True**, i.e. never in the default event mode (`EVENT_RUN_SECTION18 = False`);
   the kick-instant step (cell 36) does not need it (it follows the boxes with the detector), only the disabled section 18 does.
5. **Manual mode switches `OFFSIDE_BALL_LINE` off for the rest of the run** when `MANUAL_BALL_XY` is not given (`cfg` is changed in place).
6. **`EVENT_ID = 'P005'` by default**: the event of the author's last run; with another events file the notebook stops with "event P005
   not found". `configs/pipeline.yaml` sets it to null (= the first CLOSE / OFFSIDE event), the dataclass keeps the notebook default.
7. **`pose_target` (cell 13) shows its table with `display(df) if 'display' in globals() else print(...)`**: in Jupyter `display` exists, so
   the notebook showed a table; from the command line it prints the text table.
8. **The goalkeeper-era names stay** (`cal5`, `cal6`, `img5`, `img6` for the first / second camera of any pair, `GK_SELECT`, `RUN_GK`,
   `MODE='goalkeeper'`, section numbers 16b / 16c / 18 in the comments), as in the notebook.
9. Unused locals in the notebook: `STD` (disagree), `s` (kick_helpers), `old_x` (kick_instant), `js` (mesh), `ims`, `up_ref` (natural),
   `cx`, `cy`, `fr` (wall).

## Converter notes (tools/nb2pkg.py)

Handled patterns (each found in these notebooks): one-line function bodies (`def f(self): ...` gets `self.ctx = ctx; ` inline);
names bound in every branch of `if/else` or `try/except` (incl. handlers that `continue`) stay local; a name assigned only conditionally
before a read in a cell that another cell also assigns becomes shared; function names rebound at run time; definitions replaced by a
later cell; classes that need ctx (passed to `__init__`); functions passed as values (`functools.partial(f, ctx)`); default arguments
that were globals (`NB_DEFAULT`); `globals()` reads and writes. After every change of the tool all stages were regenerated and all checks
re-run.


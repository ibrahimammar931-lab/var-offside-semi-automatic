"""Settings of Step 2 (multi-camera fusion).
Source: detection-tracking-fusion2d.ipynb cell 30 (Configuration) and cell 36 (B1 BALL_BGS_* settings).

Same names and defaults as the notebook, except the Kaggle paths:
  * STEP1_TRACKS_DIR: notebook = Step 1's folder if Part 1 ran in the same kernel, else /kaggle/working/output/tracks; now "output/tracks"
    (`offside track-fuse` sets it to Step 1's folder, as the notebook did).
  * OUTPUT_DIR: /kaggle/working/fusion_output -> "fusion_output".
  * SEARCH_DIR (new): the folder `_bgs_find` searched after Part 1's DATASET_DIR, hard-coded "/kaggle/input" in the notebook.
  * DATASET_DIR, FRAME_OFFSETS (new here): Part 1 globals that Part 2 read through globals() when both parts ran in one kernel.
    None = "Part 1 did not run in this kernel" (the notebook's behaviour when only Part 2 runs); `offside track-fuse` fills them.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from ..common.context import StageContext


@dataclass
class FusionConfig:
    # ── inputs / outputs ──
    STEP1_TRACKS_DIR: Any = "output/tracks"          # Step 1's output folder (cam*_tracks.csv, cam*_embeddings.npy, ball_3d.csv)
    OUTPUT_DIR: Any = "fusion_output"
    DATASET_DIR: Any = None                          # Part 1's DATASET_DIR (videos + calibrations), searched first by B1
    FRAME_OFFSETS: Optional[Dict[int, int]] = None   # Part 1's FRAME_OFFSETS (only printed in section J)
    SEARCH_DIR: Optional[str] = "/kaggle/input"      # B1: further folder searched for cam*.mp4 / calib3d_cam*.json

    # ═══ Pitch Dimensions (FIFA standard) ═══
    PITCH_LENGTH: float = 105.0
    PITCH_WIDTH: float = 68.0

    # ═══ Thresholds ═══
    FPS: float = 25
    MIN_CONFIDENCE: float = 0.20
    TRUNCATED_WEIGHT: float = 0.35    # truncated boxes are KEPT but trusted less (foot point is unreliable)

    # --- cross-camera fusion (same frame) ---
    CROSS_CAM_DIST_THRESH: float = 2.0     # m  max distance to call two cameras' detections the same body
    ROLE_MISMATCH_PENALTY: float = 0.8     # m  SOFT tie-break only (never blocks a spatial match)

    # --- temporal tracking ---
    MAX_PLAYER_SPEED: float = 11.0    # m/s  physical limit -> gate grows with the gap, not a fixed 2 m
    TEMPORAL_BASE_GATE: float = 1.0   # m  measurement noise allowance
    TEMPORAL_MAX_GATE: float = 5.0    # m
    LINK_BONUS: float = 0.8           # m  bonus if the cam-local track_id was already part of this UID
    MAX_COAST_FRAMES: int = 25        # frames (1 s) a track survives without a detection
    BIRTH_SUPPRESS_DIST: float = 0.8  # m  a "new" body this close to an existing one is a duplicate, not a new UID

    # --- post-processing ---
    STITCH_MAX_GAP: int = 75          # frames (3 s) to re-link a lost track
    STITCH_SPEED: float = 7.0         # m/s plausible speed while a player is out of view
    MAX_INTERP_GAP: int = 25          # frames: fill short holes so players do not blink
    MIN_TRACK_LENGTH: int = 10        # frames: dropped only AFTER stitching
    DEDUP_MAX_DIST: float = 1.0       # m
    DEDUP_MIN_SHARED: int = 15        # frames
    REFEREE_FRAC: float = 0.50
    GOALKEEPER_FRAC: float = 0.40
    # v10: duplicate & role constraints
    XCAM_DUP_MAX_DIST: float = 3.0    # m   F2b: UIDs closer than this are duplicate candidates ...
    XCAM_DUP_MIN_SHARED: int = 10     # frames  ... for at least this many frames ...
    XCAM_DUP_CLOSE_FRAC: float = 0.6  #     ... covering this fraction of the frames in which both exist ...
    XCAM_DUP_EXCL_FRAC: float = 0.9   #     ... and in this fraction of those frames NO camera sees both (one body, two cameras)
    GK_MIN_FRAC: float = 0.25         # goalkeeper-vote share that makes a UID a goalkeeper candidate
    GK_MAX_GOAL_DIST: float = 35.0    # m   a goalkeeper's median distance from his goal line (along world_x) must be below this
    GK_MERGE_DIST: float = 4.0        # m   a surplus goalkeeper this close to the accepted one (mean over shared frames) is merged into it
    GK_OVERLAP_TOL: int = 5           # frames two goalkeeper UIDs of one half may overlap (hand-over between fragments)
    REFEREE_MAX: int = 3
    # C3 appearance check of each camera track's team label (needs ReID). Colour alone mislabels some camera tracks, e.g. the same
    # player blue in one camera and yellow in another; the ReID vectors are an independent second opinion.
    TEAM_EMB_FIX: bool = True
    TEAM_EMB_MIN_ROWS: int = 20       # embedded detections a camera track needs to be checked
    TEAM_EMB_MARGIN: float = 0.04     # flip when the other team's appearance is closer by at least this (cosine) ...
    TEAM_EMB_MARGIN_XCAM: float = 0.015   # ... or by this much when the other cameras ALSO see that body in the other team
    TRACK_SPLIT: bool = True          # C3a: cut a camera track where its appearance switches team (the tracker jumped to another player in a duel)
    TRACK_SPLIT_MIN_FRAMES: int = 25  # frames each side of a cut must last (with an appearance vector)
    TRACK_SPLIT_MIN_ABS: float = 0.15     # each side's mean appearance score must be at least this clearly on its side ...
    TRACK_SPLIT_MIN_GAP: float = 0.60     # ... the two sides' means at least this far apart ...
    TRACK_SPLIT_CONSIST: float = 0.80     # ... and at least this share of each side's frames must agree with it
    TEAM_EMB_MIN_TRACKS: int = 6      # a camera needs this many checkable tracks to remove its own appearance bias
    # F3c position-based role correction (colour cannot tell a red-kit goalkeeper from the referee, or a linesman from a player)
    ROLE_POS_FIX: bool = True
    ROLE_POS_MIN_ROWS: int = 50       # frames a UID needs before its position pattern is trusted
    GKPOS_BOX_FRAC: float = 0.50      # goalkeeper by position: in that goal's penalty area at least this share of its frames ...
    GKPOS_DEEPEST_FRAC: float = 0.60  # ... AND the deepest body (closest to that goal line) at least this share of its frames
    AR_LINE_M: float = 3.0            # assistant referee: within this distance of a touchline (or outside it) ...
    AR_LINE_FRAC: float = 0.85        # ... at least this share of its frames ...
    AR_MEDIAN_M: float = 1.5          # ... and median distance to that touchline below this       # referee + 2 assistants at the same time
    SMOOTHING_WINDOW: int = 7
    SMOOTHING_ORDER: int = 2          # (SMOOTHING_WINDOW / ORDER: only used when PLAYER_RTS_SMOOTH = False)
    # Player smoothing v2: per-UID constant-velocity Kalman filter + RTS backward pass (offline, uses past AND future frames)
    PLAYER_RTS_SMOOTH: bool = True    # False = old Savitzky-Golay smoothing
    PLAYER_SMOOTH_ACCEL_STD: float = 2.0  # m/s²  main knob: LOWER = smoother / steadier dots, HIGHER = follows sharp turns and sprints faster
    PLAYER_SMOOTH_MIN_STD: float = 0.15   # m     floor on one fused measurement's std (no frame is trusted more than this)
    PLAYER_SMOOTH_R_SCALE: float = 1.0    # multiplies every measurement covariance (> 1 = trust detections less = smoother)
    PLAYER_SMOOTH_OUTLIER_P: float = 0.999  # innovation beyond this chi-square quantile -> that frame is down-weighted (robust to one-frame jumps)
    PLAYER_SMOOTH_MAX_GAP: int = 25   # frames: a hole longer than this splits the track into independent segments

    # --- appearance ReID (needs cam*_embeddings.npy from Step 1; USE_REID=False reproduces v4) ---
    USE_REID: bool = True
    EMB_WINDOW: int = 15              # frames: a camera track's embeddings are averaged over +/- this window
    EMB_HARD_REJECT: float = 0.75     # cosine distance above which two things are NOT the same body (veto)
    EMB_LAMBDA_FUSE: float = 1.0      # m per unit cosine distance, cross-camera matching (same frame)
    EMB_LAMBDA_TRACK: float = 2.0     # m per unit cosine distance, frame-to-frame tracker
    EMB_LAMBDA_STITCH: float = 1.0    # stitch cost (dimensionless) per unit cosine distance
    EMB_EMA: float = 0.10             # how fast a track's appearance gallery adapts
    EMB_UPDATE_ISOLATION: float = 3.0 # m: gallery only updates when no other body is this close (no contamination)
    EMB_UPDATE_MAX_DIST: float = 0.50 # gallery only learns from a detection that already looks like the track
    EMB_STITCH_N: int = 8             # embedded rows at each end of a UID averaged for stitching
    EMB_DEDUP_REJECT: float = 0.50    # never merge "duplicate" UIDs whose mean appearance differs more than this

    # --- Kalman tracker (replaces the v5 velocity blend + fixed-metre gate) ---
    USE_KALMAN: bool = True           # False = v5 tracker
    KF_MEAS_STD: float = 0.7          # m    position noise of ONE clean camera detection, per axis. Deliberately on the safe (loose) side: a gate that is
                                      #      too TIGHT fragments tracks, one that is a bit too loose only costs a few swaps. Tighten using the NIS line.
    KF_ACCEL_STD: float = 3.0         # m/s² process noise: how much a player's velocity can change per second
    KF_INIT_VEL_STD: float = 3.0      # m/s  velocity uncertainty of a brand-new track
    KF_GATE_PROB: float = 0.99        # Mahalanobis gate = chi-square quantile (2 dof): 0.99 ≈ 3.0 sigma
    KF_LINK_GATE_SCALE: float = 2.25  # gate multiplier (on d²) when the camera-local track id already belongs to this UID
    KF_MAX_EXTRAP_FRAMES: int = 10    # a coasting track's MEAN is extrapolated at most this far (its covariance keeps growing)
    KF_ROLE_PENALTY: float = 4.0      # cost when the two team labels disagree            (cost unit: -2·log-likelihood)
    KF_EMB_LAMBDA: float = 8.0        # cost per unit ReID cosine distance
    KF_LINK_BONUS: float = 3.0        # cost reduction when the camera-local track id is shared
    # TEMPORAL_BASE_GATE, LINK_BONUS, ROLE_MISMATCH_PENALTY and EMB_LAMBDA_TRACK are only used when USE_KALMAN = False.
    # TEMPORAL_MAX_GATE stays as a physical sanity cap in both modes.

    # --- covariance-weighted fusion (needs cov_xx / cov_xy / cov_yy from the new Step 1 or from Step 1b) ---
    USE_COV_FUSION: bool = True       # False = v6 (confidence-weighted mean + Euclidean gate)
    COV_SYS_STD: float = 0.4          # m   error floor that does not shrink with the pixel noise (calibration bias between cameras, foot-point ambiguity)
    COV_SCALE: float = 1.0            # scale of the pixel-propagated covariance
    COV_AUTO_CALIBRATE: bool = True   # fit COV_SCALE and COV_SYS_STD from cross-camera residuals in near / mid / far bands (needs no ground truth);
                                      # the two values above are then only the starting point
    COV_MAX_STD: float = 6.0          # m   cap on one detection's pixel-propagated std (rays close to the horizon explode)
    COV_CONF_REF: float = 0.8         # detections below this confidence count proportionally less (as v6's confidence weight did)
    COV_GATE_PROB: float = 0.99       # cross-camera association: chi-square gate on the Mahalanobis distance
    COV_DIST_CAP: float = 4.0         # m   hard cap on the cross-camera association distance, whatever the covariance says
    # (role mismatch and appearance costs of the covariance path reuse KF_ROLE_PENALTY and KF_EMB_LAMBDA)

    # --- ball (logic of ball_position_two_cameras_v2_3dcalib, generalised to all cameras; see section H) ---
    BALL_V2: bool = True              # False = old behaviour (ball_3d.csv + linear interpolation + Savitzky-Golay)
    BALL_H_M: float = 0.11            # m    ball-centre height when it rolls (= ball radius)
    BALL_MIN_CONF: float = 0.20       # detections below this are ignored
    BALL_TRI_MIN_CONF: float = 0.25   # only detections above this take part in the 3D triangulation
    # false-positive filter on the stored boxes (pixels of the inference frame; same meaning as in Step 1)
    BALL_MIN_PX: float = 2            # (notebook: BALL_MIN_PX, BALL_MAX_PX = 2, 85)
    BALL_MAX_PX: float = 85
    BALL_MIN_AR: float = 0.35         # (notebook: BALL_MIN_AR, BALL_MAX_AR = 0.35, 2.8)
    BALL_MAX_AR: float = 2.8
    BALL_RELAX: float = 1.5           # boxes up to this × BALL_MAX_PX are kept if ball-shaped ...
    BALL_RELAXED_SIGMA_MULT: float = 1.5  # ... but their measurement noise is multiplied by this
    # 3D triangulation and height
    BALL_RANGE_WEIGHT: bool = True    # weight each ray by 1/range² (a far camera's pixel is worth more metres)
    BALL_TRI_MAX_RESID_M: float = 1.0 # m    every ray of a triangulated point must pass within this distance of it
    BALL_TRI_Z_RANGE: Tuple[float, float] = (-0.5, 45.0)   # m  plausible ball heights
    BALL_AIR_MIN_M: float = 0.5       # m    "airborne" = height above this
    BALL_Z_MEDIAN: int = 7            # frames  running-median window of the triangulated height (a single ghost point cannot flip a frame)
    BALL_Z_MIN_PTS: int = 3           #      triangulated frames needed inside that window
    BALL_Z_CONSIST_M: float = 2.0     # m    a frame's own triangulated height must be this close to the running median to be used as 3D
    BALL_HEIGHT_INTERP_MAX: int = 10  # frames  single-camera airborne frames borrow the height from triangulated frames this close
    BALL_SIGMA_3D_M: float = 0.5      # m    measurement noise of a triangulated position
    # fusion of the cameras (ground plane)
    BALL_OUT_MARGIN_M: float = 10.0   # m    drop detections projecting further than this outside the pitch
    BALL_DISAGREEMENT_GATE_M: Optional[float] = 5.0  # m    cameras further apart than this: the outliers are dropped (2 cameras: keep the more confident one); None = off
    BALL_FUSION_WEIGHTING: str = "auto"   # "auto" (covariance if the ball rows carry cov_*, else 1/range²) | "cov" | "range" | "confidence" | "mean"
    BALL_SYS_STD_M: float = 0.3       # m    error floor added to the covariance (calibration bias between cameras)
    BALL_SIGMA_BOTH_M: float = 0.5    # m    noise when no covariance is available and >= 2 cameras agree
    BALL_SIGMA_ONE_M: float = 1.0     # m    ... and when only one camera sees the ball
    BALL_AIR_SINGLE_VAR_MULT: float = 4.0  #   variance multiplier: one camera + borrowed height is less certain
    # smoothing (Kalman + RTS)
    BALL_BALLISTIC: bool = True       # v4: gravity fit through airborne stretches, using every camera's ray (single-camera frames too).
                                      #     False = old behaviour (single-camera airborne frames far from a triangulation go to the ground plane)
    BALL_GRAVITY: float = 9.81        # m/s²
    BALL_BALLISTIC_MAX_GAP: int = 50  # frames  at most this many frames without a triangulation are filled on each side of a flight
    BALL_BALLISTIC_CONTEXT: int = 12  # frames  triangulated frames used on each side of the gap (shrunk to 8/5/3/0 until the curve fits)
    BALL_BALLISTIC_MIN_OBS: int = 8   #      camera detections needed for a fit
    BALL_BALLISTIC_MIN_ONE_SIDED: int = 5  # frames  triangulated airborne frames needed to continue a flight from ONE side only
    BALL_BALLISTIC_MAX_MRAD: float = 4.0   # mrad median ray-to-curve angle for a fit to be accepted (≈ 10-20 px); worse = smaller context, else the gap stays as before
    BALL_BALLISTIC_FSCALE_MRAD: float = 2.0  # mrad robust-loss scale (outlier detections count less beyond this)
    BALL_SIGMA_BALLISTIC_M: float = 0.5   # m    measurement noise of a gravity-fit position
    BALL_SMOOTH: bool = True
    BALL_SIGMA_A: float = 25.0        # m/s²  process noise: higher = follows detections more, lower = smoother
    BALL_MAX_GAP_FRAMES: int = 15     # frames  gaps up to this are filled by the motion model, longer gaps stay empty
    # camera synchronisation
    BALL_SYNC_SCAN: bool = True       # print the best frame shift of every camera vs the reference camera
    CAM_SYNC_OFFSETS: Dict[int, int] = field(default_factory=dict)   # v11: frames ADDED to each camera's frame_idx, players AND ball, e.g. {1: 1, 2: 1} (from the diagnostics, section C0)
    FOOT_SHIFT_M: Dict[int, float] = field(default_factory=dict)     # v12: metres per camera, player pitch points moved AWAY from the camera (diagnostics B2). e.g. {1: 0.45, 2: 0.45}
    OFFPITCH_OUT_M: float = 1.0       # v12: a non-referee UID whose DETECTED rows are mostly more than this far outside the lines = staff / subs -> dropped
    OFFPITCH_FRAC: Optional[float] = 0.5  #  ... "mostly" = this fraction of its detected rows. None = off
    GHOST_M: Optional[float] = 1.5    # v12: a gap-filled row within this distance of a DETECTED row of another UID (same frame) = ghost -> dropped. None = off
    BALL_SYNC_OFFSETS: Dict[int, int] = field(default_factory=dict)  # e.g. {3: -2}: frames ADDED to that camera's frame_idx for the ball (the scan prints a suggestion)
    BALL_PASSES: int = 3              # 1 = v8 behaviour; 2+ = re-pick each camera's candidate around the previous pass's track (ball v3)
    BALL_CAND_MIN_CONF: float = 0.05  # candidates confirmed by the track or by another camera are used down to this confidence
    BALL_REF_GATE_M: float = 3.0      # m    candidate within this distance of the previous pass's smoothed ball -> confirmed
    BALL_XCAM_GATE_M: float = 2.0     # m    candidate within this distance of another camera's candidate (same frame) -> confirmed
    BALL_XCAM_RAY_M: Optional[float] = 1.0  # v13: m  ... or whose RAY passes this close to the other camera's ray, in the air (None = off) ...
    BALL_XCAM_RAY_ZMAX: float = 20.0  #      m  ... at a height between BALL_AIR_MIN_M and this, above the pitch
    BALL_STATIC_FRAC: Optional[float] = 0.5   # fixed ball-like objects (penalty spot, spare ball, ad logo): a camera pixel spot with ball boxes in at least
                                      # this fraction of the clip's time windows is dropped; a dead ball (set piece) sits still far shorter. None = off
    BALL_STATIC_CELL_PX: float = 8    # px   size of a pixel spot (neighbouring spots are merged)
    BALL_STATIC_WINDOW_S: float = 10.0    # s    time window; needs >= 3 windows (clip >= 30 s) to be active

    # ═══ Visuals ═══
    ROLE_COLORS: Dict[str, str] = field(default_factory=lambda: {
        "team_a":     "#2563EB",   # Vibrant Blue
        "team_b":     "#EAB308",   # Vibrant Yellow
        "goalkeeper": "#A855F7",   # Purple
        "referee":    "#EF4444",   # Red
        "ball":       "#FFFFFF",   # White
        "unknown":    "#9CA3AF",
    })
    ROLE_MARKERS: Dict[str, str] = field(default_factory=lambda: {
        "team_a":     "o",   # Circle
        "team_b":     "s",   # Square
        "goalkeeper": "D",   # Diamond
        "referee":    "^",   # Triangle
        "ball":       "o",
    })

    # ═══ B1. ball motion candidates (cell 36) ═══
    BALL_BGS: bool = True             # False = v8 ball input (detector only)
    BALL_BGS_VIDEO_DIR: Optional[str] = None   # None -> DATASET_DIR of Part 1 if defined, else searched under SEARCH_DIR (cam1.mp4 …)
    BALL_BGS_CALIB_DIR: Optional[str] = None   # None -> same search for calib3d_cam*.json
    BALL_BGS_VIDEO_NAMES: Dict[int, str] = field(default_factory=lambda: {c: f"cam{c}.mp4" for c in range(1, 7)})
    BALL_BGS_REUSE: bool = True       # reuse OUTPUT_DIR/ball_bgs_candidates.csv when it exists (same frame range)
    BALL_BGS_THREADS: int = 6         # cameras processed at the same time (CPU; OpenCV releases the GIL)
    BALL_BGS_K: int = 2               # frames: blob = differs from frame t-K AND from frame t+K (K frames of delay)
    BALL_BGS_DIFF_THR: float = 18     # grey levels: minimum difference on both sides
    BALL_BGS_POLARITY: str = "bright" # "bright": the blob must be BRIGHTER than the grass at t-K and t+K (white ball; removes player
                                      # shadows, dark boots, the hole the ball leaves). "both": any difference (dark / orange winter ball)
    BALL_BGS_BLUR: int = 3            # px Gaussian blur before the difference (0 = none): removes sensor noise
    BALL_BGS_SIZE_RANGE: Tuple[float, float] = (0.35, 2.2)   # blob equivalent diameter / expected ball diameter at that distance (blur makes it bigger)
    BALL_BGS_MIN_PX: float = 2.0      # px  absolute minimum blob diameter
    BALL_BGS_MAX_ELONG: float = 4.0   # blob length / width (a fast ball is a short streak; a line or a limb is longer)
    BALL_BGS_MAX_BLOBS: int = 400     # blobs per frame above this = lighting change / camera shake -> frame skipped
    BALL_BGS_PLAYER_PAD: float = 0.05 # fraction of the box size added around each player box; blobs inside are dropped
    BALL_BGS_PITCH_MARGIN_M: float = 3.0  # m   blobs whose ground point is further outside the lines are dropped
    BALL_BGS_MAX_SPEED: float = 40.0  # m/s fastest ball (first link of a tracklet)
    BALL_BGS_LINK_PX: float = 4.0     # px  prediction gate of a running tracklet ...
    BALL_BGS_LINK_VFRAC: float = 0.35 #     ... plus this fraction of its speed in px/frame (bounces, curl, deflections)
    BALL_BGS_MAX_MISS: int = 2        # frames a tracklet survives without a blob (ball behind a player)
    BALL_BGS_MIN_LEN: int = 5         # blobs a tracklet needs before it is used (also the confirmation delay)
    BALL_BGS_MIN_SPEED: float = 1.5   # m/s median ground speed of an accepted tracklet (static things never form one anyway)
    BALL_BGS_MAX_JERK_PX: float = 2.0 # px  median |second difference| of the blob centres (a ball moves smoothly)
    BALL_BGS_CONF_LO: float = 0.08    # confidence of a candidate from a just-confirmed tracklet (needs confirmation: < BALL_MIN_CONF)
    BALL_BGS_CONF_HI: float = 0.24    # ... rising to this after BALL_BGS_CONF_LEN more frames (stands alone when >= BALL_MIN_CONF)
    BALL_BGS_CONF_LEN: int = 10
    BALL_BGS_PIX_SIGMA: float = 1.0   # px  centre noise of a blob -> ground covariance (cov_*)
    BALL_BGS_XCAM: bool = True        # two cameras' bgs candidates may confirm each other in the selection passes
    BALL_BGS_COMPARE: bool = True     # section H also runs the ball WITHOUT these candidates and prints what they added


def finalize(cfg: FusionConfig) -> FusionConfig:
    """Paths as Path objects (the notebook used Path); camera-id dict keys as int (YAML may give strings)."""
    cfg.STEP1_TRACKS_DIR = Path(cfg.STEP1_TRACKS_DIR)
    cfg.OUTPUT_DIR = Path(cfg.OUTPUT_DIR)
    if cfg.DATASET_DIR is not None:
        cfg.DATASET_DIR = Path(cfg.DATASET_DIR)
    for k in ("CAM_SYNC_OFFSETS", "FOOT_SHIFT_M", "BALL_SYNC_OFFSETS", "BALL_BGS_VIDEO_NAMES"):
        setattr(cfg, k, {int(c): v for c, v in getattr(cfg, k).items()})
    if cfg.FRAME_OFFSETS is not None:
        cfg.FRAME_OFFSETS = {int(c): v for c, v in cfg.FRAME_OFFSETS.items()}
    return cfg


class FusionContext(StageContext):
    """Step 2 run state: settings (cfg) + what the notebook's cells computed (players, ball_det, fused_df, ball_full, ...)."""
    ABSENT_IF_NONE = frozenset({"DATASET_DIR", "FRAME_OFFSETS"})

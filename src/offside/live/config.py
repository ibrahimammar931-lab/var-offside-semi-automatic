"""Settings of the live offside replay (the notebook's `cfg = SimpleNamespace(...)`, cell 1). The code reads them as `ctx.cfg.NAME`,
exactly as the notebook read `cfg.NAME`. Same names and defaults, except:
  * OUT_DIR: notebook "/kaggle/working/offside" on Kaggle, else "./offside_out" -> "./offside_out" (set it on Kaggle).
  * SEARCH_ROOTS (new): the folders find_file() searched after FUSION_DIR, hard-coded ["/kaggle/input", "/kaggle/working", "."].
  * Camera ids in YAML dict keys / pair lists are turned back into ints / tuples by finalize().
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from ..common.context import StageContext


@dataclass
class LiveConfig:
    # ---- I/O
    FUSION_DIR: Optional[str] = None              # None -> folder holding fused_players.csv under SEARCH_ROOTS (notebook: /kaggle/input/** then /kaggle/working/**, then .)
    VIDEO_DIR: Optional[str] = None               # None -> searched under SEARCH_ROOTS[0] ; only needed to write the event frames
    VIDEO_NAMES: Dict[int, str] = field(default_factory=lambda: {c: f"cam{c}.mp4" for c in range(1, 7)})
    OUT_DIR: str = "./offside_out"                # notebook: "/kaggle/working/offside" on Kaggle, else "./offside_out"
    SEARCH_ROOTS: List[str] = field(default_factory=lambda: ["/kaggle/input", "/kaggle/working", "."])
    FPS: float = 25.0
    PITCH_L: float = 105.0
    PITCH_W: float = 68.0
    # ---- touches (ball velocity change near a player)
    TOUCH_WIN: int = 5                  # frames on each side used for the before / after line fits
    TOUCH_MIN_PTS: int = 3              # measured ball positions needed in each window
    TOUCH_DV: float = 3.0               # m/s: velocity change that counts as a touch ...
    TOUCH_ANGLE_DEG: float = 35.0       # ... or a change of direction of at least this ...
    TOUCH_MIN_SPEED: float = 2.0        # ... while the ball moves at least this fast (before or after)
    TOUCH_R: float = 2.0                # m: the toucher is the nearest player within this distance of the ball
    TOUCH_NMS: int = 6                  # frames: one touch per this window (strongest kept)
    EXACT_TIME_SIGMA: float = 0.02      # s: kick-time uncertainty of a ball-refined kick (about half a frame)
    # ---- attacking direction: +1 = attacks the goal at x = PITCH_L, -1 = attacks x = 0
    ATTACK_DIR: Optional[Dict[str, int]] = None   # live: set it before kick-off, e.g. {"team_a": +1, "team_b": -1}; None = estimated on the warm-up (LIVE_WARMUP_S)
    # ---- offside check (tracking level)
    CLOSE_M: float = 1.0                # m: |margin| below this = too close for tracking -> 3D reconstruction
    BALL_LINE: bool = True              # a player level with or behind the ball is never offside (line = max(second-last defender, ball))
    LINE_DEFENDERS: int = 2             # deepest defenders always sent to 3D (+ every defender within CLOSE_M of the line)
    MAX_FRAME_LOOKUP: int = 2           # frames: a player missing at the kick frame is taken from the nearest frame within this
    # ---- semi-automated controls
    MANUAL_TRIGGERS: List[dict] = field(default_factory=list)   # e.g. [dict(frame=1224), dict(frame=1300, passer=12, receiver=32)] (kick frame + optional uids)
    KICK_OVERRIDE: Dict[str, int] = field(default_factory=dict) # {pass_id: kick_frame}  operator correction of a detected kick frame
    DROP_PASSES: List[str] = field(default_factory=list)        # pass ids to ignore (restart, deflection, wrong touch)
    EXPORT: str = "flagged"             # events written for notebook 4: "close" | "flagged" (close + offside) | "all" (every checked pass)
    # ---- camera pair for the 3D reconstruction
    CAM_PAIR_PREF: List[Tuple[int, int]] = field(default_factory=lambda: [(1, 2), (3, 4), (5, 6)])   # preferred pairs on a tie (cameras facing each other)
    CAM_PAIR_FACING_ONLY: bool = True   # v2.1: 3D pair only among CAM_PAIR_PREF (notebook 4 reconstructs facing pairs only)
    KICK_CAM_NEAR_M: float = 8.0        # v2.1: kick camera = camera that best sees the passer + the players within this of the ball
    SHEET_CAMS: int = 1                 # v2.1: contact sheets for the 1 best kick camera, or 2 = both cameras of its facing pair
    WRITE_FRAMES: bool = True           # cut the pair's frames out of the videos (notebook 4 then needs no video)
    FRAME_HALF: int = 0                 # also write this many frames on each side of the kick frame
    SHEET_HALF: int = 8                 # contact sheet: frames shown before / after each event's kick frame
    # ---- live replay
    LIVE_ACCEL_STD: float = 2.0         # m/s²: short-lag smoother of the player positions (lower = smoother)
    LIVE_MEAS_STD: float = 0.5          # m: position noise when the fusion gives no covariance
    LIVE_MIN_STD: float = 0.15          # m: floor on every measurement's std
    LIVE_HIST_S: float = 2.0            # s of past frames used to estimate a player's state at an instant
    LIVE_WARMUP_S: float = 60.0         # s: attacking direction estimated on this warm-up only (when ATTACK_DIR is not set)
    LIVE_FRAME_BUFFER_S: float = 10.0   # s of video a live system keeps for the 3D step; older kicks are flagged
    COMPARE_OFFLINE: bool = True        # section 4: same passes with offline positions (whole track), to see the cost of live
    # ---- v2: passes from a possession model (works across ball gaps)
    PASS_SOURCE: str = "possession"     # "possession" (v2) | "touch" (v1: two consecutive ball kinks by different players)
    POSS_LAG_S: float = 0.75            # s: fixed lag of the possession decision (who had the ball is known this long after)
    POSS_SIGMA: float = 0.9             # m: spread of the ball around the feet of the player who has it
    POSS_FREE_R: float = 2.2            # m: ball further than this from everyone is more likely in flight than at someone's feet
    POSS_REL_SPEED: float = 3.0         # m/s: ball faster than its holder by more than this is penalised (a pass going past a player is not his)
    POSS_REL_SPEED_SIGMA: float = 3.0
    P_MISS_POSS: float = 0.6            # probability that the ball is NOT detected while held (feet / bodies hide it) ...
    P_MISS_FLIGHT: float = 0.4          # ... / while in flight
    POSS_P_CHANGE: float = 0.03         # per frame: kick or reception
    POSS_P_SWITCH: float = 0.003        # per frame: direct change of holder between two players within POSS_SWITCH_R (tackle, one-touch at close range)
    POSS_SWITCH_R: float = 2.5
    POSS_MIN_FRAMES: int = 3            # frames a possession must last to count (a ball rolling past a player's feet does not)
    POSS_REGAIN: int = 10               # frames: the same player losing and regaining the ball within this is one possession
    POSS_HOLD: int = 10                 # frames a player's last position is kept when his measurement is missing
    KICK_KINK_SEARCH: int = 6           # frames around the end of a possession searched for a measured ball kink (exact kick time)
    KICK_DV_FRAC: float = 0.6           # the kick = earliest ball kink whose velocity change is at least this fraction of the strongest one near it
    KICK_FLIGHT_MIN: int = 3            # measured flight frames used to back-extrapolate the kick when no kink is measured ...
    KICK_FLIGHT_MAX: int = 15
    KICK_BACK_MAX: int = 15             # frames before the end of the possession searched for the kick (a slow pass stays near the passer's feet)
    # ---- v2: restarts without offside (goal kick, corner kick, throw-in); a free kick is flagged but checked
    RESTART_CHECK: bool = True
    RESTART_STILL_S: float = 1.2        # ball still (within RESTART_STILL_M) for this long before the kick = set piece
    RESTART_STILL_M: float = 0.6
    RESTART_OUT_S: float = 4.0          # ball out of play (beyond a line by RESTART_OUT_M) during this long before the kick
    RESTART_OUT_M: float = 0.3
    RESTART_CORNER_R: float = 2.0
    RESTART_TOUCH_M: float = 1.5


def finalize(cfg: LiveConfig) -> LiveConfig:
    cfg.VIDEO_NAMES = {int(k): v for k, v in cfg.VIDEO_NAMES.items()}
    cfg.CAM_PAIR_PREF = [tuple(int(c) for c in p) for p in cfg.CAM_PAIR_PREF]
    return cfg


class LiveContext(StageContext):
    """Live-offside run state: ctx.cfg (settings) + what the cells computed (PLR, BM, POS, PASSES, CHECKS, EVENTS, ...)."""

"""Command-line entry point:  offside <command> [--config FILE.yaml] [--set KEY=VALUE ...] [--show]

  calibrate-2d   notebook 03: homographies from clicked pitch markings         -> calib2d.OUT_DIR
  calibrate-3d   notebook 04: shared lens + 6 poses from calibrate-2d's folder  -> calib3d.OUT_DIR (calib3d_cam*.json)
  calibrate      both (calibrate-3d reads calibrate-2d's OUT_DIR)
  track          fusion notebook, Part 1 (Step 1): detect, track, classify     -> tracking.OUTPUT_DIR (tracks/, videos/)
  fuse           fusion notebook, Part 2 (Step 2): multi-camera fusion          -> fusion.OUTPUT_DIR (fused_*.csv)
  track-fuse     both, as the notebook runs them (fuse reads track's tracks/ folder, videos and FRAME_OFFSETS)
  detect         offside notebook: passes from the ball, offside checks, events  -> live.OUT_DIR (offside_events.json)
  recon3d        3D notebook: skeletons, body meshes, offside wall, decision, clip -> recon3d.OUT_DIR
  run-all        track -> fuse -> detect -> recon3d, each reading the previous output (calibration too with --calibrate)

A YAML file holds one section per stage (calib2d:, calib3d:, tracking:, fusion:, ...); every command reads its own section(s).
`--set KEY=VALUE` changes one setting (VALUE is YAML); with several stages, `--set SECTION.KEY=VALUE` (a plain KEY goes to every
stage that has it).
"""
from __future__ import annotations

import argparse
import dataclasses
import sys

from .common import plotting
from .common.config import load_config, parse_overrides


def _split_overrides(items, sections):
    raw = parse_overrides(items)
    out = {s: {} for s in sections}
    for k, v in raw.items():
        if "." in k and k.split(".", 1)[0] in sections:
            s, key = k.split(".", 1); out[s][key] = v
        else:
            for s in sections:
                out[s][k] = v
    return out


_KNOWN = {}          # section -> setting names, filled by _cfg (used to reject a --set key that no stage of the command has)


def _cfg(cls, args, section, overrides):
    """config of one stage: defaults <- YAML section <- --set (a plain KEY only applies where the stage has that setting)"""
    names = {f.name for f in dataclasses.fields(cls)}
    _KNOWN[section] = names
    ov = {k: v for k, v in overrides.get(section, {}).items() if k in names or len(overrides) == 1}
    return load_config(cls, args.config, ov, section=section if args.config else None)


def _check_overrides(args):
    """a --set key that none of the command's stages has is an error (a typo must not be ignored)"""
    raw = parse_overrides(args.set)
    for k in raw:
        sec, key = (k.split(".", 1) if "." in k and k.split(".", 1)[0] in _KNOWN else (None, k))
        if (sec is None and not any(key in n for n in _KNOWN.values())) or (sec is not None and key not in _KNOWN[sec]):
            raise SystemExit(f"--set {k}: no such setting in {sorted(_KNOWN) if sec is None else sec}")


def _calib2d(args, ov):
    from .calibration.calib2d.config import CFG
    return _cfg(CFG, args, "calib2d", ov)


def _calib3d(args, ov):
    from .calibration.calib3d.config import CFG
    return _cfg(CFG, args, "calib3d", ov)


def _tracking(args, ov):
    from .tracking.config import TrackingConfig
    return _cfg(TrackingConfig, args, "tracking", ov)


def _fusion(args, ov):
    from .fusion.config import FusionConfig
    return _cfg(FusionConfig, args, "fusion", ov)


def _live(args, ov):
    from .live.config import LiveConfig
    return _cfg(LiveConfig, args, "live", ov)


def _recon3d(args, ov):
    from .recon3d.config import Recon3DConfig
    return _cfg(Recon3DConfig, args, "recon3d", ov)


def cmd_calibrate_2d(args):
    from .calibration.calib2d.run import run
    return run(_calib2d(args, _split_overrides(args.set, ["calib2d"])))


def cmd_calibrate_3d(args):
    from .calibration.calib3d.run import run
    return run(_calib3d(args, _split_overrides(args.set, ["calib3d"])))


def cmd_calibrate(args):
    from .calibration.calib2d.run import run as run2
    from .calibration.calib3d.run import run as run3
    ov = _split_overrides(args.set, ["calib2d", "calib3d"])
    c2, c3 = _calib2d(args, ov), _calib3d(args, ov); _check_overrides(args)
    c3.IN_DIR = c2.OUT_DIR                     # the chain: notebook 04 reads notebook 03's output folder
    run2(c2)
    return run3(c3)


def cmd_track(args):
    from .tracking.run import run
    return run(_tracking(args, _split_overrides(args.set, ["tracking"])))


def cmd_fuse(args):
    from .fusion.run import run
    return run(_fusion(args, _split_overrides(args.set, ["fusion"])))


def link_track_to_fuse(t_ctx, f_cfg):
    """What Part 2 took from Part 1's globals when both ran in one kernel: STEP1_TRACKS_DIR (hand-over cell),
    DATASET_DIR (B1 video / calibration search) and FRAME_OFFSETS (section J check)."""
    f_cfg.STEP1_TRACKS_DIR = t_ctx.STEP1_TRACKS_DIR
    f_cfg.DATASET_DIR = t_ctx.DATASET_DIR
    f_cfg.FRAME_OFFSETS = dict(t_ctx.FRAME_OFFSETS)
    return f_cfg


def cmd_track_fuse(args):
    from .fusion.run import run as run_f
    from .tracking.run import run as run_t
    ov = _split_overrides(args.set, ["tracking", "fusion"])
    t_cfg, f_cfg = _tracking(args, ov), _fusion(args, ov); _check_overrides(args)
    t_ctx = run_t(t_cfg)
    return run_f(link_track_to_fuse(t_ctx, f_cfg))


def cmd_detect(args):
    from .live.run import run
    return run(_live(args, _split_overrides(args.set, ["live"])))


def cmd_recon3d(args):
    from .recon3d.run import run
    return run(_recon3d(args, _split_overrides(args.set, ["recon3d"])))


def link_fuse_to_detect(f_cfg, l_cfg):
    """the offside notebook read the fusion notebook's output folder"""
    l_cfg.FUSION_DIR = str(f_cfg.OUTPUT_DIR)
    return l_cfg


def link_detect_to_recon3d(f_cfg, l_cfg, r_cfg):
    """the 3D notebook read the offside notebook's events (and frames) and the fusion notebook's fused_members / fused_players"""
    from pathlib import Path
    r_cfg.OFFSIDE_EVENTS = str(Path(l_cfg.OUT_DIR) / "offside_events.json")
    r_cfg.MEMBERS_FILE = str(Path(f_cfg.OUTPUT_DIR) / "fused_members.csv")
    r_cfg.TRACKS_FILE = str(Path(f_cfg.OUTPUT_DIR) / "fused_players.csv")
    return r_cfg


def cmd_run_all(args):
    """the whole chain; calibration only with --calibrate (the calib3d folder is an input otherwise)"""
    from .fusion.run import run as run_f
    from .live.run import run as run_l
    from .recon3d.run import run as run_r
    from .tracking.run import run as run_t
    secs = ["tracking", "fusion", "live", "recon3d"] + (["calib2d", "calib3d"] if args.calibrate else [])
    ov = _split_overrides(args.set, secs)
    t_cfg, f_cfg, l_cfg, r_cfg = _tracking(args, ov), _fusion(args, ov), _live(args, ov), _recon3d(args, ov)
    if args.calibrate:
        from .calibration.calib2d.run import run as run2
        from .calibration.calib3d.run import run as run3
        c2, c3 = _calib2d(args, ov), _calib3d(args, ov); c3.IN_DIR = c2.OUT_DIR
    _check_overrides(args)
    if args.calibrate:
        run2(c2); run3(c3)
    t_ctx = run_t(t_cfg)
    f_ctx = run_f(link_track_to_fuse(t_ctx, f_cfg))
    run_l(link_fuse_to_detect(f_ctx.cfg, l_cfg))
    return run_r(link_detect_to_recon3d(f_ctx.cfg, l_cfg, r_cfg))


COMMANDS = {
    "calibrate-2d": (cmd_calibrate_2d, "notebook 03: 2D calibration (homographies)"),
    "calibrate-3d": (cmd_calibrate_3d, "notebook 04: 3D calibration (calib3d_cam*.json)"),
    "calibrate": (cmd_calibrate, "notebooks 03 + 04"),
    "track": (cmd_track, "Step 1: detect, track, classify (GPU recommended)"),
    "fuse": (cmd_fuse, "Step 2: multi-camera fusion (CPU)"),
    "track-fuse": (cmd_track_fuse, "Step 1 + Step 2, as the notebook runs them"),
    "detect": (cmd_detect, "live offside detection on the fusion output (CPU)"),
    "recon3d": (cmd_recon3d, "3D measurement and decision of one event (GPU recommended)"),
    "run-all": (cmd_run_all, "track -> fuse -> detect -> recon3d (+ calibration with --calibrate)"),
}


def build_parser():
    p = argparse.ArgumentParser(prog="offside", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    for name, (fn, help_) in COMMANDS.items():
        s = sub.add_parser(name, help=help_)
        s.add_argument("--config", help="YAML file with the settings (one section per stage)")
        s.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override one setting (repeatable)")
        s.add_argument("--show", action="store_true", help="display the figures (plt.show) instead of only saving those the notebook saves")
        if name == "run-all":
            s.add_argument("--calibrate", action="store_true", help="also run calibrate-2d and calibrate-3d first (interactive)")
        s.set_defaults(func=fn)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.show:
        plotting.set_show(True)
    else:
        plotting.use_headless_backend()
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())

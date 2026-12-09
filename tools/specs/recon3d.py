"""3d-reconstruction.ipynb -> offside.recon3d"""
SPEC = dict(
    notebook="notebooks/3d-reconstruction.ipynb",
    out_dir="src/offside/recon3d",
    common_import="..common",
    draft_dir="tools/specs/drafts",
    cells={
        2: ("event", "load_event"),                      # 0. config (cfg -> config.py) + event / manual mode + camera pair setup
        4: ("setup", "setup"),                           # 1. setup (imports, devices, helpers)
        6: ("calib", "load_pair_calibrations"),          # 2. calibrations of the camera pair
        7: ("calib", "verify_calibrations"),
        9: ("pitch", "pitch_overlay"),                   # 3. pitch model, overlay
        11: ("detect", "detect_target"),                 # 4. the target: detection
        13: ("pose2d", "pose_target"),                   # 5. 2D pose (ViTPose / YOLO)
        15: ("triangulate", "triangulate_target"),       # 6. triangulation
        17: ("skeleton", "fit_target"),                  # 7. constrained skeleton fit
        19: ("uncertainty", "target_uncertainty"),       # 8. Monte-Carlo uncertainty
        21: ("disagree", "target_disagreement"),         # 9. cameras that disagree -> one camera
        23: ("mesh", None),                              # 10. mesh helpers
        24: ("mesh", "init_mesh_constants"),
        25: ("mesh", None),
        27: ("players", "init_player_constants"),        # 11. all players of the frame pair
        28: ("players", "detect_and_match_players"),
        29: ("players", "reconstruct_players"),
        30: ("players", "player_mannequins"),
        31: ("players", "player_checks_and_export"),
        33: ("kick_helpers", "init_kick_helpers"),       # 12. kick-instant helpers (events, decision)
        34: ("multiview", "init_multiview"),             # 12. RTMW whole-body pose, bone models, multi-frame fit
        36: ("kick_instant", "kick_instant"),            # 13. event players over several frames, toes / heels
        38: ("natural", "init_natural"),                 # 14. (helpers of the natural mannequin)
        39: ("multihmr", "body_meshes"),                 # 14. Multi-HMR 2 body meshes
        41: ("kits", "team_kits"),                       # 14b. team kits
        43: ("tube", "tube_mannequins"),                 # 15. tube mannequin for players without a body mesh
        45: ("wall", "offside_wall"),                    # 16. offside wall and decision
        47: ("broadcast", "broadcast"),                  # 17. broadcast clip
    },
    config_cells=[2],
    config_exclude=["EVENT", "EVENT_DIR", "EVENT_FPS", "CAM_A", "CAM_B", "NA", "NB", "GOAL_RIGHT", "GOAL_WORD", "VIEW_X",
                    "GOAL_IN_VIEW", "RUN_GK", "RUN_OFFSIDE", "EVENT_VF", "_dd", "_gk_found", "_vx", "_ep", "_doc", "_evs",
                    "_vf", "_c", "_fr", "_f", "_role", "_t"],
    force_need=["_find"],                                  # reads the search-folder settings (text_replace below)
    text_replace=[
        ("plt.show()", "show()"),
        # Kaggle / uploads search folders -> settings KAGGLE_INPUT, KAGGLE_WORKING, UPLOADS_DIR (same defaults)
        ("f'/kaggle/input/", "f'{ctx.cfg.KAGGLE_INPUT}/"),
        ("'/kaggle/input/**/", "f'{ctx.cfg.KAGGLE_INPUT}/**/"),
        ("f'/mnt/user-data/uploads/", "f'{ctx.cfg.UPLOADS_DIR}/"),
        ("'/mnt/user-data/uploads/**/", "f'{ctx.cfg.UPLOADS_DIR}/**/"),
        ("'/kaggle/input'", "ctx.cfg.KAGGLE_INPUT"),
        ('"/kaggle/input"', "ctx.cfg.KAGGLE_INPUT"),
        ("'/kaggle/working'", "ctx.cfg.KAGGLE_WORKING"),
        ("'/mnt/user-data/uploads'", "ctx.cfg.UPLOADS_DIR"),
    ],
    expected_diffs=["_find_events", "_find_video", "build_manual_event", "find_dataset_dir", "_view_x", "setup", "find_events_file",
                    "load_cam", "event_image", "get_rtmw", "_find", "FrameSource", "mhmr_setup", "scene_mesh", "broadcast", "BoneModel", "init_multiview"],
    post_edits=[
        # inside a class method the context is self.ctx
        ("multiview", "[self.ctx.cfg.VIDEO_DIR, self.ctx.cfg.DATASET_DIR, ctx.cfg.KAGGLE_INPUT, '.']",
                      "[self.ctx.cfg.VIDEO_DIR, self.ctx.cfg.DATASET_DIR, self.ctx.cfg.KAGGLE_INPUT, '.']"),
        # BoneModel needs ctx (its methods read settings): the classmethod that builds one passes it on
        ("multiview", "    def from_json(cls, d):\n        o = cls(); ", "    def from_json(cls, ctx, d):\n        o = cls(ctx); "),
        ("multiview", "BoneModel.from_json(d)", "BoneModel.from_json(ctx, d)"),
        # runtime installs -> requirements-gpu.txt / scripts/setup_multihmr2.sh (a clear error instead of pip / git)
        ("setup", "        print('pip install', need)\n        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', *need])",
                  "        raise ImportError(f'missing packages {need}: pip install -r requirements.txt -r requirements-gpu.txt (the notebook pip-installed them here)')"),
        ("multiview", "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'rtmlib', 'onnxruntime-gpu' if gpu else 'onnxruntime'])",
                      "raise ImportError('rtmlib is not installed: pip install -r requirements-gpu.txt (rtmlib + onnxruntime-gpu or onnxruntime; the notebook pip-installed them here)')"),
        ("multihmr", "if not repo.exists(): subprocess.check_call(['git', 'clone', '-q', 'https://github.com/naver/multi-hmr2.git', str(repo)])",
                     "if not repo.exists(): raise FileNotFoundError(f'Multi-HMR 2 not found at {repo}: run scripts/setup_multihmr2.sh {repo} (the notebook cloned https://github.com/naver/multi-hmr2.git here)')"),
        ("multihmr", "except ImportError: subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-e', str(repo)])",
                     "except ImportError: raise ImportError(f'multihmr2 is not installed: run scripts/setup_multihmr2.sh {repo} (the notebook ran pip install -e on it here)')"),
        ("wall", "import subprocess, sys; subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'fast-simplification']); import fast_simplification",
                 "raise ImportError('fast-simplification is not installed: pip install -r requirements-gpu.txt (the notebook pip-installed it here)')"),
        # IPython display -> common.plotting (display only in a notebook; the mp4 is written either way)
        ("broadcast", "            from IPython.display import Video, display\n            ctx.display(Video(str(_out), embed=True, width=960))",
                      "            from ..common.plotting import show_video; show_video(str(_out), embed=True, width=960)"),
    ],
    extra_imports={"show": "from ..common.plotting import show"},
    titles={
        "event": "3D stage, section 0: the event (offside_events.json or manual mode), the camera pair and its frames, which goal is in view.",
        "setup": "3D stage, section 1: setup (seeds, devices, figure / check helpers).",
        "calib": "3D stage, section 2: Calib3D (own projection with lens distortion, rays, ground hits) and its verification.",
        "pitch": "3D stage, section 3: pitch model and calibration overlay.",
        "detect": "3D stage, section 4: person detection, the target person (second-last defender / receiver / keeper).",
        "pose2d": "3D stage, section 5: 2D pose (ViTPose++ or YOLO-pose) on an upscaled crop, flip / box-jitter TTA.",
        "triangulate": "3D stage, section 6: triangulation per joint, left / right swap fix.",
        "skeleton": "3D stage, section 7: constrained skeleton fit (reprojection, bones, hinge, ground, height).",
        "uncertainty": "3D stage, section 8: Monte-Carlo uncertainty.",
        "disagree": "3D stage, section 9: cameras that disagree -> one-camera fit; kit colours from the boxes.",
        "mesh": "3D stage, section 10: tube mannequin, mesh rendering and export helpers.",
        "players": "3D stage, section 11: every player of the frame pair (detection, matching, measured skeleton X_ref, players_3d.json).",
        "kick_helpers": "3D stage, section 12: kick-instant helpers (events file, cameras, legal parts, decision, VAR picture).",
        "multiview": "3D stage, section 12: RTMW whole-body pose, N-view triangulation, per-player bone models, multi-frame fit, v9 decision.",
        "kick_instant": "3D stage, section 13: the event's key players over kick +- 4 frames, toes / heels, skeleton at the exact kick instant.",
        "natural": "3D stage, section 14 (helpers): natural mannequin from one camera.",
        "multihmr": "3D stage, section 14: Multi-HMR 2 body meshes (appearance only), placed on the measured skeleton.",
        "kits": "3D stage, section 14b: team kits painted per body part.",
        "tube": "3D stage, section 15: tube mannequin for players without a body mesh.",
        "wall": "3D stage, section 16: offside wall at the second-last defender, decision, 3D scene, camera frames, JSON.",
        "broadcast": "3D stage, section 17: broadcast clip (real camera -> 3D at the same viewpoint -> flight to the offside line).",
    },
)

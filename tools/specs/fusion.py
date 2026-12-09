"""detection-tracking-fusion2d.ipynb, PART 2 (Step 2: multi-camera fusion) -> offside.fusion"""
SPEC = dict(
    notebook="notebooks/detection-tracking-fusion2d.ipynb",
    out_dir="src/offside/fusion",
    common_import="..common",
    draft_dir="tools/specs/drafts",
    cells={
        28: ("load", "print_imports_ok"),
        30: ("load", "find_inputs"),                    # configuration (settings -> config.py) + input search
        32: ("load", "load_data"),                      # A
        34: ("load", "sync_and_filter"),                # B
        36: ("ball_bgs", "ball_motion_candidates"),     # B1 (BALL_BGS_* settings -> config.py)
        38: ("embeddings", "appearance_per_detection"), # B2
        40: ("covariance", "measurement_covariance"),   # B3
        42: ("team_align", "camera_track_roles"),       # C1, C2
        43: ("team_align", "appearance_team_check"),    # C3
        45: ("fuse_frame", "select_fusion"),            # D
        47: ("tracker", "temporal_tracking"),           # E
        49: ("stitch_roles", "stitch_and_roles"),       # F
        51: ("reid_report", "reid_self_consistency"),   # F4
        53: ("ball", "ball_core_setup"),                # H (definitions)
        54: ("ball", "run_ball"),                       # H run
        55: ("ball", "ball_quality_report"),            # H report
        56: ("ball", "ball_fallback"),                  # H fallback (old path)
        58: ("smoothing", "smooth_players"),            # I
        60: ("export", "save_outputs"),                 # J
        62: ("viz", "pitch_layout"),                    # K
        64: ("viz", "frame_snapshot"),
        66: ("viz", "animation"),                       # L
        67: ("viz", "show_animation"),
        69: ("summary", "print_summary"),
    },
    config_cells=[30, 36],
    config_exclude=["INPUT_ROOT", "TRACK_CSV_PATHS", "BALL_3D_PATH", "BALL_BGS_DONE"],
    force_shared=["BALL_BGS_DONE"],                        # read in cell 54 through globals().get("BALL_BGS_DONE")
    extra_config_names=["DATASET_DIR", "FRAME_OFFSETS"],   # Part 1 globals that Part 2 reads through globals()
    text_replace=[("plt.show()", "show()")],
    expected_diffs=["_bgs_find", "show_animation"],
    post_edits=[
        # Kaggle search root -> setting SEARCH_DIR (default "/kaggle/input": same search on Kaggle)
        ("ball_bgs", '[ctx.globals().get("DATASET_DIR"), "/kaggle/input", "."]', '[ctx.globals().get("DATASET_DIR"), ctx.SEARCH_DIR, "."]'),
        # IPython display -> common.plotting helpers (display only in a notebook; the files are written either way)
        ("viz", "from IPython.display import HTML\nfrom IPython.display import Video\nfrom IPython.display import display\n",
                "from ..common.plotting import show_html, show_video\n"),
        ("viz", "display(Video(str(ctx.mp4_path), embed=True, width=900))", "show_video(str(ctx.mp4_path), embed=True, width=900)"),
        ("viz", """display(HTML(f'<img src="{gif_path}" width="900">'))""", """show_html(f'<img src="{gif_path}" width="900">')"""),
    ],
    extra_imports={"show": "from ..common.plotting import show"},
    titles={
        "load": "Step 2 inputs: Step 1 track CSVs, ball_3d.csv, ReID embeddings; camera sync, foot shift, quality / pitch filter (sections A, B).",
        "ball_bgs": "Step 2 ball motion candidates by background subtraction on the fixed cameras (section B1, v13).",
        "embeddings": "Step 2 appearance embedding per detection (section B2).",
        "covariance": "Step 2 measurement covariance per detection, auto-calibrated from cross-camera pairs (section B3).",
        "team_align": "Step 2 per-camera role smoothing, team-label alignment, appearance check / track split (sections C1-C3).",
        "fuse_frame": "Step 2 intra-frame multi-camera fusion, Euclidean (v6) or covariance-weighted (v7) (section D).",
        "tracker": "Step 2 temporal tracking: Kalman filter + Mahalanobis gating, link memory, birth suppression (section E).",
        "stitch_roles": "Step 2 stitching, duplicate merges, role limits / position roles, gap filling (section F).",
        "reid_report": "Step 2 ReID self-consistency report (section F4).",
        "ball": "Step 2 ball trajectory: multi-camera 3D fusion, ballistic fill, Kalman + RTS, candidate selection passes (section H).",
        "smoothing": "Step 2 player trajectory smoothing: per-UID Kalman + RTS (section I).",
        "export": "Step 2 outputs: fused_players.csv, fused_ball.csv, fused_all.csv, fused_members.csv (section J).",
        "viz": "Step 2 pictures: pitch layout, snapshot, 2D match animation (sections K, L).",
        "summary": "Step 2 summary.",
    },
)

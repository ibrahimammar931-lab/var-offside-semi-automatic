"""pass-frames.ipynb -> offside.live"""
SPEC = dict(
    notebook="notebooks/pass-frames.ipynb",
    out_dir="src/offside/live",
    common_import="..common",
    draft_dir="tools/specs/drafts",
    cells={
        1: ("data", "find_inputs"),                 # CONFIG (cfg -> config.py: LiveConfig) + input search
        3: ("data", "load_fusion_output"),          # 1. load the fusion output
        5: ("player_state", "init_attack"),         # 2. short-lag smoother, attacking direction
        7: ("touches", "init_touches"),             # 3. ball kinks, offside check of one pass
        8: ("possession", "init_possession"),       # 3a. possession model, kick instant, restarts
        9: ("replay", "replay"),                    # 3. live replay loop, operator triggers / corrections
        10: ("replay", "possession_timeline"),
        12: ("compare", "compare_offline"),         # 4. live vs offline
        14: ("events", "write_events"),             # 5. events for the 3D notebook
        16: ("figures", "event_pictures"),          # 6. picture of every event
        18: ("figures", "contact_sheets"),          # 7. contact sheets
    },
    config_cells=[1],
    config_exclude=["TEAMS", "_fp"],
    force_need=["find_file"],                 # reads the setting SEARCH_ROOTS (post_edits)
    force_local=["p"],                        # cell 9: assigned in both branches of if/else before use
    text_replace=[("plt.show()", "show()")],
    extra_imports={"show": "from ..common.plotting import show"},
    expected_diffs=["find_file", "find_video"],
    post_edits=[
        # Kaggle search roots -> setting SEARCH_ROOTS (default ["/kaggle/input", "/kaggle/working", "."]: same search on Kaggle)
        ("data", 'roots = ([prefer] if prefer else []) + ["/kaggle/input", "/kaggle/working", "."]',
                 'roots = ([prefer] if prefer else []) + list(ctx.cfg.SEARCH_ROOTS)'),
        ("data", 'return find_file(ctx, name, "/kaggle/input")',
                 'return find_file(ctx, name, ctx.cfg.SEARCH_ROOTS[0] if ctx.cfg.SEARCH_ROOTS else None)'),
    ],
    titles={
        "data": "Live offside: inputs (fusion output, videos) and the per-frame measurements a live system has (sections 0-1).",
        "player_state": "Live offside: player state at any instant from frames up to 'now' (short-lag Kalman + RTS), attacking direction (section 2).",
        "touches": "Live offside: ball kinks (touches) and the offside check of one pass (section 3).",
        "possession": "Live offside: fixed-lag possession model, kick instant of a pass, restarts without offside (section 3a).",
        "replay": "Live offside: frame-by-frame replay, operator triggers / kick corrections, possession timeline (section 3).",
        "compare": "Live offside: live decision vs the offline answer (section 4).",
        "events": "Live offside: events for the 3D stage -> offside_events.json, offside_checks.csv, event frames (section 5).",
        "figures": "Live offside: picture of every event, kick contact sheets (sections 6-7).",
    },
)

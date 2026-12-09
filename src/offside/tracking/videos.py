"""Step 1 annotated videos and 6-camera grid (STEP 17-18).
Source: detection-tracking-fusion2d.ipynb cell(s) 23, 24.
"""
from tqdm.auto import tqdm
import cv2
import numpy as np
import os
import supervision as sv
from .setup import frame_range


def annotated_videos(ctx):
    """Notebook cell 23."""
    # ╔══════════════════════════════════════════════════════════════════╗
    # ║  STEP 17  ·  GENERATE ANNOTATED VIDEOS                           ║
    # ╚══════════════════════════════════════════════════════════════════╝
    if not ctx.STEP1_VIDEOS:
        print('STEP1_VIDEOS = False -> skipped')
    else:

        print("\n── Generating annotated videos ──\n")

        # Build colour palette for supervision annotators
        #   class_id mapping: team_a=0, team_b=1, goalkeeper=2, referee=3, ball=4, unknown=5
        ROLE_TO_CID = {"team_a": 0, "team_b": 1, "goalkeeper": 2,
                       "referee": 3, "ball": 4, "unknown": 5}
        hex_list = [ctx.ROLE_HEX[r] for r in ["team_a","team_b","goalkeeper","referee","ball","unknown"]]
        palette  = sv.ColorPalette.from_hex(hex_list)

        COLOR_LOOKUP = getattr(sv.ColorLookup, "CLASS", None) or getattr(sv.ColorLookup, "CLASS_ID")   # name differs between supervision versions
        box_ann   = sv.BoxAnnotator(color=palette, color_lookup=COLOR_LOOKUP, thickness=2)
        label_ann = sv.LabelAnnotator(color=palette, color_lookup=COLOR_LOOKUP,
                                       text_scale=0.5, text_thickness=1, text_padding=4)
        trace_ann = sv.TraceAnnotator(color=palette, color_lookup=COLOR_LOOKUP,
                                       trace_length=45, thickness=2)

        for cid, df in sorted(ctx.all_dfs.items()):
            vpath = ctx.DATASET_DIR / ctx.VIDEO_NAMES[cid]
            opath = ctx.OUTPUT_DIR / "videos" / f"cam{cid}_annotated.mp4"
            cap   = cv2.VideoCapture(str(vpath))
            fps   = cap.get(cv2.CAP_PROP_FPS)
            W     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            H     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            fc    = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(opath), fourcc, fps, (W, H))

            # pre-index detections by frame
            grouped = df.groupby("frame_idx")

            a_start, a_stop = frame_range(ctx, fc)
            if a_start > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, a_start)
            for fidx in tqdm(range(a_start, a_stop), desc=f"cam{cid} annotate", unit="f"):
                ret, frame = cap.read()
                if not ret:
                    break

                if fidx in grouped.groups:
                    fdf = grouped.get_group(fidx)
                    if "ball_rank" in fdf.columns:                 # ball v3: several candidates per frame, draw only the best
                        fdf = fdf[(fdf["role"] != "ball") | (fdf["ball_rank"].fillna(0) <= ctx.BALL_DRAW_MAX_RANK)]
                    if len(fdf) == 0:
                        writer.write(frame)
                        continue
                    xyxy = fdf[["x1","y1","x2","y2"]].values.astype(np.float32)
                    confs = fdf["confidence"].values.astype(np.float32)
                    cids_arr  = np.array([ROLE_TO_CID.get(r, 5) for r in fdf["role"]], dtype=int)
                    tids_arr  = fdf["track_id"].values.astype(int)

                    dets = sv.Detections(
                        xyxy=xyxy,
                        confidence=confs,
                        class_id=cids_arr,
                        tracker_id=tids_arr,
                    )

                    labels = []
                    for _, row in fdf.iterrows():
                        r = row["role"]
                        t = int(row["track_id"])
                        short = {"team_a":"A","team_b":"B","goalkeeper":"GK",
                                 "referee":"REF","ball":"BALL","unknown":"?","off_pitch":"OFF"}
                        labels.append(f"BALL {row['confidence']:.2f}" if r == "ball" else f"{short.get(r,r)} #{t}")

                    frame = trace_ann.annotate(frame, dets)
                    frame = box_ann.annotate(frame, dets)
                    frame = label_ann.annotate(frame, dets, labels=labels)

                writer.write(frame)

            writer.release()
            cap.release()
            sz = os.path.getsize(opath) / (1024*1024)
            print(f"  ✓ {opath.name}  ({sz:.0f} MB)")

        print("\n  ✓ All annotated videos generated")


def grid_video(ctx):
    """Notebook cell 24."""
    # ╔══════════════════════════════════════════════════════════════════╗
    # ║  STEP 18  ·  GENERATE 2×3 GRID VIEW (ALL 6 CAMERAS)              ║
    # ╚══════════════════════════════════════════════════════════════════╝
    if not ctx.STEP1_VIDEOS:
        print('STEP1_VIDEOS = False -> skipped')
    else:

        print("\n── Generating 6-camera grid view ──\n")

        GRID_COLS = 3
        GRID_ROWS = 2
        CELL_W    = 480     # width of each cell in the grid
        # Compute cell height from first camera's aspect ratio
        first_meta = list(ctx.cam_meta.values())[0]
        aspect     = first_meta["height"] / first_meta["width"]
        CELL_H     = int(CELL_W * aspect)
        GRID_W     = GRID_COLS * CELL_W
        GRID_H     = GRID_ROWS * CELL_H

        # Open all annotated videos
        ann_paths = {cid: ctx.OUTPUT_DIR / "videos" / f"cam{cid}_annotated.mp4"
                     for cid in sorted(ctx.all_cam.keys())}
        caps = {cid: cv2.VideoCapture(str(p)) for cid, p in ann_paths.items() if p.exists()}

        if len(caps) == 6:
            fps = list(ctx.cam_meta.values())[0]["fps"]
            fc  = min(int(c.get(cv2.CAP_PROP_FRAME_COUNT)) for c in caps.values())
            out_path = ctx.OUTPUT_DIR / "videos" / "grid_6cam.mp4"
            writer   = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                       fps, (GRID_W, GRID_H))

            cam_order = sorted(caps.keys())   # 1,2,3,4,5,6
            for fidx in tqdm(range(fc), desc="grid", unit="f"):
                grid = np.zeros((GRID_H, GRID_W, 3), dtype=np.uint8)
                for idx, cid in enumerate(cam_order):
                    ret, frame = caps[cid].read()
                    if not ret:
                        break
                    cell = cv2.resize(frame, (CELL_W, CELL_H))
                    r, c = divmod(idx, GRID_COLS)
                    y0, x0 = r * CELL_H, c * CELL_W
                    grid[y0:y0+CELL_H, x0:x0+CELL_W] = cell
                    # camera label
                    cv2.putText(grid, f"CAM {cid}", (x0+8, y0+28),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
                writer.write(grid)

            writer.release()
            for c in caps.values():
                c.release()
            sz = os.path.getsize(out_path) / (1024*1024)
            print(f"  ✓ {out_path.name}  ({sz:.0f} MB)  |  {GRID_W}×{GRID_H} @{fps:.0f}fps")
        else:
            print(f"  ⚠  Only {len(caps)} annotated videos found, skipping grid view")
            for c in caps.values():
                c.release()

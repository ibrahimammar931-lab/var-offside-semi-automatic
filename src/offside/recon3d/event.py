"""3D stage, section 0: the event (offside_events.json or manual mode), the camera pair and its frames, which goal is in view.
Source: 3d-reconstruction.ipynb cell(s) 2.
"""
from pathlib import Path
from types import SimpleNamespace
import glob
import json
import numpy as np
import os


def _find_events(ctx):
    if ctx.cfg.OFFSIDE_EVENTS: return Path(ctx.cfg.OFFSIDE_EVENTS) if Path(ctx.cfg.OFFSIDE_EVENTS).exists() else None
    h = (sorted(glob.glob(f'{ctx.cfg.KAGGLE_INPUT}/**/offside_events*.json', recursive=True)) + sorted(glob.glob(f'{ctx.cfg.UPLOADS_DIR}/**/offside_events*.json', recursive=True))
         + sorted(glob.glob('./offside_events*.json')))
    return Path(h[0]) if h else None


def _find_video(ctx, cam):
    for r in (ctx.cfg.VIDEO_DIR, ctx.cfg.DATASET_DIR, ctx.cfg.KAGGLE_INPUT, '.'):
        if r and Path(r).is_dir():
            h = sorted(glob.glob(f'{r}/**/cam{cam}.mp4', recursive=True))
            if h: return Path(h[0])
    return None


def _extract_frame(ctx, cam, vf):
    """the event frame of a camera from its video (when the offside notebook did not write it as a JPG)"""
    import cv2
    v = _find_video(ctx, cam)
    if v is None: raise FileNotFoundError(f'event mode: no frame file for cam{cam} and cam{cam}.mp4 not found (attach the videos or the offside notebook output)')
    cap = cv2.VideoCapture(str(v)); cap.set(cv2.CAP_PROP_POS_FRAMES, int(vf)); ok, im = cap.read(); cap.release()
    if not ok: raise RuntimeError(f'could not read frame {vf} of {v}')
    p = Path(ctx.cfg.OUT_DIR).resolve() / 'event_frames' / f'cam{cam}_frame_{int(vf):06d}.jpg'; p.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(p), im, [cv2.IMWRITE_JPEG_QUALITY, 97]); return p


# ---- v24 manual mode: an "event" built from any frame of the tracking (no real pass needed)
def _kit_of_box(ctx, im, box):
    """kit name (TEAM_KITS) of the person in a box: shirt band 20-45 % and shorts band 45-60 % of the box, grass removed, nearest kit in Lab"""
    import cv2
    x0, y0, x1, y1 = [float(v) for v in box]; w, h = x1 - x0, y1 - y0
    X0, Y0, X1, Y1 = int(max(0, x0 - 0.3*w)), int(max(0, y0 - 0.15*h)), int(min(im.shape[1], x1 + 0.3*w)), int(min(im.shape[0], y1 + 0.15*h))
    roi = im[Y0:Y1, X0:X1]
    if roi.size == 0 or h < 12: return None, np.inf
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32); ring = np.r_[lab[:2].reshape(-1, 3), lab[-2:].reshape(-1, 3), lab[:, :2].reshape(-1, 3), lab[:, -2:].reshape(-1, 3)]
    fg = np.linalg.norm(lab - np.median(ring, 0), axis=2) > 22
    def band(f0, f1):
        ya, yb = int(y0 + f0*h) - Y0, int(y0 + f1*h) - Y0; xa, xb = int(x0 + 0.2*w) - X0, int(x1 - 0.2*w) - X0
        m = fg[max(0, ya):max(0, yb), max(0, xa):max(0, xb)]; L = lab[max(0, ya):max(0, yb), max(0, xa):max(0, xb)][m]
        return np.median(L, 0) if len(L) >= 6 else None
    sh, so = band(0.20, 0.45), band(0.45, 0.60)
    if sh is None and so is None: return None, np.inf
    tolab = lambda rgb: cv2.cvtColor(np.uint8([[rgb[::-1]]]), cv2.COLOR_BGR2LAB)[0, 0].astype(float)
    best = None
    for k, v in ctx.cfg.TEAM_KITS.items():
        c = (np.linalg.norm(sh - tolab(v['shirt'])) if sh is not None else 0) + 0.5*(np.linalg.norm(so - tolab(v['shorts'])) if so is not None else 0)
        if best is None or c < best[1]: best = (k, c)
    return best


def build_manual_event(ctx):
    """offside_events.json-like event for frame MANUAL_FRAME of the camera pair MANUAL_CAMS, from the tracking notebook's output:
    positions / velocities (fused_players.csv), boxes (fused_members.csv), teams from the kit colours (TEAM_KITS) in the two frames."""
    import cv2, pandas as pd
    F = int(ctx.cfg.MANUAL_FRAME); cams = tuple(int(c) for c in ctx.cfg.MANUAL_CAMS); s_fps = float(ctx.cfg.MANUAL_FPS)
    def _f(name, given):
        if given and Path(given).exists(): return Path(given)
        h = sorted(glob.glob(f'{ctx.cfg.KAGGLE_INPUT}/**/{name}', recursive=True)) + sorted(glob.glob(f'{ctx.cfg.UPLOADS_DIR}/**/{name}', recursive=True)) + sorted(glob.glob(f'./**/{name}', recursive=True))
        if not h: raise FileNotFoundError(f'manual mode needs {name} (tracking notebook output): attach it or set cfg.{"MEMBERS_FILE" if "members" in name else "TRACKS_FILE"}')
        return Path(h[0])
    M = pd.read_csv(_f('fused_members.csv', ctx.cfg.MEMBERS_FILE)); M['uid'] = M['uid'].astype(str)
    T = pd.read_csv(_f('fused_players.csv', ctx.cfg.TRACKS_FILE), usecols=lambda c: c in ('frame_idx', 'uid', 'world_x', 'world_y')); T['uid'] = T['uid'].astype(str)
    if F not in set(M.frame_idx): raise ValueError(f'MANUAL_FRAME {F} is not in fused_members.csv (frames {int(M.frame_idx.min())}..{int(M.frame_idx.max())})')
    Mf = M[(M.frame_idx == F) & (M.camera_id.astype(int).isin(cams))]
    vf = {c: int(Mf[Mf.camera_id.astype(int) == c].video_frame.median()) if (Mf.camera_id.astype(int) == c).any() else F for c in cams}
    ims = {}
    for c in cams:
        v = _find_video(ctx, c)
        if v is None: raise FileNotFoundError(f'manual mode: cam{c}.mp4 not found (set cfg.VIDEO_DIR)')
        cap = cv2.VideoCapture(str(v)); cap.set(cv2.CAP_PROP_POS_FRAMES, vf[c]); ok, ims[c] = cap.read(); cap.release()
        if not ok: raise RuntimeError(f'frame {vf[c]} of {v} not readable')
    Tf = T[T.frame_idx == F].dropna(subset=['world_x', 'world_y']).set_index('uid')
    def vel(u):
        a, b = T[(T.uid == u) & (T.frame_idx == F - 2)], T[(T.uid == u) & (T.frame_idx == F + 2)]
        if a.empty or b.empty: return 0.0, 0.0
        return float((b.world_x.iloc[0] - a.world_x.iloc[0])/4*s_fps), float((b.world_y.iloc[0] - a.world_y.iloc[0])/4*s_fps)
    # direction of the attack
    if ctx.cfg.MANUAL_ATTACK_TOWARDS in ('right', 'left'): s = 1 if ctx.cfg.MANUAL_ATTACK_TOWARDS == 'right' else -1
    else:
        vx_ = []
        for c in cams:
            h_ = sorted(glob.glob(f'{ctx.cfg.DATASET_DIR or ctx.cfg.KAGGLE_INPUT}/**/calib3d_cam{c}.json', recursive=True)) or sorted(glob.glob(f'{ctx.cfg.KAGGLE_INPUT}/**/calib3d_cam{c}.json', recursive=True))
            if h_:
                j = json.load(open(h_[0])); R = np.array(j['R'], float); t = np.array(j['tvec'], float).ravel(); C = -R.T @ t; d = R[2]
                if d[2] < -1e-6: vx_.append(C[0] - C[2]/d[2]*d[0])
        s = 1 if (np.mean(vx_) if vx_ else ctx.cfg.PITCH_L) > ctx.cfg.PITCH_L/2 else -1
    # every tracked person at this frame: position, boxes, kit
    people = []
    for u, row in Tf.iterrows():
        bx = {}; kits = []
        for c in cams:
            q = Mf[(Mf.uid == u) & (Mf.camera_id.astype(int) == c)]
            if q.empty: continue
            q = q.iloc[0]; b = [float(q.x1), float(q.y1), float(q.x2), float(q.y2)]
            bx[str(c)] = dict(box=b, conf=float(q.get('confidence', 1.0)), frame_used=F, video_frame=int(q.video_frame))
            k = _kit_of_box(ctx, ims[c], b)
            if k[0] is not None: kits.append(k)
        kit = ctx.cfg.MANUAL_KIT_OVERRIDE.get(u) if u in ctx.cfg.MANUAL_KIT_OVERRIDE else (min(kits, key=lambda t: t[1])[0] if kits else None)
        vx, vy = vel(u); people.append(dict(uid=int(u) if u.isdigit() else u, team=kit, x=float(row.world_x), y=float(row.world_y), vx=vx, vy=vy, boxes=bx, in_pair=len(bx) == 2))
    byuid = {str(p['uid']): p for p in people}
    if ctx.cfg.MANUAL_RECEIVER is not None and str(ctx.cfg.MANUAL_RECEIVER) not in byuid:
        raise ValueError(f'MANUAL_RECEIVER {ctx.cfg.MANUAL_RECEIVER} is not tracked at frame {F} (uids: {sorted(byuid, key=lambda u: (len(u), u))})')
    if ctx.cfg.MANUAL_LINE_DEFENDER is not None and str(ctx.cfg.MANUAL_LINE_DEFENDER) not in byuid:
        raise ValueError(f'MANUAL_LINE_DEFENDER {ctx.cfg.MANUAL_LINE_DEFENDER} is not tracked at frame {F} (uids: {sorted(byuid, key=lambda u: (len(u), u))})')
    att = ctx.cfg.MANUAL_ATTACK_KIT or (byuid[str(ctx.cfg.MANUAL_RECEIVER)]['team'] if ctx.cfg.MANUAL_RECEIVER is not None else 'team_a')
    if att not in ctx.cfg.TEAM_KITS: raise ValueError(f'MANUAL_ATTACK_KIT {att!r} is not a TEAM_KITS name ({list(ctx.cfg.TEAM_KITS)}); the receiver\'s kit was not recognised: set MANUAL_KIT_OVERRIDE or MANUAL_ATTACK_KIT')
    gk_names = [k for k in ctx.cfg.TEAM_KITS if 'goal' in k.lower() or 'keeper' in k.lower()]
    own_goal_x = 0.0 if s > 0 else ctx.cfg.PITCH_L                                 # the attacking team's own goal (its keeper stands there)
    defenders = [p for p in people if p['team'] not in (att, None) and (p['team'] not in gk_names or abs(p['x'] - own_goal_x) > ctx.cfg.PITCH_L/2)
                 and not (ctx.cfg.TEAM_KITS.get(p['team'], {}).get('referee'))]
    # the defending keeper by position: the player nearest the defended goal inside its penalty area counts as a defender whatever his kit
    gx_ = ctx.cfg.PITCH_L if s > 0 else 0.0
    box_ = [p for p in people if abs(p['x'] - gx_) <= 16.5 and abs(p['y'] - ctx.cfg.PITCH_W/2) <= 20.16 and str(p['uid']) != str(ctx.cfg.MANUAL_RECEIVER)]
    if box_:
        gk_ = min(box_, key=lambda p: abs(p['x'] - gx_))
        if gk_ not in defenders:
            print(f"   keeper of the defended goal by position: uid {gk_['uid']} (kit {gk_['team']}) at x {gk_['x']:.2f} -> counted as a defender"); gk_['team'] = gk_['team'] or 'goalkeeper'
            defenders.append(gk_)
    defenders.sort(key=lambda p: -s*p['x'])
    if ctx.cfg.MANUAL_LINE_DEFENDER is not None:                                  # the line at the chosen defender
        ld = byuid[str(ctx.cfg.MANUAL_LINE_DEFENDER)]
        if ld['team'] == att: print(f"   note: line defender uid {ld['uid']} has the attacking kit ({att}); he is used as a defender anyway")
        rest = [p for p in defenders if p is not ld]
        last = rest[0] if rest else None                                       # nearest the goal (usually the keeper)
        dropped = [p for p in rest[1:] if s*p['x'] > s*ld['x']]
        if last is not None and s*last['x'] < s*ld['x']: print(f"   note: no defender nearer the goal than uid {ld['uid']}: he would be the LAST defender; the line uses him anyway")
        for p in dropped: p['_left_out'] = True
        if dropped: print(f"   note: defenders nearer the goal than uid {ld['uid']} left out so that he makes the line: {[p['uid'] for p in dropped]}")
        defenders = ([last] if last is not None else []) + [ld] + [p for p in rest[1:] if p not in dropped]
        if last is None: defenders = [ld] + [p for p in rest]
    if len(defenders) < 2: raise ValueError(f'manual frame {F}: fewer than 2 defenders found (kits found: {sorted({str(p["team"]) for p in people})}); check TEAM_KITS / MANUAL_ATTACK_KIT')
    attackers = [p for p in people if p['team'] == att and p not in defenders]
    if ctx.cfg.MANUAL_RECEIVER is not None: rec = byuid[str(ctx.cfg.MANUAL_RECEIVER)]
    else: rec = max(attackers, key=lambda p: s*p['x']) if attackers else None
    if rec is None: raise ValueError(f'manual frame {F}: receiver {ctx.cfg.MANUAL_RECEIVER} not found among the tracked players')
    line = byuid[str(ctx.cfg.MANUAL_LINE_DEFENDER)] if ctx.cfg.MANUAL_LINE_DEFENDER is not None else defenders[1]
    for p in people:
        p['role'] = p['team']
        p['role_in_event'] = ('receiver' if p is rec else 'second_last_defender' if p is line else 'last_defender' if p is defenders[0]
                              else 'defender (left out)' if p.get('_left_out') else 'defender_near_line' if p in defenders and abs(p['x'] - line['x']) <= ctx.cfg.EVENT_T_NEAR_M else 'defender' if p in defenders else 'attacker')
    keep = [p for p in people if p['role_in_event'] not in ('attacker', 'defender (left out)') or abs(p['x'] - line['x']) <= 25]
    for p in people: p.pop('_left_out', None)
    ball = dict(x=float(ctx.cfg.MANUAL_BALL_XY[0]), y=float(ctx.cfg.MANUAL_BALL_XY[1])) if ctx.cfg.MANUAL_BALL_XY else dict(x=float(ctx.cfg.PITCH_L/2 - s*ctx.cfg.PITCH_L), y=ctx.cfg.PITCH_W/2)
    if not ctx.cfg.MANUAL_BALL_XY: ctx.cfg.OFFSIDE_BALL_LINE = False                   # no ball position given: the line is the second-last defender
    ev = dict(id=f'M{F:06d}', source='manual (no real pass): frame chosen by the user, roles from the tracking and the kit colours',
              kick_frame=F, kick_subframe=0.0, kick_time_s=F/s_fps, kick_time_sigma_s=0.0, decided_at_frame=F + ctx.cfg.EVENT_T_HALF,
              attack_team=att, direction=s, passer=None, receiver=rec['uid'], ball=ball, camera_pair=list(cams),
              tracking=dict(status='manual', margin_m=round(s*(rec['x'] - line['x']), 3), line_x=line['x'], line_source='defender', line_uid=line['uid'], warnings=[]),
              all_defenders=[dict(uid=p['uid'], x=p['x'], y=p['y']) for p in defenders],
              frames={str(c): dict(video_frame=vf[c], video=f'cam{c}.mp4') for c in cams}, players=keep,
              force_line_uid=(line['uid'] if ctx.cfg.MANUAL_LINE_DEFENDER is not None else None))
    p_ = Path(ctx.cfg.OUT_DIR) / f"manual_event_{ev['id']}.json"; json.dump(ev, open(p_, 'w'), indent=1)
    print(f"MANUAL event {ev['id']}: frame {F}, cams {cams} (video frames {vf}), {att} attacks towards X = {'105' if s > 0 else '0'} | written {p_}")
    for p in sorted(people, key=lambda p: -s*p['x']):
        print(f"   uid {str(p['uid']):>4}  kit {str(p['team']):<11} x {p['x']:6.2f}  y {p['y']:5.2f}  {p['role_in_event']:<22} cams {sorted(p['boxes'])}")
    print(f"   -> receiver uid {rec['uid']} (x {rec['x']:.2f}), second-last defender uid {line['uid']} (x {line['x']:.2f}): tracking margin {s*(rec['x'] - line['x']):+.2f} m"
          + ('' if ctx.cfg.MANUAL_BALL_XY else ' | no ball position: ball line off'))
    return ev


def gx(ctx, x): return ctx.cfg.PITCH_L - x if ctx.GOAL_RIGHT else x          # X coordinate in the pitch model written for the X = 0 goal -> the goal that is really in view


def xr(ctx, lo, hi): return sorted([gx(ctx, lo), gx(ctx, hi)])                   # same for a plot range


def find_dataset_dir(ctx):
    """Folder with the keeper frames (sections 1-17). In 'auto' / 'offside' mode a missing keeper frame is not an error: the folder holding
    calib3d_cam<a>.json is used instead and the keeper sections are skipped (RUN_GK = False)."""
    if ctx.cfg.DATASET_DIR: return Path(ctx.cfg.DATASET_DIR), True
    if ctx.cfg.EVENT_MODE:                            # v10: frames come from the event; the dataset dir is the calibrations' folder
        c = sorted(glob.glob(f'{ctx.cfg.KAGGLE_INPUT}/**/calib3d_{ctx.NA}.json', recursive=True)) + sorted(glob.glob(f'{ctx.cfg.UPLOADS_DIR}/**/calib3d_{ctx.NA}.json', recursive=True)) + sorted(glob.glob(f'./calib3d_{ctx.NA}.json'))
        return (Path(c[0]).parent if c else Path('.')), True
    name = ctx.cfg.CAM_A_FILE or f'{ctx.NA}_frame_{ctx.cfg.FRAME_ID}.jpg'
    hits = glob.glob(f'{ctx.cfg.KAGGLE_INPUT}/**/{name}', recursive=True)
    for d in (ctx.cfg.UPLOADS_DIR, '.'):
        if not hits and os.path.exists(os.path.join(d, name)): hits = [os.path.join(d, name)]
    if hits: return Path(hits[0]).parent, True
    if ctx.cfg.MODE in ('goalkeeper', 'both'): raise FileNotFoundError(f'{name} not found under /kaggle/input: attach the dataset or set cfg.DATASET_DIR')
    c = glob.glob(f'{ctx.cfg.KAGGLE_INPUT}/**/calib3d_{ctx.NA}.json', recursive=True) + glob.glob(f'{ctx.cfg.UPLOADS_DIR}/calib3d_{ctx.NA}.json')
    return (Path(c[0]).parent if c else Path('.')), False


def cam_file(ctx, D, cam, override=None):
    if override: return Path(D) / override
    exact = Path(D) / f'{cam}_frame_{ctx.cfg.FRAME_ID}.jpg'
    if exact.exists(): return exact
    c = sorted(Path(D).glob(f'{cam}_frame_{ctx.cfg.FRAME_ID}*.jpg'))
    if not c: raise FileNotFoundError(f'no {cam}_frame_{ctx.cfg.FRAME_ID}*.jpg in {D}')
    return c[0]


# ---- v7: where the pair looks -> which goal is in view (cams 1-2 the right goal, 5-6 the left one, 3-4 none)
def _view_x(ctx, cam):
    """X (m) where the optical axis of a camera meets the ground, from its calibration; None if not found."""
    p = Path(ctx.cfg.DATASET_DIR) / f'calib3d_cam{cam}.json'
    if not p.exists():
        h = glob.glob(f'{ctx.cfg.KAGGLE_INPUT}/**/calib3d_cam{cam}.json', recursive=True) + glob.glob(f'{ctx.cfg.UPLOADS_DIR}/calib3d_cam{cam}.json')
        p = Path(h[0]) if h else None
    if p is None: return None
    j = json.load(open(p)); R = np.array(j['R'], float); t = np.array(j['tvec'], float).ravel(); C = -R.T @ t; d = R[2]
    return float(np.clip(C[0] - C[2] / d[2] * d[0], 0, ctx.cfg.PITCH_L)) if d[2] < -1e-6 else None


def load_event(ctx):
    """Notebook cell 2."""
    if ctx.cfg.WEIGHTS_DIR is None: ctx.cfg.WEIGHTS_DIR = str(Path(ctx.cfg.OUT_DIR) / 'weights')
    Path(ctx.cfg.OUT_DIR).mkdir(parents=True, exist_ok=True)
    (Path(ctx.cfg.OUT_DIR) / 'figures').mkdir(exist_ok=True)

    # ---- v10 event mode: camera pair, frame pair and players come from offside_events.json (output of the offside notebook)
    ctx.EVENT, EVENT_DIR, ctx.EVENT_FPS = None, None, 25.0

    if ctx.cfg.EVENT_MODE:
        if ctx.cfg.MANUAL_FRAME is not None:
            ctx.EVENT = build_manual_event(ctx); EVENT_DIR, ctx.EVENT_FPS = Path(ctx.cfg.OUT_DIR).resolve(), float(ctx.cfg.MANUAL_FPS)
        else:
            _ep = _find_events(ctx)
            if _ep is None: raise FileNotFoundError('EVENT_MODE: offside_events.json not found: attach the offside notebook output (Add Input) or set cfg.OFFSIDE_EVENTS')
            _doc = json.load(open(_ep)); _evs = [e for e in _doc.get('events', []) if e.get('camera_pair')]
            print(f"events file {_ep}:\n  " + '\n  '.join(f"{e['id']}: kick frame {e['kick_frame']}, cams {e['camera_pair']}, receiver {e.get('receiver')}, tracking said {e.get('tracking', {}).get('status')} "
                                                          f"({e.get('tracking', {}).get('margin_m')} m)" for e in _evs))
            if ctx.cfg.EVENT_ID: ctx.EVENT = next((e for e in _evs if e['id'] == ctx.cfg.EVENT_ID), None)
            else: ctx.EVENT = next((e for e in _evs if any(k in str(e.get('tracking', {}).get('status')) for k in ('CLOSE', 'OFFSIDE'))), _evs[0] if _evs else None)
            if ctx.EVENT is None: raise ValueError(f'event {ctx.cfg.EVENT_ID} not found in {_ep} (events with a camera pair: {[e["id"] for e in _evs]})')
            EVENT_DIR, ctx.EVENT_FPS = _ep.resolve().parent, float(_doc.get('fps', 25.0))

        ctx.cfg.CAM_PAIR = tuple(int(c) for c in (ctx.cfg.EVENT_CAM_PAIR or ctx.EVENT['camera_pair']))
        _vf = {}
        for _c in ctx.cfg.CAM_PAIR:
            _fr = ctx.EVENT.get('frames', {}).get(str(_c), {})
            _vf[_c] = int(_fr.get('video_frame', ctx.EVENT['kick_frame']))
            _f = (EVENT_DIR / _fr['file']) if _fr.get('file') else None
            if _f is None or not _f.exists(): _f = _extract_frame(ctx, _c, _vf[_c])
            if _c == ctx.cfg.CAM_PAIR[0]: ctx.cfg.CAM_A_FILE = str(_f)
            else: ctx.cfg.CAM_B_FILE = str(_f)
        ctx.cfg.FRAME_ID = f'{_vf[ctx.cfg.CAM_PAIR[0]]:06d}'; ctx.EVENT_VF = dict(_vf)
        if not ctx.cfg.EVENT_TEMPORAL: ctx.cfg.TEMPORAL = False
        print(f"EVENT {ctx.EVENT['id']}: cameras {ctx.cfg.CAM_PAIR}, video frames {_vf} (kick at fusion frame {ctx.EVENT['kick_frame']} {ctx.EVENT.get('kick_subframe', 0):+.2f}), "
              f"attack {ctx.EVENT['attack_team']} towards X {'105' if ctx.EVENT['direction'] > 0 else '0'}, receiver {ctx.EVENT.get('receiver')}\n  frames: {ctx.cfg.CAM_A_FILE}\n          {ctx.cfg.CAM_B_FILE}")

    ctx.CAM_A, ctx.CAM_B = (int(c) for c in ctx.cfg.CAM_PAIR); ctx.NA, ctx.NB = f'cam{ctx.CAM_A}', f'cam{ctx.CAM_B}'     # names of the two cameras of sections 1-17
    ctx.GOAL_RIGHT = ctx.cfg.GOAL_SIDE == 'right'; ctx.GOAL_WORD = 'right' if ctx.GOAL_RIGHT else 'left'          # 'auto' is resolved below, once the calibrations are found
    _dd, _gk_found = find_dataset_dir(ctx); ctx.cfg.DATASET_DIR = str(_dd)
    if ctx.cfg.DATASET_DIR and not _gk_found and ctx.cfg.MODE == 'auto' and any(Path(ctx.cfg.DATASET_DIR).glob(f'{ctx.NA}_frame_{ctx.cfg.FRAME_ID}*.jpg')): _gk_found = True
    ctx.RUN_GK = ctx.cfg.MODE in ('goalkeeper', 'both') or (ctx.cfg.MODE == 'auto' and _gk_found)      # sections 3-17 (the keeper frame pair)
    ctx.RUN_OFFSIDE = ctx.cfg.MODE in ('offside', 'both', 'auto') and not (ctx.cfg.EVENT_MODE and not ctx.cfg.EVENT_RUN_SECTION18)                                     # section 18 (runs if offside_events.json is found)
    print(f'mode {ctx.cfg.MODE}: goalkeeper sections {"ON" if ctx.RUN_GK else "OFF (keeper frames not found)" if ctx.cfg.MODE == "auto" else "OFF"} | '
          f'offside section {"ON (if offside_events.json is found)" if ctx.RUN_OFFSIDE else "OFF"}')
    print('dataset dir :', ctx.cfg.DATASET_DIR); print('output dir  :', ctx.cfg.OUT_DIR)
    _vx = [v for v in (_view_x(ctx, ctx.CAM_A), _view_x(ctx, ctx.CAM_B)) if v is not None]
    VIEW_X = float(np.mean(_vx)) if _vx else None
    if ctx.cfg.GOAL_SIDE == 'auto':
        ctx.GOAL_RIGHT = (VIEW_X if VIEW_X is not None else ctx.cfg.PITCH_L) > ctx.cfg.PITCH_L / 2; ctx.GOAL_WORD = 'right' if ctx.GOAL_RIGHT else 'left'
    if ctx.cfg.EVENT_MODE and ctx.EVENT is not None and ctx.cfg.EVENT_TARGET in ('second_last', 'receiver'):
        _role = 'second_last_defender' if ctx.cfg.EVENT_TARGET == 'second_last' else 'receiver'
        _t = next((p for p in ctx.EVENT.get('players', []) if p.get('role_in_event') == _role), None)
        if _t is not None:
            ctx.cfg.GK_SELECT, ctx.cfg.TARGET_XY = 'point', (float(_t['x']), float(_t['y']))
            print(f"sections 4-15 reconstruct the event's {_role.replace('_', ' ')} (uid {_t['uid']}, tracking ({_t['x']:.1f}, {_t['y']:.1f}) m) in detail")
    GOAL_IN_VIEW = VIEW_X is None or min(VIEW_X, ctx.cfg.PITCH_L - VIEW_X) <= ctx.cfg.GOAL_VIEW_MAX
    if not GOAL_IN_VIEW and ctx.cfg.GK_SELECT == 'goal':
        ctx.cfg.GK_SELECT = 'point'
        if ctx.cfg.TARGET_XY is None: ctx.cfg.TARGET_XY = (VIEW_X, ctx.cfg.PITCH_W / 2)
        print(f"  {ctx.NA}+{ctx.NB} look at the middle of the pitch (X = {VIEW_X:.0f} m): no goal, no keeper -> target = the person nearest "
              f"({ctx.cfg.TARGET_XY[0]:.1f}, {ctx.cfg.TARGET_XY[1]:.1f}) m (GK_SELECT 'point'; set cfg.TARGET_XY to pick someone else); goal checks skipped")
    if ctx.cfg.GK_SELECT == 'point' and ctx.cfg.TARGET_XY is None:
        raise ValueError("GK_SELECT = 'point' needs cfg.TARGET_XY = (x, y) in metres")
    print(f'camera pair {ctx.NA} + {ctx.NB}: view centre X = ' + (f'{VIEW_X:.1f} m' if VIEW_X is not None else '? (calibrations not found)')
          + f' | goal side: {ctx.GOAL_WORD}' + ('' if GOAL_IN_VIEW else ' (not in view)') + f' | target: {ctx.cfg.GK_SELECT}')

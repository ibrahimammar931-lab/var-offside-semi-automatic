"""Download the public model weights up front (into weights/), so the pipeline can run on a machine without internet.
The pipeline itself is unchanged: it finds the files there (or downloads them on first use, as the notebooks did).

  yolo      yolo11x.pt, yolo11x-pose.pt         Ultralytics release v8.3.0     Step 1 players; 3D detector / YOLO pose (WEIGHTS_DIR)
  osnet     osnet_x1_0_msmt17.pt                Google Drive id from BoxMOT's model catalog (boxmot/reid/core/catalog.py) = the
                                                torchreid model-zoo checkpoint; needs `gdown` (in requirements-gpu.txt)
  vitpose   usyd-community/vitpose-plus-huge    Hugging Face, into weights/hf (the cache_dir the 3D stage uses) - several GB
  rtmw      rtmw-dw-x-l ... 384x288 (ONNX)      openmmlab: the model of rtmlib's 'performance' preset (= RTMW_FALLBACK_URL);
                                                extracted to weights/rtmw/ -> set recon3d.RTMW_MODEL to the printed path
  mhmr      multihmr2.pt                        downloaded by the multihmr2 command-line tool, as the notebook did
                                                (needs Multi-HMR 2 installed: scripts/setup_multihmr2.sh)

NOT downloadable: best.pt (your own fine-tuned ball model) -> copy it to weights/best.pt.

usage: python scripts/download_weights.py [--weights-dir weights] [--only yolo osnet vitpose rtmw mhmr] [--check]
       --check: only test that every source answers (no download)
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

YOLO_URL = "https://github.com/ultralytics/assets/releases/download/v8.3.0/{name}"
YOLO_FILES = ["yolo11x.pt", "yolo11x-pose.pt"]
OSNET_DRIVE_ID = "112EMUfBPYeYg70w-syK6V6Mx8-Qb9Q1M"            # boxmot/reid/core/catalog.py: "osnet_x1_0_msmt17.pt"
VITPOSE_REPO = "usyd-community/vitpose-plus-huge"               # recon3d.VITPOSE_MODEL default
RTMW_URL = "https://download.openmmlab.com/mmpose/v1/projects/rtmw/onnx_sdk/rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.zip"
RTMW_INPUT_SIZE = (288, 384)                                    # rtmlib Wholebody.MODE['performance']['pose_input_size']


def fetch(url, dst: Path):
    if dst.exists() and dst.stat().st_size > 0:
        print(f"   exists: {dst}"); return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    print(f"   downloading {url}\n            -> {dst}")
    with urllib.request.urlopen(url) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0); done = 0
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b); done += len(b)
            if total:
                print(f"\r   {done / 1e6:8.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()
    tmp.replace(dst)
    return dst


def answers(url):
    req = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.status in (200, 206)
    except Exception as e:
        print(f"   ! {url}: {e}"); return False


def do_yolo(w, check):
    for n in YOLO_FILES:
        u = YOLO_URL.format(name=n)
        if check:
            print(f"   {'ok' if answers(u) else 'FAILED'}  {u}")
        else:
            fetch(u, w / n)


def do_osnet(w, check):
    dst = w / "osnet_x1_0_msmt17.pt"
    url = f"https://drive.google.com/uc?id={OSNET_DRIVE_ID}"
    if check:
        print(f"   {'ok' if answers(url) else 'FAILED'}  {url}"); return
    if dst.exists():
        print(f"   exists: {dst}"); return
    try:
        import gdown
    except ImportError:
        print("   ! gdown is not installed (pip install gdown): download it by hand from", url, "to", dst); return
    w.mkdir(parents=True, exist_ok=True)
    gdown.download(id=OSNET_DRIVE_ID, output=str(dst), quiet=False)


def do_vitpose(w, check, repo):
    if check:
        u = f"https://huggingface.co/{repo}/resolve/main/config.json"
        print(f"   {'ok' if answers(u) else 'FAILED'}  {u}"); return
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        print("   ! huggingface_hub is not installed (it comes with transformers: pip install -r requirements-gpu.txt)"); return
    p = snapshot_download(repo_id=repo, cache_dir=str(w / "hf"))       # same cache_dir as load_vitpose: from_pretrained finds it there
    print(f"   {repo} -> {p}")


def do_rtmw(w, check):
    if check:
        print(f"   {'ok' if answers(RTMW_URL) else 'FAILED'}  {RTMW_URL}"); return
    z = fetch(RTMW_URL, w / "rtmw" / Path(RTMW_URL).name)
    out = w / "rtmw" / z.stem
    if not any(out.rglob("*.onnx")):
        with zipfile.ZipFile(z) as f:
            f.extractall(out)
    onnx = sorted(out.rglob("*.onnx"))[0]
    print(f"   RTMW model: {onnx}\n   -> in configs/pipeline.yaml, recon3d:\n        RTMW_MODEL: {onnx.as_posix()}\n"
          f"        RTMW_INPUT_SIZE: [{RTMW_INPUT_SIZE[0]}, {RTMW_INPUT_SIZE[1]}]")


def do_mhmr(w, check, ck):
    exe = shutil.which("multihmr2")
    if check:
        print(f"   {'ok' if exe else 'not installed (run scripts/setup_multihmr2.sh first)'}  multihmr2 command"); return
    ck = Path(ck)
    if ck.exists():
        print(f"   exists: {ck}"); return
    if exe is None:
        print("   ! multihmr2 is not installed: run scripts/setup_multihmr2.sh first (the checkpoint is downloaded by its CLI)"); return
    import numpy as np, cv2                                       # the notebook's trick: one call on a dummy image downloads the checkpoint
    ck.parent.mkdir(parents=True, exist_ok=True); dummy = w / "mhmr_dummy.jpg"
    cv2.imwrite(str(dummy), np.full((64, 64, 3), 128, np.uint8))
    subprocess.call([exe, "--checkpoint", str(ck), "--image", str(dummy), "--out", str(w / "mhmr_dummy")])
    print(f"   {'ok' if ck.exists() else 'FAILED'}: {ck}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--weights-dir", default="weights")
    p.add_argument("--only", nargs="*", choices=["yolo", "osnet", "vitpose", "rtmw", "mhmr"])
    p.add_argument("--check", action="store_true", help="only test that every source answers")
    p.add_argument("--vitpose-model", default=VITPOSE_REPO)
    p.add_argument("--mhmr-checkpoint", default=None, help="default: <weights-dir>/multihmr2.pt (= recon3d.MHMR_CHECKPOINT in configs/pipeline.yaml)")
    a = p.parse_args(argv)
    w = Path(a.weights_dir)
    todo = a.only or ["yolo", "osnet", "vitpose", "rtmw", "mhmr"]
    steps = dict(yolo=lambda: do_yolo(w, a.check), osnet=lambda: do_osnet(w, a.check),
                 vitpose=lambda: do_vitpose(w, a.check, a.vitpose_model), rtmw=lambda: do_rtmw(w, a.check),
                 mhmr=lambda: do_mhmr(w, a.check, a.mhmr_checkpoint or w / "multihmr2.pt"))
    for k in todo:
        print(f"[{k}]")
        steps[k]()
    if not (w / "best.pt").exists():
        print(f"\nnote: {w / 'best.pt'} (your fine-tuned ball model) is not there: copy it in; it cannot be downloaded.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Article clip "before": the original panorama run on top, its top-down view with sensor truth rings below.

Needs the panorama run first:
    .venv/bin/python scripts/run_pipeline.py data/raw/alfheim/2013-11-03_first_panorama_600s_9s.mp4 \
        --out outputs/tromso_600s/2013-11-03_first_panorama_600s_9s
Then:
    .venv/bin/python scripts/article/before_clip.py
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
from evaluate_alfheim import load_gt  # noqa: E402
from src.pitch import PitchCanvas  # noqa: E402
from src.render import REFEREE_COLOUR, UNKNOWN_COLOUR, _draw_pitch_lines  # noqa: E402

RUN = ROOT / "outputs/tromso_600s/2013-11-03_first_panorama_600s_9s"
VIDEO = ROOT / "data/raw/alfheim/2013-11-03_first_panorama_600s_9s.mp4"
GT = ROOT / "data/raw/alfheim/2013-11-03_tromso_stromsgodset_raw_first.csv"
OUT = ROOT / "outputs/article/before_panorama_minute10.mp4"
OFFSET = 3.4  # sensor clock minus video clock, seconds
W = 1800

t = pd.read_parquet(RUN / "tracking.parquet")
Hs = np.load(RUN / "homographies.npy")
tc = {int(k): tuple(v) for k, v in json.loads((RUN / "meta.json").read_text())["team_colours_bgr"].items()}
clip = json.loads(VIDEO.with_suffix(".json").read_text())
gt = load_gt(GT, pd.Timestamp(clip["first_frame_time"]), clip["frames"], clip["fps"], OFFSET, False, True)
canvas = PitchCanvas(scale=10.0)
by, gt_by = dict(tuple(t.groupby("frame"))), dict(tuple(gt.groupby("frame")))


def col(r):
    return REFEREE_COLOUR if r.cls == "referee" else tc.get(int(r.team), UNKNOWN_COLOUR)


cap = cv2.VideoCapture(str(VIDEO))
writer, f = None, 0
while True:
    ok, fr = cap.read()
    if not ok:
        break
    H = Hs[f] if f < len(Hs) else None
    if H is not None and not np.isnan(H).any():
        _draw_pitch_lines(fr, H, canvas.pitch)
    top = canvas.background.copy()
    g = gt_by.get(f)
    if g is not None:
        for p in canvas.to_px(g[["gx", "gy"]].to_numpy()):
            cv2.circle(top, tuple(p), 16, (255, 255, 255), 3, cv2.LINE_AA)
    rows = by.get(f)
    if rows is not None:
        for r in rows.itertuples():
            if r.cls == "ball":
                x, y = int(r.px), int(r.y1)
                tri = np.array([[x, y - 4], [x - 10, y - 22], [x + 10, y - 22]], np.int32)
                cv2.fillPoly(fr, [tri], (0, 255, 0))
                cv2.polylines(fr, [tri], True, (0, 0, 0), 2)
                if not np.isnan(r.x_m):
                    p = tuple(canvas.to_px([r.x_m, r.y_m]))
                    cv2.circle(top, p, 7, (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(top, p, 7, (0, 0, 0), 2, cv2.LINE_AA)
                continue
            wd = int(r.x2 - r.x1)
            cv2.ellipse(fr, (int(r.px), int(r.py)), (wd, int(0.35 * wd)), 0, -45, 235, col(r), 3, cv2.LINE_AA)
            if not np.isnan(r.x_m):
                p = tuple(canvas.to_px([r.x_m, r.y_m]))
                cv2.circle(top, p, 10, col(r), -1, cv2.LINE_AA)
                cv2.circle(top, p, 10, (20, 20, 20), 2, cv2.LINE_AA)

    fr = cv2.resize(fr, (W, int(fr.shape[0] * W / fr.shape[1])), interpolation=cv2.INTER_AREA)
    th = 640
    top = cv2.resize(top, (int(top.shape[1] * th / top.shape[0]), th), interpolation=cv2.INTER_AREA)
    bottom = np.full((th, W, 3), 25, np.uint8)
    x0 = (W - top.shape[1]) // 2
    bottom[:, x0:x0 + top.shape[1]] = top
    out = np.vstack([fr, np.full((12, W, 3), 25, np.uint8), bottom])
    out = out[: out.shape[0] // 2 * 2]
    if writer is None:
        writer = cv2.VideoWriter(str(OUT), cv2.VideoWriter_fourcc(*"avc1"), clip["fps"], (out.shape[1], out.shape[0]))
    if f == 100:
        cv2.imwrite(str(OUT.with_suffix(".preview.jpg")), out)
    writer.write(out)
    f += 1
writer.release()
print(OUT, f, "frames")

"""Article clip "after": camera 1 at minute 3 next to the merged top-down view with sensor truth rings.

Needs the camera and merged outputs for the 180s_10s clip in outputs/tromso_600s (run_pipeline.py with
--calibration, then merge_cameras.py). Then:
    .venv/bin/python scripts/article/after_clip.py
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
from src.homography import Calibration  # noqa: E402
from src.pitch import PitchCanvas  # noqa: E402
from src.render import _draw_pitch_lines  # noqa: E402

OUT_DIR = ROOT / "outputs/tromso_600s"
VIDEO = ROOT / "data/raw/alfheim/2013-11-03_first_1_180s_10s.mp4"
CALIB = ROOT / "data/raw/alfheim/2013-11-03_first_1_600s_9s.calibration.json"
GT = ROOT / "data/raw/alfheim/2013-11-03_tromso_stromsgodset_raw_first.csv"
OUT = ROOT / "outputs/article/after_minute3_camera1_vs_merged.mp4"
OFFSET = 3.4  # sensor clock minus video clock, seconds
REF = (0, 220, 255)

cam = pd.read_parquet(OUT_DIR / "2013-11-03_first_1_180s_10s/tracking.parquet")
merged = pd.read_parquet(OUT_DIR / "2013-11-03_first_merged_180s_10s/tracking.parquet")
colours = {int(k): tuple(v) for k, v in
           json.loads((OUT_DIR / "2013-11-03_first_merged_180s_10s/meta.json").read_text())["team_colours_bgr"].items()}
clip = json.loads(VIDEO.with_suffix(".json").read_text())
n = int(merged.frame.max()) + 1
gt = load_gt(GT, pd.Timestamp(clip["first_frame_time"]), n, clip["fps"], OFFSET, False, True)
calib = Calibration.load(CALIB)
canvas = PitchCanvas(scale=10.0)
cam_by, mer_by, gt_by = (dict(tuple(d.groupby("frame"))) for d in (cam, merged, gt))


def col(cls, team):
    return REF if cls == "referee" else colours.get(int(team), (160, 160, 160))


cap = cv2.VideoCapture(str(VIDEO))
H_CAM = 960
writer, f = None, 0
while True:
    ok, frame = cap.read()
    if not ok:
        break
    _draw_pitch_lines(frame, calib.H, canvas.pitch, calib)
    rows = cam_by.get(f)
    if rows is not None:
        for r in rows.itertuples():
            if r.cls == "ball":
                x, y = int(r.px), int(r.y1)
                tri = np.array([[x, y - 4], [x - 10, y - 22], [x + 10, y - 22]], np.int32)
                cv2.fillPoly(frame, [tri], (0, 255, 0))
                cv2.polylines(frame, [tri], True, (0, 0, 0), 2)
                continue
            c = col(r.cls, r.team)
            w = int(r.x2 - r.x1)
            cv2.ellipse(frame, (int(r.px), int(r.py)), (w, int(0.35 * w)), 0, -45, 235, c, 3, cv2.LINE_AA)
            cv2.putText(frame, str(r.track_id), (int(r.px) - 12, int(r.py) + 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 2, cv2.LINE_AA)

    # Top-down: merged players (filled) and sensor positions (white rings).
    top = canvas.background.copy()
    g = gt_by.get(f)
    if g is not None:
        for p in canvas.to_px(g[["gx", "gy"]].to_numpy()):
            cv2.circle(top, tuple(p), 16, (255, 255, 255), 3, cv2.LINE_AA)
    m = mer_by.get(f)
    if m is not None:
        for r in m.itertuples():
            if np.isnan(r.x_m):
                continue
            p = tuple(canvas.to_px([r.x_m, r.y_m]))
            if r.cls == "ball":
                cv2.circle(top, p, 7, (255, 255, 255), -1, cv2.LINE_AA)
                cv2.circle(top, p, 7, (0, 0, 0), 2, cv2.LINE_AA)
                continue
            cv2.circle(top, p, 10, col(r.cls, r.team), -1, cv2.LINE_AA)
            cv2.circle(top, p, 10, (20, 20, 20), 2, cv2.LINE_AA)

    tw = int(top.shape[1] * H_CAM / top.shape[0] * 0.78)
    top = cv2.resize(top, (tw, int(top.shape[0] * tw / top.shape[1])))
    pad = (H_CAM - top.shape[0]) // 2
    right = np.full((H_CAM, tw, 3), 25, np.uint8)
    right[pad:pad + top.shape[0]] = top
    gap = np.full((H_CAM, 12, 3), 255, np.uint8)
    out = np.hstack([frame, gap, right])
    out = cv2.resize(out, (out.shape[1] * 3 // 4 // 2 * 2, out.shape[0] * 3 // 4 // 2 * 2))
    if writer is None:
        writer = cv2.VideoWriter(str(OUT), cv2.VideoWriter_fourcc(*"avc1"), clip["fps"], (out.shape[1], out.shape[0]))
        cv2.imwrite(str(OUT.with_suffix(".preview.jpg")), out)
    writer.write(out)
    f += 1
cap.release()
writer.release()
print(OUT, f, "frames")

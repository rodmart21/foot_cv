# foot_cv

Football match video → tracking data (player and ball positions in metres, team labels), with off-the-shelf
YOLO models, hand camera calibration and multi-camera merging. Evaluated against the sensor ground truth of
the [Alfheim dataset](https://datasets.simula.no/alfheim/).

- Full project documentation: [docs/project_status.md](docs/project_status.md)
- Write-up: [Will computer vision work on your camera?](https://thesportoverthinkers.substack.com/p/will-computer-vision-work-on-your)

## What is in the repo and what is not

| In git | Local only (too heavy) |
|---|---|
| `src/`, `scripts/`: all code | `models/*.pt`: the three YOLO models (~400 MB) |
| `data/raw/alfheim/*.calibration.json`: the hand calibrations (**not reproducible without re-clicking**) | `data/raw/alfheim/*.mp4` and the sensor CSV: Alfheim clips (re-downloadable) |
| `data/raw/alfheim/*_*s_*s.json`: the clips' timing sidecars | `data/clips/`: other test clips (Stuttgart broadcast, youth match) |
| `outputs/tromso_600s/metrics_log.csv`, `*/evaluation/summary.json`, `*/merge_report.json`: results | `outputs/**/tracking.parquet`, `raw_inference.pkl`, annotated videos: regenerable |
| `outputs/article/`: images and clips of the Substack article | |

## Setup on a new machine

```bash
uv sync                                   # Python 3.11 environment in .venv
```

**Models:** put `football-player-detection.pt`, `football-ball-detection.pt` and `football-pitch-detection.pt` in
`models/`. They are Roboflow's pretrained models from their open-source
[sports repository](https://github.com/roboflow/sports) (its setup script downloads them).

**Alfheim clips + sensor CSV** (the downloader also fetches the sensor file):

```bash
.venv/bin/python scripts/download_alfheim.py --start 180  --duration 10 --camera 0 1 2
.venv/bin/python scripts/download_alfheim.py --start 600  --duration 9  --camera 0 1 2 panorama
.venv/bin/python scripts/download_alfheim.py --start 1500 --duration 20 --camera 0 1 2
.venv/bin/python scripts/download_alfheim.py --start 2400 --duration 10 --camera 0 1 2
```

The downloader caches 3-second chunks in `data/raw/alfheim/chunks/`; they can be deleted once the clips exist.

**Rebuild the outputs** for one clip (here minute 10), then score it against the sensors:

```bash
for cam in 0 1 2; do
  .venv/bin/python scripts/run_pipeline.py data/raw/alfheim/2013-11-03_first_${cam}_600s_9s.mp4 \
      --calibration data/raw/alfheim/2013-11-03_first_${cam}_600s_9s.calibration.json \
      --out outputs/tromso_600s/2013-11-03_first_${cam}_600s_9s
done
.venv/bin/python scripts/merge_cameras.py outputs/tromso_600s/2013-11-03_first_{0,1,2}_600s_9s
.venv/bin/python scripts/evaluate_alfheim.py outputs/tromso_600s/2013-11-03_first_merged_600s_9s
```

The calibrations were clicked on the minute-10 clip, but the cameras never move, so they are valid for every
clip of the match. Article media: `scripts/article/before_clip.py` and `scripts/article/after_clip.py`.

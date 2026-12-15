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

## Recovering local files

Everything outside git, and how to get it back if it is lost:

| File(s) | How to recover |
|---|---|
| `models/*.pt` | Roboflow [sports repository](https://github.com/roboflow/sports) setup script (see Setup above). |
| `data/raw/alfheim/*.mp4`, sensor CSV | `download_alfheim.py` commands above. |
| `data/raw/alfheim/chunks/` (download cache, deleted to save 2.1 GB) | Re-created automatically by `download_alfheim.py`; not needed once the clips exist. |
| `data/raw/alfheim/2013-11-03_first_panorama_600s_600s.mp4` (10-minute panorama, deleted, 551 MB) | `download_alfheim.py --start 600 --duration 600` (panorama is the default camera). |
| `data/raw/0bfacc_0.mp4` (Bundesliga broadcast sample) | Downloaded by the same Roboflow sports setup script as the models. |
| `data/clips/stuttgart_10s.mp4` | `scripts/make_clip.py data/raw/0bfacc_0.mp4 data/clips/stuttgart_10s.mp4 --duration 10` |
| `data/raw/veo_automatic_cam/ryfc_veo_full.mp4` (full youth match, 2 GB) | **Not recoverable from this repo**: our own recording, kept locally only. Back it up somewhere else. |
| `data/clips/veo_youth_2min.mp4` | `scripts/make_clip.py` from the full youth match (`--duration 120`); the original start time was not recorded, so a re-cut may be a different 2 minutes. |
| `outputs/tromso_600s/*/` (tracking, caches, annotated videos) | Re-run the pipeline, merge and evaluation commands above. Panorama run: `run_pipeline.py data/raw/alfheim/2013-11-03_first_panorama_600s_9s.mp4 --out outputs/tromso_600s/2013-11-03_first_panorama_600s_9s` |
| `outputs/veo_youth_2min/`, `outputs/stuttgart_10s/` | `run_pipeline.py` on the matching clip in `data/clips/`. |

Deleted for good: `outputs/batch_a.log` and `outputs/validation.log` (console output of past runs; their numbers
are in `outputs/tromso_600s/metrics_log.csv` and `docs/project_status.md`).

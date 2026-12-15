# foot_cv

Football match video → tracking data (player/ball positions in metres, team labels) with small pretrained YOLO
models, hand camera calibration and multi-camera merging. No LLMs in the pipeline. Evaluated on the Alfheim
dataset (Tromsø vs Strømsgodset, 2013-11-03), whose home team wore position sensors.

**Read first:**
- [docs/project_status.md](docs/project_status.md): full history (phases 1–10), metrics, lessons, limitations, next steps.
- [README.md](README.md): what is in git vs local only, setup, and how to recover every local file.

## Working conventions

- Python via uv: run everything with `.venv/bin/python` from the repo root. `src` is an installed package
  (imports `from src.x import ...`; inside `src/` use relative imports).
- Git identity for this repo: **rodmart21 / rmartinezalonso@hotmail.es**, never another account or email.
  Check `gh api user --jq .login` prints `rodmart21` before opening a PR (`gh auth switch -u rodmart21`).
- Don't leave duplicated or superseded files: when a result is regenerated, replace the old one.
- `data/`, `models/` and most of `outputs/` are local only (see `.gitignore`). Never commit videos other than the
  final article media, and don't re-commit new renders of it (binaries stay in git history forever).
- `scripts/calibrate_camera.py` ends with the user's own terminal-output notes: keep them.

## Facts that are easy to get wrong

- Alfheim cameras 0/1/2 are 1280×960 at **30 fps** (OpenCV reports 25 for the raw h264; the downloader measures
  it per chunk and writes it to the clip's `.json` sidecar). The panorama is 4450×2000 at 25 fps.
- Sensor clock = video clock **+ 3.4 s**, and the sensor y-axis is flipped (defaults in `evaluate_alfheim.py`).
- Sensors cover Tromsø's 10 outfield players only; Tromsø is the lighter kit.
- Always report scores next to their chance baseline (`*_by_chance` in `evaluation/summary.json`).
- The hand calibrations (`data/raw/alfheim/*.calibration.json`) are valid for every clip of the match: the
  cameras never move. They cannot be regenerated without re-clicking.

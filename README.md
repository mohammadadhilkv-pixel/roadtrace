# RoadTrace

**Pothole detection, severity scoring, and an inspection audit trail.**

RoadTrace is a computer-vision tool for a common civic problem: road damage is usually reported as a photo with no consistent severity score and no record of when or where it was inspected.

This project turns a road image into:

- pothole detections with bounding boxes
- a low / medium / high severity label per pothole
- an overall road severity score
- a downloadable CSV report
- a SQLite audit record with road name, coordinates, timestamp, engine, and result

It runs with a **classical OpenCV baseline** out of the box. A custom **YOLO** model can be dropped in for stronger detection after training on a labelled pothole dataset.

> RoadTrace is an inspection aid, not a replacement for a qualified road engineer.

---

## What makes it different

Most pothole-detection demos stop at drawing a box on an image. RoadTrace adds the workflow around the model:

| Layer | What RoadTrace does |
| --- | --- |
| Detection | Black-hat morphology + contour filtering baseline, or custom YOLO weights |
| Severity | Area-ratio thresholds produce low / medium / high labels |
| Prioritisation | Weighted severity score ranks the image for review |
| Audit | SQLite record with location, time, engine, count, score, and detection JSON |
| Reporting | CSV download for sharing or further analysis |
| Explainability | The mask and per-box metrics show why a region was flagged |

The classical baseline is intentionally transparent. It is useful for a first pass, but lighting, shadows, and wet roads will affect it. The YOLO path is the upgrade path.

---

## Demo

```text
Upload image -> choose engine -> tune threshold -> inspect boxes
             -> review severity score -> save audit -> download CSV
```

The Streamlit app shows the original image and the annotated result side by side, followed by a detection table and recent audit history.

---

## Project structure

```text
roadtrace/
├── app.py              # Streamlit interface
├── detector.py         # Classical CV + optional YOLO detection
├── database.py         # SQLite audit helpers
├── train_yolo.py       # YOLO training entry point
├── data.yaml           # YOLO dataset template
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

---

## Run locally

### 1. Create an environment

Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Start the app

```bash
streamlit run app.py
```

Open the local URL Streamlit prints, usually `http://localhost:8501`.

---

## Using the classical baseline

1. Upload a road image.
2. Keep the engine on **Classical CV baseline**.
3. Adjust **Dark-object threshold** if the mask misses potholes or picks up shadows.
4. Adjust **Minimum pothole area** to ignore small dark patches.
5. Click **Save audit to SQLite** when you want a record.

The baseline detects dark, compact regions using a black-hat transform. It is deliberately simple and works without model weights.

### Severity rules

| Severity | Pothole area as share of image |
| --- | --- |
| Low | below 0.8% |
| Medium | 0.8% to 2.5% |
| High | above 2.5% |

These are configurable starting points, not universal road-engineering standards.

### Severity score

```text
score = average(low=1, medium=2, high=3) / 3 * 100
```

A score of `0` means no potholes were detected. A score of `100` means every detected pothole is high severity.

---

## Using custom YOLO weights

The app accepts a `.pt` YOLO weights file from the sidebar.

Train your own model with the included script:

```bash
python train_yolo.py --data dataset/data.yaml --epochs 50 --imgsz 640
```

Expected dataset layout:

```text
dataset/
├── data.yaml
├── images/
│   ├── train/
│   └── val/
└── labels/
    ├── train/
    └── val/
```

`data.yaml`:

```yaml
path: dataset
train: images/train
val: images/val

names:
  0: pothole
```

Good public starting points for pothole data include Roboflow Universe pothole-detection datasets. Check each dataset's licence before publishing weights or training results.

---

## Audit database

`database.py` creates `audit.db` on first use. The `audits` table stores:

```text
id, created_at, road_name, latitude, longitude,
engine, pothole_count, severity_score, detections_json
```

The app shows the ten most recent audits. `audit.db` is ignored by Git so personal or location data does not get committed by accident.

---

## CSV report columns

- `x`, `y`, `width`, `height`
- `area_ratio`
- `severity`
- `confidence`
- `road_name`, `latitude`, `longitude`, `engine`, `created_at`

---

## Limitations

- The classical baseline is sensitive to shadows, wet surfaces, and dark road texture.
- The area-ratio severity rule is a heuristic, not an engineering measurement.
- YOLO performance depends entirely on the training data and labels.
- A single image cannot capture road depth or ride quality.
- GPS coordinates are entered manually in this version.

## Ethical use

RoadTrace is meant for inspection support and civic reporting. Do not use it to publish unsafe claims about a road or a contractor without human verification.

---

## Roadmap

- [ ] Batch image upload and side-by-side comparison
- [ ] EXIF GPS extraction
- [ ] Map view of saved audits
- [ ] Calibration mode using a known reference object
- [ ] Export a PDF inspection report

---

## License

MIT. See [LICENSE](LICENSE).

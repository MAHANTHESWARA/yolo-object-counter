# YOLO Real-Time Object Counter

A FastAPI service that detects and counts objects in images/videos using YOLOv8,
with results logged to CSV for auditability. Also supports a live webcam stream
with bounding boxes drawn in real time.

## Setup

```bash
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
uvicorn main:app --reload
```

Then open: http://127.0.0.1:8000/docs

## Endpoints

- `POST /detect/image` — upload an image, get back object counts as JSON
- `POST /detect/video` — upload a video, get back aggregated object counts
- `GET /stream` — live webcam feed with bounding boxes drawn (open directly in browser)
- `GET /logs` — view full detection history (reads from `detections_log.csv`)
- `GET /health` — health check endpoint

## Model

YOLOv8n (nano) — chosen for CPU-friendly, real-time inference speed.
Pretrained on the COCO dataset (80 everyday object classes: person, car, dog,
phone, etc). Weights auto-download on first run (~6MB).

## Project Structure

```
yolo-counter/
├── main.py              # FastAPI app + all endpoints
├── detector.py          # YOLOv8 wrapper class (load model, run inference, count objects)
├── logger.py             # CSV logging + reading utility
├── requirements.txt
├── Dockerfile             # optional containerization
└── detections_log.csv     # auto-generated after first detection
```

## Docker (optional)

```bash
docker build -t yolo-counter .
docker run -p 8000:8000 yolo-counter
```

## Known Limitations

- Video mode samples every 5th frame for speed, so very fast-moving objects
  may be undercounted.
- No object tracking — the same physical object appearing across multiple
  frames is counted once per frame it's detected in, not once overall.
  (See "Next Steps" below for the fix.)
- Small or heavily occluded objects have lower detection confidence and may
  be missed.

## Possible Next Steps

- Add ByteTrack (built into `ultralytics`) to assign persistent IDs to
  objects and count unique occurrences instead of per-frame counts.
- Swap CSV for SQLite to support concurrent read/write access.
- Add authentication if deploying publicly.

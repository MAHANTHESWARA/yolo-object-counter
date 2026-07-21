"""
main.py
FastAPI app exposing the YOLO object counter as a REST API.

Endpoints:
  GET  /health          -> health check
  POST /detect/image    -> upload an image, get object counts back
  POST /detect/video    -> upload a video, get aggregated object counts back
  GET  /stream          -> live webcam feed with bounding boxes drawn
  GET  /logs            -> view detection history (from CSV)
"""

from fastapi import FastAPI, UploadFile, File
from fastapi.responses import StreamingResponse
import shutil
import os
import cv2

from detector import ObjectDetector
from logger import log_detection, read_logs

app = FastAPI(title="YOLO Real-Time Object Counter")
detector = ObjectDetector()

UPLOAD_DIR = "temp_uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/detect/image")
async def detect_image(file: UploadFile = File(...)):
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    counts, _ = detector.detect_image(file_path)
    log_detection(file.filename, counts)

    os.remove(file_path)
    return {"filename": file.filename, "counts": counts}


@app.post("/detect/video")
async def detect_video(file: UploadFile = File(...)):
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    counts = detector.detect_video(file_path)
    log_detection(file.filename, counts)

    os.remove(file_path)
    return {"filename": file.filename, "counts": counts}


@app.get("/logs")
def get_logs():
    return read_logs()


def generate_webcam_stream():
    cap = cv2.VideoCapture(0)  # 0 = default webcam
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        annotated = detector.annotate_frame(frame)
        _, buffer = cv2.imencode(".jpg", annotated)
        frame_bytes = buffer.tobytes()
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")
    cap.release()


@app.get("/stream")
def video_stream():
    return StreamingResponse(
        generate_webcam_stream(),
        media_type="multipart/x-mixed-replace; boundary=frame"
    )

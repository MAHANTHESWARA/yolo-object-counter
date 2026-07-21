"""
detector.py
Wraps YOLOv8 model loading + inference logic.
Handles: single images, video files, and live webcam frames.
"""

from ultralytics import YOLO
import cv2
from collections import Counter


class ObjectDetector:
    def __init__(self, model_path="yolov8n.pt"):
        # yolov8n.pt = "nano" model -> smallest, fastest, runs fine on CPU
        # Auto-downloads the first time this line runs.
        self.model = YOLO(model_path)

    def detect_image(self, image_path):
        """Run detection on a single image file. Returns class counts + raw results."""
        results = self.model(image_path)[0]
        class_names = self.model.names
        detected_classes = [class_names[int(box.cls[0])] for box in results.boxes]
        counts = dict(Counter(detected_classes))
        return counts, results

    def detect_frame(self, frame):
        """Run detection on a single video frame (numpy array from OpenCV)."""
        results = self.model(frame, verbose=False)[0]
        class_names = self.model.names
        detected_classes = [class_names[int(box.cls[0])] for box in results.boxes]
        counts = dict(Counter(detected_classes))
        return counts, results

    def detect_video(self, video_path, sample_every_n_frames=5):
        """
        Run detection across a video file.
        Only samples every Nth frame for speed (default: every 5th frame).
        Returns aggregated class counts across the whole video.
        """
        cap = cv2.VideoCapture(video_path)
        total_counts = Counter()
        frame_idx = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % sample_every_n_frames == 0:
                counts, _ = self.detect_frame(frame)
                total_counts.update(counts)
            frame_idx += 1

        cap.release()
        return dict(total_counts)

    def annotate_frame(self, frame):
        """Returns the frame with bounding boxes + labels drawn on it (for live streaming)."""
        results = self.model(frame, verbose=False)[0]
        annotated = results.plot()
        return annotated

"""
logger.py
Handles writing detection results to a CSV file and reading them back.
"""

import csv
import os
from datetime import datetime

LOG_FILE = "detections_log.csv"


def log_detection(source, counts: dict):
    """Append one row per detected class to the CSV log."""
    file_exists = os.path.isfile(LOG_FILE)
    with open(LOG_FILE, mode="a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["timestamp", "source", "class", "count"])
        timestamp = datetime.now().isoformat()
        for cls, count in counts.items():
            writer.writerow([timestamp, source, cls, count])


def read_logs():
    """Read all logged detections back as a list of dicts."""
    if not os.path.isfile(LOG_FILE):
        return []
    with open(LOG_FILE, mode="r") as f:
        reader = csv.DictReader(f)
        return list(reader)

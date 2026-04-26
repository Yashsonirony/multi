from pathlib import Path
from urllib.request import Request, urlopen
from shutil import copyfile

import cv2
import numpy as np


def _download_if_missing(path: Path, url: str, local_file: Path = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        if local_file and local_file.exists():
            # Copy the local file to the destination
            copyfile(local_file, path)
        else:
            # Use a proper User-Agent to avoid being blocked by GitHub
            print(f"📥 Downloading biometric asset from: {url}...")
            req = Request(url, headers={'User-Agent': 'Mozilla/5.0'})
            with urlopen(req) as response, open(path, 'wb') as out_file:
                out_file.write(response.read())
            print(f"✅ Saved to: {path}")


class OpenCVFaceDetector:
    """CPU-friendly OpenCV DNN face detector."""

    def __init__(self, proto_path: Path, model_path: Path, conf_threshold: float = 0.7):
        self.proto_path = proto_path
        self.model_path = model_path
        self.conf_threshold = conf_threshold

        _download_if_missing(
            self.proto_path,
            "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt",
        )
        _download_if_missing(
            self.model_path,
            "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel",
        )

        self.net = cv2.dnn.readNetFromCaffe(str(self.proto_path), str(self.model_path))

    def detect_largest_face(self, frame_bgr: np.ndarray):
        h, w = frame_bgr.shape[:2]
        blob = cv2.dnn.blobFromImage(
            cv2.resize(frame_bgr, (300, 300)),
            scalefactor=1.0,
            size=(300, 300),
            mean=(104.0, 177.0, 123.0),
            swapRB=False,
            crop=False,
        )
        self.net.setInput(blob)
        detections = self.net.forward()

        best = None
        best_area = 0
        for i in range(detections.shape[2]):
            confidence = float(detections[0, 0, i, 2])
            if confidence < self.conf_threshold:
                continue
            box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
            x1, y1, x2, y2 = box.astype(int)
            x1 = max(0, min(w - 1, x1))
            y1 = max(0, min(h - 1, y1))
            x2 = max(0, min(w - 1, x2))
            y2 = max(0, min(h - 1, y2))
            area = max(0, x2 - x1) * max(0, y2 - y1)
            if area > best_area:
                best_area = area
                best = (x1, y1, x2, y2, confidence)
        return best

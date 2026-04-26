import sys
from pathlib import Path

import cv2
import numpy as np

# -------- IMPORT HANDLING --------
if __package__ is None or __package__ == "":
    root = Path(__file__).resolve().parents[2]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from src.face.config import (
        DETECTION_CONFIDENCE,
        EMBEDDING_DB_PATH,
        FACE_INPUT_SIZE,
        FACE_MODEL_PATH,
        FACE_PROTO_PATH,
        REALTIME_FRAME_WIDTH,
        THRESHOLD_PATH,
    )
    from src.face.detector import OpenCVFaceDetector
    from src.face.embedder import FaceNetEmbedder
    from src.face.matcher import predict_identity
    from src.face.preprocess import crop_and_resize
else:
    from .config import (
        DETECTION_CONFIDENCE,
        EMBEDDING_DB_PATH,
        FACE_INPUT_SIZE,
        FACE_MODEL_PATH,
        FACE_PROTO_PATH,
        REALTIME_FRAME_WIDTH,
        THRESHOLD_PATH,
    )
    from .detector import OpenCVFaceDetector
    from .embedder import FaceNetEmbedder
    from .matcher import predict_identity
    from .preprocess import crop_and_resize


# -------- LOAD THRESHOLD --------
def load_threshold(default=0.6):
    if THRESHOLD_PATH.exists():
        return float(THRESHOLD_PATH.read_text().strip())
    return default


# -------- REALTIME VERIFY FUNCTION --------
def realtime_verify(max_frames=100):
    print("\n📸 Starting Face Verification...")

    # Load embeddings
    data = np.load(EMBEDDING_DB_PATH, allow_pickle=True)
    db_embeddings = data["embeddings"].astype(np.float32)
    db_labels = data["labels"]

    threshold = load_threshold()

    detector = OpenCVFaceDetector(
        proto_path=FACE_PROTO_PATH,
        model_path=FACE_MODEL_PATH,
        conf_threshold=DETECTION_CONFIDENCE,
    )
    embedder = FaceNetEmbedder()

    cap = None
    for idx in [0, 1, 2]:
        for backend in [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]:
            cap = cv2.VideoCapture(idx + backend)
            if cap.isOpened():
                ret, _ = cap.read()
                if ret:
                    break
            cap.release()
        if cap and cap.isOpened():
            break

    if cap is None or not cap.isOpened():
        return {"decision": "reject", "message": "Camera access failed"}

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, REALTIME_FRAME_WIDTH)

    scores = []
    frame_count = 0

    while frame_count < max_frames:
        ok, frame = cap.read()
        if not ok:
            break

        display = frame.copy()
        det = detector.detect_largest_face(frame)

        if det is not None:
            x1, y1, x2, y2, conf = det
            face_rgb = crop_and_resize(frame, (x1, y1, x2, y2))

            if face_rgb is not None and face_rgb.shape[:2] == FACE_INPUT_SIZE:
                emb = embedder.embed(face_rgb)
                pred_id, score = predict_identity(emb, db_embeddings, db_labels)

                scores.append(score)

                # Show debug info
                cv2.putText(display, f"Score: {score:.3f}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

                # Draw box
                cv2.rectangle(display, (x1, y1), (x2, y2), (255, 0, 0), 2)

                # Wait for enough frames
                if len(scores) >= 5:
                    avg_score = sum(scores[-5:]) / 5
                    accepted = avg_score >= threshold

                    cap.release()
                    cv2.destroyAllWindows()

                    if accepted:
                        print(f"✅ Face verified: {pred_id}")
                        return {
                            "modality": "face",
                            "user_id": str(pred_id),
                            "score": float(avg_score),
                            "decision": "accept",
                            "message": "Face verified"
                        }
                    else:
                        print("❌ Unknown user — enroll first")
                        return {
                            "modality": "face",
                            "user_id": str(pred_id),
                            "score": float(avg_score),
                            "decision": "reject",
                            "message": "Unknown user - enroll first"
                        }

        # Show camera
        cv2.imshow("Face Verification", display)

        # Quit option
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

        frame_count += 1

    cap.release()
    cv2.destroyAllWindows()

    print("❌ No face detected")
    return {
        "modality": "face",
        "user_id": None,
        "score": 0,
        "decision": "reject",
        "message": "No face detected"
    }


# -------- OPTIONAL TEST RUN --------
if __name__ == "__main__":
    result = realtime_verify()
    print(result)
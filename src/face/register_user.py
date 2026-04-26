import cv2
import time
from pathlib import Path
import numpy as np

from src.face.config import (
    FACE_DATASET_DIR,
    EMBEDDING_DB_PATH,
    FACE_MODEL_PATH,
    FACE_PROTO_PATH,
    DETECTION_CONFIDENCE,
)

from src.face.detector import OpenCVFaceDetector
from src.face.embedder import FaceNetEmbedder
from src.face.matcher import predict_identity

THRESHOLD = 0.6


# ---------------- CAPTURE IMAGES ----------------
def capture_images(name, count=50, camera_id=0, interval_ms=400):
    out_dir = FACE_DATASET_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)

    detector = OpenCVFaceDetector(
        proto_path=FACE_PROTO_PATH,
        model_path=FACE_MODEL_PATH,
        conf_threshold=DETECTION_CONFIDENCE,
    )

    cap = None
    # Try a range of indices and backends
    for idx in [camera_id, 0, 1, 2]:
        for backend in [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]:
            cap = cv2.VideoCapture(idx + backend)
            if cap.isOpened():
                ret, _ = cap.read()
                if ret:
                    print(f"📸 Camera initialized at index {idx} with backend {backend}")
                    break
            cap.release()
        if cap and cap.isOpened():
            break

    if cap is None or not cap.isOpened():
        raise RuntimeError(f"No accessible camera found. Please check Windows Privacy settings.")

    saved = 0
    last_save = 0.0

    while saved < count:
        ok, frame = cap.read()
        if not ok:
            continue

        det = detector.detect_largest_face(frame)
        display = frame.copy()

        if det is not None:
            x1, y1, x2, y2, conf = det

            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)

            now = time.time()
            if (now - last_save) * 1000 >= interval_ms:
                saved += 1
                face_img = frame[y1:y2, x1:x2]

                out_file = out_dir / f"{name}_{saved:03d}.jpg"
                cv2.imwrite(str(out_file), face_img)

                last_save = now

        cv2.putText(
            display,
            f"Saving {saved}/{count} for {name}",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 0),
            2,
        )

        cv2.imshow("Capture Face", display)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()

    print(f"Saved {saved} images to: {out_dir}")


# ---------------- REGISTER USER ----------------
def register_user(name):

    # Step 1: Capture images
    capture_images(name)

    detector = OpenCVFaceDetector(
        proto_path=FACE_PROTO_PATH,
        model_path=FACE_MODEL_PATH,
        conf_threshold=DETECTION_CONFIDENCE,
    )

    embedder = FaceNetEmbedder()

    out_dir = FACE_DATASET_DIR / name

    embeddings = []

    # Step 2: Generate embeddings
    for image_path in out_dir.glob("*.jpg"):
        frame = cv2.imread(str(image_path))

        det = detector.detect_largest_face(frame)
        if det is None:
            continue

        x1, y1, x2, y2, _ = det
        face = frame[y1:y2, x1:x2]

        emb = embedder.embed(face)
        embeddings.append(emb)

    # -------- CHECK EMPTY --------
    if len(embeddings) == 0:
        print("❌ No valid face detected")
        return False

    # Convert to numpy array (CRITICAL)
    embeddings = np.array(embeddings).astype(np.float32)

    print("Embedding shape:", embeddings.shape)

    # -------- DUPLICATE CHECK --------
    if Path(EMBEDDING_DB_PATH).exists():
        db = np.load(EMBEDDING_DB_PATH, allow_pickle=True)
        db_embeddings = db["embeddings"].astype(np.float32)
        db_labels = db["labels"]

        test_emb = embeddings[0]

        pred_id, score = predict_identity(test_emb, db_embeddings, db_labels)

        print(f"Duplicate check → Match: {pred_id}, Score: {score}")

        if score >= THRESHOLD:
            print(f"❌ Face already registered as {pred_id}")

            # delete captured images
            for file in out_dir.glob("*"):
                file.unlink()
            out_dir.rmdir()

            return False

    # -------- FINAL RETURN --------
    print("✅ Face captured successfully (not saved yet)")

    return embeddings
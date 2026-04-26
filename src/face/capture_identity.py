import argparse
import sys
import time
from pathlib import Path

import cv2

if __package__ is None or __package__ == "":
    root = Path(__file__).resolve().parents[2]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from src.face.config import FACE_DATASET_DIR
    from src.face.detector import OpenCVFaceDetector
    from src.face.config import DETECTION_CONFIDENCE, FACE_MODEL_PATH, FACE_PROTO_PATH
else:
    from .config import FACE_DATASET_DIR
    from .detector import OpenCVFaceDetector
    from .config import DETECTION_CONFIDENCE, FACE_MODEL_PATH, FACE_PROTO_PATH


def parse_args():
    p = argparse.ArgumentParser(description="Capture enrollment images for one identity")
    p.add_argument("--name", required=True, help='Identity folder name, e.g. "Saura"')
    p.add_argument("--count", type=int, default=20, help="How many images to capture")
    p.add_argument("--camera-id", type=int, default=0)
    p.add_argument(
        "--interval-ms",
        type=int,
        default=400,
        help="Minimum delay between saved frames in milliseconds",
    )
    return p.parse_args()


def main():
    args = parse_args()
    out_dir = FACE_DATASET_DIR / args.name
    out_dir.mkdir(parents=True, exist_ok=True)

    detector = OpenCVFaceDetector(
        proto_path=FACE_PROTO_PATH,
        model_path=FACE_MODEL_PATH,
        conf_threshold=DETECTION_CONFIDENCE,
    )

    cap = cv2.VideoCapture(args.camera_id)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open camera id {args.camera_id}")

    saved = 0
    last_save = 0.0

    while saved < args.count:
        ok, frame = cap.read()
        if not ok:
            continue

        det = detector.detect_largest_face(frame)
        display = frame.copy()

        if det is not None:
            x1, y1, x2, y2, conf = det
            cv2.rectangle(display, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(
                display,
                f"Face conf={conf:.2f}",
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )

            now = time.time()
            if (now - last_save) * 1000 >= args.interval_ms:
                saved += 1
                out_file = out_dir / f"{args.name}_{saved:03d}.jpg"
                cv2.imwrite(str(out_file), frame)
                last_save = now

        cv2.putText(
            display,
            f"Saving {saved}/{args.count} for {args.name} | press q to quit",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.imshow("Capture Identity", display)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"Saved {saved} images to: {out_dir}")


if __name__ == "__main__":
    main()

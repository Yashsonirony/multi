from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Dataset path provided by user.
_FACE_DATASET_ROOT = PROJECT_ROOT / "Face" / "lfw-deepfunneled"
# Some archives extract to Face/lfw-deepfunneled/lfw-deepfunneled.
_NESTED_LFW_DIR = _FACE_DATASET_ROOT / "lfw-deepfunneled"
FACE_DATASET_DIR = _NESTED_LFW_DIR if _NESTED_LFW_DIR.exists() else _FACE_DATASET_ROOT

# Artifact paths.
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
EMBEDDING_DB_PATH = ARTIFACT_DIR / "face_embeddings.npz"
THRESHOLD_PATH = ARTIFACT_DIR / "face_threshold.txt"

# OpenCV DNN face detector files.
MODEL_DIR = PROJECT_ROOT / "models"
FACE_PROTO_PATH = MODEL_DIR / "deploy.prototxt"
FACE_MODEL_PATH = MODEL_DIR / "res10_300x300_ssd_iter_140000_fp16.caffemodel"

# Runtime configs tuned for CPU.
FACE_INPUT_SIZE = (160, 160)  # FaceNet input.
DETECTION_CONFIDENCE = 0.70
MAX_IMAGES_PER_IDENTITY = 20
MIN_IMAGES_PER_IDENTITY = 2
REALTIME_FRAME_WIDTH = 640


import sys
import os
import shutil   # ✅ ADD THIS

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, BASE_DIR)

from src.face.config import FACE_DATASET_DIR, EMBEDDING_DB_PATH
import sys
import os
import shutil

# -------- PATH SETUP --------
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, 'fingerprint_scipt'))

# -------- IMPORTS --------
from src.face.config import FACE_DATASET_DIR, EMBEDDING_DB_PATH
from fingerprint_sensor import init_sensor

print("\n⚠️ WARNING: This will DELETE ALL DATA (face, fingerprint, iris, users)")
confirm = input("Type 'YES' to continue: ")

if confirm != "YES":
    print("❌ Cancelled")
    exit()

print("\n🔄 Starting FULL RESET...\n")

# -------- 1. FACE DATA --------
try:
    print("Face dataset path:", FACE_DATASET_DIR)
    if os.path.exists(FACE_DATASET_DIR):
        shutil.rmtree(FACE_DATASET_DIR)
        print("✅ Face dataset deleted")
    else:
        print("ℹ️ Face dataset not found")

    print("Embedding DB path:", EMBEDDING_DB_PATH)
    if os.path.exists(EMBEDDING_DB_PATH):
        os.remove(EMBEDDING_DB_PATH)
        print("✅ Face embeddings deleted")
    else:
        print("ℹ️ Embedding DB not found")

except Exception as e:
    print("❌ Face reset error:", e)

# -------- 2. IRIS --------
try:
    IRIS_PATH = os.path.join(BASE_DIR, "iris_db")
    print("Iris path:", IRIS_PATH)

    if os.path.exists(IRIS_PATH):
        shutil.rmtree(IRIS_PATH)
        print("✅ Iris data deleted")
    else:
        print("ℹ️ Iris DB not found")

except Exception as e:
    print("❌ Iris reset error:", e)

# -------- 3. USERS --------
try:
    USERS_PATH = os.path.join(BASE_DIR, "users.json")
    print("Users path:", USERS_PATH)

    with open(USERS_PATH, "w") as f:
        f.write("{}")

    print("✅ users.json cleared")

except Exception as e:
    print("❌ Users reset error:", e)

# -------- 4. FINGERPRINT (HARDWARE) --------
try:
    print("\n🔌 Connecting to fingerprint sensor...")
    f = init_sensor()

    if f:
        before = f.getTemplateCount()
        print(f"📊 Templates BEFORE reset: {before}")

        if before > 0:
            print("🧹 Clearing fingerprint database...")
            f.clearDatabase()

            after = f.getTemplateCount()
            print(f"📊 Templates AFTER reset: {after}")

            if after == 0:
                print("✅ Fingerprint database cleared")
            else:
                print("❌ Fingerprint NOT fully cleared (retry needed)")
        else:
            print("ℹ️ Fingerprint DB already empty")

    else:
        print("❌ Could not connect to fingerprint sensor")

except Exception as e:
    print("❌ Fingerprint reset error:", e)

print("\n🔥 FULL SYSTEM RESET COMPLETE\n")
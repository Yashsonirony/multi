import sys
import os
import json
import re
import numpy as np
from pathlib import Path

# -------- PATH FIX --------
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, 'fingerprint_scipt'))

# -------- IMPORTS --------
from enroll import enroll_fingerprint
from src.face.register_user import register_user
from iris_module.enroll import enroll_iris
from src.face.config import EMBEDDING_DB_PATH

DB_PATH = os.path.join(BASE_DIR, "users.json")


# -------- USERS --------
def load_users():
    if not os.path.exists(DB_PATH):
        return {}
    try:
        with open(DB_PATH, "r") as f:
            return json.load(f)
    except:
        return {}


def save_users(data):
    with open(DB_PATH, "w") as f:
        json.dump(data, f, indent=4)


# -------- VALIDATION --------
def is_valid_email(email):
    return re.match(r"^[\w\.-]+@[\w\.-]+\.\w+$", email)


def is_strong_password(password):
    return (
        len(password) >= 8 and
        any(c.isupper() for c in password) and
        any(c.islower() for c in password) and
        any(c.isdigit() for c in password)
    )


# -------- MAIN REGISTER --------
def register():
    print("\n🆕 USER REGISTRATION\n")

    users = load_users()

    email = input("Enter Email: ").strip()

    if not is_valid_email(email):
        print("❌ Invalid email")
        return

    if email in users:
        print("⚠️ User already exists")
        return

    password = input("Enter Password: ").strip()

    if not is_strong_password(password):
        print("❌ Weak password")
        return

    # -------- FACE --------
    print("\n📸 Register Face")
    embeddings = register_user(email)

    # 🔥 FIX: handle wrong return types safely
    if embeddings is False or embeddings is None:
        print("❌ Face failed or duplicate")
        return

    if not isinstance(embeddings, np.ndarray):
        print("❌ Invalid face data returned")
        return

    print("✅ Face captured (not saved yet)")

    # -------- FINGERPRINT --------
    print("\n👉 Enroll Fingerprint")

    try:
        fp = enroll_fingerprint()
    except Exception as e:
        print("❌ Fingerprint crashed:", e)
        return

    if fp is None:
        print("❌ Fingerprint failed")
        return

    print("✅ Fingerprint linked")

    # -------- IRIS --------
    print("\n👁️ Enroll Iris")
    enroll_iris(email)
    print("✅ Iris registered")

    # -------- SAVE FACE --------
    if Path(EMBEDDING_DB_PATH).exists():
        db = np.load(EMBEDDING_DB_PATH, allow_pickle=True)
        existing_embeddings = db["embeddings"]
        existing_labels = db["labels"]
    else:
        existing_embeddings = np.empty((0, 512))
        existing_labels = np.array([])

    # 🔥 FIX: ensure correct shape
    if embeddings.ndim == 1:
        embeddings = embeddings.reshape(1, -1)

    new_embeddings = np.vstack((existing_embeddings, embeddings))
    new_labels = np.append(existing_labels, [email] * len(embeddings))

    np.savez_compressed(
        EMBEDDING_DB_PATH,
        embeddings=new_embeddings,
        labels=new_labels
    )

    print("✅ Face saved")

    # -------- SAVE USER --------
    users[email] = {
        "password": password,
        "fingerprint_id": fp,
        "face_id": email,
        "iris": True
    }

    save_users(users)

    print("\n🎉 REGISTRATION SUCCESSFUL")


# -------- ENTRY POINT --------
if __name__ == "__main__":
    import src.face.register_user
    print("Using file:", src.face.register_user.__file__)
    register()
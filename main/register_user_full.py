import sys
import os
import json

# ---------------- PATH SETUP ----------------
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, 'fingerprint_scipt'))
sys.path.insert(0, os.path.join(BASE_DIR, 'src'))

# ---------------- IMPORTS ----------------
from enroll import enroll_fingerprint
from face.register_user import register_user

# ---------------- DB PATH ----------------
DB_PATH = os.path.join(BASE_DIR, "users.json")


# ---------------- LOAD USERS ----------------
def load_users():
    if not os.path.exists(DB_PATH):
        return {}

    try:
        with open(DB_PATH, "r") as f:
            return json.load(f)
    except:
        return {}


# ---------------- SAVE USERS ----------------
def save_users(data):
    with open(DB_PATH, "w") as f:
        json.dump(data, f, indent=4)


# ---------------- MAIN REGISTRATION ----------------
def register_full_user():
    print("\n🆕 USER REGISTRATION\n")

    users = load_users()

    user_id = input("Enter User ID: ").strip()

    if user_id in users:
        print("❌ User already exists!")
        return

    password = input("Enter Password: ").strip()

    # -------- STEP 1: CREATE USER --------
    users[user_id] = {
        "password": password,
        "fingerprint_id": None,
        "face_id": user_id
    }

    save_users(users)
    print("✅ Basic user created")

    # -------- STEP 2: FINGERPRINT --------
    print("\n👉 Enroll Fingerprint")
    fp_position = enroll_fingerprint()

    if fp_position is None:
        print("❌ Fingerprint enrollment failed")
        del users[user_id]  # rollback
        save_users(users)
        return

    users[user_id]["fingerprint_id"] = fp_position
    save_users(users)

    print("✅ Fingerprint linked")

    # -------- STEP 3: FACE --------
    print("\n📸 Register Face")
    register_user(user_id)

    print("\n🎉 USER REGISTERED SUCCESSFULLY")


# ---------------- RUN ----------------
if __name__ == "__main__":
    register_full_user()
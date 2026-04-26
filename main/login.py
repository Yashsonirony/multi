import sys
import os
import json

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))

sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, 'fingerprint_scipt'))
sys.path.insert(0, os.path.join(BASE_DIR, 'src'))

from verify import verify_fingerprint
from face.realtime_verify import realtime_verify
from iris_module.enroll import enroll_iris
from iris_module.verify import verify_iris


DB_PATH = os.path.join(BASE_DIR, "users.json")


def load_users():
    if not os.path.exists(DB_PATH):
        return {}
    try:
        with open(DB_PATH, "r") as f:
            return json.load(f)
    except:
        return {}


def login():
    print("\n🔐 LOGIN SYSTEM\n")

    users = load_users()

    email = input("Enter Email: ").strip()
    password = input("Enter Password: ").strip()

    # -------- CHECK USER --------
    if email not in users:
        print("❌ User not found")
        return

    if users[email]["password"] != password:
        print("❌ Wrong password")
        return

    print("✅ Credentials verified")

    # -------- FINGERPRINT (WITH RETRY) --------
    for attempt in range(3):
        print(f"\n👉 Fingerprint Verification (Attempt {attempt+1}/3)")
        fp_result = verify_fingerprint()

        if not fp_result or fp_result.get("decision") != "accept":
            print("❌ Fingerprint failed")
            continue

        # Safe extraction
        try:
            actual = int(fp_result["user_id"].split("_")[1])
        except:
            print("❌ Invalid fingerprint data")
            continue

        expected = users[email]["fingerprint_id"]

        if expected != actual:
            print("❌ Fingerprint belongs to another user")
            continue

        print("✅ Fingerprint verified")
        break
    else:
        print("🚫 Too many failed fingerprint attempts")
        return

    # -------- FACE (WITH RETRY) --------
    for attempt in range(3):
        print(f"\n📸 Face Verification (Attempt {attempt+1}/3)")
        face_result = realtime_verify()

        if not face_result or face_result.get("decision") != "accept":
            print("❌ Face not recognized")
            continue

        if face_result.get("user_id") != email:
            print("❌ Face belongs to another user")
            continue

        print("✅ Face verified")
        break
    else:
        print("🚫 Too many failed face attempts")
        return


    # -------- IRIS (WITH RETRY) --------
    for attempt in range(3):
        print(f"\n👁️ Iris Verification (Attempt {attempt+1}/3)")
        iris_result = verify_iris()

        if not iris_result or iris_result.get("decision") != "accept":
            print("❌ Iris not recognized")
            continue

        if iris_result.get("user_id") != email:
            print("❌ Iris belongs to another user")
            continue

        print("✅ Iris verified")
        break
    else:
        print("🚫 Too many failed iris attempts")
        return

    # -------- FINAL --------
    print("\n🎉 LOGIN SUCCESSFUL")  

if __name__ == "__main__":
    login()
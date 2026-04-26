import sys
import os
import json
import re
import numpy as np
from pathlib import Path
from fastapi import FastAPI, HTTPException
from urllib.error import HTTPError
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware


# --- KEEPING YOUR PATH LOGIC IDENTICAL ---
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, BASE_DIR)
sys.path.insert(0, os.path.join(BASE_DIR, 'fingerprint_scipt'))
sys.path.insert(0, os.path.join(BASE_DIR, 'src'))


from verify import verify_fingerprint # From fingerprint_scipt
from enroll import enroll_fingerprint # From fingerprint_scipt
from face.realtime_verify import realtime_verify
from face.register_user import register_user
# from face.config import EMBEDDING_DB_PATH

from face.config import EMBEDDING_DB_PATH, FACE_PROTO_PATH, FACE_MODEL_PATH
from iris_module.verify import verify_iris
from iris_module.enroll import enroll_iris

DB_PATH = os.path.join(BASE_DIR, "users.json")

app = FastAPI(title="Biometric Multi-Modal Auth API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # allow all (for dev)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
# async def startup_event():
#     """Verify biometric assets and hardware availability on startup."""
#     print("\n🔍 Checking Biometric Assets...")
#     required_files = [
#         FACE_PROTO_PATH,
#         FACE_MODEL_PATH
#     ]
    
#     missing = [f for f in required_files if not os.path.exists(f)]
#     if missing:

@app.on_event("startup")
async def startup_event():
    print("\n🔍 Checking Biometric Assets...")

    required_files = [FACE_PROTO_PATH, FACE_MODEL_PATH]
    missing = [f for f in required_files if not os.path.exists(f)]

    if missing:
        print(f"⚠️ Missing model weights: {missing}")
    else:
        print("✅ All biometric models found")

    print("📸 Checking camera...")

    import cv2
    cap = cv2.VideoCapture(0)

    if cap.isOpened():
        print("✅ Camera working")
        cap.release()
    else:
        print("❌ Camera not detected")

@app.get("/")
async def root():
    return {"message": "Biometric Multi-Modal Auth API is running", "docs": "/docs"}

class LoginRequest(BaseModel):
    email: str
    password: str

class RegisterRequest(BaseModel):
    email: str
    password: str

def load_users():
    if not os.path.exists(DB_PATH):
        return {}
    try:
        with open(DB_PATH, "r") as f:
            return json.load(f)
    except json.JSONDecodeError:
        print(f"⚠️ Warning: {DB_PATH} is corrupted. Starting with empty database.")
        return {}

def save_users(data):
    with open(DB_PATH, "w") as f:
        json.dump(data, f, indent=4)

def is_valid_email(email):
    return re.match(r"^[\w\.-]+@[\w\.-]+\.\w+$", email)

def is_strong_password(password):
    return (
        len(password) >= 8 and
        any(c.isupper() for c in password) and
        any(c.islower() for c in password) and
        any(c.isdigit() for c in password)
    )

@app.post("/register")
async def register_api(details: RegisterRequest):
    users = load_users()
    email = details.email.strip()
    
    # 1. Validations
    if not is_valid_email(email):
        raise HTTPException(status_code=400, detail="Invalid email format")
    if email in users:
        raise HTTPException(status_code=400, detail="User already exists")
    if not is_strong_password(details.password):
        raise HTTPException(status_code=400, detail="Password too weak")

    # 2. Face Enrollment
    print(f"📸 Starting Face Enrollment for: {email}")
    try:
        embeddings = register_user(email)
        if embeddings is None or embeddings is False:
            raise HTTPException(status_code=500, detail="Face capture failed or user canceled")
    except HTTPError:
        raise HTTPException(status_code=503, detail="Face model download failed (404). Please manually install model weights.")
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=f"Hardware Error: {str(e)}. Check if the camera is in use by another app.")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Face module error: {str(e)}")
    
    # 3. Fingerprint Enrollment
    print(f"👉 Starting Fingerprint Enrollment for: {email}")
    try:
        fp_id = enroll_fingerprint()
        if fp_id is None:
            raise HTTPException(status_code=500, detail="Fingerprint enrollment failed")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Fingerprint hardware error: {str(e)}")

    # 4. Iris Enrollment
    print(f"👁️ Starting Iris Enrollment for: {email}")
    enroll_iris(email)



    # 5. Save Face Data (.npz)
    if Path(EMBEDDING_DB_PATH).exists():
        db = np.load(EMBEDDING_DB_PATH, allow_pickle=True)
        existing_embeddings = db["embeddings"]
        existing_labels = db["labels"]
    else:
        existing_embeddings = np.empty((0, 512))
        existing_labels = np.array([])

    if embeddings.ndim == 1:
        embeddings = embeddings.reshape(1, -1)

    # create new embeddings
    new_embeddings = np.vstack((existing_embeddings, embeddings))
    new_labels = np.append(existing_labels, [email] * len(embeddings))


    # before saving embeddings
    os.makedirs(os.path.dirname(EMBEDDING_DB_PATH), exist_ok=True)

    np.savez_compressed(
        EMBEDDING_DB_PATH,
        embeddings=new_embeddings,
        labels=new_labels
    )



    # 6. Save User Metadata
    print(f"💾 Saving user data to {DB_PATH}")
    users[email] = {
        "password": details.password,
        "fingerprint_id": fp_id,
        "face_id": email,
        "iris": True
    }
    save_users(users)
    
    return {"status": "success", "message": "User registered successfully"}

@app.post("/login")
async def login_api(credentials: LoginRequest):
    users = load_users()
    email = credentials.email.strip()
    password = credentials.password.strip()

    # 1. Credentials Check
    if email not in users:
        raise HTTPException(status_code=404, detail="User not found")

    if users[email]["password"] != password:
        raise HTTPException(status_code=401, detail="Wrong password")

    user_data = users[email]

    # 2. Fingerprint Verification
    fp_success = False
    for attempt in range(3):
        try:
            fp_result = verify_fingerprint()
            if fp_result and fp_result.get("decision") == "accept":
                actual_id = int(fp_result["user_id"].split("_")[1])
                if actual_id == user_data["fingerprint_id"]:
                    fp_success = True
                    break
        except Exception as e:
            print(f"Fingerprint attempt {attempt+1} failed: {e}")
            continue
    
    if not fp_success:
        raise HTTPException(status_code=403, detail="Fingerprint verification failed or identity mismatch")

    # 3. Face Verification
    face_success = False
    for attempt in range(3):
        face_result = realtime_verify()
        if face_result and face_result.get("decision") == "accept":
            if face_result.get("user_id") == email:
                face_success = True
                break
                
    if not face_success:
        raise HTTPException(status_code=403, detail="Face verification failed or identity mismatch")

    # 4. Iris Verification
    iris_success = False
    for attempt in range(3):
        iris_result = verify_iris()
        if iris_result and iris_result.get("decision") == "accept":
            if iris_result.get("user_id") == email:
                iris_success = True
                break

    if not iris_success:
        raise HTTPException(status_code=403, detail="Iris verification failed or identity mismatch")

    return {
        "status": "success",
        "message": "Login successful",
        "user": email
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
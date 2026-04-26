import cv2
import numpy as np
import os

DB_PATH = "iris_db"


def verify_iris():
    print("\n👁️ Iris Verification Started")

    cap = cv2.VideoCapture(0)
    eye_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_eye.xml'
    )

    # Load DB
    iris_db = {}
    for file in os.listdir(DB_PATH):
        user_id = file.replace(".npy", "")
        iris_db[user_id] = np.load(os.path.join(DB_PATH, file))

    while True:
        ret, frame = cap.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        eyes = eye_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in eyes:
            eye = gray[y:y+h, x:x+w]
            eye = cv2.resize(eye, (64, 64)).flatten()

            best_user = None
            best_score = float("inf")

            for user, samples in iris_db.items():
                for sample in samples:
                    score = np.linalg.norm(eye - sample)

                    if score < best_score:
                        best_score = score
                        best_user = user

            # Threshold (tune this)
            threshold = 15000

            cap.release()
            cv2.destroyAllWindows()

            if best_score < threshold:
                print(f"✅ Iris matched: {best_user}")
                return {
                    "modality": "iris",
                    "user_id": best_user,
                    "score": float(best_score),
                    "decision": "accept"
                }
            else:
                print("❌ Iris not recognized")
                return {
                    "modality": "iris",
                    "user_id": None,
                    "score": float(best_score),
                    "decision": "reject"
                }

        cv2.imshow("Iris Verify", frame)

        if cv2.waitKey(1) == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

    return {"decision": "reject"}

if __name__ == "__main__":
    result = verify_iris()
    print(result)
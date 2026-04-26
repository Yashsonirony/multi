import cv2
import numpy as np
import os

DB_PATH = "iris_db"


def enroll_iris(user_id):
    print("\n👁️ Iris Enrollment Started")

    if not os.path.exists(DB_PATH):
        os.makedirs(DB_PATH)

    cap = cv2.VideoCapture(0)
    eye_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + 'haarcascade_eye.xml'
    )

    samples = []

    while len(samples) < 20:
        ret, frame = cap.read()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        eyes = eye_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in eyes:
            eye = gray[y:y+h, x:x+w]
            eye = cv2.resize(eye, (64, 64))

            samples.append(eye.flatten())

            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            print(f"Captured sample {len(samples)}")

            break

        cv2.imshow("Iris Enrollment", frame)

        if cv2.waitKey(1) == 27:
            break

    cap.release()
    cv2.destroyAllWindows()

    samples = np.array(samples)
    np.save(os.path.join(DB_PATH, f"{user_id}.npy"), samples)

    print(f"✅ Iris saved for {user_id}")


if __name__ == "__main__":
    user_id = input("Enter User ID for iris: ")
    enroll_iris(user_id)
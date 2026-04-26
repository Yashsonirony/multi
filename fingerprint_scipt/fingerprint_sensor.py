from pyfingerprint.pyfingerprint import PyFingerprint
from config import *
def init_sensor():
    try:
        f = PyFingerprint(PORT, BAUD_RATE, ADDRESS, PASSWORD)

        if f.verifyPassword():
            print("Fingerprint sensor connected")
            return f
        else:
            raise ValueError("Wrong password")

    except Exception as e:
        print("Error:", e)
        return None
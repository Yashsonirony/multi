from fingerprint_sensor import init_sensor
import time

def enroll_fingerprint():
    print("🚀 Starting enrollment script...")

    f = init_sensor()
    if not f:
        print("❌ Sensor not connected")
        return None

    print("👉 Place finger...")

    while True:
        if f.readImage():
            try:
                f.convertImage(0x01)
                break
            except Exception as e:
                print("⚠️ Poor scan, try again...")

    # -------- REMOVE --------
    print("✋ Remove finger...")
    while f.readImage():
        pass

    print("👉 Place SAME finger again...")

    while True:
        if f.readImage():
            try:
                f.convertImage(0x02)
                break
            except Exception as e:
                print("⚠️ Poor scan, try again...")
    time.sleep(0.5)

    if f.compareCharacteristics() == 0:
        print("❌ Fingerprints do not match")
        return None

    # -------- CREATE TEMPLATE --------
    f.createTemplate()

    # 🔥 DUPLICATE CHECK
    result = f.searchTemplate()
    if result[0] != -1:
        print("❌ Fingerprint already registered at position:", result[0])
        return None

    # -------- STORE --------
    position = f.storeTemplate()
    print("🎉 Stored at position:", position)

    return position
from fingerprint_sensor import init_sensor
import time

def verify_fingerprint():
    try:
        f = init_sensor()

        if not f:
            return {"decision": "reject"}

        print("👉 Place finger...")

        # Wait for proper finger placement
        while not f.readImage():
            pass

        try:
            f.convertImage(0x01)
        except:
            return {"decision": "reject"}

        time.sleep(0.5)  # 🔥 IMPORTANT (prevents 0x17 error)

        try:
            pos, score = f.searchTemplate()
        except Exception as e:
            print("⚠️ Sensor error:", e)
            return {"decision": "reject"}

        if pos == -1:
            return {"decision": "reject"}

        return {
            "modality": "fingerprint",
            "user_id": f"user_{pos}",
            "score": score,
            "decision": "accept"
        }

    except Exception as e:
        print("❌ Critical fingerprint error:", e)
        return {"decision": "reject"}
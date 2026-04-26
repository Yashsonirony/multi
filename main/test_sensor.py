from pyfingerprint.pyfingerprint import PyFingerprint

try:
    f = PyFingerprint('COM3', 57600, 0xFFFFFFFF, 0x00000000)

    if f.verifyPassword():
        print("✅ R307 Sensor Connected Successfully")
        print(f"📊 Templates stored: {f.getTemplateCount()}")
    else:
        print("❌ Wrong password (sensor not responding properly)")

except Exception as e:
    print("❌ Sensor not found or connection failed")
    print("Error:", e)
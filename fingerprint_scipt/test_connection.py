# test_connection.py
from pyfingerprint.pyfingerprint import PyFingerprint

try:
    f = PyFingerprint('COM13', 57600, 0xFFFFFFFF, 0x00000000)

    if f.verifyPassword():
        print('✅ Sensor connected successfully!')
    else:
        print('❌ Wrong password')

except Exception as e:
    print('❌ Error:', e)
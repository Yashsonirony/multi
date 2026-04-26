import serial
from serial.tools import list_ports

PORT = "COM13"
BAUDRATE = 57600
TIMEOUT = 1

available_ports = [p.device for p in list_ports.comports()]

if PORT not in available_ports:
	print(f"Port {PORT} not found.")
	if available_ports:
		print("Available ports:", ", ".join(available_ports))
	else:
		print("No serial ports detected.")
else:
	try:
		ser = serial.Serial(PORT, BAUDRATE, timeout=TIMEOUT)
		print("Connected to:", ser.name)
		ser.close()
	except serial.SerialException as e:
		print(f"Failed to open {PORT}: {e}")
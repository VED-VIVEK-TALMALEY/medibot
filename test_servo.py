
import serial
import time

# --- Configuration ---
# Try to find the NodeMCU port automatically, or set it manually
# Common ports on Windows are COM3, COM4, etc.
# Common ports on Linux are /dev/ttyUSB0, /dev/ttyACM0, etc.
NODEMCU_PORT = None  # Set to your NodeMCU's port, e.g., 'COM4'
BAUD_RATE = 115200

def find_nodemcu_port():
    """Find and return the NodeMCU serial port"""
    try:
        import serial.tools.list_ports
        ports = serial.tools.list_ports.comports()
        print(f"Scanning for NodeMCU... Found {len(ports)} serial ports")
        
        for port in ports:
            print(f"  - Found port: {port.device} - {port.description}")
            desc_lower = port.description.lower() if port.description else ""
            man_lower = (port.manufacturer.lower() if port.manufacturer else "") or ""
            
            identifiers = ['ch340', 'cp210', 'ftdi', 'arduino', 'silicon', 'usb serial']
            
            if any(identifier in desc_lower or identifier in man_lower for identifier in identifiers):
                print(f"--> Found potential NodeMCU on {port.device}")
                return port.device
        
        if ports:
            print(f"No specific NodeMCU identifier found. Using the first available port: {ports[0].device}")
            return ports[0].device
            
        return None
    except Exception as e:
        print(f"Error finding NodeMCU port: {e}")
        return None

def test_servo():
    """
    Directly sends servo commands to the NodeMCU to test its functionality.
    """
    global NODEMCU_PORT
    
    print("--- NodeMCU Servo Test Script ---")

    # Find NodeMCU port if not set
    if not NODEMCU_PORT:
        NODEMCU_PORT = find_nodemcu_port()

    if not NODEMCU_PORT:
        print("\nError: Could not find NodeMCU serial port.")
        print("Please specify the port manually in the NODEMCU_PORT variable.")
        return

    print(f"\nAttempting to connect to NodeMCU on {NODEMCU_PORT} at {BAUD_RATE} baud...")

    try:
        # Connect to NodeMCU
        ser = serial.Serial(NODEMCU_PORT, BAUD_RATE, timeout=2)
        time.sleep(2)  # Wait for the connection to establish
        
        print("Successfully connected to NodeMCU.")
        
        # Read any initial messages from NodeMCU
        if ser.in_waiting > 0:
            initial_message = ser.read(ser.in_waiting).decode('utf-8', errors='ignore')
            print("\n--- Initial NodeMCU Message ---")
            print(initial_message)
            print("-----------------------------\n")

    except serial.SerialException as e:
        print(f"\nError: Could not connect to {NODEMCU_PORT}. Please check the port and connection.")
        print(f"Details: {e}")
        if "Access is denied" in str(e) or "PermissionError" in str(e):
            print("\n********************************************************************************")
            print("** HINT: The serial port is likely in use by another program. **")
            print("** 1. Stop the Flask web application (prescription-parser/app.py). **")
            print("** 2. Close the Arduino IDE Serial Monitor. **")
            print("** 3. Then run this script again. **")
            print("********************************************************************************")
        return

    # --- Interactive Servo Control ---
    print("--- Interactive Servo Control ---")
    print("Enter an angle (0-180) to move the servo.")
    print("Type 'center', 'left', 'right', or 'status'.")
    print("Type 'exit' to quit.")

    try:
        while True:
            command = input("\nEnter command > ").strip().upper()

            if command == 'EXIT':
                break
            
            if command in ['CENTER', 'LEFT', 'RIGHT', 'STATUS']:
                full_command = f"SERVO_{command}"
            elif command.isdigit():
                angle = int(command)
                if 0 <= angle <= 180:
                    full_command = f"SERVO_{angle}"
                else:
                    print("Invalid angle. Please enter a value between 0 and 180.")
                    continue
            else:
                print("Invalid command. Please enter an angle or one of the keywords.")
                continue

            # Send the command to NodeMCU
            print(f"Sending command: {full_command}")
            ser.write(f"{full_command}\n".encode('utf-8'))
            ser.flush()
            
            # Wait a moment for the response
            time.sleep(0.5)
            
            # Read the response from NodeMCU
            response = ""
            if ser.in_waiting > 0:
                response = ser.read(ser.in_waiting).decode('utf-8', errors='ignore').strip()
            
            if response:
                print(f"NodeMCU Response:\n---\n{response}\n---")
            else:
                print("No response from NodeMCU (this might be normal).")

    except KeyboardInterrupt:
        print("\nExiting test script.")
    finally:
        if 'ser' in locals() and ser.is_open:
            ser.close()
            print("Serial port closed.")

if __name__ == '__main__':
    test_servo()

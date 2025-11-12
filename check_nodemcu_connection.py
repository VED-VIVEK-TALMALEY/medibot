#!/usr/bin/env python3
"""
Quick script to check if NodeMCU is connected and detectable
Run this to verify your NodeMCU connection before testing the website
"""

import serial.tools.list_ports

print("=" * 60)
print("NodeMCU Connection Checker")
print("=" * 60)
print()

# List all COM ports
print("Scanning for COM ports...")
print("-" * 60)
ports = serial.tools.list_ports.comports()

if not ports:
    print("❌ No COM ports found!")
    print("\nMake sure your NodeMCU is plugged in via USB")
else:
    print(f"✓ Found {len(ports)} COM port(s):")
    print()
    
    for i, port in enumerate(ports, 1):
        print(f"{i}. Device: {port.device}")
        print(f"   Description: {port.description}")
        print(f"   Manufacturer: {port.manufacturer}")
        print(f"   VID: {port.vid}, PID: {port.pid}")
        print()
    
    # Check for common NodeMCU identifiers
    print("-" * 60)
    print("Checking for NodeMCU...")
    nodemcu_found = False
    
    for port in ports:
        desc_lower = port.description.lower()
        if any(identifier in desc_lower for identifier in ['ch340', 'cp210', 'ftdi', 'arduino', 'usb']):
            nodemcu_found = True
            print(f"✓ Potential NodeMCU found on: {port.device}")
            print(f"  Description: {port.description}")
    
    if not nodemcu_found:
        print("⚠ No obvious NodeMCU detected, but a COM port is available")
        print("  This might still work - try connecting anyway")

print()
print("=" * 60)
print("Next Steps:")
print("1. If you see a COM port above, note the port name (e.g., COM3)")
print("2. Open Arduino IDE and upload nodemcu_example.ino")
print("3. Close Arduino Serial Monitor")
print("4. Start your Flask app: python prescription-parser/app.py")
print("5. Go to http://localhost:5000 and click 'Connect'")
print("=" * 60)



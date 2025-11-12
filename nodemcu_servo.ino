/*
 * NodeMCU Servo Control for Smart Medicine Dispenser
 * Compatible with Flask web application
 * 
 * This code:
 * - Listens for servo commands via Serial (USB)
 * - Controls servo motor based on medication detected
 * - Responds to commands from the website
 * - Sends notifications via Blynk
 */

#define BLYNK_PRINT Serial
#include <ESP8266WiFi.h>
#include <BlynkSimpleEsp8266.h>
#include <Servo.h>

// --- Blynk Configuration ---
// You should get Auth Token in the Blynk App.
// Go to the Project Settings (nut icon).
char auth[] = "YOUR_BLYNK_AUTH_TOKEN";

// Your WiFi credentials.
// Set password to "" for open networks.
char ssid[] = "YOUR_WIFI_SSID";
char pass[] = "YOUR_WIFI_PASSWORD";

// --- Hardware Configuration ---
#define BAUD_RATE 115200
#define SERVO_PIN D1  // Servo signal pin on NodeMCU
#define BUTTON_PIN 0  // Onboard FLASH button pin (GPIO0)

// --- Servo & Button Objects ---
Servo servo;
int servoAngle = 90;
bool servoAttached = false;

bool buttonPressed = false;
bool lastButtonState = HIGH;
unsigned long lastDebounceTime = 0;
unsigned long debounceDelay = 50;
bool waitingForButtonPress = false;

void setup() {
  // --- Serial & Blynk Initialization ---
  Serial.begin(BAUD_RATE);
  Serial.setTimeout(1000);
  delay(1000);

  Serial.println("Connecting to WiFi...");
  WiFi.begin(ssid, pass);
  int wifi_attempts = 0;
  while (WiFi.status() != WL_CONNECTED && wifi_attempts < 20) {
    delay(500);
    Serial.print(".");
    wifi_attempts++;
  }

  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("\nWiFi connection failed!");
  } else {
    Serial.println("\nWiFi connected!");
    Serial.print("IP address: ");
    Serial.println(WiFi.localIP());
  }

  Serial.println("Connecting to Blynk...");
  Blynk.begin(auth, ssid, pass);
  int blynk_attempts = 0;
  while (Blynk.connect() == false && blynk_attempts < 20) {
    delay(500);
    Serial.print(".");
    blynk_attempts++;
  }

  if (!Blynk.connected()) {
    Serial.println("\nBlynk connection failed!");
  } else {
    Serial.println("\nBlynk connected!");
  }
  
  // --- Hardware Initialization ---
  pinMode(BUTTON_PIN, INPUT_PULLUP);
  delay(200);
  lastButtonState = digitalRead(BUTTON_PIN);

  servo.attach(SERVO_PIN);
  servoAttached = true;
  servo.write(servoAngle);

  // --- Ready Message ---
  Serial.println("\n\n=================================");
  Serial.println("Smart Medicine Dispenser Ready!");
  Serial.println("=================================");
  Serial.println("NodeMCU Connected via USB Serial & Blynk");
  Serial.print("Servo Pin: D");
  Serial.println(SERVO_PIN);
  Serial.print("Button Pin: GPIO");
  Serial.println(BUTTON_PIN);
  Serial.println("=================================\n");
  Serial.flush();
}

void loop() {
  Blynk.run();
  checkButtonState();

  if (Serial.available() > 0) {
    String command = Serial.readStringUntil('\n');
    command.trim();
    if (command.length() > 0) {
      command.toUpperCase();
      processCommand(command);
      Serial.flush();
    }
  }

  if (waitingForButtonPress) {
    if (digitalRead(BUTTON_PIN) == LOW) {
      Serial.println("BUTTON_PRESSED");
      Blynk.notify("Button Pressed!");
      waitingForButtonPress = false;
      buttonPressed = false;
      Serial.flush();
    }
  }
  
  delay(50);
}

void processCommand(String command) {
  Serial.println("");
  Serial.print("> ");
  Serial.println(command);
  
  // Notify Blynk that a command was received
  String notification = "Received command: " + command;
  Blynk.notify(notification);

  if (command == "CHECK_BUTTON" || command == "BUTTON_STATUS") {
    bool currentState = (digitalRead(BUTTON_PIN) == LOW);
    checkButtonState();
    Serial.print("BUTTON_STATUS:");
    Serial.println(currentState ? "PRESSED" : "RELEASED");
    
  } else if (command == "WAIT_BUTTON") {
    waitingForButtonPress = true;
    buttonPressed = false;
    Serial.println("WAIT_BUTTON:Waiting");
    
  } else if (command.startsWith("SERVO_")) {
    String angleStr = command.substring(6);
    
    if (angleStr == "LEFT") {
      rotateServo(0);
      Serial.println("OK LEFT: 0°");
    } else if (angleStr == "RIGHT") {
      rotateServo(180);
      Serial.println("OK RIGHT: 180°");
    } else if (angleStr == "CENTER") {
      rotateServo(90);
      Serial.println("OK CENTER: 90°");
    } else if (angleStr == "STATUS") {
      printServoStatus();
    } else {
      int angle = angleStr.toInt();
      if (angle >= 0 && angle <= 180) {
        rotateServo(angle);
        Serial.print("OK ANGLE: ");
        Serial.print(angle);
        Serial.println("°");
      } else {
        Serial.print("ERROR: Invalid angle (0-180°). Parsed value: ");
        Serial.println(angle);
      }
    }
  } else {
    Serial.print("ERROR: Unknown command ");
    Serial.println(command);
  }
  
  Serial.flush();
}

void rotateServo(int angle) {
  if (angle < 0) angle = 0;
  if (angle > 180) angle = 180;
  
  servoAngle = angle;
  
  if (!servoAttached) {
    servo.attach(SERVO_PIN);
    servoAttached = true;
  }
  
  servo.write(servoAngle);
  delay(20);
}

void printServoStatus() {
  Serial.print("STATUS Angle:");
  Serial.print(servoAngle);
  Serial.println("°");
  Serial.print("STATUS Pin:D");
  Serial.println(SERVO_PIN);
  Serial.print("STATUS Attached:");
  Serial.println(servoAttached ? "Yes" : "No");
  bool btnState = (digitalRead(BUTTON_PIN) == LOW);
  Serial.print("STATUS Button:");
  Serial.println(btnState ? "PRESSED" : "RELEASED");
  Serial.flush();
}

void checkButtonState() {
  int reading = digitalRead(BUTTON_PIN);
  
  if (reading != lastButtonState) {
    lastDebounceTime = millis();
  }
  
  if ((millis() - lastDebounceTime) > debounceDelay) {
    if (reading == LOW && lastButtonState == HIGH) {
      buttonPressed = true;
    }
    lastButtonState = reading;
  }
}

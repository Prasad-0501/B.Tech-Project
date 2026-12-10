/*
 * SmartGuard Multi-Modal Surveillance — Arduino IoT Buzzer, Gate Servo & Status LEDs
 * ===================================================================================
 * Hardware Wiring (Arduino Uno + 400-pt Breadboard):
 *   - 5V Buzzer (+)         -> D8   | (-) -> Breadboard GND rail
 *   - Servo Signal (Orange) -> D9   | Red -> +5V rail | Brown -> GND rail
 *   - Green LED (+)         -> 220R -> D10 | (-) -> GND rail (Normal / Gate Open)
 *   - Red LED (+)           -> 220R -> D11 | (-) -> GND rail (Alert / Gate Locked)
 *
 * Serial Commands (9600 baud):
 *   '1' or "ON"         -> Start alarm buzzer & flash Red LED
 *   '0' or "OFF"        -> Stop alarm buzzer
 *   "G1" / "GATE_CLOSE" -> Close gate servo (90 deg)
 *   "G0" / "GATE_OPEN"  -> Open gate servo (0 deg)
 *   'T' or "TEST"       -> Play 1.2s test beep & flash Red LED
 *   'P' or "PING"       -> Reply SMARTGUARD_IOT_READY
 *   'A' / "ACTIVE"      -> Digital HIGH/LOW mode (Active 5V Buzzer / Relay)
 *   'S' / "PASSIVE"     -> tone() two-tone siren mode (Passive Piezo Buzzer)
 */

#include <Servo.h>

const int BUZZER_PIN = 8;
const int GATE_SERVO_PIN = 9;
const int GREEN_LED_PIN = 10;
const int RED_LED_PIN = 11;
const int STATUS_LED_PIN = LED_BUILTIN;

const int GATE_OPEN_ANGLE = 0;
const int GATE_CLOSE_ANGLE = 90;

Servo gateServo;
bool alarmActive = false;
bool gateClosed = false;
bool passiveMode = false;
unsigned long autoTestUntil = 0;
unsigned long lastTick = 0;
bool pulseState = false;
String rxBuffer = "";

void syncIdleLeds() {
  if (gateClosed) {
    digitalWrite(GREEN_LED_PIN, LOW);
    digitalWrite(RED_LED_PIN, HIGH);
  } else {
    digitalWrite(GREEN_LED_PIN, HIGH);
    digitalWrite(RED_LED_PIN, LOW);
  }
}

void stopHardwareSound() {
  noTone(BUZZER_PIN);
  digitalWrite(BUZZER_PIN, LOW);
  digitalWrite(STATUS_LED_PIN, LOW);
  pulseState = false;
  syncIdleLeds();
}

void setGateClosed(bool closeGate) {
  gateClosed = closeGate;
  gateServo.write(closeGate ? GATE_CLOSE_ANGLE : GATE_OPEN_ANGLE);
  if (!alarmActive) {
    syncIdleLeds();
  }
}

void updateAlarmOutput() {
  unsigned long now = millis();
  if (autoTestUntil > 0 && now >= autoTestUntil) {
    autoTestUntil = 0;
    alarmActive = false;
    stopHardwareSound();
    return;
  }

  if (!alarmActive) {
    return;
  }

  // Dual-step cadence every 220 ms: buzzer + flashing Red LED
  if (now - lastTick >= 220) {
    lastTick = now;
    pulseState = !pulseState;
    digitalWrite(STATUS_LED_PIN, pulseState ? HIGH : LOW);
    digitalWrite(GREEN_LED_PIN, LOW);
    digitalWrite(RED_LED_PIN, pulseState ? HIGH : LOW);

    if (passiveMode) {
      tone(BUZZER_PIN, pulseState ? 2400 : 1650);
    } else {
      digitalWrite(BUZZER_PIN, pulseState ? HIGH : LOW);
    }
  }
}

void handleCommand(String cmd) {
  cmd.trim();
  cmd.toUpperCase();
  if (cmd.length() == 0) {
    return;
  }

  if (cmd == "1" || cmd == "ON" || cmd == "ALARM_ON") {
    autoTestUntil = 0;
    alarmActive = true;
    lastTick = 0;
    Serial.println("ACK:ON");
  } else if (cmd == "0" || cmd == "OFF" || cmd == "ALARM_OFF") {
    autoTestUntil = 0;
    alarmActive = false;
    stopHardwareSound();
    Serial.println("ACK:OFF");
  } else if (cmd == "G1" || cmd == "GATE_CLOSE") {
    setGateClosed(true);
    Serial.println("ACK:GATE_CLOSED");
  } else if (cmd == "G0" || cmd == "GATE_OPEN") {
    setGateClosed(false);
    Serial.println("ACK:GATE_OPEN");
  } else if (cmd == "T" || cmd == "TEST") {
    alarmActive = true;
    autoTestUntil = millis() + 1200;
    lastTick = 0;
    Serial.println("ACK:TEST");
  } else if (cmd == "A" || cmd == "ACTIVE") {
    stopHardwareSound();
    passiveMode = false;
    lastTick = 0;
    Serial.println("ACK:MODE_ACTIVE");
  } else if (cmd == "S" || cmd == "PASSIVE") {
    stopHardwareSound();
    passiveMode = true;
    lastTick = 0;
    Serial.println("ACK:MODE_PASSIVE");
  } else if (cmd == "P" || cmd == "PING") {
    Serial.println("SMARTGUARD_IOT_READY");
  }
}

void setup() {
  pinMode(BUZZER_PIN, OUTPUT);
  pinMode(GREEN_LED_PIN, OUTPUT);
  pinMode(RED_LED_PIN, OUTPUT);
  pinMode(STATUS_LED_PIN, OUTPUT);

  gateServo.attach(GATE_SERVO_PIN);
  gateServo.write(GATE_OPEN_ANGLE);
  gateClosed = false;
  stopHardwareSound();

  Serial.begin(9600);
  delay(200);
  Serial.println("SMARTGUARD_IOT_READY");
}

void loop() {
  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    // Single-character fast commands act immediately; multi-char ("G1", "G0", etc.) wait for newline
    if (rxBuffer.length() == 0 && (c == '1' || c == '0' || c == 'T' || c == 'P' || c == 'A' || c == 'S')) {
      handleCommand(String(c));
    } else if (c == '\n' || c == '\r') {
      handleCommand(rxBuffer);
      rxBuffer = "";
    } else if (rxBuffer.length() < 32) {
      rxBuffer += c;
      String upper = rxBuffer;
      upper.toUpperCase();
      if (upper == "G1" || upper == "G0") {
        handleCommand(upper);
        rxBuffer = "";
      }
    }
  }

  updateAlarmOutput();
}

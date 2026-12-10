"""
SmartGuard IoT Buzzer & Siren Controller
========================================
Bridges Module 4/5 security alerts to:
  1. Physical Arduino USB-Serial Buzzer / 5V Relay Siren (D8 & GND)
  2. Browser Web Audio API Siren telemetry state
  3. Optional Windows PC Speaker fallback (winsound)

All serial I/O runs thread-safely and asynchronously so the 30 FPS camera
pipeline is never blocked even if the Arduino resets or disconnects.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from typing import Any, Dict, List, Optional

try:
    import serial
    import serial.tools.list_ports
    HAS_PYSERIAL = True
except Exception:
    serial = None
    HAS_PYSERIAL = False

try:
    import winsound
    HAS_WINSOUND = True
except Exception:
    winsound = None
    HAS_WINSOUND = False


SIREN_ACTIONS = frozenset({
    "TRIGGER_EMERGENCY_SIREN_PROTOCOL",
    "LOCK_SECTOR_DOORS_AND_SOUND_ALARM",
    "LOCKDOWN_ALL_SECTORS_AND_DISPATCH_ARMED_SECURITY",
    "ALERT_SECURITY_THEFT_IN_PROGRESS_AND_INTERCEPT_FLEEING_SUSPECT",
    "DISPATCH_SECURITY_PATROL_PHYSICAL_ALTERCATION",
})

LOCK_ACTIONS = frozenset({
    "LOCK_SECTOR_DOORS_AND_SOUND_ALARM",
    "LOCKDOWN_ALL_SECTORS_AND_DISPATCH_ARMED_SECURITY",
    "ALERT_SECURITY_THEFT_IN_PROGRESS_AND_INTERCEPT_FLEEING_SUSPECT",
})


class SmartGuardIoTController:
    """Thread-safe controller for Arduino USB-Serial buzzer & alarm state."""

    def __init__(
        self,
        port: Optional[str] = None,
        baudrate: int = 9600,
        max_continuous_s: float = 12.0,
        clear_delay_s: float = 2.0,
    ) -> None:
        self._preferred_port = port or os.environ.get("SMARTGUARD_ARDUINO_PORT") or None
        self._baudrate = baudrate
        self._max_continuous_s = max_continuous_s
        self._clear_delay_s = clear_delay_s

        self._lock = threading.RLock()
        self._ser: Optional[Any] = None
        self._port_name: Optional[str] = None
        self._port_desc: str = "Not connected"
        self._handshake_ok: bool = False
        self._last_error: str = ""

        self._armed: bool = True
        self._browser_enabled: bool = True
        self._pc_speaker_enabled: bool = False
        self._buzzer_mode: str = "active"  # "active" (5V/relay HIGH-LOW) or "passive" (tone)

        self._buzzer_active: bool = False
        self._hw_on: bool = False
        self._gate_closed: bool = False
        self._gate_auto_lock: bool = True
        self._gate_open_cooldown_until: float = 0.0
        self._trigger_reason: str = "IDLE"
        self._alarm_started_at: float = 0.0
        self._last_trigger_seen_at: float = 0.0
        self._test_until: float = 0.0
        self._silenced_until: float = 0.0
        self._last_buzz_ended_at: float = 0.0

        self._stop_event = threading.Event()
        self._pc_thread: Optional[threading.Thread] = None
        self._connect_thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------
    # Lifecycle & Serial Auto-Discovery
    # ------------------------------------------------------------------
    def start(self) -> None:
        """Starts background Arduino connection and PC speaker monitor."""
        self._stop_event.clear()
        self._start_connect_async()
        if self._pc_thread is None or not self._pc_thread.is_alive():
            self._pc_thread = threading.Thread(target=self._pc_beep_loop, daemon=True)
            self._pc_thread.start()

    def stop(self) -> None:
        """Silences buzzer, stops worker threads, and closes serial port."""
        self._stop_event.set()
        with self._lock:
            self._set_alarm_state_locked(False, "SHUTDOWN")
            self._close_serial_locked()
        if self._pc_thread and self._pc_thread.is_alive():
            self._pc_thread.join(timeout=1.0)

    def reconnect(self, port: Optional[str] = None) -> Dict[str, Any]:
        """Re-scans COM ports and reconnects cleanly."""
        with self._lock:
            if port:
                self._preferred_port = port
            self._close_serial_locked()
        self._connect_sync()
        return self.get_state()

    def _start_connect_async(self) -> None:
        if self._connect_thread and self._connect_thread.is_alive():
            return
        self._connect_thread = threading.Thread(target=self._connect_sync, daemon=True)
        self._connect_thread.start()

    @staticmethod
    def list_candidate_ports() -> List[Dict[str, str]]:
        if not HAS_PYSERIAL:
            return []
        candidates: List[Dict[str, str]] = []
        for p in serial.tools.list_ports.comports():
            desc = f"{p.description or ''} {p.manufacturer or ''} {p.hwid or ''}".lower()
            score = 0
            if "2341" in desc or "arduino" in desc:
                score = 3
            elif "ch340" in desc or "cp210" in desc or "ftdi" in desc or "usb serial" in desc:
                score = 2
            elif "bluetooth" in desc or "intel" in desc:
                score = 0
            else:
                score = 1
            if score > 0:
                candidates.append({
                    "device": p.device,
                    "description": p.description or p.device,
                    "score": str(score),
                })
        candidates.sort(key=lambda x: int(x["score"]), reverse=True)
        return candidates

    def _connect_sync(self) -> None:
        if not HAS_PYSERIAL:
            with self._lock:
                self._last_error = "pyserial not installed"
                self._port_desc = "pyserial missing"
            return

        target_port = self._preferred_port
        target_desc = target_port or ""
        if not target_port:
            ports = self.list_candidate_ports()
            if not ports:
                with self._lock:
                    self._port_name = None
                    self._port_desc = "No Arduino USB port detected"
                    self._handshake_ok = False
                    self._last_error = ""
                return
            target_port = ports[0]["device"]
            target_desc = ports[0]["description"]

        try:
            ser = serial.Serial(target_port, self._baudrate, timeout=0.35, write_timeout=0.35)
        except Exception as exc:
            with self._lock:
                self._port_name = target_port
                self._port_desc = target_desc
                self._handshake_ok = False
                self._last_error = f"Open failed on {target_port}: {exc}"
            return

        # Arduino Uno resets over DTR when serial opens; wait briefly for bootloader
        time.sleep(1.8)
        handshake = False
        try:
            boot_lines = ser.read_all().decode("utf-8", errors="ignore")
            if "SMARTGUARD_IOT_READY" in boot_lines:
                handshake = True
            else:
                ser.reset_input_buffer()
                ser.write(b"P\n")
                ser.flush()
                deadline = time.time() + 1.0
                acc = ""
                while time.time() < deadline:
                    chunk = ser.read(64).decode("utf-8", errors="ignore")
                    if chunk:
                        acc += chunk
                        if "SMARTGUARD_IOT_READY" in acc or "ACK:" in acc:
                            handshake = True
                            break
        except Exception:
            handshake = False

        with self._lock:
            self._close_serial_locked()
            self._ser = ser
            self._port_name = target_port
            self._port_desc = target_desc
            self._handshake_ok = handshake
            self._last_error = "" if handshake else "Port open — upload smartguard_buzzer.ino via Arduino IDE"
            mode_cmd = b"S\n" if self._buzzer_mode == "passive" else b"A\n"
            self._write_serial_locked(mode_cmd)
            self._write_serial_locked(b"G1\n" if self._gate_closed else b"G0\n")
            if self._buzzer_active:
                self._write_serial_locked(b"1\n")
                self._hw_on = True

    def _close_serial_locked(self) -> None:
        if self._ser is not None:
            try:
                if self._ser.is_open:
                    self._ser.close()
            except Exception:
                pass
            self._ser = None
        self._hw_on = False
        self._handshake_ok = False

    def _write_serial_locked(self, payload: bytes) -> bool:
        if self._ser is None or not getattr(self._ser, "is_open", False):
            return False
        try:
            self._ser.write(payload)
            self._ser.flush()
            return True
        except Exception as exc:
            self._last_error = f"Serial write failed: {exc}"
            self._close_serial_locked()
            return False

    # ------------------------------------------------------------------
    # Alarm Logic & Surveillance Integration
    # ------------------------------------------------------------------
    def _set_alarm_state_locked(self, active: bool, reason: str) -> None:
        now = time.time()
        if active and not self._armed:
            active = False
            reason = "MUTED"

        if active:
            if not self._buzzer_active:
                self._alarm_started_at = now
            self._buzzer_active = True
            self._trigger_reason = reason
            if not self._hw_on:
                if self._write_serial_locked(b"1\n"):
                    self._hw_on = True
        else:
            if self._buzzer_active:
                self._last_buzz_ended_at = now
            self._buzzer_active = False
            self._trigger_reason = reason
            if self._hw_on or (self._ser is not None and self._ser.is_open):
                self._write_serial_locked(b"0\n")
            self._hw_on = False

    def update_from_surveillance(
        self,
        threat_level: str,
        decided_action: str = "MONITOR_ONLY",
        fused_score: float = 0.05,
        behavior: str = "",
    ) -> None:
        """Updates alarm and gate lock state from Module 4 Fusion and Module 5 LLM actions."""
        now = time.time()
        t_lvl = str(threat_level or "NORMAL").upper()
        act = str(decided_action or "MONITOR_ONLY").upper()
        beh = str(behavior or "").upper()

        with self._lock:
            is_theft_or_lock = (
                beh == "THEFT_SNATCHING_ROBBERY"
                or act in LOCK_ACTIONS
                or t_lvl == "CRITICAL"
            )
            if (
                self._gate_auto_lock
                and is_theft_or_lock
                and not self._gate_closed
                and now >= self._gate_open_cooldown_until
            ):
                self._gate_closed = True
                self._write_serial_locked(b"G1\n")

            # Manual test beep has priority until its timer expires
            if self._test_until > 0.0:
                if now < self._test_until:
                    return
                self._test_until = 0.0
                self._set_alarm_state_locked(False, "IDLE")

            is_critical = (t_lvl == "CRITICAL") or (act in SIREN_ACTIONS) or (beh == "THEFT_SNATCHING_ROBBERY")
            if is_critical:
                if now < self._silenced_until:
                    self._set_alarm_state_locked(False, "SILENCED_COOLDOWN")
                    return
                # Auto-cutoff protection after continuous max duration
                if self._buzzer_active and (now - self._alarm_started_at) >= self._max_continuous_s:
                    self._silenced_until = now + 8.0
                    self._set_alarm_state_locked(False, "AUTO_COOLDOWN")
                    return
                self._last_trigger_seen_at = now
                reason = (
                    "THEFT_SNATCHING_ROBBERY"
                    if beh == "THEFT_SNATCHING_ROBBERY"
                    else (act if act in SIREN_ACTIONS else f"CRITICAL_THREAT ({fused_score:.2f})")
                )
                self._set_alarm_state_locked(True, reason)
            else:
                if self._buzzer_active and (now - self._last_trigger_seen_at) >= self._clear_delay_s:
                    self._set_alarm_state_locked(False, "IDLE")

    def trigger_test(self, duration_s: float = 1.5) -> Dict[str, Any]:
        """Rings hardware + browser buzzer briefly for testing/demo."""
        with self._lock:
            now = time.time()
            self._silenced_until = 0.0
            self._test_until = now + max(0.4, min(float(duration_s), 5.0))
            self._last_trigger_seen_at = now
            self._alarm_started_at = now
            self._buzzer_active = True
            self._trigger_reason = "MANUAL_TEST"
            if self._handshake_ok:
                self._hw_on = self._write_serial_locked(b"T\n")
            else:
                self._hw_on = self._write_serial_locked(b"1\n")
            return self.get_state()

    def silence(self, cooldown_s: float = 12.0) -> Dict[str, Any]:
        """Immediately stops buzzer and suppresses auto-retrigger for cooldown_s."""
        with self._lock:
            self._test_until = 0.0
            self._silenced_until = time.time() + max(0.0, float(cooldown_s))
            self._set_alarm_state_locked(False, "MANUAL_SILENCE")
            return self.get_state()

    def set_armed(self, armed: bool) -> Dict[str, Any]:
        with self._lock:
            self._armed = bool(armed)
            if not self._armed:
                self._test_until = 0.0
                self._set_alarm_state_locked(False, "MUTED")
            else:
                self._silenced_until = 0.0
                if not self._buzzer_active:
                    self._trigger_reason = "IDLE"
            return self.get_state()

    def set_browser_enabled(self, enabled: bool) -> Dict[str, Any]:
        with self._lock:
            self._browser_enabled = bool(enabled)
            return self.get_state()

    def set_pc_speaker_enabled(self, enabled: bool) -> Dict[str, Any]:
        with self._lock:
            self._pc_speaker_enabled = bool(enabled)
            return self.get_state()

    def set_buzzer_mode(self, mode: str) -> Dict[str, Any]:
        norm = "passive" if str(mode).strip().lower() == "passive" else "active"
        with self._lock:
            self._buzzer_mode = norm
            cmd = b"S\n" if norm == "passive" else b"A\n"
            self._write_serial_locked(cmd)
            return self.get_state()

    def close_gate(self) -> Dict[str, Any]:
        """Closes automatic gate servo (90 deg) and illuminates Red LED."""
        with self._lock:
            self._gate_open_cooldown_until = 0.0
            self._gate_closed = True
            self._write_serial_locked(b"G1\n")
            return self.get_state()

    def open_gate(self, cooldown_s: float = 10.0) -> Dict[str, Any]:
        """Opens automatic gate servo (0 deg) and sets brief auto-relock cooldown."""
        with self._lock:
            self._gate_open_cooldown_until = time.time() + max(0.0, float(cooldown_s))
            self._gate_closed = False
            self._write_serial_locked(b"G0\n")
            return self.get_state()

    def set_gate_auto_lock(self, enabled: bool) -> Dict[str, Any]:
        with self._lock:
            self._gate_auto_lock = bool(enabled)
            return self.get_state()

    def should_damp_live_mic(self, audio_source: str) -> bool:
        """Prevents laptop mic YAMNet from self-triggering on active buzzer sound."""
        if str(audio_source or "").lower() != "mic":
            return False
        with self._lock:
            if self._buzzer_active:
                return True
            return (time.time() - self._last_buzz_ended_at) < 1.2

    def get_state(self) -> Dict[str, Any]:
        with self._lock:
            now = time.time()
            # Expire test state cleanly when telemetry is polled
            if self._test_until > 0.0 and now >= self._test_until:
                self._test_until = 0.0
                self._set_alarm_state_locked(False, "IDLE")

            hw_connected = bool(self._ser is not None and getattr(self._ser, "is_open", False))
            return {
                "pyserial_ready": HAS_PYSERIAL,
                "arduino_connected": hw_connected,
                "arduino_ready": hw_connected and self._handshake_ok,
                "port": self._port_name,
                "port_desc": self._port_desc,
                "last_error": self._last_error,
                "armed": self._armed,
                "browser_enabled": self._browser_enabled,
                "pc_speaker_enabled": self._pc_speaker_enabled,
                "buzzer_mode": self._buzzer_mode,
                "buzzer_active": self._buzzer_active,
                "gate_closed": self._gate_closed,
                "gate_auto_lock": self._gate_auto_lock,
                "led_state": "RED_FLASH" if self._buzzer_active else ("RED_SOLID" if self._gate_closed else "GREEN_ON"),
                "trigger_reason": self._trigger_reason,
                "silenced_remaining_s": round(max(0.0, self._silenced_until - now), 1),
            }

    def _pc_beep_loop(self) -> None:
        """Optional Windows PC speaker tone when pc_speaker_enabled is turned on."""
        while not self._stop_event.is_set():
            should_beep = False
            with self._lock:
                should_beep = self._buzzer_active and self._pc_speaker_enabled and self._armed
            if should_beep and HAS_WINSOUND:
                try:
                    winsound.Beep(2200, 180)
                    time.sleep(0.12)
                    continue
                except Exception:
                    pass
            time.sleep(0.15)

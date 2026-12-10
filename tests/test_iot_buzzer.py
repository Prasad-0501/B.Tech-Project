import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from fastapi.testclient import TestClient

from modules.iot_buzzer import SmartGuardIoTController
import run_surveillance as rs


class _FakeSerial:
    def __init__(self) -> None:
        self.is_open = True
        self.writes = []

    def write(self, data: bytes) -> int:
        self.writes.append(data)
        return len(data)

    def flush(self) -> None:
        pass

    def close(self) -> None:
        self.is_open = False


def test_controller_triggers_on_critical_and_llm_siren_actions() -> None:
    ctrl = SmartGuardIoTController(clear_delay_s=0.05)
    fake = _FakeSerial()
    ctrl._ser = fake
    ctrl._port_name = "COM_FAKE"
    ctrl._handshake_ok = True

    # Normal baseline stays silent
    ctrl.update_from_surveillance("NORMAL", "MONITOR_ONLY", 0.05)
    assert ctrl.get_state()["buzzer_active"] is False
    assert fake.writes == []

    # CRITICAL threat turns buzzer ON immediately
    ctrl.update_from_surveillance("CRITICAL", "MONITOR_ONLY", 0.92)
    st = ctrl.get_state()
    assert st["buzzer_active"] is True
    assert fake.writes[-1] == b"1\n"

    # Returning to NORMAL clears after clear_delay_s
    time.sleep(0.08)
    ctrl.update_from_surveillance("NORMAL", "MONITOR_ONLY", 0.05)
    st = ctrl.get_state()
    assert st["buzzer_active"] is False
    assert fake.writes[-1] == b"0\n"

    # Module 5 SIREN / LOCKDOWN action triggers buzzer even if threat text is WARNING
    ctrl.update_from_surveillance("WARNING", "TRIGGER_EMERGENCY_SIREN_PROTOCOL", 0.78)
    assert ctrl.get_state()["buzzer_active"] is True
    assert fake.writes[-1] == b"1\n"

    # Lock sector alarm action also triggers buzzer
    ctrl.silence(cooldown_s=0.05)
    assert ctrl.get_state()["buzzer_active"] is False
    assert fake.writes[-1] == b"0\n"
    time.sleep(0.08)
    ctrl.update_from_surveillance("WARNING", "LOCK_SECTOR_DOORS_AND_SOUND_ALARM", 0.85)
    assert ctrl.get_state()["buzzer_active"] is True


def test_mute_mode_and_mic_damping() -> None:
    ctrl = SmartGuardIoTController()
    fake = _FakeSerial()
    ctrl._ser = fake
    ctrl._handshake_ok = True

    ctrl.set_buzzer_mode("passive")
    assert fake.writes[-1] == b"S\n"
    ctrl.set_buzzer_mode("active")
    assert fake.writes[-1] == b"A\n"

    ctrl.trigger_test(duration_s=0.6)
    assert ctrl.get_state()["buzzer_active"] is True
    assert ctrl.should_damp_live_mic("Mic") is True
    assert ctrl.should_damp_live_mic("siren_alarm.wav") is False

    ctrl.set_armed(False)
    st = ctrl.get_state()
    assert st["armed"] is False
    assert st["buzzer_active"] is False
    assert fake.writes[-1] == b"0\n"

    ctrl.update_from_surveillance("CRITICAL", "LOCK_SECTOR_DOORS_AND_SOUND_ALARM", 0.99)
    assert ctrl.get_state()["buzzer_active"] is False


def test_fastapi_iot_endpoints_and_dashboard_html() -> None:
    orig = rs.IOT_BUZZER
    fake_ctrl = SmartGuardIoTController()
    fake = _FakeSerial()
    fake_ctrl._ser = fake
    fake_ctrl._port_name = "COM_TEST"
    fake_ctrl._handshake_ok = True
    rs.IOT_BUZZER = fake_ctrl
    try:
        client = TestClient(rs.app)
        res = client.get("/api/iot/status")
        assert res.status_code == 200
        assert res.json()["iot"]["port"] == "COM_TEST"

        res = client.post("/api/iot/buzzer/test")
        assert res.status_code == 200
        assert res.json()["iot"]["buzzer_active"] is True
        assert fake.writes[-1] == b"T\n"

        res = client.post("/api/iot/buzzer/silence")
        assert res.status_code == 200
        assert res.json()["iot"]["buzzer_active"] is False
        assert fake.writes[-1] == b"0\n"

        res = client.post("/api/iot/buzzer/mode?mode=passive")
        assert res.status_code == 200
        assert res.json()["iot"]["buzzer_mode"] == "passive"

        res = client.post("/api/iot/buzzer/arm?enabled=false")
        assert res.status_code == 200
        assert res.json()["iot"]["armed"] is False

        res = client.post("/api/iot/gate/close")
        assert res.status_code == 200
        assert res.json()["iot"]["gate_closed"] is True
        assert res.json()["iot"]["led_state"] == "RED_SOLID"
        assert b"G1\n" in fake.writes

        res = client.post("/api/iot/gate/open")
        assert res.status_code == 200
        assert res.json()["iot"]["gate_closed"] is False
        assert res.json()["iot"]["led_state"] == "GREEN_ON"
        assert b"G0\n" in fake.writes

        res = client.post("/api/iot/gate/auto?enabled=false")
        assert res.status_code == 200
        assert res.json()["iot"]["gate_auto_lock"] is False

        home = client.get("/")
        assert home.status_code == 200
        assert "IoT Smart Buzzer, Gate & LEDs" in home.text
        assert "/api/iot/gate/close" in home.text
    finally:
        rs.IOT_BUZZER = orig


def test_auto_gate_closes_on_theft_and_stays_locked_when_silenced() -> None:
    ctrl = SmartGuardIoTController(clear_delay_s=0.05)
    fake = _FakeSerial()
    ctrl._ser = fake
    ctrl._port_name = "COM_FAKE"
    ctrl._handshake_ok = True

    ctrl.update_from_surveillance("WARNING", "MONITOR_ONLY", 0.55, behavior="RUNNING_FLEEING")
    assert ctrl.get_state()["gate_closed"] is False

    # Theft automatically locks gate + rings buzzer + sets RED_FLASH LED state
    ctrl.update_from_surveillance(
        "CRITICAL",
        "ALERT_SECURITY_THEFT_IN_PROGRESS_AND_INTERCEPT_FLEEING_SUSPECT",
        0.94,
        behavior="THEFT_SNATCHING_ROBBERY",
    )
    st = ctrl.get_state()
    assert st["gate_closed"] is True
    assert st["buzzer_active"] is True
    assert st["led_state"] == "RED_FLASH"
    assert b"G1\n" in fake.writes

    # Silencing the buzzer keeps the gate safely locked closed until operator opens it
    st2 = ctrl.silence(cooldown_s=5.0)
    assert st2["buzzer_active"] is False
    assert st2["gate_closed"] is True
    assert st2["led_state"] == "RED_SOLID"

    st3 = ctrl.open_gate(cooldown_s=5.0)
    assert st3["gate_closed"] is False
    assert st3["led_state"] == "GREEN_ON"
    assert b"G0\n" in fake.writes


if __name__ == "__main__":
    test_controller_triggers_on_critical_and_llm_siren_actions()
    print("PASS  test_controller_triggers_on_critical_and_llm_siren_actions")
    test_mute_mode_and_mic_damping()
    print("PASS  test_mute_mode_and_mic_damping")
    test_fastapi_iot_endpoints_and_dashboard_html()
    print("PASS  test_fastapi_iot_endpoints_and_dashboard_html")
    test_auto_gate_closes_on_theft_and_stays_locked_when_silenced()
    print("PASS  test_auto_gate_closes_on_theft_and_stays_locked_when_silenced")
    print("\nAll IoT buzzer & gate tests passed!")

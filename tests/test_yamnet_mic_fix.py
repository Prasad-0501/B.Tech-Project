"""
Tests for YAMNet microphone device fallback, stereo-array channel selection,
48kHz/44.1kHz -> 16kHz resampling, and quiet-speech gain recovery.
Run: python tests/test_yamnet_mic_fix.py
"""

import sys
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import modules.m3_audio_ast as m3  # noqa: E402


def test_to_mono_picks_loudest_channel():
    stereo = np.zeros((4000, 2), dtype=np.float32)
    stereo[:, 1] = 0.05 * np.sin(np.linspace(0, 20 * np.pi, 4000))
    mono = m3._to_mono(stereo)
    assert mono.shape == (4000,)
    assert float(np.max(np.abs(mono))) > 0.04


def test_resample_48k_and_44k_to_16k():
    t48 = np.linspace(0, 0.25, 12000, endpoint=False, dtype=np.float32)
    sig48 = np.sin(2 * np.pi * 200 * t48)
    out48 = m3._resample_to(sig48, 48000, 16000)
    assert len(out48) == 4000

    t44 = np.linspace(0, 0.25, 11025, endpoint=False, dtype=np.float32)
    sig44 = np.sin(2 * np.pi * 200 * t44)
    out44 = m3._resample_to(sig44, 44100, 16000)
    assert abs(len(out44) - 4000) <= 2


def test_ranked_devices_skips_stereo_mix_and_prefers_mme():
    fake_devs = [
        {"name": "Stereo Mix (Realtek)", "max_input_channels": 2, "default_samplerate": 48000.0, "hostapi": 0},
        {"name": "Mic WDM", "max_input_channels": 2, "default_samplerate": 48000.0, "hostapi": 2},
        {"name": "Mic MME", "max_input_channels": 2, "default_samplerate": 44100.0, "hostapi": 0},
        {"name": "Default Dead Mic", "max_input_channels": 1, "default_samplerate": 16000.0, "hostapi": 1},
    ]
    fake_apis = [{"name": "MME"}, {"name": "Windows DirectSound"}, {"name": "Windows WDM-KS"}]

    class FakeSD:
        class default:
            device = [3, 0]

        @staticmethod
        def query_devices():
            return fake_devs

        @staticmethod
        def query_hostapis():
            return fake_apis

    with patch.object(m3, "sd", FakeSD), patch.object(m3, "HAS_SOUNDDEVICE", True):
        ranked = m3._ranked_input_devices()
    names = [r[1] for r in ranked]
    assert "Stereo Mix (Realtek)" not in names
    assert names[0] == "Default Dead Mic"
    assert names.index("Mic MME") < names.index("Mic WDM")


def test_fallback_from_dead_default_to_48k_stereo_quiet_mic():
    fake_devs = [
        {"name": "Dead Default Mic", "max_input_channels": 1, "default_samplerate": 16000.0, "hostapi": 0},
        {"name": "Working Array Mic", "max_input_channels": 2, "default_samplerate": 48000.0, "hostapi": 0},
    ]
    fake_apis = [{"name": "MME"}]

    class FakeInputStream:
        def __init__(self, device=None, samplerate=16000, channels=1, dtype="float32", blocksize=4000):
            self.device = device
            self.sr = samplerate
            self.ch = channels
            self.phase = 0

        def start(self):
            pass

        def stop(self):
            pass

        def close(self):
            pass

        def read(self, frames):
            # Dead default returns 1-LSB dither; Working Array only works at 48kHz stereo on ch1
            if self.device == 0:
                return np.full((frames, self.ch), 2e-5, dtype=np.float32), False
            if self.device == 1 and self.sr != 48000:
                raise RuntimeError("Invalid sample rate")
            t = (np.arange(frames, dtype=np.float32) + self.phase) / float(self.sr)
            self.phase += frames
            out = np.zeros((frames, self.ch), dtype=np.float32)
            # Quiet speech-range fundamental + harmonics (~ -45 dB before gentle gain)
            sig = 0.0055 * (
                np.sin(2 * np.pi * 165 * t)
                + 0.6 * np.sin(2 * np.pi * 330 * t)
                + 0.35 * np.sin(2 * np.pi * 495 * t)
            )
            out[:, -1] = sig
            time.sleep(0.02)
            return out, False

    class FakeSD:
        class default:
            device = [0, 0]

        @staticmethod
        def query_devices():
            return fake_devs

        @staticmethod
        def query_hostapis():
            return fake_apis

        InputStream = FakeInputStream

    with patch.object(m3, "sd", FakeSD), patch.object(m3, "HAS_SOUNDDEVICE", True):
        mgr = m3.AudioStreamManager()
        deadline = time.time() + 5.0
        st = mgr.get_state()
        while time.time() < deadline and not st.get("voice_detected"):
            time.sleep(0.1)
            st = mgr.get_state()
        mgr.stop()

    assert "Working Array Mic" in st["source"], f"Expected fallback mic, got {st['source']}"
    assert st["db_level"] > -40.0, f"Expected boosted voice level > -40 dB, got {st['db_level']}"
    assert st["voice_detected"] is True, f"Expected voice_detected=True, got {st}"


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS  {name}")
    print("\nAll YAMNet mic fix tests passed!")

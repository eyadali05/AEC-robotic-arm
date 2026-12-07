"""
v12.24 sound feedback: short musical "earcons" synthesised in code (no audio files), played on the laptop's
default speaker from a background thread, so the control loop never waits for a sound.

Meaning of the notes (rising = good / going, falling = problem, high & tiny = "I hear you"):
    ready         C5 G5            voice recognition loaded - you can talk to the arm
    listen        A5               the microphone is open (you pressed ENTER): speak now
    speech_start  C6 (tiny)        your voice was detected (kept short and quiet so it does not disturb you)
    heard         E5 G5            you stopped talking: understanding what you said
    searching     C5 E5 G5         the object name is understood: searching for it
    found         G5 C6            object located: the pick starts
    success       C5 E5 G5 C6      object picked up
    done          E5 G5 C6~        placed and back home: task complete
    ack           G5               command accepted (e.g. HOME)
    nothing       A4 A4            nothing (understandable) was heard
    fail          E4 C4            could not do it (not understood, not found, not reachable, pick failed)
    stop          C4~              stopped / cancelled
Backends: sounddevice (Windows / macOS / Linux) -> winsound (Windows, no extra install) -> silent.
"""
from __future__ import annotations

import io
import queue
import threading
import time
import wave
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

SR = 44100
_SEMI = {"C": -9, "C#": -8, "D": -7, "D#": -6, "E": -5, "F": -4, "F#": -3, "G": -2, "G#": -1, "A": 0, "A#": 1, "B": 2}

# name -> [(note, seconds, relative loudness)]
EARCONS: Dict[str, List[Tuple[str, float, float]]] = {
    "ready":        [("C5", 0.10, 0.8), ("G5", 0.16, 0.8)],
    "listen":       [("A5", 0.12, 0.8)],
    "speech_start": [("C6", 0.05, 0.45)],
    "heard":        [("E5", 0.08, 0.7), ("G5", 0.11, 0.7)],
    "searching":    [("C5", 0.09, 0.8), ("E5", 0.09, 0.8), ("G5", 0.14, 0.8)],
    "found":        [("G5", 0.08, 0.9), ("C6", 0.16, 0.9)],
    "success":      [("C5", 0.08, 0.9), ("E5", 0.08, 0.9), ("G5", 0.08, 0.9), ("C6", 0.26, 1.0)],
    "done":         [("E5", 0.10, 0.8), ("G5", 0.10, 0.8), ("C6", 0.38, 0.85)],
    "ack":          [("G5", 0.10, 0.8)],
    "nothing":      [("A4", 0.08, 0.7), ("A4", 0.10, 0.7)],
    "fail":         [("E4", 0.16, 0.95), ("C4", 0.30, 0.95)],
    "stop":         [("C4", 0.36, 0.9)],
}
GAP_S = 0.025


def note_hz(name: str) -> float:
    """'A4' -> 440 Hz (equal temperament)."""
    pitch, octave = name[:-1], int(name[-1])
    return 440.0 * 2.0 ** ((_SEMI[pitch] + 12 * (octave - 4)) / 12.0)


def synth(notes: Sequence[Tuple[str, float, float]], volume: float = 0.35, sr: int = SR) -> np.ndarray:
    """Soft bell-like tones: sine + a little 2nd/3rd harmonic, 6 ms attack, exponential decay, gentle release."""
    parts = []
    for name, dur, rel in notes:
        n = max(1, int(dur * sr))
        t = np.arange(n) / sr
        f = note_hz(name)
        tone = np.sin(2 * np.pi * f * t) + 0.22 * np.sin(4 * np.pi * f * t) + 0.08 * np.sin(6 * np.pi * f * t)
        env = np.minimum(1.0, t / 0.006) * np.exp(-t / max(0.35 * dur + 0.03, 1e-3))
        rel_n = min(n, int(0.012 * sr))
        env[-rel_n:] *= np.linspace(1.0, 0.0, rel_n)
        parts.append((tone * env * rel).astype(np.float32))
        parts.append(np.zeros(int(GAP_S * sr), dtype=np.float32))
    wave_ = np.concatenate(parts) if parts else np.zeros(1, np.float32)
    peak = float(np.max(np.abs(wave_))) or 1.0
    return (wave_ / peak * float(np.clip(volume, 0.0, 1.0))).astype(np.float32)


def to_wav_bytes(samples: np.ndarray, sr: int = SR) -> bytes:
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


class SoundPlayer:
    """Non-blocking earcon player. play(name) returns immediately; sounds play one after another."""

    def __init__(self, cfg: Optional[dict] = None):
        cfg = dict(cfg or {})
        self.enabled = bool(cfg.get("enabled", True))
        self.volume = float(cfg.get("volume", 0.35))
        self.device = cfg.get("device", None)
        self.backend = "none"
        self.reason = ""
        self._busy_until = 0.0
        self._q: "queue.Queue[str]" = queue.Queue(maxsize=8)
        self._cache: Dict[str, np.ndarray] = {name: synth(n, self.volume) for name, n in EARCONS.items()}
        self.history: List[Tuple[float, str]] = []          # (time, name) - diagnostics / tests
        if not self.enabled:
            self.reason = "sound feedback disabled (sound.enabled = false)"
            return
        self._sd = None
        try:
            import sounddevice as sd                        # bundles PortAudio on Windows
            sd.query_devices(kind="output")
            self._sd, self.backend = sd, "sounddevice"
        except Exception as e:                              # no PortAudio / no output device
            try:
                import winsound                              # noqa: F401  (Windows standard library)
                self.backend = "winsound"
            except Exception:
                self.reason = f"no audio output available ({e})"
        if self.backend != "none":
            threading.Thread(target=self._run, daemon=True, name="sound").start()
        print(f"[SOUND] feedback backend: {self.backend}{' - ' + self.reason if self.reason else ''}")

    @property
    def available(self) -> bool:
        return self.backend != "none"

    def busy(self, margin_s: float = 0.15) -> bool:
        """True while a sound plays (+margin): the voice detector ignores the speaker's own notes."""
        return time.monotonic() < self._busy_until + margin_s

    def duration(self, name: str) -> float:
        w = self._cache.get(name)
        return 0.0 if w is None else len(w) / SR

    def play(self, name: str) -> None:
        if name not in self._cache:
            return
        self.history.append((time.time(), name))
        del self.history[:-50]
        if not self.available:
            return
        # mark busy immediately (before the thread starts the sound) so the microphone ignores it
        self._busy_until = max(self._busy_until, time.monotonic()) + self.duration(name)
        try:
            self._q.put_nowait(name)
        except queue.Full:
            pass

    def _run(self):
        while True:
            name = self._q.get()
            w = self._cache[name]
            try:
                if self.backend == "sounddevice":
                    self._sd.play(w, SR, device=self.device, blocking=True)
                else:
                    import winsound
                    winsound.PlaySound(to_wav_bytes(w), winsound.SND_MEMORY)
            except Exception as e:
                print(f"[SOUND] playback failed ({self.backend}): {e}")
                time.sleep(0.2)

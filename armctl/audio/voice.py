"""
v12.24 voice input: laptop microphone -> speech detection -> offline speech-to-text (faster-whisper) -> the SAME
command pipeline as a typed System> line (LLM object extraction -> search -> pick).

Flow (push-to-talk, the default):  press ENTER in the camera window -> "listen" note -> speak
    -> your voice is detected ("speech_start" note) -> 0.8 s of silence ends it ("heard" note) -> transcribed
    -> the text is handled exactly like a typed command.
voice.mode = "continuous" listens all the time instead (no key; louder rooms may trigger it by accident).

Threads (nothing here touches the app or the robot; results go out through `events`, a thread-safe queue):
    PortAudio callback -> raw blocks -> processing thread (resample to 16 kHz, 30 ms frames, EnergyVAD)
    -> transcription thread (faster-whisper on the CPU, int8; model downloaded once into weights/whisper).
"""
from __future__ import annotations

import collections
import os
import queue
import re
import threading
import time
from typing import Callable, Deque, List, Optional, Tuple

import numpy as np

SR = 16000                       # Whisper's sample rate
FRAME = 480                      # 30 ms frames

# Whisper sometimes "hears" these in noise or silence; they are never commands.
_HALLUCINATIONS = {"", "you", "thank you", "thanks", "thank you for watching", "thanks for watching", "bye",
                   "okay", "ok", "uh", "um", "hmm", "so", "the", "a"}


def frame_db(x: np.ndarray) -> float:
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))) if len(x) else 0.0
    return 20.0 * np.log10(max(rms, 1e-7))


class EnergyVAD:
    """
    Adaptive energy speech detector on 30 ms frames. The background level (noise floor) is tracked continuously
    (follows quiet rooms fast, loud steady noise slowly); speech = several frames clearly above it.
    feed(frame) -> None | "start" | ("end", audio) | ("short", None)
    """

    def __init__(self, margin_db: float = 10.0, min_db: float = -52.0, start_frames: int = 3,
                 end_silence_s: float = 0.8, min_speech_s: float = 0.35, max_speech_s: float = 8.0,
                 preroll_s: float = 0.3):
        self.margin_db, self.min_db = float(margin_db), float(min_db)
        self.start_frames = int(start_frames)
        self.end_frames = max(1, int(round(end_silence_s / (FRAME / SR))))
        self.min_frames = max(1, int(round(min_speech_s / (FRAME / SR))))
        self.max_frames = max(2, int(round(max_speech_s / (FRAME / SR))))
        self.noise_db = -60.0
        self._n_noise = 0
        self.in_speech = False
        self._above = 0
        self._below = 0
        self._pre: Deque[np.ndarray] = collections.deque(maxlen=max(1, int(round(preroll_s / (FRAME / SR)))))
        self._buf: List[np.ndarray] = []
        self._voiced = 0

    @property
    def start_db(self) -> float:
        return max(self.noise_db + self.margin_db, self.min_db)

    @property
    def end_db(self) -> float:
        return max(self.noise_db + self.margin_db - 4.0, self.min_db - 4.0)

    def track_noise(self, db: float) -> None:
        self._n_noise += 1
        if self._n_noise <= 1:
            self.noise_db = float(np.clip(db, -90.0, -15.0))     # first frame: start from the real room level
            return
        # quieter -> follow fast; louder -> follow within ~1 s (a noisy hall), but not instantly (speech)
        a = 0.2 if db < self.noise_db else 0.04
        self.noise_db = float(np.clip(self.noise_db + a * (db - self.noise_db), -90.0, -15.0))

    def reset(self) -> None:
        self.in_speech, self._above, self._below, self._voiced = False, 0, 0, 0
        self._buf = []
        self._pre.clear()

    def feed(self, frame: np.ndarray, allow_start: bool = True):
        db = frame_db(frame)
        if not self.in_speech:
            self._pre.append(frame)
            if self._n_noise == 0:
                self.track_noise(db)                               # learn the room before anything else
                return None
            if allow_start and db > self.start_db:
                self._above += 1
                if self._above >= self.start_frames:
                    self.in_speech = True
                    self._buf = list(self._pre)
                    self._below, self._voiced = 0, self._above
                    return "start"
            else:
                self._above = 0
                self.track_noise(db)
            return None
        self._buf.append(frame)
        if db > self.end_db:
            self._below = 0
            self._voiced += 1
        else:
            self._below += 1
        if self._below >= self.end_frames or len(self._buf) >= self.max_frames:
            audio = np.concatenate(self._buf).astype(np.float32)
            voiced = self._voiced
            self.reset()
            if voiced < self.min_frames:
                return ("short", None)
            return ("end", audio)
        return None


class Transcriber:
    """faster-whisper, loaded in the background (first run downloads the model into weights/whisper)."""

    def __init__(self, cfg: dict, base_dir: str):
        self.cfg = cfg
        self.base_dir = base_dir
        self.model = None
        self.state = "loading"            # loading | ready | error
        self.error = ""
        self.desc = ""

    def load(self) -> None:
        try:
            from faster_whisper import WhisperModel
        except Exception as e:
            self.state, self.error = "error", f"faster-whisper is not installed ({e}) - run: pip install faster-whisper"
            return
        name = str(self.cfg.get("model", "base.en"))
        root = str(self.cfg.get("model_dir", "weights/whisper"))
        root = root if os.path.isabs(root) else os.path.join(self.base_dir, root)
        device = str(self.cfg.get("device", "cpu"))
        ctype = str(self.cfg.get("compute_type", "int8"))
        try:
            os.makedirs(root, exist_ok=True)
            try:                          # use the copy already downloaded, without touching the internet
                self.model = WhisperModel(name, device=device, compute_type=ctype, download_root=root,
                                          local_files_only=True)
            except Exception:
                print(f"[VOICE] downloading speech model '{name}' into {root} (first run only) ...")
                self.model = WhisperModel(name, device=device, compute_type=ctype, download_root=root)
            self.desc = f"faster-whisper {name} ({device}, {ctype})"
            self.state = "ready"
        except Exception as e:
            self.state = "error"
            self.error = (f"could not load the speech model '{name}': {e}. Connect to the internet once and run "
                          f"python tools/check_voice.py")

    def transcribe(self, audio: np.ndarray, prompt: str = "") -> str:
        segs, _info = self.model.transcribe(
            audio.astype(np.float32), language="en", beam_size=int(self.cfg.get("beam_size", 3)),
            initial_prompt=prompt or None, condition_on_previous_text=False, without_timestamps=True,
            vad_filter=False, temperature=0.0)
        out = []
        for s in segs:
            if float(getattr(s, "no_speech_prob", 0.0)) > 0.75 and float(getattr(s, "avg_logprob", 0.0)) < -1.0:
                continue
            out.append(s.text)
        return " ".join(t.strip() for t in out).strip()


def clean_transcript(text: str) -> str:
    """'' for empty / typical Whisper noise phantoms, else the text without surrounding quotes."""
    t = str(text or "").strip().strip("\"'").strip()
    key = re.sub(r"[^a-z ]+", "", t.lower()).strip()
    return "" if key in _HALLUCINATIONS else t


class VoiceInput:
    """
    Owns the microphone. arm() (push-to-talk) / always listening (continuous). Emits events into `self.events`:
        ("state", text) ("ready", desc) ("error", msg) ("listening",) ("speech_start",) ("heard",)
        ("transcript", text) ("nothing", why)
    `is_speaker_busy()` (from the SoundPlayer) blocks speech *starts* while the arm's own notes play.
    """

    def __init__(self, cfg: dict, base_dir: str, is_speaker_busy: Callable[[], bool] = lambda: False,
                 prompt_fn: Callable[[], str] = lambda: "", transcriber=None):
        self.cfg = dict(cfg or {})
        self.mode = str(self.cfg.get("mode", "push_to_talk")).lower()
        self.events: "queue.Queue[tuple]" = queue.Queue()
        self.is_speaker_busy = is_speaker_busy
        self.prompt_fn = prompt_fn
        self.vad = EnergyVAD(float(self.cfg.get("vad_margin_db", 10.0)), float(self.cfg.get("vad_min_db", -52.0)),
                             end_silence_s=float(self.cfg.get("end_silence_s", 0.8)),
                             min_speech_s=float(self.cfg.get("min_speech_s", 0.35)),
                             max_speech_s=float(self.cfg.get("max_utterance_s", 8.0)))
        self.stt = transcriber if transcriber is not None else Transcriber(self.cfg, base_dir)
        self.state = "starting"
        self._armed_until = 0.0
        self._busy = False                  # transcribing
        self._raw: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=400)
        self._stt_q: "queue.Queue[np.ndarray]" = queue.Queue(maxsize=2)
        self._stream = None
        self._in_sr = SR
        self._carry = np.zeros(0, np.float32)
        self._stop = threading.Event()
        self.mic_desc = ""
        self._t_open = time.monotonic()

    # ---------------------------------------------------------------- public (GUI thread)
    def start(self, open_mic: bool = True) -> None:
        threading.Thread(target=self._load_stt, daemon=True, name="voice-stt-load").start()
        threading.Thread(target=self._stt_loop, daemon=True, name="voice-stt").start()
        if open_mic:
            threading.Thread(target=self._open_mic_and_run, daemon=True, name="voice-mic").start()

    def arm(self) -> Tuple[bool, str]:
        """Push-to-talk: listen for one command (ENTER)."""
        if self.state in ("error", "starting") or self.stt.state != "ready":
            return False, self.status_text()
        if self._busy:
            return False, "still understanding the last command"
        self.vad.reset()
        self._armed_until = time.monotonic() + float(self.cfg.get("listen_timeout_s", 6.0))
        self.events.put(("listening",))
        self._set_state("listening")
        return True, "listening"

    def close(self) -> None:
        self._stop.set()
        try:
            if self._stream is not None:
                self._stream.stop()
                self._stream.close()
        except Exception:
            pass

    def status_text(self) -> str:
        if self.state == "error":
            return "VOICE OFF"
        if self.stt.state == "loading":
            return "VOICE: loading speech model..."
        if self.stt.state == "error":
            return "VOICE OFF (speech model missing)"
        return {"idle": ("VOICE: press ENTER and speak" if self.mode != "continuous" else "VOICE: listening (say a command)"),
                "listening": "VOICE: LISTENING - speak now",
                "speech": "VOICE: hearing you...",
                "thinking": "VOICE: understanding...",
                "starting": "VOICE: starting microphone..."}.get(self.state, f"VOICE: {self.state}")

    # ---------------------------------------------------------------- internals
    def _set_state(self, s: str) -> None:
        self.state = s

    def _load_stt(self) -> None:
        if self.stt.state != "ready":
            self.stt.load()
        if self.stt.state == "ready":
            self.events.put(("ready", getattr(self.stt, "desc", "")))
        else:
            self.events.put(("error", self.stt.error))

    def _open_mic_and_run(self) -> None:
        try:
            import sounddevice as sd
        except Exception as e:
            self._fail(f"microphone library missing ({e}) - run: pip install sounddevice")
            return
        dev = self.cfg.get("input_device", None)
        stream = None
        for sr in (SR, None):
            try:
                if sr is None:
                    info = sd.query_devices(dev, kind="input")
                    sr = int(round(float(info["default_samplerate"])))
                stream = sd.InputStream(samplerate=sr, channels=1, dtype="float32", device=dev,
                                        blocksize=int(sr * 0.03), callback=self._callback)
                stream.start()
                self._in_sr = sr
                break
            except Exception as e:
                stream = None
                last = e
        if stream is None:
            self._fail(f"could not open the microphone: {last}")
            return
        self._stream = stream
        self._t_open = time.monotonic()
        try:
            name = sd.query_devices(dev, kind="input")["name"]
        except Exception:
            name = "default microphone"
        self.mic_desc = f"{name} @ {self._in_sr} Hz"
        print(f"[VOICE] microphone open: {self.mic_desc} (mode {self.mode})")
        self._set_state("idle")
        self._process_loop()

    def _fail(self, msg: str) -> None:
        self._set_state("error")
        self.events.put(("error", msg))

    def _callback(self, indata, frames, t, status):      # PortAudio thread: copy and leave
        try:
            self._raw.put_nowait(indata[:, 0].copy())
        except queue.Full:
            pass

    def _resample(self, x: np.ndarray) -> np.ndarray:
        """Microphone rate -> 16 kHz (only used when the device refuses to record at 16 kHz)."""
        x = x.astype(np.float32)
        if self._in_sr == SR:
            return x
        x = np.concatenate([self._carry, x])
        if self._in_sr % SR == 0:                          # 32 / 48 kHz: average groups (simple anti-alias)
            k = self._in_sr // SR
            n = (len(x) // k) * k
            self._carry = x[n:]
            return x[:n].reshape(-1, k).mean(axis=1).astype(np.float32)
        step = self._in_sr / SR                             # 44.1 kHz etc.: linear interpolation
        n_out = int((len(x) - 1) // step) + 1 if len(x) > 1 else 0
        if n_out < 1:
            self._carry = x
            return np.zeros(0, np.float32)
        y = np.interp(np.arange(n_out) * step, np.arange(len(x)), x).astype(np.float32)
        self._carry = x[int(np.floor(n_out * step)):]
        return y

    def _process_loop(self) -> None:
        pending = np.zeros(0, np.float32)
        while not self._stop.is_set():
            try:
                block = self._raw.get(timeout=0.2)
            except queue.Empty:
                self._check_timeout()
                continue
            pending = np.concatenate([pending, self._resample(block)])
            while len(pending) >= FRAME:
                frame, pending = pending[:FRAME], pending[FRAME:]
                self.process_frame(frame)

    def _check_timeout(self) -> None:
        if self.state == "listening" and time.monotonic() > self._armed_until:
            self.vad.reset()
            self._set_state("idle")
            self.events.put(("nothing", "no speech heard"))

    def process_frame(self, frame: np.ndarray) -> None:
        """One 30 ms frame at 16 kHz (public so tests can feed synthetic audio)."""
        # continuous mode learns the room level for 2 s after the microphone opens before it reacts to anything
        warm = time.monotonic() - self._t_open >= float(self.cfg.get("warmup_s", 2.0))
        listening = (self.mode == "continuous" and warm) or self.state in ("listening", "speech")
        if self._busy or not listening:
            self.vad.feed(frame, allow_start=False)            # keep learning the background level
            self._check_timeout()
            return
        ev = self.vad.feed(frame, allow_start=not self.is_speaker_busy())
        if ev == "start":
            self._set_state("speech")
            self.events.put(("speech_start",))
        elif isinstance(ev, tuple):
            if ev[0] == "end":
                self._busy = True
                self._set_state("thinking")
                self.events.put(("heard",))
                try:
                    self._stt_q.put_nowait(ev[1])
                except queue.Full:
                    self._busy = False
            else:                                              # too short (cough, click): keep listening
                self._set_state("listening" if self.mode != "continuous" else "idle")
        else:
            self._check_timeout()

    def _stt_loop(self) -> None:
        while not self._stop.is_set():
            try:
                audio = self._stt_q.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                t0 = time.time()
                text = clean_transcript(self.stt.transcribe(audio, self.prompt_fn()))
                print(f"[VOICE] transcribed {len(audio)/SR:.1f}s of audio in {time.time()-t0:.2f}s: '{text}'")
                self.events.put(("transcript", text) if text else ("nothing", "could not understand that"))
            except Exception as e:
                self.events.put(("nothing", f"speech recognition failed: {e}"))
            finally:
                self._busy = False
                self.vad.reset()
                self._set_state("idle")

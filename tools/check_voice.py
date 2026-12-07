#!/usr/bin/env python3
"""
v12.24: test voice + sound ONCE before using them with the arm (no robot needed; run with internet the first time):

    pip install faster-whisper sounddevice
    python tools/check_voice.py               # speaker notes, microphone level, speech model download, 2 test commands
    python tools/check_voice.py --list        # list audio devices (use the index/name in voice.input_device)

What it does:
  1. plays every feedback note (you should hear them on the laptop speaker) and names each one
  2. downloads the speech model into weights/whisper (first time only, ~145 MB for base.en) and loads it
  3. opens the microphone, shows the room level, then: press ENTER, say e.g. "pick the blue cube"
     -> prints what was heard and the object the LLM extracted (if Ollama is running), exactly like the app.
"""
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from armctl.audio.sounds import EARCONS, SoundPlayer  # noqa: E402
from armctl.audio.voice import VoiceInput  # noqa: E402
from armctl.config import ArmConfig  # noqa: E402

MEANING = {
    "ready": "voice recognition ready", "listen": "microphone open - speak now", "speech_start": "your voice detected",
    "heard": "you stopped talking - understanding", "searching": "object understood - searching",
    "found": "object found - picking", "success": "object picked up", "done": "placed and home - task complete",
    "ack": "command accepted", "nothing": "nothing understandable heard", "fail": "could not do it",
    "stop": "stopped / cancelled",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="list audio devices and exit")
    ap.add_argument("--tries", type=int, default=2)
    a = ap.parse_args()
    try:
        import sounddevice as sd
    except Exception as e:
        print(f"[FAIL] sounddevice missing ({e}). Run: pip install sounddevice")
        return 1
    if a.list:
        print(sd.query_devices())
        return 0
    cfg = ArmConfig(os.path.join(ROOT, "arm_calibration_config_v2.json"))
    print(f"default input : {sd.query_devices(kind='input')['name']}")
    print(f"default output: {sd.query_devices(kind='output')['name']}")

    print("\n1) Feedback notes (listen on the laptop speaker):")
    player = SoundPlayer(cfg.section("sound"))
    if not player.available:
        print(f"[FAIL] no sound output: {player.reason}")
    for name in EARCONS:
        print(f"   {name:13s} - {MEANING.get(name, '')}")
        player.play(name)
        time.sleep(player.duration(name) + 0.45)

    print("\n2) Loading the speech model (the first run downloads it - needs internet once) ...")
    voice = VoiceInput(cfg.section("voice"), ROOT, is_speaker_busy=player.busy,
                       prompt_fn=lambda: "Commands for a robot arm: Pick up the blue cube. Pick up the toy. Go home. Stop.")
    voice.start()
    t0 = time.time()
    ready = False
    while time.time() - t0 < 600:
        try:
            ev = voice.events.get(timeout=0.5)
        except Exception:
            continue
        if ev[0] == "ready":
            print(f"[OK] {ev[1]} loaded in {time.time() - t0:.1f}s")
            player.play("ready")
            ready = True
            break
        if ev[0] == "error":
            print(f"[FAIL] {ev[1]}")
            return 1
    if not ready:
        print("[FAIL] the speech model did not load")
        return 1
    while voice.state == "starting":
        time.sleep(0.1)
    if voice.state == "error":
        print("[FAIL] microphone could not be opened (see message above)")
        return 1
    time.sleep(1.5)
    print(f"\n3) Microphone: {voice.mic_desc} | room background level {voice.vad.noise_db:.0f} dBFS "
          f"(speech must exceed {voice.vad.start_db:.0f} dBFS)")
    extract = None
    try:
        from armctl.command_extractor import extract_target
        C = cfg.section("command")
        extract = lambda text: extract_target(text, model=str(C.get("model")), host=str(C.get("host")),  # noqa: E731
                                              gpu_layers=int(C.get("gpu_layers", 0)), timeout=int(C.get("timeout_s", 45)))
    except Exception:
        pass
    for i in range(a.tries):
        input(f"\n   Try {i + 1}/{a.tries}: press ENTER, then say e.g. 'pick the blue cube' ...")
        ok, why = voice.arm()
        if not ok:
            print(f"[FAIL] {why}")
            continue
        t_end = time.time() + 20
        while time.time() < t_end:
            try:
                ev = voice.events.get(timeout=0.2)
            except Exception:
                continue
            if ev[0] in ("listening", "speech_start", "heard"):
                player.play({"listening": "listen"}.get(ev[0], ev[0]))
                print(f"   ... {ev[0]}")
            elif ev[0] == "nothing":
                player.play("nothing")
                print(f"[--] {ev[1]}")
                break
            elif ev[0] == "transcript":
                print(f'[OK] heard: "{ev[1]}"')
                if extract is not None:
                    try:
                        print(f"[OK] LLM object: '{extract(ev[1])}'")
                        player.play("searching")
                    except Exception as e:
                        print(f"[--] LLM extraction not available here ({e}); the app uses the same Ollama setup")
                break
    voice.close()
    time.sleep(1.0)
    print("\nDone. If the notes and the transcript were right, voice works in the app: press ENTER in the camera "
          "window, then speak.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

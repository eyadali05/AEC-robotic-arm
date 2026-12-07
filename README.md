# AEC-robotic-arm
Repo for Aurora Engineering Club's Autonomous LLM-controlled Pick-and-Place Robotic Arm which won 2nd runner up in UCSI University's 2026 Engineering Fair.
> **A robotic arm that hears what you want, sees the object, picks it up, and places it exactly where you point your finger.**

<table>
  <tr>
    <th align="center">Robot with Competition Certificate</th>
    <th align="center">Robotic Arm & Conveyor Setup</th>
  </tr>
  <tr>
    <td align="center">
      <img src="assets/arm_cert.jpeg" height="360" alt="Robot with Competition Certificate" />
    </td>
    <td align="center">
      <img src="assets/robot_only.jpg" height="360" alt="Robotic Arm & Conveyor Setup" />
    </td>
  </tr>
</table>

## 🏆 Competition Achievement

**🥉 3rd Place (2nd Runner-Up) — UCSI Engineering Fair Competition 2026**

Our project brought together robotics, computer vision, local LLMs, voice interaction, and embedded systems into one cohesive autonomous pick-and-place platform.

## 💡 Why We Built This

Traditional industrial pick-and-place robots rely on rigid, pre-programmed coordinates and fixed object classes. Our goal was to bridge the gap between **modern AI** and **physical mechatronics** by building an intuitive, accessible robotic assistant:

* **Accessible Hardware, Smart Software:** Built from an [AliExpress 6-DOF hobby robotic arm]([https://your-aliexpress-link-here](https://www.aliexpress.com/item/1005005352898104.html?spm=a2g0o.productlist.main.2.634239c8ABNBzJ&algo_pvid=2049f525-8e41-402c-8fb7-c302400b8c68&algo_exp_id=2049f525-8e41-402c-8fb7-c302400b8c68-1&pdp_ext_f=%7B%22order%22%3A%22290%22%2C%22eval%22%3A%221%22%2C%22fromPage%22%3A%22search%22%7D&pdp_npi=6%40dis%21EUR%2170.21%2130.19%21%21%21523.96%21225.30%21%400b15841617905158990327646e0cd9%2112000032717884039%21sea%21IT%210%21ABX%211%210%21n_tag%3A-29910%3Bd%3A44aed501%3Bm03_new_user%3A-29895&curPageLogUid=dswOp4djuKfD&utparam-url=scene%3Asearch%7Cquery_from%3A%7Cx_object_id%3A1005005352898104%7C_p_origin_prod%3A&gatewayAdapt=ita2glo)) (MG996R servos) mounted on a **custom-designed 520 mm linear conveyor rail** (NEMA 17 stepper motor), paired with a **hobbyist HD webcam** on the wrist, an **ESP32-S3**, and a **PCA9685** servo driver.
* **URDF to SIM**: Base 6-DOF arm URDF and meshes adapted from [aliexpress-robot-arm-urdf](https://github.com/lightoshadow/aliexpress-robot-arm-urdf/tree/main) by [@lightoshadow](https://github.com/lightoshadow)
* **Zero-Shot Object Recognition:** Instead of retraining a model for every new item, we use open-vocabulary vision (`YOLOE-26n`) so the arm can recognize and segment arbitrary objects on the fly.
* **Natural Human-Robot Interaction (HRI):** Speak naturally (*"pick the blue box"*), and simply point your fingertip to show the arm where to place it—no manual coordinate entry required.
* **Extended Workspace:** Mounting the 6-DOF arm on a 7th prismatic axis dramatically expands its reach while keeping shoulder torque within safe limits.
* **Real-World Systems Integration:** Making each subsystem work in isolation is straightforward; the true engineering challenge we set out to solve was unifying vision, inverse kinematics, local LLM reasoning, voice I/O, and real-time microcontroller firmware into one reliable system.

## 🧠 System Architecture & Workflow

```mermaid
flowchart LR
    V["🎤 Voice (Push-to-Talk)"] -->|faster-whisper| B["🧠 Qwen 2.5 0.5B (Ollama)"]
    T["⌨️ Terminal"] --> B
    B -->|Target Object| C["👁️ YOLOE-26n + ArUco"]
    C -->|Camera-Primary Closed Loop| D["📐 IK & Rail Planner"]
    D -->|Serial Protocol| E["⚡ ESP32-S3 + PCA9685"]
    E --> F["🦾 6-DOF Arm + NEMA 17 Rail"]
    F -->|Post-Pick Scan| G["✋ MediaPipe Fingertip Tracking"]
    G -->|2s Lock + Hand Withdrawal| D
    B & C & D -.->|State Events| H["🔊 Musical Chime Feedback"]
```

### End-to-End Autonomous Loop

1. **Command Input:** Press `ENTER` and speak (e.g., *"pick the blue cube"*) or type in the terminal. `faster-whisper` (`base.en` on CPU) transcribes the audio, and **Qwen 2.5 0.5B** (running locally via Ollama) extracts the target object.
2. **Camera-Primary Search & Pickup:** The wrist-mounted HD webcam scans the workspace using **YOLOE-26n**. If the object is out of comfortable reach or requires excessive shoulder torque, the custom 7th-axis conveyor rail repositions the arm using camera-primary closed-loop feedback, reconfirms the target, solves constrained Inverse Kinematics (IK), and grasps the object.
3. **Fingertip-Guided Placement:** After pickup, the arm returns to its scan pose, homes the rail, and rotates to the placement view. **MediaPipe Hand Landmarker** (running in an isolated child process) tracks your index fingertip. Holding your finger steady for **2 seconds** locks the target (with an 80 mm forward pointing offset).
4. **Safety Gate & Placement:** Once you withdraw your hand (verified by 1 second of clear frames), the arm plans and executes the placement and plays a completion chime.

### Key Motion & Safety Highlights

* **Shoulder Slew Limiting:** S2 (shoulder) speed is capped at **12 deg/s** and acceleration at **25 deg/s²** in both host software and ESP32 firmware to prevent jerky loads.
* **Torque-Aware Rail Planning:** If a grasp exceeds the shoulder's comfort torque ratio, the planner automatically evaluates rail positions to move the base closer for a lighter lift.
* **Camera-Primary Closed Loop:** Instead of blindly trusting open-loop stepper counts, the wrist webcam re-measures the object in the arm-base frame after every rail move, compensating for mechanical drift or scale error.

## 🧪 Simulation (PyBullet)

Before running on physical hardware, every kinematic update, rail search, and pick-and-place sequence is validated in our **PyBullet** digital twin.

![PyBullet Simulation](assets/pybullet_simulation.png)

## 🚀 Setup & Installation

### 1. Prerequisites

* **Python 3.10+** (recommended inside a dedicated virtual environment)
* **Ollama** installed and running locally with the Qwen 2.5 0.5B model:
  ```bash
  ollama pull qwen2.5:0.5b
  ```
* **Arduino IDE / PlatformIO** for flashing the ESP32-S3 firmware.

### 2. Flash the ESP32-S3 Firmware

Open and flash the servo/stepper controller firmware to your ESP32-S3:
```text
firmware/esp32_pca9685_servo/esp32_pca9685_servo.ino
```

### 3. Install Python Dependencies

```bash
# Clone the repository
git clone https://github.com/<your-username>/<your-repo-name>.git
cd AEC-robotic-arm

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install core, vision, and voice dependencies
pip install -r requirements.txt
pip install mediapipe faster-whisper sounddevice
```

> **Note:** On first run, MediaPipe downloads `weights/hand_landmarker.task` and `check_voice.py` downloads the `base.en` Whisper model (~145 MB) into `weights/whisper`. After that, the system runs fully offline.

### 4. Verify Voice & Audio (No Robot Required)

```bash
python tools/check_voice.py
```

This plays all musical feedback chimes, downloads the Whisper model, and lets you test your microphone + LLM extraction.

## 🎮 Usage

### Dry Run (Simulation Only)

Always validate changes in dry-run mode before powering physical motors:
```bash
python main.py --dry-run
```

### Live Hardware Mode

1. Place the carriage on the physical **HOME** reference mark (the ESP32 boots with the stepper unpowered so you can position it by hand).
2. Launch the controller:
   ```bash
   python main.py
   ```
   The arm glides to `HOME`, and after 3 seconds the rail automatically zeroes and enables.
3. Click the camera window, press **ENTER**, and say your command (e.g., *"pick the blue cube"*), or type it into the `System>` terminal.

### Useful CLI Flags

| Flag | Description |
| :--- | :--- |
| `--dry-run` | Run in PyBullet simulation without sending hardware commands |
| `--voice-continuous` | Always-listening voice mode (no `ENTER` key needed) |
| `--no-voice` / `--no-sound` | Disable voice recognition or musical chime feedback |
| `--no-rail-autohome` | Disable automatic rail homing on startup (use manual `rail home` + `rail confirm`) |

### Voice Commands & Musical Feedback

You can say *"pick the `<object>`"*, *"go home"*, *"stop"* (immediate halt, bypasses LLM), or *"cancel"*.

| Musical Chime | Meaning |
| :--- | :--- |
| **C5 → G5** (rising) | Voice system ready |
| **A5** (single ding) | Microphone open — speak now |
| **E5 → G5** | Speech ended — LLM parsing command |
| **C5 → E5 → G5** | Object understood — searching |
| **G5 → C6** (bright) | Object found — executing pickup |
| **C5 → E5 → G5 → C6** (fanfare) | Object picked up! |
| **E5 → G5 → C6** (long) | Placed / returned home — task complete |
| **E4 → C4** (falling) | Could not complete (not found / unreachable / failed) |
| **Low C4** | Stopped / cancelled |

### Rail Calibration (Optional)

If you need to recalibrate your rail's `steps/mm` or safe travel distance across the JSON config and all URDFs:
```bash
python3 tools/calibrate_rail_scale.py --steps <N> --measured-mm <D> --safe-travel-mm <L>
# Add --apply after reviewing the preview
```

## ⚠️ Safety Notice

* **Supervise all physical runs** and keep a physical Emergency Stop (E-Stop) within reach.
* **MediaPipe is not a safety-rated sensor.** Always keep hands and people outside the entire swept envelope of the arm and linear rail during motion.
* Test new poses and calibration changes with an empty gripper and low speed before handling payloads.

## 👥 Team & Acknowledgments

This project was developed at **UCSI University** for the **UCSI Engineering Fair Competition 2026**.

| Our Team | Competition Group Photo |
| :---: | :---: |
| ![Team Group Photo](assets/group_stage.JPG) | ![Big Group Photo](assets/big_group.jpeg) |

### Team Members

* **Eyad Mohamed**
* **Zeyad Ramadan**
* **Medo Amr**
* **Abdelrahman Saleh**
* **Hoda Khaled**
* **Zeina Amr**


[My Linkedin :)](https://www.linkedin.com/in/eyad-mohamed-363b07238/)

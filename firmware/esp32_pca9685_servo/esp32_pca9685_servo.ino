#include <Wire.h>
#include <Adafruit_PWMServoDriver.h>
#include <AccelStepper.h>   // v12.14: linear rail (P1), same library + DRIVER interface as the tested rail sketch

// ---------------------------------------------------------------------------
// v13 (ESP32-S3 dual core). The serial protocol below is UNCHANGED - the Python app works with v12 and v13.
//   * CORE 0: the stepper. A dedicated FreeRTOS task generates the rail's step pulses, so step timing never
//     waits for servo I2C frames or serial parsing on core 1 (and vice versa).
//   * CORE 1 (Arduino loop): serial protocol + servo output (50 Hz synchronized PCA9685 frames, slew limits).
//   * PCA9685 watchdog: every 250 ms the chip's MODE1/PRESCALE registers are read back. If the board lost power
//     or reset (its outputs are then OFF and every servo goes limp - "the arm collapses"), the chip is
//     re-initialised at once and the last commanded pulses are restored. Each event is reported to the PC as
//     "SYS:PCA_RESET,<count>" so the app can show it (a PCA reset is an ELECTRICAL symptom: servo supply dip,
//     missing common ground, or stepper noise on the I2C wires). All six pulses are also re-sent on every check,
//     so a channel register garbled by noise is corrected within 250 ms (identical values cause no glitch).
//   * I2C at 100 kHz (more robust next to stepper wiring than 400 kHz), 10 ms bus timeout, automatic bus
//     recovery (9 clock pulses + STOP) after repeated I2C errors.
//   * "SYS?" -> SYS:INFO,fw=13,reset=<why the ESP32 last rebooted, e.g. BROWNOUT>,uptime_ms=..,pca_resets=..,
//     i2c_errors=..,i2c_recoveries=..,rail_core=<0 = own core>,loop_max_us=..  (diagnostics for the app)
// ---------------------------------------------------------------------------
#if defined(ARDUINO_ARCH_ESP32)
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <freertos/semphr.h>
#include <esp_system.h>
#define RAIL_ON_OWN_CORE 1
static SemaphoreHandle_t rail_mutex = nullptr;
#define RAIL_LOCK()   do { if (rail_mutex) xSemaphoreTake(rail_mutex, portMAX_DELAY); } while (0)
#define RAIL_UNLOCK() do { if (rail_mutex) xSemaphoreGive(rail_mutex); } while (0)
#define I2C_RECOVERY_PIN_MODE OUTPUT_OPEN_DRAIN
#else
#define RAIL_ON_OWN_CORE 0      // PC host test build: the rail runs from loop() exactly like v12
#define RAIL_LOCK()   do { } while (0)
#define RAIL_UNLOCK() do { } while (0)
#define I2C_RECOVERY_PIN_MODE OUTPUT
#endif

const int I2C_SDA_PIN = 8;
const int I2C_SCL_PIN = 9;
const uint32_t I2C_CLOCK_HZ = 100000;          // v13: 100 kHz (v12: 400 kHz); a 6-servo frame still takes < 3 ms
const unsigned long PCA_CHECK_MS = 250;        // v13: PCA9685 register watchdog period
const int I2C_FAILS_BEFORE_RECOVERY = 3;
unsigned long pca_resets = 0, i2c_errors = 0, i2c_recoveries = 0;
unsigned long last_pca_check_ms = 0;
void noteI2cResult(bool ok);                     // defined below; used by the servo frame writer
int i2c_fail_streak = 0;
unsigned long loop_max_us = 0;

// ---------------------------------------------------------------------------
// Serial protocol (from arm_aruco_controller.py):
//   "P:<s1>,<s2>,<s3>,<s4>,<s5>,<s6>,T:<ms>\n"   pulse widths in microseconds
//   "PING\n"                                     -> replies ESP32_READY / ESP32_ERR
//   "GET\n"   (v11)                              -> replies POS:<s1>,..,<s6>,WARM|COLD
//
// v12.14 linear rail (P1, NEMA17 on a step/dir driver). Namespaced so the servo protocol above is untouched:
//   "RAIL P"          status request                -> RAIL:STAT:<cur>,<tgt>,<running>,<enabled>,<homed>,<fault>
//   "RAIL G<steps>"   absolute move                 -> RAIL:OK:G,<target>   | RAIL:ERR:<code>
//   "RAIL M<delta>"   relative move                 -> RAIL:OK:M,<target>   | RAIL:ERR:<code>
//   "RAIL X"          decelerating stop             -> RAIL:OK:X
//   "RAIL K"          immediate halt (emergency)    -> RAIL:OK:K  (clears HOMED if it halted at speed)
//   "RAIL E1" / "E0"  enable / disable the driver   -> RAIL:OK:E,<0|1>  (E0 also clears HOMED: hand-movable)
//   "RAIL Z"          manual homing confirmation: current position := 0 steps, axis becomes HOMED
//   "RAIL U"          mark NOT HOMED (e.g. before re-homing)
//   "RAIL S<sps>"     max speed (steps/s)           -> RAIL:CFG:<speed>,<accel>,<min>,<max>
//   "RAIL A<sps2>"    acceleration (steps/s^2)      -> RAIL:CFG:...
//   "RAIL L<min>,<max>" software travel limits (inside the hard limits below; not while moving)
//   "RAIL C"          configuration query           -> RAIL:CFG:...
// Error codes: NOT_HOMED, DISABLED, RANGE, RUNNING, BAD_ARG, UNKNOWN_CMD.
// Fault codes in RAIL:STAT: 0 none, 1 link watchdog stop, 2 abrupt halt at speed, 3 travel-limit halt.
// Every accepted command is followed by a RAIL:STAT line; while moving a RAIL:STAT line is sent every 100 ms
// and once more when the move ends. The axis always boots NOT HOMED with the driver DISABLED: a stepper without
// an endstop or encoder cannot know where the carriage is (see docs/RAIL_P1_v12_14.md).
//
// v11 "warm start": if the ESP32 resets while the PCA9685 keeps power (USB re-plug, DTR reset when the PC
// opens the port, re-flashing), the PCA9685 is still driving the servos. The sketch now READS those pulses
// back instead of forcing every servo to 1500 us, so the arm does not jump; Python asks for them with GET
// and starts its motion from the real pose. On a real power-up (COLD) the old behaviour is kept: all servos
// go to 1500 us (HOME) one after another, plus the S4 wiring twitch.
//
// Servo numbering (matches the physical arm, base first):
//   S1 Base -> PCA ch0, S2 Shoulder -> ch1, S3 Elbow -> ch2,
//   S4 Wrist pitch -> ch3, S5 Wrist roll -> ch4, S6 Gripper -> ch5
// If you plugged the servos into different PCA9685 sockets, change SERVO_CH only.
// Servo DIRECTION is handled in Python (arm_calibration_config_v2.json "servo_dir"),
// never here, so there is exactly one place to flip a joint.
// ---------------------------------------------------------------------------

Adafruit_PWMServoDriver pca = Adafruit_PWMServoDriver(0x40);

const int NUM_SERVOS = 6;
const uint8_t SERVO_CH[NUM_SERVOS] = {0, 1, 2, 3, 4, 5};

const uint32_t PCA_OSC_HZ = 27000000;   // must match setOscillatorFrequency() below
const bool BOOT_TWITCH_S4 = true;       // cold boot only: twitch S4 so you can verify the wiring

const float US_MIN = 500.0f;
const float US_MAX = 2500.0f;

float current_us[NUM_SERVOS] = {1500, 1500, 1500, 1500, 1500, 1500};
float start_us[NUM_SERVOS]   = {1500, 1500, 1500, 1500, 1500, 1500};
float target_us[NUM_SERVOS]  = {1500, 1500, 1500, 1500, 1500, 1500};

unsigned long move_start_ms = 0;
unsigned long move_duration_ms = 0;
bool pca_found = false;
bool warm_start = false;

// v12.10: separate fast serial reception from servo output updates. PCA9685 keeps generating 50Hz pulses;
// targets are updated as one synchronized frame. Each channel now has a velocity AND acceleration limit.
// On target reversals the channel decelerates to zero, waits briefly for MG996R gearbox backlash to settle,
// then accelerates in the new direction. This is backlash-aware smoothing, NOT position-feedback compensation:
// without encoders/current sensing, an unknown mechanical dead zone cannot safely be cancelled with a guessed offset.
const float MAX_SLEW_US_PER_MS[NUM_SERVOS] = {0.65f, 0.17f, 0.60f, 0.60f, 0.65f, 0.55f};
const float MAX_ACCEL_US_PER_MS2[NUM_SERVOS] = {0.012f, 0.003f, 0.011f, 0.011f, 0.012f, 0.014f};
const unsigned long REVERSAL_SETTLE_MS[NUM_SERVOS] = {20, 100, 25, 25, 20, 15};
const float REVERSAL_TRIGGER_US = 2.5f;
const float VELOCITY_ZERO_EPS = 0.015f;
const unsigned long SERVO_OUTPUT_PERIOD_MS = 20;
unsigned long last_servo_output_ms = 0;
int16_t last_written_ticks[NUM_SERVOS] = {-1, -1, -1, -1, -1, -1};
float output_velocity_us_ms[NUM_SERVOS] = {0, 0, 0, 0, 0, 0};
int8_t last_motion_dir[NUM_SERVOS] = {0, 0, 0, 0, 0, 0};
bool reversing_dir[NUM_SERVOS] = {false, false, false, false, false, false};
unsigned long reversal_hold_until_ms[NUM_SERVOS] = {0, 0, 0, 0, 0, 0};

// Non-blocking line buffer. The old code used readStringUntil() with a 5 ms timeout,
// which can return HALF a packet if the USB data arrives in two chunks.
char rx_buf[96];
uint8_t rx_len = 0;
bool rx_overflow = false;

// ---------------------------------------------------------------------------
// v12.14 linear rail (P1). Pins from the tested stand-alone rail sketch; they do not collide with the PCA9685
// I2C bus (SDA 8 / SCL 9), the native USB serial pins (19/20) or the ESP32-S3 strapping pins (0, 3, 45, 46).
// ---------------------------------------------------------------------------
const int RAIL_STEP_PIN = 4;
const int RAIL_DIR_PIN  = 5;
const int RAIL_EN_PIN   = 6;
const bool RAIL_EN_ACTIVE_LOW = true;           // A4988 / DRV8825 style: EN LOW = driver enabled
const long RAIL_HARD_MIN_STEPS = 0;             // measured: mechanical zero (manual reference mark)
const long RAIL_HARD_MAX_STEPS = 2600;          // measured: 2600 steps = 520 mm (5 steps/mm)
const float RAIL_DEFAULT_SPEED = 1000.0f;       // steps/s  (tested sketch; Python sends rail.max_speed_sps)
const float RAIL_DEFAULT_ACCEL = 500.0f;        // steps/s^2 (tested sketch; Python sends rail.accel_sps2)
const float RAIL_SPEED_CAP = 1500.0f;           // firmware ceiling for "RAIL S" (300 mm/s)
const float RAIL_ACCEL_CAP = 2000.0f;           // firmware ceiling for "RAIL A"
const float RAIL_KEEP_HOME_SPEED = 150.0f;      // "RAIL K" faster than this -> steps may be lost -> NOT HOMED
const unsigned long RAIL_REPORT_MS = 100;       // telemetry period while moving
const unsigned long RAIL_LINK_TIMEOUT_MS = 1500;// moving and no serial line from the PC for this long -> stop

AccelStepper rail(AccelStepper::DRIVER, RAIL_STEP_PIN, RAIL_DIR_PIN);
bool rail_enabled = false;
bool rail_homed = false;
bool rail_was_running = false;
long rail_min_steps = RAIL_HARD_MIN_STEPS;
long rail_max_steps = RAIL_HARD_MAX_STEPS;
uint8_t rail_fault = 0;
unsigned long rail_last_report_ms = 0;
unsigned long last_rx_ms = 0;                   // any complete line from the PC (P:, GET, RAIL ...)

uint8_t g_prescale = 131;   // PRESCALE register value in use (read back from the chip)

// Pulse conversion uses the prescale actually programmed in the chip (including warm starts).
uint16_t pulseToTicks(float us) {
  us = constrain(us, US_MIN, US_MAX);
  uint32_t ticks = (uint32_t)(us * (float)PCA_OSC_HZ / ((float)(g_prescale + 1) * 1000000.0f) + 0.5f);
  if (ticks > 4095) ticks = 4095;
  return (uint16_t)ticks;
}

// Single-channel write is retained for cold boot and unusual channel remaps.
void writeServoUS(uint8_t ch, float us) {
  uint16_t ticks = pulseToTicks(us);
  Wire.beginTransmission(0x40);
  Wire.write((uint8_t)(0x06 + 4 * ch));
  Wire.write((uint8_t)0x00);                     // ON_L
  Wire.write((uint8_t)0x00);                     // ON_H
  Wire.write((uint8_t)(ticks & 0xFF));           // OFF_L
  Wire.write((uint8_t)((ticks >> 8) & 0x0F));    // OFF_H
  Wire.endTransmission();
}

// Update the six standard contiguous servo channels atomically. A single STOP condition applies the
// new pulse widths together rather than issuing six separately-timed I2C writes. If SERVO_CH is remapped,
// safely fall back to individual channel writes instead of overwriting unrelated PCA9685 channels.
bool writeServoFrameUS(const float us[NUM_SERVOS]) {
  uint16_t ticks[NUM_SERVOS];
  bool contiguous = true;
  bool changed = false;
  for (int i = 0; i < NUM_SERVOS; i++) {
    ticks[i] = pulseToTicks(us[i]);
    if (SERVO_CH[i] != i) contiguous = false;
    if ((int16_t)ticks[i] != last_written_ticks[i]) changed = true;
  }
  if (!changed) return true;

  if (contiguous) {
    // 1-byte register pointer + 24 data bytes fits the 32-byte Wire transmit buffer.
    Wire.beginTransmission(0x40);
    Wire.write((uint8_t)0x06);  // LED0_ON_L; PCA9685 auto-increment must be enabled
    for (int i = 0; i < NUM_SERVOS; i++) {
      Wire.write((uint8_t)0x00);                       // ON_L
      Wire.write((uint8_t)0x00);                       // ON_H
      Wire.write((uint8_t)(ticks[i] & 0xFF));          // OFF_L
      Wire.write((uint8_t)((ticks[i] >> 8) & 0x0F));   // OFF_H
    }
    uint8_t status = Wire.endTransmission();
    noteI2cResult(status == 0);
    if (status != 0) return false;                 // retried on the next 20 ms frame (ticks not cached)
    for (int i = 0; i < NUM_SERVOS; i++) last_written_ticks[i] = (int16_t)ticks[i];
    return true;
  }

  for (int i = 0; i < NUM_SERVOS; i++) {
    if ((int16_t)ticks[i] != last_written_ticks[i]) {
      writeServoUS(SERVO_CH[i], us[i]);
      last_written_ticks[i] = (int16_t)ticks[i];
    }
  }
  return true;
}

void cacheCurrentPulseTicks() {
  for (int i = 0; i < NUM_SERVOS; i++) {
    last_written_ticks[i] = (int16_t)pulseToTicks(current_us[i]);
  }
}

bool checkPCA9685() {
  Wire.beginTransmission(0x40);
  return (Wire.endTransmission() == 0);
}

// ---- raw register access (used BEFORE the library re-initialises the chip) ----
bool pcaRead(uint8_t reg, uint8_t *buf, uint8_t n) {
  Wire.beginTransmission(0x40);
  Wire.write(reg);
  if (Wire.endTransmission(false) != 0) return false;
  if (Wire.requestFrom((uint8_t)0x40, n) != n) return false;
  for (uint8_t i = 0; i < n; i++) buf[i] = Wire.read();
  return true;
}

// If the PCA9685 is already running (oscillator awake, 50 Hz-ish prescale, sane pulses on every channel),
// read the pulses it is outputting right now. Returns true and fills out_us on success.
bool readRunningPulses(float out_us[NUM_SERVOS]) {
  uint8_t mode1 = 0, prescale = 0;
  if (!pcaRead(0x00, &mode1, 1) || !pcaRead(0xFE, &prescale, 1)) return false;
  if (mode1 & 0x10) return false;                 // SLEEP bit set -> chip was just powered / not running
  if (prescale < 100 || prescale > 160) return false;  // not ~50 Hz
  for (int i = 0; i < NUM_SERVOS; i++) {
    uint8_t r[4];
    if (!pcaRead(0x06 + 4 * SERVO_CH[i], r, 4)) return false;
    if (r[3] & 0x10) return false;                // channel fully OFF
    uint16_t on = ((r[1] & 0x0F) << 8) | r[0];
    uint16_t off = ((r[3] & 0x0F) << 8) | r[2];
    uint16_t ticks = (off - on) & 0x0FFF;
    float us = (float)ticks * (prescale + 1) * 1000000.0f / (float)PCA_OSC_HZ;
    if (us < 400.0f || us > 2600.0f) return false;
    out_us[i] = us;
  }
  return true;
}

const char *resetReasonText() {
#if defined(ARDUINO_ARCH_ESP32)
  switch (esp_reset_reason()) {
    case ESP_RST_POWERON:   return "POWERON";
    case ESP_RST_EXT:       return "EXTERNAL";
    case ESP_RST_SW:        return "SOFTWARE";
    case ESP_RST_PANIC:     return "PANIC";
    case ESP_RST_INT_WDT:   return "INT_WDT";
    case ESP_RST_TASK_WDT:  return "TASK_WDT";
    case ESP_RST_WDT:       return "WDT";
    case ESP_RST_DEEPSLEEP: return "DEEPSLEEP";
    case ESP_RST_BROWNOUT:  return "BROWNOUT";
    case ESP_RST_SDIO:      return "SDIO";
    default:                return "OTHER";
  }
#else
  return "HOST";
#endif
}

void sendSysInfo() {
  Serial.print("SYS:INFO,fw=13,reset=");
  Serial.print(resetReasonText());
  Serial.print(",uptime_ms=");
  Serial.print((unsigned long)millis());
  Serial.print(",pca_resets=");
  Serial.print(pca_resets);
  Serial.print(",i2c_errors=");
  Serial.print(i2c_errors);
  Serial.print(",i2c_recoveries=");
  Serial.print(i2c_recoveries);
  Serial.print(",rail_core=");
  Serial.print(RAIL_ON_OWN_CORE ? 0 : -1);
  Serial.print(",loop_max_us=");
  Serial.println(loop_max_us);
  loop_max_us = 0;
}

void i2cBegin() {
  Wire.begin(I2C_SDA_PIN, I2C_SCL_PIN);
  Wire.setClock(I2C_CLOCK_HZ);
#if defined(ARDUINO_ARCH_ESP32)
  Wire.setTimeOut(10);                            // ms: a disturbed bus must never freeze the servo loop
#endif
}

// A slave that lost a clock edge (noise) can hold SDA low forever: clock it out, send STOP, restart the driver.
void i2cBusRecover() {
  Wire.end();
  pinMode(I2C_SDA_PIN, INPUT);
  pinMode(I2C_SCL_PIN, I2C_RECOVERY_PIN_MODE);
  for (int i = 0; i < 9; i++) {
    digitalWrite(I2C_SCL_PIN, LOW);
    delayMicroseconds(6);
    digitalWrite(I2C_SCL_PIN, HIGH);
    delayMicroseconds(6);
  }
  pinMode(I2C_SDA_PIN, I2C_RECOVERY_PIN_MODE);    // STOP: SDA low -> high while SCL is high
  digitalWrite(I2C_SDA_PIN, LOW);
  delayMicroseconds(6);
  digitalWrite(I2C_SDA_PIN, HIGH);
  delayMicroseconds(6);
  i2cBegin();
  i2c_recoveries++;
  i2c_fail_streak = 0;
  Serial.print("SYS:I2C_RECOVERED,");
  Serial.println(i2c_recoveries);
}

void noteI2cResult(bool ok) {
  if (ok) {
    i2c_fail_streak = 0;
    return;
  }
  i2c_errors++;
  if (++i2c_fail_streak >= I2C_FAILS_BEFORE_RECOVERY) i2cBusRecover();
}

void sendPos() {
  Serial.print("POS:");
  for (int i = 0; i < NUM_SERVOS; i++) {
    Serial.print((int)(current_us[i] + 0.5f));
    Serial.print(",");
  }
  Serial.println(warm_start ? "WARM" : "COLD");
}

void commandNewTarget(const float new_target[NUM_SERVOS], unsigned long duration_ms) {
  // Python streams small 30-60 ms trajectory slices: follow them through the slew limiter (see loop()).
  if (duration_ms <= 100) {
    move_duration_ms = 0;
    for (int i = 0; i < NUM_SERVOS; i++) {
      target_us[i] = constrain(new_target[i], US_MIN, US_MAX);
      start_us[i]  = current_us[i];
    }
    return;
  }

  // Longer standalone moves (e.g. flipping a servo direction) use an onboard S-curve.
  for (int i = 0; i < NUM_SERVOS; i++) {
    start_us[i]  = current_us[i];
    target_us[i] = constrain(new_target[i], US_MIN, US_MAX);
  }
  move_start_ms = millis();
  move_duration_ms = duration_ms;
}

// Parses "P:a,b,c,d,e,f,T:ms". Returns false (and changes NOTHING) unless the packet
// has exactly 6 sane values and a T field. The old parser turned a missing/garbled
// number into 0 us, which constrain() made 500 us -> servo slammed to its end stop.
bool parsePacket(const char *line, float out_us[NUM_SERVOS], unsigned long &out_ms) {
  if (strncmp(line, "P:", 2) != 0) return false;
  const char *ptr = line + 2;
  for (int i = 0; i < NUM_SERVOS; i++) {
    char *end = nullptr;
    long v = strtol(ptr, &end, 10);
    if (end == ptr) return false;          // no digits
    if (v < 400 || v > 2600) return false; // not a plausible servo pulse
    out_us[i] = (float)v;
    if (*end != ',') return false;
    ptr = end + 1;
  }
  if (strncmp(ptr, "T:", 2) != 0) return false;
  ptr += 2;
  char *end = nullptr;
  long ms = strtol(ptr, &end, 10);
  if (end == ptr || ms < 0 || ms > 10000) return false;
  out_ms = (unsigned long)ms;
  return true;
}

void sendAck() {
  Serial.print("ACK:");
  for (int i = 0; i < NUM_SERVOS; i++) {
    Serial.print((int)target_us[i]);
    if (i < NUM_SERVOS - 1) Serial.print(",");
  }
  Serial.print(" I2C:");
  Serial.println(pca_found ? "OK" : "FAIL");
}

// ---------------------------------------------------------------------------
// v12.14 rail helpers. Nothing here blocks: rail.run() is called from loop() on every pass.
// ---------------------------------------------------------------------------
void railWriteEnablePin(bool enable) {
  digitalWrite(RAIL_EN_PIN, (enable == RAIL_EN_ACTIVE_LOW) ? LOW : HIGH);
}

void railSendStatus() {
  Serial.print("RAIL:STAT:");
  Serial.print(rail.currentPosition());
  Serial.print(",");
  Serial.print(rail.targetPosition());
  Serial.print(",");
  Serial.print(rail.isRunning() ? 1 : 0);
  Serial.print(",");
  Serial.print(rail_enabled ? 1 : 0);
  Serial.print(",");
  Serial.print(rail_homed ? 1 : 0);
  Serial.print(",");
  Serial.println((int)rail_fault);
}

void railSendConfig() {
  Serial.print("RAIL:CFG:");
  Serial.print(rail.maxSpeed(), 1);
  Serial.print(",");
  Serial.print(rail.acceleration(), 1);
  Serial.print(",");
  Serial.print(rail_min_steps);
  Serial.print(",");
  Serial.println(rail_max_steps);
}

void railError(const char *code) {
  Serial.print("RAIL:ERR:");
  Serial.println(code);
  railSendStatus();
}

// Immediate halt: AccelStepper::setCurrentPosition() also zeroes the speed and sets target = current.
void railHaltNow() {
  rail.setCurrentPosition(rail.currentPosition());
}

// Decelerating stop that never ends beyond the commanded target or the travel limits. AccelStepper::stop()
// sets target = position + braking distance + 1 step, which near the end of a move can lie 1 step past the
// original target (and therefore past a limit).
void railStopDecel() {
  long old_target = rail.targetPosition();
  long pos = rail.currentPosition();
  rail.stop();
  long t = rail.targetPosition();
  if ((old_target >= pos && t > old_target) || (old_target <= pos && t < old_target)) t = old_target;
  t = constrain(t, rail_min_steps, rail_max_steps);
  if (t != rail.targetPosition()) rail.moveTo(t);
}

void railSetEnabled(bool enable) {
  if (!enable) {
    railHaltNow();
    rail_homed = false;            // an unpowered stepper can be pushed by hand: the position is no longer known
  }
  rail_enabled = enable;
  railWriteEnablePin(enable);
}

// Integer argument parser: optional sign and digits. railParseLongPrefix() reports where the number ended;
// railParseLong() is strict (nothing but trailing spaces may follow). No default arguments: the Arduino
// builder generates prototypes automatically and would duplicate them.
bool railParseLongPrefix(const char *s, long &out, const char **end_out) {
  while (*s == ' ') s++;
  char *end = nullptr;
  long v = strtol(s, &end, 10);
  if (end == s) return false;
  *end_out = end;
  out = v;
  return true;
}

bool railParseLong(const char *s, long &out) {
  const char *end = nullptr;
  if (!railParseLongPrefix(s, out, &end)) return false;
  while (*end == ' ') end++;
  return *end == '\0';
}

bool railParseFloat(const char *s, float &out) {
  while (*s == ' ') s++;
  char *end = nullptr;
  double v = strtod(s, &end);
  if (end == s) return false;
  while (*end == ' ') end++;
  if (*end != '\0') return false;
  out = (float)v;
  return true;
}

void railMoveTo(long target, char op) {
  if (!rail_enabled) { railError("DISABLED"); return; }
  if (!rail_homed) { railError("NOT_HOMED"); return; }
  if (target < rail_min_steps || target > rail_max_steps) { railError("RANGE"); return; }
  rail_fault = 0;
  rail.moveTo(target);
  Serial.print("RAIL:OK:");
  Serial.print(op);
  Serial.print(",");
  Serial.println(target);
  railSendStatus();
}

// "line" is everything after "RAIL", e.g. " G1300". Returns after one reply; never waits for the motor.
void handleRailCommand(const char *line) {
  while (*line == ' ') line++;
  char op = (char)toupper((unsigned char)line[0]);
  const char *arg = (line[0] == '\0') ? line : line + 1;
  long v = 0;
  float f = 0.0f;
  switch (op) {
    case 'P':
      railSendStatus();
      break;
    case 'G':
      if (!railParseLong(arg, v)) { railError("BAD_ARG"); return; }
      railMoveTo(v, 'G');
      break;
    case 'M':
      if (!railParseLong(arg, v)) { railError("BAD_ARG"); return; }
      railMoveTo(rail.targetPosition() + v, 'M');
      break;
    case 'X':
      railStopDecel();                               // decelerate with the configured acceleration
      Serial.println("RAIL:OK:X");
      railSendStatus();
      break;
    case 'K':
      if (fabsf(rail.speed()) > RAIL_KEEP_HOME_SPEED) {
        rail_homed = false;                          // halting at speed can skip steps under load
        rail_fault = 2;
      }
      railHaltNow();
      Serial.println("RAIL:OK:K");
      railSendStatus();
      break;
    case 'E':
      if (!railParseLong(arg, v) || (v != 0 && v != 1)) { railError("BAD_ARG"); return; }
      railSetEnabled(v == 1);
      Serial.print("RAIL:OK:E,");
      Serial.println(rail_enabled ? 1 : 0);
      railSendStatus();
      break;
    case 'Z':
      if (rail.isRunning()) { railError("RUNNING"); return; }
      rail.setCurrentPosition(0);                    // the user confirmed: carriage is on the reference mark
      rail_homed = true;
      rail_fault = 0;
      Serial.println("RAIL:OK:Z");
      railSendStatus();
      break;
    case 'U':
      if (rail.isRunning()) { railError("RUNNING"); return; }
      rail_homed = false;
      Serial.println("RAIL:OK:U");
      railSendStatus();
      break;
    case 'S':
      if (!railParseFloat(arg, f) || f <= 0.0f || f > RAIL_SPEED_CAP) { railError("BAD_ARG"); return; }
      rail.setMaxSpeed(f);
      railSendConfig();
      break;
    case 'A':
      if (!railParseFloat(arg, f) || f <= 0.0f || f > RAIL_ACCEL_CAP) { railError("BAD_ARG"); return; }
      rail.setAcceleration(f);
      railSendConfig();
      break;
    case 'L': {
      long lo = 0, hi = 0;
      const char *rest = nullptr;
      if (!railParseLongPrefix(arg, lo, &rest) || *rest != ',' || !railParseLong(rest + 1, hi)) {
        railError("BAD_ARG");
        return;
      }
      if (rail.isRunning()) { railError("RUNNING"); return; }
      if (lo < RAIL_HARD_MIN_STEPS || hi > RAIL_HARD_MAX_STEPS || lo >= hi) { railError("RANGE"); return; }
      rail_min_steps = lo;
      rail_max_steps = hi;
      railSendConfig();
      break;
    }
    case 'C':
      railSendConfig();
      break;
    default:
      railError("UNKNOWN_CMD");
      break;
  }
}

// Telemetry, end-of-move report, link watchdog and travel guard. Called every loop pass; never blocks.
void railService(unsigned long now_ms) {
  bool running = rail.isRunning();
  if (running) {
    long pos = rail.currentPosition();
    if (pos < rail_min_steps || pos > rail_max_steps) {
      railHaltNow();                                  // cannot happen with validated targets; belt and braces
      rail_fault = 3;
      running = false;
    } else if (rail_fault != 1 && (now_ms - last_rx_ms) > RAIL_LINK_TIMEOUT_MS) {
      railStopDecel();                                // PC/link silent while moving: decelerate to a stop
      rail_fault = 1;
    }
  }
  if (running && (now_ms - rail_last_report_ms) >= RAIL_REPORT_MS) {
    rail_last_report_ms = now_ms;
    railSendStatus();
  } else if (rail_was_running && !running) {
    railSendStatus();                                 // final position once the move has ended
  }
  rail_was_running = running;
}

// ---------------------------------------------------------------------------
// v13: the stepper on its own core. AccelStepper is shared with core 1 (commands, telemetry), so every access
// holds rail_mutex; the task only holds it for one run() call (a few microseconds).
// ---------------------------------------------------------------------------
#if RAIL_ON_OWN_CORE
TaskHandle_t rail_task_handle = nullptr;

void railTask(void *) {
  uint32_t spins = 0;
  for (;;) {
    RAIL_LOCK();
    rail.run();
    bool running = rail.isRunning();
    RAIL_UNLOCK();
    if (running) {
      if (++spins >= 1500) {                          // ~50 ms of tight polling, then 1 ms for core 0's idle task
        spins = 0;
        vTaskDelay(1);
      } else {
        delayMicroseconds(20);
      }
    } else {
      spins = 0;
      vTaskDelay(1);                                  // idle: a new move starts within 1 ms
    }
  }
}

void startRailTask() {
  rail_mutex = xSemaphoreCreateMutex();
  xTaskCreatePinnedToCore(railTask, "rail_steps", 4096, nullptr, 2, &rail_task_handle, 0);
}
#else
void startRailTask() {}
#endif

void setupServos();
bool pcaInitChip();
void pcaWatchdog(unsigned long now_ms);

inline void railRunFromLoop() {
#if !RAIL_ON_OWN_CORE
  rail.run();                                         // host test build: v12 behaviour (step pulses from loop)
#endif
}

void setup() {
  // v12.14: keep the rail driver DISABLED from the first instruction (no holding torque, carriage hand-movable
  // for manual homing). Note: many A4988/DRV8825 boards pull EN low (= enabled) while the ESP32 is in reset;
  // add an external pull-up (e.g. 10k EN -> 3.3V) if the driver must also stay disabled during reset.
  railWriteEnablePin(false);                          // latch the "disabled" level first ...
  pinMode(RAIL_EN_PIN, OUTPUT);                       // ... then drive the pin
  railWriteEnablePin(false);
  rail.setMinPulseWidth(20);
  rail.setMaxSpeed(RAIL_DEFAULT_SPEED);
  rail.setAcceleration(RAIL_DEFAULT_ACCEL);
  rail.setCurrentPosition(0);                         // a placeholder count only: rail_homed stays false
  rail_enabled = false;
  rail_homed = false;

  Serial.begin(115200);

  i2cBegin();                                         // SDA = GPIO 8, SCL = GPIO 9 (v13: 100 kHz + timeout)
  setupServos();
  startRailTask();                                    // v13: step pulses on core 0 from now on
}

// Full PCA9685 initialisation (power-up, or after the chip lost power / reset). Outputs stay off until written.
bool pcaInitChip() {
  pca.begin();
  pca.setOscillatorFrequency(PCA_OSC_HZ);
  pca.setPWMFreq(50);
  Wire.setClock(I2C_CLOCK_HZ);                        // in case the driver library changed the bus speed
  delay(5);
  if (!pcaRead(0xFE, &g_prescale, 1)) return false;
  uint8_t mode1 = 0;
  if (pcaRead(0x00, &mode1, 1) && !(mode1 & 0x20)) {
    Wire.beginTransmission(0x40);
    Wire.write((uint8_t)0x00);
    Wire.write((uint8_t)(mode1 | 0x20));             // MODE1 AI: enable auto-increment for atomic frame writes
    Wire.endTransmission();
  }
  return true;
}

// v13 watchdog (core 1, every 250 ms): a PCA9685 that restarted has SLEEP set and its power-on prescale - its
// outputs are OFF and every servo is limp. Re-initialise it and restore the last commanded pulses at once.
void pcaWatchdog(unsigned long now_ms) {
  if (now_ms - last_pca_check_ms < PCA_CHECK_MS) return;
  last_pca_check_ms = now_ms;
  uint8_t mode1 = 0, prescale = 0;
  bool ok = pcaRead(0x00, &mode1, 1) && pcaRead(0xFE, &prescale, 1);
  noteI2cResult(ok);
  if (!ok) return;
  if (!pca_found) pca_found = true;                   // the board answered (again)
  bool was_reset = (mode1 & 0x10) || prescale != g_prescale;
  if (was_reset) {                                    // confirm with a second read: one noisy byte must never
    ok = pcaRead(0x00, &mode1, 1) && pcaRead(0xFE, &prescale, 1);   // make us reset a healthy chip
    if (!ok || !((mode1 & 0x10) || prescale != g_prescale)) return;
    if (!pcaInitChip()) return;
  }
  // Re-send all six pulses every check, not only changed ones: a write garbled by stepper noise (or the reset
  // above) would otherwise leave a channel off/wrong until that servo is commanded to move. Same value -> no
  // glitch (the PCA9685 latches outputs on STOP).
  for (int i = 0; i < NUM_SERVOS; i++) last_written_ticks[i] = -1;
  writeServoFrameUS(current_us);
  if (was_reset) {
    pca_resets++;
    Serial.print("SYS:PCA_RESET,");
    Serial.println(pca_resets);
  }
}

void setupServos() {
  pca_found = checkPCA9685();
  float running_us[NUM_SERVOS];
  warm_start = pca_found && readRunningPulses(running_us);

  if (warm_start) {
    // The chip is running and driving the servos: do NOT call begin()/setPWMFreq() (they reset the chip and
    // briefly output 1 kHz / no pulses). Keep its prescale, make sure register auto-increment is on.
    uint8_t mode1 = 0;
    pcaRead(0xFE, &g_prescale, 1);
    if (pcaRead(0x00, &mode1, 1) && !(mode1 & 0x20)) {
      Wire.beginTransmission(0x40);
      Wire.write((uint8_t)0x00);
      Wire.write((uint8_t)((mode1 & 0x7F) | 0x20));
      Wire.endTransmission();
    }
    for (int i = 0; i < NUM_SERVOS; i++) {
      current_us[i] = start_us[i] = target_us[i] = running_us[i];   // no movement at all
    }
    cacheCurrentPulseTicks();
    last_servo_output_ms = millis();
    return;
  }

  pcaInitChip();

  // COLD boot: initialize all 6 channels to 1500us (HOME)
  for (int i = 0; i < NUM_SERVOS; i++) {
    writeServoUS(SERVO_CH[i], 1500.0f);
    delay(40);
  }

  // Boot self-test: twitch S4 (wrist pitch, PCA ch3).
  // If a DIFFERENT servo twitches at power-up, your servo plugs are on the wrong
  // PCA9685 sockets -> fix the wiring or SERVO_CH above.
  if (BOOT_TWITCH_S4) {
    writeServoUS(SERVO_CH[3], 1600.0f);
    delay(250);
    writeServoUS(SERVO_CH[3], 1500.0f);
  }
  cacheCurrentPulseTicks();
  last_servo_output_ms = millis();
}

void handleLine(const char *line) {
  if (strcmp(line, "PING") == 0) {
    pca_found = checkPCA9685();
    Serial.println(pca_found ? "ESP32_READY:SMOOTH_V12_14_RAIL:PCA9685_OK_0x40" : "ESP32_ERR:PCA9685_NOT_FOUND_ON_PIN_8_9");
    return;
  }
  if (strcmp(line, "GET") == 0) {
    sendPos();
    return;
  }
  if (strcmp(line, "SYS?") == 0) {               // v13 diagnostics
    sendSysInfo();
    return;
  }
  if (strncmp(line, "RAIL", 4) == 0) {          // v12.14: namespaced rail commands (never coalesced like P:)
    RAIL_LOCK();
    handleRailCommand(line + 4);
    RAIL_UNLOCK();
    return;
  }
  float parsed_us[NUM_SERVOS];
  unsigned long dur = 0;
  if (parsePacket(line, parsed_us, dur)) {
    commandNewTarget(parsed_us, dur);
    sendAck();
  } else if (line[0] != '\0') {
    Serial.print("NAK:");
    Serial.println(line);
  }
}

void loop() {
  // Read every available byte; only act on complete lines. If several packets queued
  // up, only the newest one is executed (older ones are stale trajectory points).
  static char latest[sizeof(rx_buf)];
  bool have_latest = false;
  unsigned long loop_t0_us = micros();

  railRunFromLoop();                            // ESP32: no-op, the core-0 task makes the step pulses

  while (Serial.available() > 0) {
    char c = (char)Serial.read();
    if (c == '\r') continue;
    if (c == '\n') {
      rx_buf[rx_len] = '\0';
      last_rx_ms = millis();                    // v12.14 rail link watchdog: the PC is alive
      if (!rx_overflow) {
        if (strncmp(rx_buf, "P:", 2) == 0) {
          strcpy(latest, rx_buf);
          have_latest = true;
        } else {
          handleLine(rx_buf);
        }
      }
      rx_len = 0;
      rx_overflow = false;
    } else if (rx_len < sizeof(rx_buf) - 1) {
      rx_buf[rx_len++] = c;
    } else {
      rx_overflow = true; // drop over-long garbage lines entirely
    }
  }

  if (have_latest) {
    handleLine(latest);
  }

  railRunFromLoop();

  // Servo output updates run at a stable 50Hz cadence. Serial packets are still read every ~5ms,
  // so a new target is accepted quickly, but the PCA9685 receives one synchronized pulse frame.
  unsigned long now_ms = millis();
  unsigned long raw_frame_dt = now_ms - last_servo_output_ms;
  if (raw_frame_dt >= SERVO_OUTPUT_PERIOD_MS) {
    last_servo_output_ms = now_ms;  // deliberately do not catch up missed frames after a loop stall
    // Never allow a missed frame to turn into a bigger compensating step.
    float slew_dt_ms = (float)min(raw_frame_dt, SERVO_OUTPUT_PERIOD_MS);
    if (move_duration_ms > 0) {
      // Long standalone moves sample a cosine S-curve, but the pulse output still has the same
      // per-frame slew cap. If a short requested duration is too aggressive, it finishes by gliding
      // to the endpoint on subsequent frames rather than jumping to it.
      float alpha = (float)(now_ms - move_start_ms) / (float)move_duration_ms;
      if (alpha >= 1.0f) {
        alpha = 1.0f;
        move_duration_ms = 0;
      }
      float smooth = 0.5f * (1.0f - cos(PI * alpha));
      for (int i = 0; i < NUM_SERVOS; i++) {
        float profiled_us = start_us[i] + smooth * (target_us[i] - start_us[i]);
        target_us[i] = constrain(profiled_us, US_MIN, US_MAX);
      }
    }

    // Velocity/acceleration-limited servo update for both streamed trajectories and standalone S-curves.
    // A loop stall uses at most one nominal 20ms frame, never a large catch-up dt.
    for (int i = 0; i < NUM_SERVOS; i++) {
      float diff = target_us[i] - current_us[i];
      int8_t wanted_dir = (diff > REVERSAL_TRIGGER_US) ? 1 : ((diff < -REVERSAL_TRIGGER_US) ? -1 : 0);
      float velocity = output_velocity_us_ms[i];
      float desired_velocity = 0.0f;

      if (wanted_dir != 0 && last_motion_dir[i] != 0 && wanted_dir != last_motion_dir[i]) {
        reversing_dir[i] = true;
      }
      if (reversing_dir[i]) {
        // First brake to zero. Only then wait for the configured reversal-settle interval.
        desired_velocity = 0.0f;
        if (fabsf(velocity) <= VELOCITY_ZERO_EPS) {
          output_velocity_us_ms[i] = 0.0f;
          if (reversal_hold_until_ms[i] == 0) {
            reversal_hold_until_ms[i] = now_ms + REVERSAL_SETTLE_MS[i];
          }
          if ((long)(now_ms - reversal_hold_until_ms[i]) >= 0) {
            reversing_dir[i] = false;
            reversal_hold_until_ms[i] = 0;
            if (wanted_dir != 0) last_motion_dir[i] = wanted_dir;
          }
        }
      } else if (wanted_dir != 0) {
        last_motion_dir[i] = wanted_dir;
        // Braking-distance speed profile: smoothly reduces velocity as the remaining pulse error shrinks.
        float brake_speed = sqrtf(2.0f * MAX_ACCEL_US_PER_MS2[i] * fabsf(diff));
        float speed = fminf(MAX_SLEW_US_PER_MS[i], brake_speed);
        desired_velocity = (float)wanted_dir * speed;
      }

      float max_dv = MAX_ACCEL_US_PER_MS2[i] * slew_dt_ms;
      float dv = constrain(desired_velocity - velocity, -max_dv, max_dv);
      velocity += dv;
      float step_us = velocity * slew_dt_ms;
      if (fabsf(step_us) >= fabsf(diff) && (step_us * diff) > 0.0f) {
        step_us = diff;
        velocity = 0.0f;
      }
      if (fabsf(diff) <= 0.5f) {
        step_us = 0.0f;
        velocity = 0.0f;
      }
      current_us[i] = constrain(current_us[i] + step_us, US_MIN, US_MAX);
      output_velocity_us_ms[i] = velocity;
    }
    railRunFromLoop();
    writeServoFrameUS(current_us);
  }
  railRunFromLoop();
  RAIL_LOCK();
  railService(millis());
  RAIL_UNLOCK();
  pcaWatchdog(millis());                        // v13: re-arms a PCA9685 that browned out (arm went limp)
  unsigned long loop_us = micros() - loop_t0_us;
  if (loop_us > loop_max_us) loop_max_us = loop_us;
  // v12.14: the former delay(5) is removed. Servo output is still paced by the 20 ms frame timer above (servo
  // timing is unchanged); the loop now spins freely so AccelStepper can emit up to RAIL_SPEED_CAP steps/s.
}

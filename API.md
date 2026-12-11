# Autonomous Vehicle API (v1)

This is the contract between the three software parts of the robot:

```
 Vision (Pi 5, Braden) --Queue--> Brain (Pi 5, Iker) <--UART--> Movement (Pico 2 W, Ana)
```

If you write Vision code, read sections **1, 2 and 5**.
If you write Movement (Pico) code, read sections **1, 3, 4 and 5**.
Anything marked **PROPOSED** isn't running yet and can still change. Agree on it before you code it.

Status words: **WORKING** = runs today (uart-first-try / Vision repo). **PROPOSED** = planned, not implemented.

---

## 1. Conventions (everybody)

| Thing | Rule |
|---|---|
| Units | meters, degrees, seconds (ms only in the Pico timers) |
| Robot reference point | **midpoint between the two front drive wheels**. All distances and angles are measured from here. |
| Robot frame | x = forward, y = left |
| **Vision angle** | **+ = LEFT**, − = right, 0 = straight ahead, range −180 to 180 |
| **MOVE heading** | **+ = CLOCKWISE (right)**, − = counterclockwise (left) |
| MOVE distance | + = forward, − = backward |
| Clocks | Pi uses `time.monotonic()` in both Vision and Brain (same clock, so they can be compared). The Pico has its own clock. **Never compare Pico time with Pi time.** |

> Vision and MOVE use **opposite** angle signs on purpose: Vision follows the math convention, and MOVE follows the report.
> The Brain is the ONLY place that converts: `heading = -vision_angle` (`hfsm.turn_cmd`).
> Vision never sends clockwise angles, and the Pico never gets left-positive angles.

---

## 2. Vision → Brain (WORKING, defined in `vision_communication.py`)

### 2.1 Transport

- Vision runs as its own process (`vision_main.start_vision_process`).
- It sends to Brain through a `multiprocessing.Queue(maxsize=1)`, so **only the newest batch** is kept.
- Vision publishes about **every 50 ms**, with `put_nowait`. If the queue is full, it removes the old batch and puts the new one. It **never blocks**.
- Brain reads with `get_nowait` every 50 ms and keeps the newest one. It **never blocks**.
- Each message is a plain `dict` (JSON-safe: no numpy, no images, no NaN).

### 2.2 Batch fields (one message)

| Field | Type | Meaning |
|---|---|---|
| `schema_version` | int | always `1` for now |
| `frame_id` | int ≥ 0 | goes up by 1 every frame |
| `timestamp` | float | Pi monotonic time when the frame was **captured** (not when it was published) |
| `detections` | list | objects in this frame (see 2.3), can be empty |
| `camera_ok` | bool | camera is working |
| `lidar_ok` | bool | LiDAR is working |
| `status` | str | `camera_lidar`, `camera_only`, `positions_unavailable`, `demo_not_hardware`, `fault` |
| `units` | dict | always `{"distance": "meters", "angle": "degrees", "positive_angle": "left"}` |
| `capabilities` | dict of bool | what Vision can do right now (see 2.4) |
| `diagnostics` | dict | debug info only, Brain doesn't use it to decide anything |
| `course_features` | list | raw ramp/boundary features (debug, Brain uses `detections`) |

### 2.3 Detection fields (one object)

| Field | Type | Meaning |
|---|---|---|
| `object_type` | str | `ball`, `bucket`, `ramp`, `boundary`, `obstacle`, `unknown` |
| `color` | str or None | `red`, `yellow`, `green`, `blue`. **Required** for a valid ball/bucket, `None` for the others |
| `angle` | float or None | deg from robot forward, **+ = left** |
| `distance` | float or None | m, straight-line from the reference point to the object |
| `valid` | bool | **Brain only uses detections with `valid = True`** |
| `timestamp` | float or None | capture time of this measurement (Pi monotonic) |
| `position_source` | str | `camera`, `camera_lidar`, `lidar`, `course_camera` |
| `distance_reference` | str | what point `distance` goes to: `approximate_target_center`, `corrected_target_reference`, `visible_surface`, `ground_feature` |
| `object_id` | int or None | optional tracking id |
| `invalid_reason` | str or None | why it's not valid (debug) |

Rules for a **valid** detection (checked by `validate_observation`):
- `angle` is finite and within −180 to 180, and `distance` is > 0
- `timestamp` is present
- the `object_type` is not `unknown`
- a ball or bucket has a `color`

### 2.4 Capabilities

| Key | Meaning for Brain |
|---|---|
| `camera_positions` | camera offsets are calibrated, so angle and distance mean something |
| `lidar_surface_positions` | LiDAR is calibrated |
| `fusion_used` | camera and LiDAR were combined in this frame |
| `ramp_detection` | Vision can publish valid `ramp` detections |
| `boundary_detection` | Vision can publish valid `boundary` detections |
| `classification_validated` | color/type classification has been tested |
| `ramp_parking_verification` | Vision can confirm the robot is parked (not yet) |

### 2.5 Example batch

```python
{
  "schema_version": 1, "frame_id": 1532, "timestamp": 8123.412,
  "camera_ok": True, "lidar_ok": True, "status": "camera_lidar",
  "units": {"distance": "meters", "angle": "degrees", "positive_angle": "left"},
  "detections": [
    {"object_type": "ball", "color": "red", "angle": 12.4, "distance": 1.38,
     "valid": True, "timestamp": 8123.412, "position_source": "camera_lidar",
     "distance_reference": "corrected_target_reference", "object_id": 0, "invalid_reason": None},
    {"object_type": "bucket", "color": "blue", "angle": -30.1, "distance": None,
     "valid": False, "timestamp": 8123.412, "position_source": "camera",
     "distance_reference": "approximate_target_center", "object_id": 1,
     "invalid_reason": "Camera offsets not measured."}
  ],
  "capabilities": {"camera_positions": True, "fusion_used": True, "ramp_detection": False, ...},
  "diagnostics": {...}, "course_features": []
}
```
Here the red ball is 1.38 m away, 12.4° to the **left**. To face it, Brain sends `MOVE,<id>,-12.4,0.000`.

### 2.6 How Brain uses Vision (so Vision knows what matters)

| Situation | What Brain does |
|---|---|
| Queue empty this cycle | keeps the last batch. **This means "no new data", NOT "nothing there".** |
| Batch older than **300 ms** | won't start a move with it |
| Batch captured **before the last move finished** | ignored, because the robot has turned since and the angle is wrong |
| Valid batch with **empty `detections`** | "Vision looked and found nothing", so Brain keeps searching |
| `camera_ok = False` or `status = "fault"` | batch can't be used |
| No usable batch for **1 s** | Brain goes to RECOVERY (stops and waits for Vision) |
| Several valid matches | Brain picks the **closest** of the color it wants |

### 2.7 What Brain still needs from Vision

1. Valid `ramp` detections (`ramp_detection = True`), so Brain can find and approach the ramp.
2. `obstacle` and `boundary` detections, so Brain can avoid them while approaching (not used by Brain yet).
3. The detection range: how far away a ball and a bucket can be seen reliably.
4. Fix the file names to match the imports (`camera.py`, `vision_config.py`, `vision_types.py`), or the Vision process won't start.

---

## 3. Brain ↔ Movement: UART link (WORKING, from uart-first-try)

### 3.1 Physical

| | |
|---|---|
| Port | Pi 5 `/dev/ttyAMA0` ↔ Pico UART0 |
| Wiring | Pico GP0 (TX, pin 1) → Pi pin 10 (RXD) · Pico GP1 (RX, pin 2) ← Pi pin 8 (TXD) · GND ↔ GND |
| Settings | 115200 baud, 8 data bits, no parity, 1 stop bit (8N1) |

### 3.2 Frame format

```
$<BODY>*<CRC>\n
```
- `BODY` = ASCII fields separated by commas, no spaces. The first field is the message type.
- `CRC` = **CRC-16/CCITT-FALSE** of the BODY bytes only (not `$` or `*`), written as **4 uppercase hex digits**.
  - poly 0x1021, init 0xFFFF, no reflection, no final XOR. Test: `"123456789"` → `29B1`.
- Ends with `\n`.
- Receiver: split on `\n`, check `$`, `*` and the CRC. **If anything is wrong, drop the frame and do nothing.**
- If more than 256 bytes arrive without a `\n`, throw the buffer away.

```python
def crc16_ccitt_false(data):
    crc = 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) if (crc & 0x8000) else (crc << 1)
            crc &= 0xFFFF
    return crc
```
(The same code runs on the Pico in MicroPython. Both copies are in `protocol.py` and `pico_main.py`.)

### 3.3 Brain → Pico messages

#### `HB,<seq>` (heartbeat, WORKING)
| Field | Type | Meaning |
|---|---|---|
| seq | int 0-65535 | goes up by 1, wraps around |

- Brain sends it **every 100 ms** from its main loop. If the Brain loop freezes, HB stops.
- It **only feeds the watchdog**. It never starts, continues or extends a move.
- Example: `$HB,42*AD5A`

#### `MOVE,<id>,<heading_deg>,<distance_m>` (WORKING on the mock)
| Field | Type | Meaning |
|---|---|---|
| id | int ≥ 1 | action id, goes up by 1 for each new move |
| heading_deg | float, 1 decimal | relative turn, **+ = clockwise** |
| distance_m | float, 3 decimals | straight drive after the turn, **+ = forward** |

What the Pico does:
1. **Turn in place** by `heading_deg` (left wheel forward and right wheel back for + / clockwise).
2. **Stop**, then **drive straight** `distance_m`.
3. `heading = 0` skips the turn, and `distance = 0` skips the drive.
4. Use encoders to know when it's reached. When both wheels have stayed below the "stopped" speed for **150 ms**, state = `DONE`.

Rules:
- **Same id again** while BUSY or DONE → **ignore it** (it's a resend, don't move twice).
- **New id while BUSY** → the report says reject it. The mock currently starts the new move. Brain never does this anyway: it sends `STOP` first and waits.
- Brain sends a **new id only after the last move is DONE / STOPPED**.

Examples:
```
$MOVE,7,15.0,0.000*0632      turn 15° right in place
$MOVE,8,0.0,0.200*DA39       drive 0.20 m forward
$MOVE,9,-12.5,0.050*2E04     turn 12.5° left, then 0.05 m forward
```

#### `STOP` (WORKING on the mock)
- Stop the drive motors **now**. Has priority over everything.
- The current move is finished (state `STOPPED`). It does **not** continue later.
- Example: `$STOP*AF2E`

### 3.4 Pico → Brain messages

#### `FB,<seq>,<action_id>,<state>,<motor_fault>` (WORKING on the mock)
| Field | Type | Meaning |
|---|---|---|
| seq | int 0-65535 | FB counter, wraps around |
| action_id | int | id of the **last MOVE accepted** (0 = none yet) |
| state | str | see 3.5 |
| motor_fault | 0/1 | 1 = SPARK MAX / encoder / stall problem |

- Sent **every 100 ms**, always, even when IDLE.
- Example: `$FB,1203,7,BUSY,0*2B1E`

### 3.5 Pico states

| State | Meaning | Goes to |
|---|---|---|
| `IDLE` | nothing to do, motors off | BUSY on a new MOVE |
| `BUSY` | doing the move for `action_id` | DONE, STOPPED, SAFE_STOP |
| `DONE` | move for `action_id` finished, robot stopped | BUSY on a new MOVE |
| `STOPPED` | a STOP was received | BUSY on a new MOVE |
| `SAFE_STOP` | watchdog: no valid frame for 500 ms, motors off | IDLE as soon as a valid frame arrives (it does **NOT** continue the old move) |

```
         new MOVE            reached target
 IDLE ─────────────> BUSY ─────────────────> DONE
   ^                  │  STOP                  │ new MOVE
   │                  v                        v
   │               STOPPED ── new MOVE ──>   BUSY
   │
   └── valid frame ── SAFE_STOP <── no valid frame for 500 ms (from any state)
```

### 3.6 Timing and safety

| Who | Rule |
|---|---|
| Brain | HB every **100 ms** |
| Pico | FB every **100 ms** |
| Pico | no valid frame for **500 ms** → motors off, `SAFE_STOP` (must be done ON the Pico, because a STOP can't arrive over a dead cable) |
| Brain | no FB for **500 ms** → sends STOP, stops sending HB, goes to **Safe Stop** (latched, needs a restart) |
| Brain | MOVE sent but no FB with that id (BUSY or DONE) in **200 ms** → resends the **same** frame, up to **2 times** → then Safe Stop |
| Brain | `motor_fault = 1` or state `SAFE_STOP` → Safe Stop |
| Brain | a MOVE still BUSY after **10 s** → RECOVERY (STOP, wait, try again) |
| Pico | should also have its own deadline per move (no encoder progress → stop + motor_fault). PROPOSED |

### 3.7 Example sequences

**Normal move**
```
Pi  -> $MOVE,8,0.0,0.200*DA39
Pico-> $FB,..,8,BUSY,0     (Brain: move 8 accepted)
Pico-> $FB,..,8,BUSY,0     ... every 100 ms while driving
Pico-> $FB,..,8,DONE,0     (Brain: move 8 done, waits for a NEW camera frame, then decides)
```
**Lost MOVE (noise on the cable)**
```
Pi  -> $MOVE,9,...         (lost)
Pico-> $FB,..,8,DONE,0     (still says 8, so after 200 ms Brain resends)
Pi  -> $MOVE,9,...         (same id, same content)
Pico-> $FB,..,9,BUSY,0     OK
```
If the first one actually arrived, the resend has the same id, so the Pico ignores it and doesn't move twice.

**Stop in the middle**
```
Pi  -> $STOP*AF2E
Pico-> $FB,..,9,STOPPED,0
```
**Cable unplugged**
```
Pico: 500 ms with nothing -> motors off, SAFE_STOP
Brain: 500 ms with no FB  -> Safe Stop (latched)
```

---

## 4. Body commands: servos + roller (PROPOSED)

Same UART and frame format. **Still to decide:** does the Pico drive the 6 MG90S servos and the roller motor, or something else does?
Until this is implemented, the Pico mock ignores these frames (they're valid, they just do nothing).

| Message | Meaning | Example |
|---|---|---|
| `INTAKE,ON` / `INTAKE,OFF` | roller motor on/off | `$INTAKE,ON*8146` |
| `DIVERT,<bay>` | set the 2 diverter servos so the next ball goes into bay 0-3 | `$DIVERT,2*BE2E` |
| `GATE,<bay>,OPEN` / `GATE,<bay>,CLOSE` | open/close the gate of bay 0-3 | `$GATE,2,OPEN*2EDF` |

- Bays are numbered **0-3 from LEFT to RIGHT** when you look from behind the robot (PROPOSED, confirm with Mechanical).
- Servo moves take ~0.5 s. For now Brain just waits `SERVO_SETTLE`, with no feedback.
- `STOP` and `SAFE_STOP` should also turn the roller off. Gates stay where they are.
- PROPOSED feedback: add a field to FB with the 4 bay break-beam bits, for example `...,<motor_fault>,<bays>` where bays = `0101` (1 = ball in bay). The Brain would use it to confirm pick-up and release.

---

## 5. Planned v2 (from the design report, 4.3.3). NOT implemented

These were in the report but left out of v1 so the working link doesn't break. **Add fields only at the END** of a message, so older code can still read the first fields.

| Change | Why |
|---|---|
| `session` id in every message | after a Pi or Pico reboot, old ids can't be confused with new ones |
| `ACK,<id>` / `REJ,<id>,<reason>` sent right away when a MOVE arrives | faster than waiting for the next FB |
| FB adds `left_rpm,right_rpm,left_pos,right_pos,fault_code` | Brain can see real progress, and fault_code says what broke |
| states `CANCELLED`, `FAULT` | match the report (now `STOPPED`, `SAFE_STOP`) |
| Reject a different MOVE while BUSY | the mock accepts it right now |

---

## 6. Brain functions (Python, `movement_link.py`)

| Function | Sends / returns |
|---|---|
| `send_move(heading_deg, dist_m, now)` | MOVE. Returns the new id, or `None` if a move is still running |
| `send_stop()` | STOP |
| `set_intake(on)` | INTAKE |
| `set_diverter(bay)` | DIVERT |
| `set_gate(bay, is_open)` | GATE |
| `disarm()` | STOP + stops HB (used by Safe Stop) |
| `update(now)` | called every 50 ms: reads FB, sends HB, resends a MOVE if needed |
| `pico_alive(now)` | FB in the last 500 ms? |
| `motor_fault()` | fault flag or SAFE_STOP state |
| `moving()` | current move is SENT or BUSY |
| `move_status` | `SENT`, `BUSY`, `DONE`, `CANCELLED`, `FAULT`, `LOST` |

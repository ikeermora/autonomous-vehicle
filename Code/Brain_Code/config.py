# config.py -- all Brain numbers in one place.
# These are STARTING values from the design report, not measured robot values.
# Anything marked PENDING has to be measured on the real robot.

# ---- UART (same as uart-first-try) ----
PORT = "/dev/ttyAMA0"
BAUD = 115200

# ---- timing (seconds) ----
BRAIN_PERIOD = 0.050        # HFSM runs every 50 ms
HB_PERIOD = 0.100           # heartbeat to the Pico every 100 ms
FB_TIMEOUT = 0.500          # no Pico feedback for 500 ms -> SAFE STOP
ACK_TIMEOUT = 0.200         # MOVE not acknowledged in 200 ms -> resend
MAX_RESENDS = 2             # after 2 resends -> STOP + SAFE STOP
MOVE_TIMEOUT = 10.0         # Brain-side deadline for one MOVE (Pico has its own)
OBS_MAX_AGE = 0.300         # don't start a maneuver with a batch older than 300 ms
VISION_LOST_TIMEOUT = 1.0   # no fresh Vision batch for 1 s -> RECOVERY
INIT_TIMEOUT = 10.0         # Pico + Vision must be alive within 10 s of start

# ---- navigation (from report 4.3.3) ----
HEADING_TOL = 3.0           # deg, inside this we can drive forward
MAX_TURN = 15.0             # deg, biggest turn correction per step
SEARCH_TURN = 15.0          # deg, turn step while scanning for a target
SEARCH_MAX_STEPS = 24       # 24 x 15 deg = full circle, then give up -> RECOVERY
COARSE_STEP = 0.20          # m
FINE_STEP = 0.05            # m
FINE_ZONE = 0.50            # m, use fine steps when this close to the stop point
ARRIVE_TOL = 0.02           # m, close enough to the stop point
LOST_TARGET_LIMIT = 3       # fresh batches in a row without the target -> scan again

# ---- collection (PENDING MEASUREMENT) ----
BALL_STOP_DIST = 0.30       # m, stop this far from the ball before the intake push
COLLECT_DRIVE = 0.35        # m, drive forward with roller on to swallow the ball
SERVO_SETTLE = 0.5          # s, time for a servo to finish moving
COLLECT_CONFIRM_TIME = 2.0  # s, wait for the bay sensor (if we have one)

# ---- delivery (PENDING MEASUREMENT) ----
BUCKET_STOP_DIST = 0.25     # m, stop distance from the bucket
RELEASE_TIME = 2.0          # s, gate open time when there is no bay sensor
# Lateral offset of each bay exit from the robot reference point
# (midpoint between the drive wheels), + = LEFT, meters.
# PENDING: get real numbers from Mechanical (Luis). 0.0 = assume centered.
BAY_OFFSET_Y = [0.0, 0.0, 0.0, 0.0]
HAVE_BAY_SENSORS = False    # break-beam sensors are still only proposed

# ---- ramp (PENDING) ----
RAMP_STOP_DIST = 0.30       # m, stop in front of the ramp
RAMP_CLIMB = 0.80           # m, straight drive up the ramp

# ---- recovery ----
MAX_RECOVERY_TRIES = 3      # per mission phase
RECOVERY_WAIT = 1.0         # s, wait stopped before resuming

# ---- mission ----
BALL_COLORS = ["red", "yellow", "green", "blue"]
DELIVERY_ORDER = ["red", "yellow", "green", "blue"]   # can be changed with --order

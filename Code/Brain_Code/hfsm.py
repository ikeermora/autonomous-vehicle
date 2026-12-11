# hfsm.py -- Mission-level HFSM for the Brain (Raspberry Pi 5).
#
#   INITIALIZE -> SEARCH_PICK -> DELIVER -> RAMP -> FINISH
#   SEARCH_PICK / DELIVER / RAMP --(recoverable fault)--> RECOVERY --resume--> same phase
#   RECOVERY fails, comm lost, motor fault, ... --> SAFE_STOP (latched)
#
# step() is called every 50 ms. It never sleeps: when the robot is moving
# the HFSM just stays in a "wait" sub-state and keeps checking faults.
#
# Angles: Vision gives + = LEFT. MOVE wants + = CLOCKWISE (right).
# So heading_for_move = -vision_angle. This is done in ONE place: turn_cmd().

import math

import config as C
import movement_link as M

# top states
INITIALIZE = "INITIALIZE"
SEARCH_PICK = "SEARCH_PICK"
DELIVER = "DELIVER"
RAMP = "RAMP"
FINISH = "FINISH"
RECOVERY = "RECOVERY"
SAFE_STOP = "SAFE_STOP"


def turn_cmd(vision_angle_left_deg):
    """Vision angle (+left) -> MOVE heading (+clockwise)."""
    return -vision_angle_left_deg


def clamp(x, lo, hi):
    return max(lo, min(hi, x))


class Brain:
    def __init__(self, link, delivery_order=None, log=print):
        self.link = link
        self.log = log
        self.state = INITIALIZE
        self.sub = None
        self.t_state = 0.0            # when we entered the current state/sub-state
        self.start_time = None
        # vision
        self.obs = None               # newest batch we have
        self.obs_time = None          # when we got it (Pi monotonic)
        # mission data
        self.bays = [None, None, None, None]   # color in each bay, None = empty
        self.delivery_order = list(delivery_order or C.DELIVERY_ORDER)
        self.target_color = None
        self.target_bay = None
        self.search_steps = 0
        self.lost_count = 0
        self.last_used_frame = -1
        # recovery
        self.resume_state = None
        self.recovery_tries = {SEARCH_PICK: 0, DELIVER: 0, RAMP: 0}
        self.fault = None

    # ================= helpers =================
    def go(self, state, sub=None, now=0.0, why=""):
        quiet = str(sub).endswith("_WAIT") or str(self.sub).endswith("_WAIT")
        if (state != self.state or sub != self.sub) and not (quiet and state == self.state):
            self.log("[%s/%s] -> [%s/%s] %s" % (self.state, self.sub, state, sub, why))
        self.state, self.sub, self.t_state = state, sub, now

    def set_sub(self, sub, now):
        self.go(self.state, sub, now)

    def new_obs(self, obs, now):
        """Main loop gives us each new Vision batch (or nothing)."""
        if obs is not None:
            self.obs = obs
            self.obs_time = now

    def fresh_obs(self, now):
        """Newest batch if it is fresh AND taken after the robot stopped.
        Otherwise None (= no usable data, NOT 'nothing there')."""
        o = self.obs
        if o is None or not o.get("camera_ok") or o.get("status") == "fault":
            return None
        if now - o["timestamp"] > C.OBS_MAX_AGE:
            return None
        # a batch from before the last maneuver finished would repeat an old turn
        if self.link.done_time is not None and o["timestamp"] <= self.link.done_time:
            return None
        if o["frame_id"] <= self.last_used_frame:
            return None
        return o

    def use(self, obs):
        self.last_used_frame = obs["frame_id"]

    def find(self, obs, kind, color=None):
        """Closest valid detection of this type (and color)."""
        best = None
        for d in obs["detections"]:
            if not d["valid"] or d["object_type"] != kind:
                continue
            if color is not None and d.get("color") != color:
                continue
            if kind == "ball" and color is None and d.get("color") in self.bays:
                continue   # already have that color
            if best is None or d["distance"] < best["distance"]:
                best = d
        return best

    def to_recovery(self, now, why):
        self.fault = why
        self.resume_state = self.state
        self.link.send_stop()
        self.go(RECOVERY, "STOPPING", now, why)

    def to_safe_stop(self, now, why):
        self.fault = why
        self.link.disarm()
        self.link.set_intake(False)
        self.go(SAFE_STOP, None, now, why)

    # ---- the shared "approach a target" step (ball, bucket or ramp) ----
    def approach_step(self, det, stop_dist, now, aim_offset_y=0.0):
        """One bounded maneuver toward det. Returns 'MOVING' or 'ARRIVED'.
        aim_offset_y: put a point that is this far LEFT of the reference
        point (a bay exit) in line with the target instead of the center."""
        a = det["angle"]
        d = det["distance"]
        if aim_offset_y != 0.0 and d > abs(aim_offset_y):
            # target is at lateral y = d*sin(a); we want y = aim_offset_y
            a = a - math.degrees(math.asin(aim_offset_y / d))
        heading = turn_cmd(a)
        if abs(heading) > C.HEADING_TOL:
            self.link.send_move(clamp(heading, -C.MAX_TURN, C.MAX_TURN), 0.0, now)
            return "MOVING"
        remaining = d * math.cos(math.radians(a)) - stop_dist
        if remaining <= C.ARRIVE_TOL:
            return "ARRIVED"
        step = C.FINE_STEP if remaining < C.FINE_ZONE else C.COARSE_STEP
        self.link.send_move(0.0, min(step, remaining), now)
        return "MOVING"

    def move_finished(self, now):
        """While waiting on a MOVE: 'WAIT', 'OK' or a fault string."""
        s = self.link.move_status
        if s in (M.SENT, M.BUSY):
            if now - self.link.move_sent_at > C.MOVE_TIMEOUT and s == M.BUSY:
                return "move timeout"
            return "WAIT"
        if s == M.DONE:
            return "OK"
        if s == M.CANCELLED:
            return "move cancelled"
        if s == M.LOST:
            return "LOST"
        return "move fault"

    # ================= main step, every 50 ms =================
    def step(self, now):
        if self.start_time is None:
            self.start_time = now
        self.link.update(now)

        if self.state in (SAFE_STOP, FINISH):
            return

        # ---- critical faults: straight to SAFE STOP from any state ----
        if self.state != INITIALIZE:
            if not self.link.pico_alive(now):
                return self.to_safe_stop(now, "no Pico feedback > %.0f ms" % (C.FB_TIMEOUT * 1000))
            if self.link.motor_fault():
                return self.to_safe_stop(now, "motor fault")
            if self.link.move_status == M.LOST:
                self.link.send_stop()
                return self.to_safe_stop(now, "MOVE never acknowledged")

        # ---- recoverable: Vision went quiet ----
        if self.state in (SEARCH_PICK, DELIVER, RAMP):
            if self.obs_time is None or now - self.obs_time > C.VISION_LOST_TIMEOUT:
                return self.to_recovery(now, "no fresh Vision data")

        getattr(self, "st_" + self.state.lower())(now)

    # ================= INITIALIZE =================
    def st_initialize(self, now):
        pico_ok = self.link.pico_alive(now)
        vision_ok = self.obs is not None and self.obs.get("camera_ok")
        if pico_ok and vision_ok:
            self.log("Pico and Vision alive, starting mission. Order: %s" % self.delivery_order)
            self.go(SEARCH_PICK, "SCAN", now, "init ok")
        elif now - self.start_time > C.INIT_TIMEOUT:
            self.to_safe_stop(now, "init timeout (pico=%s vision=%s)" % (pico_ok, vision_ok))

    # ================= SEARCH & PICK =================
    # SCAN -> APPROACH -> DIVERT -> INTAKE -> CONFIRM -> (SCAN or DELIVER)
    def st_search_pick(self, now):
        if self.sub in ("SCAN_WAIT", "APPROACH_WAIT", "INTAKE_WAIT"):
            r = self.move_finished(now)
            if r == "WAIT":
                return
            if r != "OK":
                return self.to_recovery(now, r)
            self.set_sub(self.sub[:-5], now)   # back to SCAN / APPROACH / INTAKE->CONFIRM below
            if self.sub == "INTAKE":
                self.set_sub("CONFIRM", now)
            return

        if self.sub == "SCAN":
            obs = self.fresh_obs(now)
            if obs is None:
                return
            self.use(obs)
            ball = self.find(obs, "ball")
            if ball is not None:
                self.target_color = ball["color"]
                self.search_steps = 0
                self.lost_count = 0
                self.log("found %s ball at %.2f m, %.1f deg" % (ball["color"], ball["distance"], ball["angle"]))
                self.set_sub("APPROACH", now)
                return self.st_search_pick(now)
            if self.search_steps >= C.SEARCH_MAX_STEPS:
                self.search_steps = 0
                return self.to_recovery(now, "no ball found after a full turn")
            self.search_steps += 1
            self.link.send_move(C.SEARCH_TURN, 0.0, now)
            self.set_sub("SCAN_WAIT", now)

        elif self.sub == "APPROACH":
            obs = self.fresh_obs(now)
            if obs is None:
                return
            self.use(obs)
            ball = self.find(obs, "ball", self.target_color)
            if ball is None:
                self.lost_count += 1
                if self.lost_count >= C.LOST_TARGET_LIMIT:
                    self.log("lost the %s ball, scanning again" % self.target_color)
                    self.set_sub("SCAN", now)
                return
            self.lost_count = 0
            if self.approach_step(ball, C.BALL_STOP_DIST, now) == "ARRIVED":
                self.target_bay = self.bays.index(None)
                self.link.set_diverter(self.target_bay)
                self.set_sub("DIVERT", now)
            else:
                self.set_sub("APPROACH_WAIT", now)

        elif self.sub == "DIVERT":
            if now - self.t_state >= C.SERVO_SETTLE:
                self.link.set_intake(True)
                self.link.send_move(0.0, C.COLLECT_DRIVE, now)
                self.set_sub("INTAKE_WAIT", now)

        elif self.sub == "CONFIRM":
            # with bay sensors: wait for "occupied" here (timeout -> RECOVERY).
            # for now we just give the roller some time and trust it.
            if now - self.t_state >= (C.COLLECT_CONFIRM_TIME if C.HAVE_BAY_SENSORS else C.SERVO_SETTLE):
                self.link.set_intake(False)
                self.bays[self.target_bay] = self.target_color
                self.log("stored %s in bay %d -> bays %s" % (self.target_color, self.target_bay, self.bays))
                self.target_color = None
                if None not in self.bays:
                    self.go(DELIVER, "PICK_NEXT", now, "4 balls stored")
                else:
                    self.set_sub("SCAN", now)

    # ================= DELIVER =================
    # PICK_NEXT -> SCAN -> APPROACH -> OPEN -> CLOSE -> PICK_NEXT ... -> RAMP
    def st_deliver(self, now):
        if self.sub in ("SCAN_WAIT", "APPROACH_WAIT"):
            r = self.move_finished(now)
            if r == "WAIT":
                return
            if r != "OK":
                return self.to_recovery(now, r)
            return self.set_sub(self.sub[:-5], now)

        if self.sub == "PICK_NEXT":
            left = [c for c in self.delivery_order if c in self.bays]
            # colors we have but that are not in the order list go last
            left += [c for c in self.bays if c is not None and c not in left]
            if not left:
                return self.go(RAMP, "SCAN", now, "all balls delivered")
            self.target_color = left[0]
            self.target_bay = self.bays.index(self.target_color)
            self.search_steps = 0
            self.lost_count = 0
            self.log("next: %s ball from bay %d" % (self.target_color, self.target_bay))
            self.set_sub("SCAN", now)

        elif self.sub == "SCAN":
            obs = self.fresh_obs(now)
            if obs is None:
                return
            self.use(obs)
            if self.find(obs, "bucket", self.target_color) is not None:
                self.set_sub("APPROACH", now)
                return self.st_deliver(now)
            if self.search_steps >= C.SEARCH_MAX_STEPS:
                self.search_steps = 0
                return self.to_recovery(now, "no %s bucket found" % self.target_color)
            self.search_steps += 1
            self.link.send_move(C.SEARCH_TURN, 0.0, now)
            self.set_sub("SCAN_WAIT", now)

        elif self.sub == "APPROACH":
            obs = self.fresh_obs(now)
            if obs is None:
                return
            self.use(obs)
            bucket = self.find(obs, "bucket", self.target_color)
            if bucket is None:
                self.lost_count += 1
                if self.lost_count >= C.LOST_TARGET_LIMIT:
                    self.set_sub("SCAN", now)
                return
            self.lost_count = 0
            offset = C.BAY_OFFSET_Y[self.target_bay]
            if self.approach_step(bucket, C.BUCKET_STOP_DIST, now, aim_offset_y=offset) == "ARRIVED":
                self.link.set_gate(self.target_bay, True)
                self.set_sub("OPEN", now)
            else:
                self.set_sub("APPROACH_WAIT", now)

        elif self.sub == "OPEN":
            # with bay sensors: wait for "empty" (timeout -> RECOVERY, keep the entry)
            if now - self.t_state >= C.RELEASE_TIME:
                self.link.set_gate(self.target_bay, False)
                self.set_sub("CLOSE", now)

        elif self.sub == "CLOSE":
            if now - self.t_state >= C.SERVO_SETTLE:
                self.log("released %s from bay %d" % (self.target_color, self.target_bay))
                self.bays[self.target_bay] = None
                self.set_sub("PICK_NEXT", now)

    # ================= RAMP =================
    # SCAN -> APPROACH -> CLIMB -> FINISH
    def st_ramp(self, now):
        if self.sub in ("SCAN_WAIT", "APPROACH_WAIT", "CLIMB_WAIT"):
            r = self.move_finished(now)
            if r == "WAIT":
                return
            if r != "OK":
                return self.to_recovery(now, r)
            if self.sub == "CLIMB_WAIT":
                self.link.send_stop()
                return self.go(FINISH, None, now, "parked on the ramp")
            return self.set_sub(self.sub[:-5], now)

        if self.sub == "SCAN":
            obs = self.fresh_obs(now)
            if obs is None:
                return
            self.use(obs)
            if self.find(obs, "ramp") is not None:
                self.lost_count = 0
                self.set_sub("APPROACH", now)
                return self.st_ramp(now)
            if self.search_steps >= C.SEARCH_MAX_STEPS:
                self.search_steps = 0
                return self.to_recovery(now, "no ramp found")
            self.search_steps += 1
            self.link.send_move(C.SEARCH_TURN, 0.0, now)
            self.set_sub("SCAN_WAIT", now)

        elif self.sub == "APPROACH":
            obs = self.fresh_obs(now)
            if obs is None:
                return
            self.use(obs)
            ramp = self.find(obs, "ramp")
            if ramp is None:
                self.lost_count += 1
                if self.lost_count >= C.LOST_TARGET_LIMIT:
                    self.set_sub("SCAN", now)
                return
            if self.approach_step(ramp, C.RAMP_STOP_DIST, now) == "ARRIVED":
                self.link.send_move(0.0, C.RAMP_STOP_DIST + C.RAMP_CLIMB, now)
                self.set_sub("CLIMB_WAIT", now)
            else:
                self.set_sub("APPROACH_WAIT", now)

    # ================= RECOVERY =================
    # STOPPING -> WAIT -> resume the interrupted phase (from its first sub-state)
    def st_recovery(self, now):
        if self.sub == "STOPPING":
            if self.link.stopped():
                self.set_sub("WAIT", now)
            elif now - self.t_state > 1.0:
                self.to_safe_stop(now, "could not confirm STOP")
        elif self.sub == "WAIT":
            if now - self.t_state < C.RECOVERY_WAIT:
                return
            if self.obs_time is None or now - self.obs_time > C.VISION_LOST_TIMEOUT:
                if now - self.t_state > 5.0:
                    self.to_safe_stop(now, "Vision did not come back")
                return
            phase = self.resume_state
            self.recovery_tries[phase] += 1
            if self.recovery_tries[phase] > C.MAX_RECOVERY_TRIES:
                return self.to_safe_stop(now, "recovery failed %d times in %s" % (C.MAX_RECOVERY_TRIES, phase))
            first = {SEARCH_PICK: "SCAN", DELIVER: "PICK_NEXT", RAMP: "SCAN"}[phase]
            self.link.set_intake(False)
            self.lost_count = 0
            self.go(phase, first, now, "resume after: %s" % self.fault)

    def st_safe_stop(self, now):
        pass   # latched, needs a restart

    def st_finish(self, now):
        pass

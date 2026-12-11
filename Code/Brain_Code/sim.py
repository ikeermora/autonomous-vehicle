# sim.py -- fake Pico + fake Vision so the whole Brain can be tested on a laptop.
# The fake Pico talks through real frames (same protocol.py, same CRC),
# so the link code is tested too. Uses a fake clock, runs much faster than real time.
#
#   python3 sim.py                  full mission
#   python3 sim.py --fault comm     Pico stops answering at t=20 s
#   python3 sim.py --fault motor    motor fault at t=20 s
#   python3 sim.py --fault vision   camera off for 3 s at t=20 s (should recover)
#   python3 sim.py --order blue,green,red,yellow

import argparse
import math
import random

import config as C
import protocol as P
from hfsm import Brain, FINISH, SAFE_STOP
from movement_link import MovementLink


class Pipe:
    """One-direction byte pipe."""
    def __init__(self):
        self.data = b""

    def write(self, b):
        self.data += b

    def take(self, n=256):
        out, self.data = self.data[:n], self.data[n:]
        return out


class Port:
    """What the Brain sees (like pyserial)."""
    def __init__(self, tx, rx):
        self.tx, self.rx = tx, rx

    def write(self, b):
        self.tx.write(b)

    def read(self, n):
        return self.rx.take(n)


class FakeWorld:
    def __init__(self, seed=1):
        rnd = random.Random(seed)
        self.rnd = rnd
        # robot pose: x forward at start, y left, theta in rad (+ = left / CCW)
        self.x, self.y, self.th = 0.0, 0.0, 0.0
        cols = list(C.BALL_COLORS)
        self.balls = {}
        for c in cols:   # keep balls at least 0.5 m apart (else the roller can eat two)
            while True:
                p = (rnd.uniform(0.8, 2.5), rnd.uniform(-2.0, 2.0))
                if all(math.dist(p, q) > 0.5 for q in self.balls.values()):
                    self.balls[c] = p
                    break
        self.buckets = {c: (3.5, -1.5 + i) for i, c in enumerate(cols)}
        self.ramp = (1.0, 2.8)
        self.delivered = []
        self.intake_on = False
        self.bays = [None] * 4
        self.diverter = 0

    def rel(self, px, py):
        """world point -> (distance, angle + left in deg) from the robot."""
        dx, dy = px - self.x, py - self.y
        d = math.hypot(dx, dy)
        a = math.degrees(math.atan2(dy, dx) - self.th)
        a = (a + 180) % 360 - 180
        return d, a

    def drive(self, ds):
        self.x += ds * math.cos(self.th)
        self.y += ds * math.sin(self.th)
        if self.intake_on:   # swallow any ball right in front of the roller
            for c, (bx, by) in list(self.balls.items()):
                d, a = self.rel(bx, by)
                if d < 0.15 and abs(a) < 30:
                    del self.balls[c]
                    self.bays[self.diverter] = c

    def gate_open(self, bay):
        c = self.bays[bay]
        if c is None:
            return
        # bay exit = reference point + 0.25 m forward + bay lateral offset
        ex = self.x + 0.25 * math.cos(self.th) - C.BAY_OFFSET_Y[bay] * math.sin(self.th)
        ey = self.y + 0.25 * math.sin(self.th) + C.BAY_OFFSET_Y[bay] * math.cos(self.th)
        bx, by = self.buckets[c]
        ok = math.hypot(ex - bx, ey - by) < 0.15
        self.delivered.append((c, ok))
        self.bays[bay] = None


class FakePico:
    """Same logic as pico_main.py, but it really moves the fake robot."""
    TURN_RATE = 90.0   # deg/s
    SPEED = 0.30       # m/s

    def __init__(self, world, rx, tx):
        self.w, self.rx, self.tx = world, rx, tx
        self.buf = b""
        self.state = "IDLE"
        self.action_id = 0
        self.turn_left = 0.0    # deg still to turn (+ = clockwise)
        self.dist_left = 0.0
        self.motor_fault = 0
        self.last_valid_rx = 0.0
        self.last_fb = 0.0
        self.seq = 0
        self.dead = False       # stop answering (comm fault)

    def update(self, now, dt):
        self.buf += self.rx.take(4096)
        while b"\n" in self.buf:
            line, self.buf = self.buf.split(b"\n", 1)
            f = P.parse_frame(line)
            if f is not None and not self.dead:
                self.handle(f, now)
        if self.state == "BUSY":
            if abs(self.turn_left) > 1e-6:
                step = math.copysign(min(abs(self.turn_left), self.TURN_RATE * dt), self.turn_left)
                self.turn_left -= step
                self.w.th -= math.radians(step)      # clockwise = theta goes down
            elif abs(self.dist_left) > 1e-6:
                step = math.copysign(min(abs(self.dist_left), self.SPEED * dt), self.dist_left)
                self.dist_left -= step
                self.w.drive(step)
            else:
                self.state = "DONE"
        if self.state != "SAFE_STOP" and now - self.last_valid_rx > 0.5:
            self.state = "SAFE_STOP"
        if now - self.last_fb >= 0.1 and not self.dead:
            self.last_fb = now
            self.seq += 1
            self.tx.write(P.make_frame("FB,%d,%d,%s,%d" % (self.seq, self.action_id, self.state, self.motor_fault)))

    def handle(self, f, now):
        self.last_valid_rx = now
        if self.state == "SAFE_STOP":
            self.state = "IDLE"
        cmd = f[0]
        if cmd == "STOP":
            self.state = "STOPPED"
        elif cmd == "MOVE" and len(f) == 4:
            new_id = int(f[1])
            if new_id == self.action_id and self.state in ("BUSY", "DONE"):
                return
            self.action_id = new_id
            # a little error, like a real robot
            self.turn_left = float(f[2]) * self.w.rnd.uniform(0.95, 1.05)
            self.dist_left = float(f[3]) * self.w.rnd.uniform(0.95, 1.05)
            self.state = "BUSY"
        elif cmd == "INTAKE":
            self.w.intake_on = f[1] == "ON"
        elif cmd == "DIVERT":
            self.w.diverter = int(f[1])
        elif cmd == "GATE" and f[2] == "OPEN":
            self.w.gate_open(int(f[1]))


class FakeVision:
    FOV = 35.0     # deg each side
    RANGE = 5.0    # m  (real camera range still unknown)

    def __init__(self, world):
        self.w = world
        self.frame = 0
        self.blind = False

    def observe(self, now):
        self.frame += 1
        ts = now - 0.03     # 30 ms processing delay
        dets = []
        things = [("ball", c, p) for c, p in self.w.balls.items()]
        things += [("bucket", c, p) for c, p in self.w.buckets.items()]
        things += [("ramp", None, self.w.ramp)]
        for kind, color, (px, py) in things:
            d, a = self.w.rel(px, py)
            if d < self.RANGE and abs(a) < self.FOV and d > 0.05:
                dets.append({"object_type": kind, "color": color, "valid": True,
                             "angle": a + self.w.rnd.gauss(0, 0.5),
                             "distance": d * self.w.rnd.uniform(0.97, 1.03),
                             "timestamp": ts, "position_source": "camera"})
        return {"schema_version": 1, "frame_id": self.frame, "timestamp": ts,
                "detections": dets, "camera_ok": not self.blind, "lidar_ok": False,
                "status": "fault" if self.blind else "camera_only",
                "units": {"distance": "meters", "angle": "degrees", "positive_angle": "left"}}


def run(order=None, fault=None, seed=1, max_time=600.0, quiet=False):
    world = FakeWorld(seed)
    to_pico, to_brain = Pipe(), Pipe()
    pico = FakePico(world, to_pico, to_brain)
    vision = FakeVision(world)
    t = 0.0
    logf = (lambda *a: None) if quiet else (lambda msg: print("[%7.2fs] %s" % (t, msg)))
    link = MovementLink(Port(to_pico, to_brain), log=logf)
    brain = Brain(link, order, log=logf)

    dt = 0.01
    next_brain = next_vision = 0.0
    while t < max_time:
        if fault and 20.0 <= t < 20.0 + dt:
            logf("*** injecting fault: %s" % fault)
            if fault == "comm":
                pico.dead = True
            elif fault == "motor":
                pico.motor_fault = 1
            elif fault == "vision":
                vision.blind = True
        if fault == "vision" and t >= 23.0:
            vision.blind = False
        pico.update(t, dt)
        if t >= next_vision:
            next_vision += 0.05
            if not vision.blind:
                brain.new_obs(vision.observe(t), t)
        if t >= next_brain:
            next_brain += C.BRAIN_PERIOD
            brain.step(t)
            if brain.state in (FINISH, SAFE_STOP):
                break
        t += dt
    logf("END state=%s fault=%s delivered=%s" % (brain.state, brain.fault, world.delivered))
    return brain, world


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--order", default=None, help="e.g. blue,green,red,yellow")
    ap.add_argument("--fault", choices=["comm", "motor", "vision"])
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()
    run(a.order.split(",") if a.order else None, a.fault, a.seed)

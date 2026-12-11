#!/usr/bin/env python3
# brain_main.py -- runs the Brain on the Raspberry Pi 5.
#
#   python3 brain_main.py --vision real     real camera/LiDAR process (Braden's vision_main)
#   python3 brain_main.py --vision sim      fake field on the Pi, but REAL UART + REAL Pico
#                                            (good for the 50% demo with the Pico mock)
#   options: --port /dev/ttyAMA0  --order red,blue,green,yellow  --time 300
#
# The Pico runs pico_main.py from uart-first-try (or Ana's real Movement code).

import argparse
import os
import sys
import time

import config as C
from hfsm import Brain, FINISH, SAFE_STOP
from movement_link import MovementLink, DONE

VISION_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "..", "Color_Object_Detection", "Individual")


def latest_from_queue(q):
    """Nonblocking: newest batch in the queue, or None."""
    import queue
    latest = None
    for _ in range(64):
        try:
            latest = q.get_nowait()
        except queue.Empty:
            break
    return latest


class SimField:
    """Fake field for --vision sim. The fake robot moves only when the
    REAL Pico says DONE, by the amount we asked for."""
    def __init__(self, link):
        import sim
        self.world = sim.FakeWorld(seed=1)
        self.vision = sim.FakeVision(self.world)
        self.link = link
        self.applied = None
        self.cmd = {}
        # catch the commands we send so the fake field can react
        old_move, old_intake = link.send_move, link.set_intake
        old_div, old_gate = link.set_diverter, link.set_gate

        def send_move(h, d, now):
            r = old_move(h, d, now)
            if r is not None:
                self.cmd[r] = (h, d)
            return r
        link.send_move = send_move
        link.set_intake = lambda on: (old_intake(on), setattr(self.world, "intake_on", on))
        link.set_diverter = lambda bay: (old_div(bay), setattr(self.world, "diverter", bay))
        link.set_gate = lambda bay, o: (old_gate(bay, o), o and self.world.gate_open(bay))

    def observe(self, now):
        import math
        mid = self.link.move_id
        if self.link.move_status == DONE and mid != self.applied and mid in self.cmd:
            h, d = self.cmd[mid]
            self.world.th -= math.radians(h)
            steps = max(1, int(abs(d) / 0.01))
            for _ in range(steps):
                self.world.drive(d / steps)
            self.applied = mid
        return self.vision.observe(now)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default=C.PORT)
    ap.add_argument("--baud", type=int, default=C.BAUD)
    ap.add_argument("--vision", choices=["real", "sim"], default="real")
    ap.add_argument("--order", default=None)
    ap.add_argument("--time", type=float, default=600.0, help="max run time, s")
    a = ap.parse_args()

    import serial   # pip install pyserial
    ser = serial.Serial(a.port, a.baud, timeout=0)
    ser.reset_input_buffer()
    t0 = time.monotonic()

    def log(msg):
        print("[%7.2fs] %s" % (time.monotonic() - t0, msg), flush=True)

    link = MovementLink(ser, log=log)
    brain = Brain(link, a.order.split(",") if a.order else None, log=log)

    vision_proc = field = None
    if a.vision == "real":
        sys.path.insert(0, VISION_DIR)
        import vision_main
        from vision_config import load_config
        vision_proc, vision_q, vision_stop = vision_main.start_vision_process(load_config())
    else:
        field = SimField(link)

    next_tick = time.monotonic()
    try:
        while time.monotonic() - t0 < a.time:
            now = time.monotonic()
            obs = field.observe(now) if field else latest_from_queue(vision_q)
            brain.new_obs(obs, now)
            brain.step(now)
            if brain.state in (FINISH, SAFE_STOP):
                break
            # 50 ms tick, no drift
            next_tick += C.BRAIN_PERIOD
            delay = next_tick - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_tick = time.monotonic()   # we were late, don't try to catch up
    except KeyboardInterrupt:
        log("Ctrl+C")
    finally:
        link.disarm()
        log("END state=%s fault=%s bays=%s bad_frames=%d"
            % (brain.state, brain.fault, brain.bays, link.bad_frames))
        if field:
            log("sim delivered: %s" % field.world.delivered)
        ser.close()
        if vision_proc is not None:
            vision_main.stop_vision_process(vision_proc, vision_q, vision_stop)


if __name__ == "__main__":
    main()

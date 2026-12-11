# movement_link.py -- Brain side of the UART link to the Pico.
# Never blocks. The Brain loop calls update() every 50 ms, so the
# heartbeat comes from the main loop (if the HFSM freezes, HB stops too).
#
# `port` is anything with write(bytes) and read(n) -> bytes
# (pyserial with timeout=0 on the Pi, or a fake pipe in the simulator).

import config as C
import protocol as P

# what the Brain thinks about the current MOVE
SENT = "SENT"            # sent, no FB with this id yet
BUSY = "BUSY"            # Pico accepted it and is moving
DONE = "DONE"            # Pico finished and stopped
CANCELLED = "CANCELLED"  # stopped by STOP or by the Pico
FAULT = "FAULT"          # motor fault or Pico safe stop
LOST = "LOST"            # never acknowledged after the resends


class MovementLink:
    def __init__(self, port, log=print):
        self.port = port
        self.log = log
        self.buf = b""
        self.hb_seq = 0
        self.next_hb = 0.0
        self.armed = True          # False = stop sending HB (safe stop)
        self.last_fb = None        # last good FB dict
        self.last_fb_time = None
        self.bad_frames = 0
        # current MOVE
        self.next_id = 1
        self.move_id = None
        self.move_frame = None
        self.move_status = None
        self.move_sent_at = 0.0
        self.resends = 0
        self.done_time = None      # Pi monotonic time when we saw DONE/CANCELLED

    # ---------- called every Brain cycle ----------
    def update(self, now):
        self._read(now)
        if self.armed and now >= self.next_hb:
            self.next_hb = now + C.HB_PERIOD
            self.hb_seq = (self.hb_seq + 1) % 65536
            self.port.write(P.hb(self.hb_seq))
        # MOVE never acknowledged -> resend the SAME frame (same id)
        if self.move_status == SENT and now - self.move_sent_at > C.ACK_TIMEOUT:
            if self.resends < C.MAX_RESENDS:
                self.resends += 1
                self.move_sent_at = now
                self.port.write(self.move_frame)
                self.log("resend MOVE id=%d (%d)" % (self.move_id, self.resends))
            else:
                self.move_status = LOST

    def _read(self, now):
        data = self.port.read(256)
        if data:
            self.buf += data
        while b"\n" in self.buf:
            line, self.buf = self.buf.split(b"\n", 1)
            fb = P.parse_feedback(P.parse_frame(line))
            if fb is None:
                self.bad_frames += 1
                continue
            self.last_fb = fb
            self.last_fb_time = now
            self._check_move(fb, now)
        if len(self.buf) > 512:   # garbage with no '\n'
            self.buf = b""

    def _check_move(self, fb, now):
        if fb["motor_fault"] or fb["state"] in ("SAFE_STOP", "FAULT"):
            if self.move_status != FAULT:
                self.move_status = FAULT
            return
        # only feedback with OUR id counts (an old DONE can't finish a new MOVE)
        if self.move_id is None or fb["action_id"] != self.move_id:
            return
        if self.move_status in (SENT, BUSY):
            if fb["state"] == "BUSY":
                self.move_status = BUSY
            elif fb["state"] == "DONE":
                self.move_status = DONE
                self.done_time = now
            elif fb["state"] in ("STOPPED", "CANCELLED"):
                self.move_status = CANCELLED
                self.done_time = now

    # ---------- what the HFSM uses ----------
    def pico_alive(self, now):
        return self.last_fb_time is not None and now - self.last_fb_time <= C.FB_TIMEOUT

    def motor_fault(self):
        return self.last_fb is not None and (
            self.last_fb["motor_fault"] != 0 or self.last_fb["state"] in ("SAFE_STOP", "FAULT"))

    def moving(self):
        return self.move_status in (SENT, BUSY)

    def send_move(self, heading_deg, dist_m, now):
        """Only one MOVE at a time. Returns the new action id, or None."""
        if self.moving():
            return None
        self.move_id = self.next_id
        self.next_id += 1
        self.move_frame = P.move(self.move_id, heading_deg, dist_m)
        self.move_status = SENT
        self.move_sent_at = now
        self.resends = 0
        self.done_time = None
        self.port.write(self.move_frame)
        self.log("TX MOVE id=%d heading=%.1f dist=%.3f" % (self.move_id, heading_deg, dist_m))
        return self.move_id

    def send_stop(self):
        self.port.write(P.stop())
        if self.moving():
            self.move_status = CANCELLED

    def stopped(self):
        """True when the last STOP was confirmed by the Pico."""
        return self.last_fb is not None and self.last_fb["state"] in ("STOPPED", "IDLE", "DONE", "CANCELLED")

    # body (servos + roller) -- PROPOSED commands, no feedback yet
    def set_diverter(self, bay):
        self.port.write(P.divert(bay))

    def set_gate(self, bay, is_open):
        self.port.write(P.gate(bay, is_open))

    def set_intake(self, on):
        self.port.write(P.intake(on))

    def disarm(self):
        """Safe stop: send STOP and stop the heartbeat so the Pico watchdog also trips."""
        self.port.write(P.stop())
        self.armed = False

# protocol.py -- frame format from uart-first-try (same on Pi and Pico)
#   $<BODY>*<CRC16 hex>\n     CRC-16/CCITT-FALSE over <BODY>
#
# Brain -> Pico:
#   HB,<seq>                        heartbeat, only feeds the watchdog
#   MOVE,<id>,<heading_deg>,<dist_m> + heading = clockwise, + dist = forward
#   STOP                            immediate override
#   (PROPOSED, the Pico ignores them for now)
#   DIVERT,<bay>                    move the 2 diverter servos to bay 0-3
#   GATE,<bay>,<OPEN|CLOSE>         open/close one bay gate
#   INTAKE,<ON|OFF>                 roller on/off
# Pico -> Brain:
#   FB,<seq>,<action_id>,<state>,<motor_fault>
#   state = IDLE | BUSY | DONE | STOPPED | SAFE_STOP  (+ CANCELLED/FAULT from the report)


def crc16_ccitt_false(data):
    crc = 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) if (crc & 0x8000) else (crc << 1)
            crc &= 0xFFFF
    return crc


assert crc16_ccitt_false(b"123456789") == 0x29B1  # standard test vector


def make_frame(body):
    b = body.encode()
    return b"$" + b + b"*" + ("%04X" % crc16_ccitt_false(b)).encode() + b"\n"


def parse_frame(line):
    """Returns the list of fields, or None if the frame is bad."""
    line = line.strip()
    if len(line) < 7 or line[:1] != b"$" or line[-5:-4] != b"*":
        return None
    body = line[1:-5]
    try:
        if int(line[-4:], 16) != crc16_ccitt_false(body):
            return None
    except ValueError:
        return None
    return body.decode(errors="replace").split(",")


# ---- message builders ----
def hb(seq):
    return make_frame("HB,%d" % seq)


def move(action_id, heading_deg, dist_m):
    return make_frame("MOVE,%d,%.1f,%.3f" % (action_id, heading_deg, dist_m))


def stop():
    return make_frame("STOP")


def divert(bay):
    return make_frame("DIVERT,%d" % bay)


def gate(bay, is_open):
    return make_frame("GATE,%d,%s" % (bay, "OPEN" if is_open else "CLOSE"))


def intake(on):
    return make_frame("INTAKE,%s" % ("ON" if on else "OFF"))


def parse_feedback(fields):
    """FB fields -> dict, or None if it isn't a good FB."""
    if fields is None or fields[0] != "FB" or len(fields) != 5:
        return None
    try:
        return {"seq": int(fields[1]), "action_id": int(fields[2]),
                "state": fields[3], "motor_fault": int(fields[4])}
    except ValueError:
        return None

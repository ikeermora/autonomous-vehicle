# test_brain.py -- run with:  python3 test_brain.py
# Everything runs in the simulator, no hardware needed.
import config as C
import protocol as P
import sim
from hfsm import FINISH, SAFE_STOP, turn_cmd

fails = 0


def check(name, ok, extra=""):
    global fails
    print(("PASS " if ok else "FAIL ") + name + ("  " + extra if extra else ""))
    fails += 0 if ok else 1


# --- protocol ---
check("crc test vector", P.crc16_ccitt_false(b"123456789") == 0x29B1)
check("frame round trip", P.parse_frame(P.move(7, -15, 0.2)) == ["MOVE", "7", "-15.0", "0.200"])
bad = bytearray(P.move(7, -15, 0.2)); bad[3] ^= 1
check("bad crc rejected", P.parse_frame(bytes(bad)) is None)
check("vision +left -> MOVE +clockwise", turn_cmd(10.0) == -10.0)

# --- full missions, several random worlds ---
for seed in range(1, 21):
    b, w = sim.run(seed=seed, quiet=True)
    ok = b.state == FINISH and len(w.delivered) == 4 and all(o for _, o in w.delivered)
    check("full mission seed %d" % seed, ok, "%s %s" % (b.state, w.delivered))

# --- delivery order is followed ---
order = ["blue", "green", "red", "yellow"]
b, w = sim.run(order=order, quiet=True)
check("delivery order", [c for c, _ in w.delivered] == order, str(w.delivered))

# --- bays that are NOT centered (alignment math) ---
C.BAY_OFFSET_Y[:] = [0.15, 0.05, -0.05, -0.15]
b, w = sim.run(seed=2, quiet=True)
check("off-center bays line up with buckets", b.state == FINISH and all(o for _, o in w.delivered), str(w.delivered))
C.BAY_OFFSET_Y[:] = [0.0, 0.0, 0.0, 0.0]

# --- faults ---
b, w = sim.run(fault="comm", quiet=True)
check("Pico stops answering -> SAFE_STOP", b.state == SAFE_STOP and "feedback" in b.fault, b.fault)
check("HB stops after SAFE_STOP", b.link.armed is False)
b, w = sim.run(fault="motor", quiet=True)
check("motor fault -> SAFE_STOP", b.state == SAFE_STOP and b.fault == "motor fault", b.fault)
b, w = sim.run(fault="vision", quiet=True)
check("camera lost 3 s -> RECOVERY -> resume -> FINISH", b.state == FINISH, "%s %s" % (b.state, b.recovery_tries))

print("\n%d failed" % fails if fails else "\nALL PASSED")

# pico_main.py  -- Pico 2 W (MicroPython). Guardar en el Pico como main.py
# MOCK de Movement: recibe HB / MOVE / STOP del Pi 5 y responde FB cada 100 ms.
# NO mueve motores. El formato de trama es PROPUESTO (solo para el mock).
#
# Cableado: GP0 (pin 1) = TX -> Pi pin 10 (RXD)
#           GP1 (pin 2) = RX <- Pi pin 8  (TXD)
#           GND (pin 3) <-> Pi pin 6/14 (GND)

from machine import UART, Pin
import time

BAUD = 115200
FB_PERIOD_MS = 100      # Movement -> Brain feedback
WATCHDOG_MS = 500       # sin trama valida -> SAFE_STOP
MOCK_MOVE_MS = 2000     # duracion simulada de un MOVE

uart = UART(0, baudrate=BAUD, tx=Pin(0), rx=Pin(1), bits=8, parity=None, stop=1)
try:
    led = Pin("LED", Pin.OUT)
except Exception:
    led = None


def crc16_ccitt_false(data):
    crc = 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) if (crc & 0x8000) else (crc << 1)
            crc &= 0xFFFF
    return crc


def make_frame(body):
    # body = "FB,12,3,BUSY,0"  ->  b"$FB,12,3,BUSY,0*ABCD\n"
    b = body.encode()
    return b"$" + b + b"*" + ("%04X" % crc16_ccitt_false(b)).encode() + b"\n"


def parse_frame(line):
    # Devuelve lista de campos o None si la trama es invalida
    line = line.strip()
    if len(line) < 7 or line[0:1] != b"$" or line[-5:-4] != b"*":
        return None
    body = line[1:-5]
    try:
        rx_crc = int(line[-4:], 16)
    except ValueError:
        return None
    if rx_crc != crc16_ccitt_false(body):
        return None
    return body.decode().split(",")


# ---- estado del mock ----
state = "IDLE"          # IDLE | BUSY | DONE | STOPPED | SAFE_STOP
action_id = 0
move_start = 0
motor_fault = 0
fb_seq = 0
crc_errors = 0
last_valid_rx = time.ticks_ms()
last_fb = time.ticks_ms()
buf = b""


def handle(fields, now):
    global state, action_id, move_start, last_valid_rx
    last_valid_rx = now
    cmd = fields[0]
    if state == "SAFE_STOP":
        # Al volver la comunicacion NO se reanuda el movimiento: queda IDLE
        state = "IDLE"
    if cmd == "HB":
        return                      # heartbeat: solo alimenta el watchdog
    if cmd == "STOP":
        state = "STOPPED"           # override inmediato
        return
    if cmd == "MOVE" and len(fields) == 4:
        new_id = int(fields[1])
        if new_id == action_id and state in ("BUSY", "DONE"):
            return                  # repetido: no reinicia el movimiento
        action_id = new_id
        heading = float(fields[2])  # + = horario
        dist = float(fields[3])     # + = adelante
        print("MOVE id=%d heading=%.1f deg dist=%.3f m" % (action_id, heading, dist))
        state = "BUSY"
        move_start = now


print("Pico mock listo, UART0 GP0/GP1 @", BAUD)
while True:
    now = time.ticks_ms()

    if uart.any():
        data = uart.read()
        if data:
            buf += data
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            fields = parse_frame(line)
            if fields is None:
                crc_errors += 1
            else:
                try:
                    handle(fields, now)
                except (ValueError, IndexError):
                    crc_errors += 1
        if len(buf) > 256:          # basura sin '\n'
            buf = b""

    # simulacion del movimiento
    if state == "BUSY" and time.ticks_diff(now, move_start) >= MOCK_MOVE_MS:
        state = "DONE"

    # watchdog de seguridad
    if state != "SAFE_STOP" and time.ticks_diff(now, last_valid_rx) > WATCHDOG_MS:
        state = "SAFE_STOP"         # aqui irian los motores a 0
        print("WATCHDOG: sin comunicacion > %d ms -> SAFE_STOP" % WATCHDOG_MS)

    # feedback periodico
    if time.ticks_diff(now, last_fb) >= FB_PERIOD_MS:
        last_fb = now
        fb_seq = (fb_seq + 1) % 65536
        uart.write(make_frame("FB,%d,%d,%s,%d" % (fb_seq, action_id, state, motor_fault)))
        if led:
            led.toggle()

    time.sleep_ms(2)

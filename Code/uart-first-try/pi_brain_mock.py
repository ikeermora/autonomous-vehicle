#!/usr/bin/env python3
"""pi_brain_mock.py -- Raspberry Pi 5. MOCK del lado Brain para el enlace UART.

Envia HB cada 100 ms, manda MOVE / STOP de prueba e imprime el FB del Pico.
Formato de trama PROPUESTO (solo mock):  $<CUERPO>*<CRC16 hex>\n
  CRC-16/CCITT-FALSE sobre <CUERPO>.

Uso:
  python3 pi_brain_mock.py                 # secuencia MOVE, MOVE, STOP
  python3 pi_brain_mock.py --watchdog      # ademas corta el HB 1 s para probar el watchdog
  python3 pi_brain_mock.py --port /dev/ttyAMA0
"""
import argparse
import time

import serial  # pip install pyserial  (o: sudo apt install python3-serial)

HB_PERIOD = 0.100


def crc16_ccitt_false(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) if (crc & 0x8000) else (crc << 1)
            crc &= 0xFFFF
    return crc


assert crc16_ccitt_false(b"123456789") == 0x29B1  # vector de prueba estandar


def make_frame(body: str) -> bytes:
    b = body.encode()
    return b"$" + b + b"*" + f"{crc16_ccitt_false(b):04X}".encode() + b"\n"


def parse_frame(line: bytes):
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/ttyAMA0")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--watchdog", action="store_true", help="pausar HB 1 s para probar el watchdog")
    ap.add_argument("--duration", type=float, default=15.0)
    args = ap.parse_args()

    ser = serial.Serial(args.port, args.baud, timeout=0)
    ser.reset_input_buffer()
    t0 = time.monotonic()

    def log(msg):
        print(f"[{time.monotonic() - t0:6.2f}s] {msg}", flush=True)

    # Guion de prueba: (tiempo_s, trama). Cada MOVE lleva un action_id nuevo.
    script = [
        (1.0, "MOVE,1,15.0,0.000"),   # giro en sitio 15 deg horario
        (4.0, "MOVE,1,15.0,0.000"),   # REPETIDO: el Pico NO debe reiniciar
        (5.0, "MOVE,2,0.0,0.200"),    # recto 0.20 m
        (5.8, "STOP"),                # interrumpe el MOVE 2
        (8.0, "MOVE,3,-15.0,0.050"),  # giro antihorario + 0.05 m
    ]
    hb_pause = (11.0, 12.0) if args.watchdog else None

    buf = b""
    hb_seq = 0
    next_hb = 0.0
    last_fb = None
    last_fb_time = None
    fb_count = 0
    bad = 0

    log(f"Abierto {args.port} @ {args.baud}")
    while (now := time.monotonic() - t0) < args.duration:
        # 1) heartbeat
        paused = hb_pause and hb_pause[0] <= now < hb_pause[1]
        if now >= next_hb:
            next_hb = now + HB_PERIOD
            if not paused:
                hb_seq = (hb_seq + 1) % 65536
                ser.write(make_frame(f"HB,{hb_seq}"))

        # 2) comandos del guion (una sola vez cada uno)
        while script and now >= script[0][0]:
            _, body = script.pop(0)
            ser.write(make_frame(body))
            log(f"TX {body}")

        # 3) feedback del Pico
        buf += ser.read(256)
        while b"\n" in buf:
            line, buf = buf.split(b"\n", 1)
            f = parse_frame(line)
            if f is None or f[0] != "FB" or len(f) != 5:
                bad += 1
                continue
            fb_count += 1
            last_fb_time = now
            key = (f[2], f[3], f[4])            # action_id, state, motor_fault
            if key != last_fb:                  # solo imprimir cambios
                log(f"RX FB action={f[2]} state={f[3]} motor_fault={f[4]}")
                last_fb = key

        if last_fb_time is not None and now - last_fb_time > 0.5:
            log("ALERTA: sin FB del Pico > 500 ms")
            last_fb_time = now
        time.sleep(0.005)

    log(f"Fin. FB recibidos={fb_count} (~{fb_count / args.duration:.1f}/s), tramas malas={bad}")
    ser.close()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""board power time series (xpurt-power-budget): INA232 hwmon power1_input (uW, ~35 ms update) every PERIOD_MS, stamped
with CLOCK_MONOTONIC ns (the walker traces' clock), for DUR_S seconds or until STOPFILE exists; every 10th sample also
the emc2305 fan tach (fan1_input, rpm; -1 if absent), a suspect of the 6.9 / 7.5 W idle levels.
  psamp.py OUT.csv DUR_S [PERIOD_MS=10] [STOPFILE]"""
import glob, os, sys, time
out, dur = sys.argv[1], float(sys.argv[2])
per = float(sys.argv[3]) / 1e3 if len(sys.argv) > 3 else 0.010
stop = sys.argv[4] if len(sys.argv) > 4 else None
path, fan = None, None
for d in sorted(glob.glob("/sys/class/hwmon/hwmon*")):
    try:
        nm = open(f"{d}/name").read()
    except OSError:
        continue
    if nm.startswith("ina232"):
        path = f"{d}/power1_input"
    if nm.startswith("emc2305") and os.path.exists(f"{d}/fan1_input"):
        fan = f"{d}/fan1_input"
if path is None:
    sys.exit("psamp: no ina232 hwmon")
f = open(path)
t_end = time.monotonic() + dur
rows = []
nxt = time.monotonic()
rpm = -1
while time.monotonic() < t_end:
    f.seek(0)
    v = f.read().strip()
    if fan and len(rows) % 10 == 0:
        try:
            rpm = int(open(fan).read().strip())
        except (OSError, ValueError):
            rpm = -1
    rows.append((time.monotonic_ns(), v, rpm))
    if stop and len(rows) % 50 == 0 and os.path.exists(stop):
        break
    nxt += per
    dt = nxt - time.monotonic()
    if dt > 0:
        time.sleep(dt)
with open(out, "w") as o:
    o.write("t_ns,power_uW,fan_rpm\n")
    for t, v, r in rows:
        o.write(f"{t},{v},{r}\n")
print(f"PSAMP {out} samples={len(rows)} path={path} fan={fan}")

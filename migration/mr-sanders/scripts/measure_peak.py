#!/usr/bin/env python3
import sys
import subprocess
import time
import os

if len(sys.argv) < 2:
    print("Usage: measure_peak.py <command...>")
    sys.exit(2)

cmd = sys.argv[1:]
print("Running:", " ".join(cmd))

p = subprocess.Popen(cmd)
pid = p.pid
peak_kb = 0

try:
    while p.poll() is None:
        try:
            with open(f"/proc/{pid}/status", "r") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        parts = line.split()
                        if len(parts) >= 2:
                            val = int(parts[1])
                            if val > peak_kb:
                                peak_kb = val
                        break
        except FileNotFoundError:
            # process may have exited between polling
            pass
        time.sleep(0.05)
    # final check
    try:
        with open(f"/proc/{pid}/status", "r") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        val = int(parts[1])
                        if val > peak_kb:
                            peak_kb = val
                    break
    except FileNotFoundError:
        pass
finally:
    rc = p.wait()

print(f"PEAK_RSS_KB: {peak_kb}")
sys.exit(rc)

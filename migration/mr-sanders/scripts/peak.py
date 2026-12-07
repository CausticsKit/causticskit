#!/usr/bin/env python3
"""peak.py <command...>: measure_peak.py's polled VmRSS peak (PEAK_RSS_KB), then the exact one, the kernel's
high-water RSS of the command and its children (wait4's ru_maxrss, MAXRSS_KB), which no 50 ms poll can miss."""
import os, subprocess, sys

if len(sys.argv) < 2:
    sys.exit("Usage: peak.py <command...>")
p = subprocess.Popen([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "measure_peak.py")]
                     + sys.argv[1:])
_, status, ru = os.wait4(p.pid, 0)
p.returncode = os.waitstatus_to_exitcode(status)
print(f"MAXRSS_KB: {ru.ru_maxrss}")
sys.exit(p.returncode)

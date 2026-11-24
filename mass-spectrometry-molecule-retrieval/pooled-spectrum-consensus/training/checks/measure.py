"""Run a command; report wall time and the peak resident memory of its process tree.

measure.py COMMAND [ARG...]   (GNU time is not installed in this environment)
"""
import json
import resource
import subprocess
import sys
import time

tick = time.monotonic()
code = subprocess.call(sys.argv[1:])
usage = resource.getrusage(resource.RUSAGE_CHILDREN)
print(json.dumps(dict(event='measured', exit_code=code, wall_seconds=round(time.monotonic() - tick, 1),
                      user_seconds=round(usage.ru_utime, 1), system_seconds=round(usage.ru_stime, 1),
                      max_rss_gib=round(usage.ru_maxrss / 1024 ** 2, 2))), file=sys.stderr)
sys.exit(code)

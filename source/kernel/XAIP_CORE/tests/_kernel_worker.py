"""Kill-recovery worker. Usage: python _kernel_worker.py DIR N CRASH_AT SLEEP_S
Restores DIR/ckpt.json if present, runs the workload to tick N, checkpoints every 10 ticks,
calls os._exit(137) right after tick CRASH_AT (if >= 0). Prints full_hash|audit_head at the end."""
import os
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
MASTER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MASTER / "tests"))
from xaip.kernel.kernel import Kernel  # noqa: E402
from _kernel_workload import workload_step  # noqa: E402

d, N, crash_at, sleep_s = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
ck = d / "ckpt.json"
k = Kernel.from_checkpoint(ck) if ck.exists() else Kernel(20260926)
while k.meta["tick"] < N:
    workload_step(k)
    t = k.meta["tick"]
    if t % 10 == 0:
        k.checkpoint(ck)
    if t == crash_at:
        os._exit(137)
    if sleep_s:
        time.sleep(sleep_s)
print(f"{k.full_hash()}|{k.audit.head}|{k.meta['tick']}")

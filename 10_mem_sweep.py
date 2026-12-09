#!/usr/bin/env python3
"""10_mem_sweep.py — [RP5] Run 06_benchmark.py under several cgroup memory limits (not tested yet).

    python 10_mem_sweep.py --limits 1G 1500M 2G 3G 4G -- \
        --model-dir models/tiny-sd-lcm --unet unet/model.int8-mixed.onnx --threads 4 --tag int8 --low-mem

Needs the memory cgroup: /sys/fs/cgroup/cgroup.controllers must list memory; if not, append
cgroup_enable=memory to /boot/firmware/cmdline.txt and reboot. Limits below the model size need swap
(else OOM); SD-card vs NVMe swap changes the results, so report which. Uses sudo systemd-run, or --user (needs delegation).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--limits", nargs="+", required=True, help="MemoryMax values, e.g. 1G 1500M 2G")
    p.add_argument("--swap-max", default="infinity", help="MemorySwapMax (0 = no swap)")
    p.add_argument("--user", action="store_true", help="use systemd-run --user")
    p.add_argument("rest", nargs=argparse.REMAINDER, help="args after -- for 06_benchmark.py (must include --tag)")
    args = p.parse_args()
    rest = [a for a in args.rest if a != "--"]
    if "--tag" not in rest:
        raise SystemExit("Give the --tag of 06_benchmark.py after --.")
    base_tag = rest[rest.index("--tag") + 1]

    ctrl = Path("/sys/fs/cgroup/cgroup.controllers")
    if not ctrl.exists() or "memory" not in ctrl.read_text():
        print("[warning] the memory cgroup controller is not visible. The limits may not be applied (see the docstring).")

    bench = str(Path(__file__).resolve().parent / "06_benchmark.py")
    results = []
    for lim in args.limits:
        argv = list(rest)
        argv[argv.index("--tag") + 1] = f"{base_tag}-mem{lim}"
        cmd = ["systemd-run", "--scope", "--quiet", "-p", f"MemoryMax={lim}", "-p", f"MemorySwapMax={args.swap_max}"]
        if args.user:
            cmd.insert(1, "--user")
        elif os.geteuid() != 0:
            cmd = ["sudo"] + cmd
        cmd += [sys.executable, bench] + argv
        print(f"\n===== MemoryMax={lim} =====\n$ {' '.join(cmd)}", flush=True)
        rc = subprocess.call(cmd)
        status = "ok" if rc == 0 else ("OOM-killed" if rc in (137, -9) else f"exit {rc}")
        results.append((lim, status))
    print("\nsummary:")
    for lim, status in results:
        print(f"  MemoryMax={lim:<8} {status}")
    print("For the latencies, see the <tag>-mem<limit> rows of results/summary.csv.")


if __name__ == "__main__":
    main()

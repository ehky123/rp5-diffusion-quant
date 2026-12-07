#!/usr/bin/env python3
"""10_mem_sweep.py — [RP5] cgroup 메모리 제한을 바꿔 가며 06_benchmark.py 를 실행  (※ 샌드박스에서 미검증)

"DRAM 이 얼마나 있어야 이 설정이 제 속도를 내는가"를 재는 실험. FP32 와 INT8 각각 돌려서
지연 시간 vs 메모리 예산 곡선을 그리면 양자화가 필요한 DRAM 을 얼마나 낮추는지 보인다.

    python 10_mem_sweep.py --limits 1G 1500M 2G 3G 4G -- \
        --model-dir models/tiny-sd-lcm --unet unet/model.int8-mixed.onnx --threads 4 --tag int8 --low-mem

준비 사항
  - 메모리 cgroup 이 켜져 있어야 한다:  cat /sys/fs/cgroup/cgroup.controllers  에 memory 가 보여야 함.
    안 보이면 /boot/firmware/cmdline.txt 끝에 `cgroup_enable=memory` 를 추가하고 재부팅.
  - 제한보다 큰 모델을 돌리려면 스왑이 있어야 한다(없으면 OOM 으로 종료 → 그 자체가 결과).
    스왑을 SD 카드에 둘지 NVMe 에 둘지에 따라 결과가 크게 달라지므로 보고서에 반드시 적을 것.
  - 기본은 sudo systemd-run 을 쓴다. --user 를 주면 사용자 세션 scope 로 실행(위임 설정 필요).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--limits", nargs="+", required=True, help="MemoryMax 값들 (예: 1G 1500M 2G)")
    p.add_argument("--swap-max", default="infinity", help="MemorySwapMax (0 이면 스왑 금지)")
    p.add_argument("--user", action="store_true", help="systemd-run --user 사용")
    p.add_argument("rest", nargs=argparse.REMAINDER, help="-- 뒤는 06_benchmark.py 인자 (--tag 포함)")
    args = p.parse_args()
    rest = [a for a in args.rest if a != "--"]
    if "--tag" not in rest:
        raise SystemExit("-- 뒤에 06_benchmark.py 의 --tag 를 지정하세요.")
    base_tag = rest[rest.index("--tag") + 1]

    ctrl = Path("/sys/fs/cgroup/cgroup.controllers")
    if not ctrl.exists() or "memory" not in ctrl.read_text():
        print("[경고] 메모리 cgroup 컨트롤러가 보이지 않습니다. 제한이 적용되지 않을 수 있습니다 (docstring 참고).")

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
    print("\n요약:")
    for lim, status in results:
        print(f"  MemoryMax={lim:<8} {status}")
    print("지연 시간은 results/summary.csv 의 <tag>-mem<limit> 행을 보세요.")


if __name__ == "__main__":
    main()

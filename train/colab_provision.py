"""Helper to provision a Colab GPU session via `colab --auth=adc` with clean 42 exit on no-GPU."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys


def get_cu_balance() -> tuple[float, int]:
    res = subprocess.run(["colab", "--auth=adc", "usage"], text=True, capture_output=True)
    if res.returncode != 0:
        raise RuntimeError(f"colab usage failed:\n{res.stdout}\n{res.stderr}")
    txt = res.stdout + "\n" + res.stderr
    m_bal = re.search(r"Current balance:\s*([0-9.]+)", txt)
    m_act = re.search(r"Active assignments:\s*(\d+)", txt)
    bal = float(m_bal.group(1)) if m_bal else -1.0
    act = int(m_act.group(1)) if m_act else 0
    return bal, act


def try_provision(session: str, gpu_order: list[str]) -> str | None:
    for gpu in gpu_order:
        print(f"[colab_provision] Trying --gpu {gpu} for session {session}...", flush=True)
        res = subprocess.run(
            ["colab", "--auth=adc", "new", "-s", session, "--gpu", gpu],
            text=True,
            capture_output=True,
        )
        combined = res.stdout + "\n" + res.stderr
        if res.returncode == 0:
            print(f"[colab_provision] Provisioned {gpu}:\n{combined.strip()}", flush=True)
            return gpu
        print(f"[colab_provision] {gpu} unavailable: {combined.strip()[-400:]}", flush=True)
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Provision Colab GPU session safely")
    parser.add_argument("--session", default="typepatch-sft")
    parser.add_argument("--gpus", nargs="+", default=["H100", "A100", "G4", "L4"])
    args = parser.parse_args()

    bal, active = get_cu_balance()
    print(f"[colab_provision] Balance={bal:.2f} CUs, active_assignments={active}", flush=True)
    gpu = try_provision(args.session, args.gpus)
    if gpu is None:
        print(json.dumps({"provisioned": False, "balance": bal}))
        return 42
    bal_after, active_after = get_cu_balance()
    print(
        json.dumps({"provisioned": True, "gpu": gpu, "balance": bal_after, "active": active_after})
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

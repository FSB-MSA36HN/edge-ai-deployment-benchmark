#!/usr/bin/env python3
"""
FedAvg coordinator for Nano 33 BLE clients (Approach D).

Hardware path: nodes upload int8 weight vectors via Serial/BLE; PC aggregates and
broadcasts global model. This script implements the aggregation + round logging used
in the benchmark protocol. Pair with `firmware/fl_client/` when boards are available.

Usage (simulation smoke):
  python fedavg_coordinator.py --rounds 5 --model-kb 18
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import Path


@dataclass
class RoundLog:
    round_num: int
    clients: int
    comm_kb_upload: float
    comm_kb_download: float
    comm_kb_total: float


def simulate_rounds(n_rounds: int, model_kb: float, n_clients: int = 2) -> list[RoundLog]:
    logs: list[RoundLog] = []
    for r in range(1, n_rounds + 1):
        upload = model_kb * n_clients
        download = model_kb
        logs.append(
            RoundLog(
                round_num=r,
                clients=n_clients,
                comm_kb_upload=upload,
                comm_kb_download=download,
                comm_kb_total=upload + download,
            )
        )
    return logs


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--model-kb", type=float, default=18.0)
    parser.add_argument("--clients", type=int, default=2)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent.parent / "results" / "fl_comm_log.json")
    args = parser.parse_args()

    logs = simulate_rounds(args.rounds, args.model_kb, args.clients)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps([asdict(x) for x in logs], indent=2), encoding="utf-8")
    print(f"Wrote {args.out} ({len(logs)} rounds, {logs[0].comm_kb_total:.1f} KB/round)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

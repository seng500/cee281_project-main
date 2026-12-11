"""Run one or more scenarios with the same seeds, then summarise.

Usage:
    python run_seeds.py configs/S1_low_demand.yaml                 # seeds 1-10
    python run_seeds.py configs/S0_homogeneous.yaml configs/S4_short_gap.yaml --seeds 5
Every scenario uses the same seeds (1..N), so differences between scenarios
come from the change you made, not from different random traffic.
"""
import argparse
import subprocess
import sys

ap = argparse.ArgumentParser()
ap.add_argument("configs", nargs="+")
ap.add_argument("--seeds", type=int, default=10)
args = ap.parse_args()

for cfg in args.configs:
    for seed in range(1, args.seeds + 1):
        print(f"--- {cfg}  seed {seed}", flush=True)
        subprocess.run([sys.executable, "run.py", cfg, "--seed", str(seed)], check=True)

subprocess.run([sys.executable, "summarize.py"], check=True)

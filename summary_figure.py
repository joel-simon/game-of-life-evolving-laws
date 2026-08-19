"""Generate a single summary figure for the evolving-laws study.

Reads metrics.json / invasion.json produced by earlier runs and composes a
multi-panel narrative figure: convergent evolution, the invasion hierarchy,
and the coexistence attractor.
"""

import json
import os
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load(path):
    with open(path) as f:
        return json.load(f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--evo", default="out_res/metrics.json")
    p.add_argument("--inv-evo", default="out_inv_res/invasion.json")
    p.add_argument("--coex", default="out_coex/invasion.json")
    p.add_argument("--out", default="out_summary/summary.png")
    args = p.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    # Panel A: convergent evolution (population + diversity).
    evo = load(args.evo)
    series = evo["series"]
    steps = [s["step"] for s in series]
    pop = [s["live_fraction"] for s in series]
    div = [s["diversity"] for s in series]
    ax = axes[0, 0]
    ax.plot(steps, pop, "C0-", label="live fraction")
    ax.set_ylabel("live fraction", color="C0")
    ax.set_xlabel("step")
    ax2 = ax.twinx()
    ax2.plot(steps, div, "C3-", label="law diversity")
    ax2.set_ylabel("law diversity (Shannon)", color="C3")
    ax.set_title("A. Evolution under a resource cost:\n"
                 "population equilibrates, laws consolidate")

    # Panel B: invasion hierarchy (evolved vs Conway).
    inv = load(args.inv_evo)
    ax = axes[0, 1]
    a, b = inv["law_a"], inv["law_b"]
    for r in inv["runs"]:
        if r["invader"] == b:
            ax.plot(r["shares"], "C2-", alpha=0.7)
        else:
            ax.plot(r["shares"], "C1-", alpha=0.7)
    ax.set_ylim(0, 1)
    ax.set_xlabel("step")
    ax.set_ylabel("invader share")
    ax.set_title(f"B. Competitive exclusion:\nevolved {b} (green) always beats "
                 f"ancestor {a} (orange)")

    # Panel C+D: coexistence attractor, both directions.
    coex = load(args.coex)
    ca, cb = coex["law_a"], coex["law_b"]
    for ax, invader, resident in [(axes[1, 0], cb, ca), (axes[1, 1], ca, cb)]:
        runs = [r for r in coex["runs"] if r["invader"] == invader]
        for r in runs:
            ax.plot(r["shares"], label=f"f0={r['invader_start_frac']}")
        ax.set_ylim(0, 1)
        ax.axhline(0.5, ls=":", c="gray", lw=0.8)
        ax.set_xlabel("step")
        ax.set_ylabel(f"{invader} share")
        ax.legend(fontsize=7, ncol=2)
        ax.set_title(f"{'C' if invader==cb else 'D'}. {invader} invading "
                     f"{resident}\n(converges to interior equilibrium)")

    fig.suptitle("Evolving Laws of Life: rules compete, converge, and coexist",
                 fontsize=14, y=1.0)
    fig.tight_layout()
    fig.savefig(args.out, dpi=120, bbox_inches="tight")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

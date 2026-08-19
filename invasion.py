"""Invasion & niche-construction assays for evolving-laws Life.

Question (from the research idea): do evolved rules "outperform their
ancestors specifically in environments they helped create"?

We test this with controlled two-law arenas (mutation OFF, so we measure pure
competitive dynamics between two fixed laws):

  invade(resident, invader, invader_frac):
      Seed a world that is mostly `resident` with a small `invader` patch/
      sprinkle. Measure whether the invader's share grows or shrinks.

We run it both ways for a pair (A, B) and at several starting frequencies to
detect frequency dependence (a signature of niche construction / coexistence):
  - If A invades B AND B invades A  -> stable coexistence (protected polymorphism)
  - If A invades B but B cannot invade A -> A is globally superior
  - If neither invades -> mutual exclusion (founder takes all)

Outputs a JSON + a heatmap-style summary per pair.
"""

import argparse
import json
import os
import numpy as np
import taichi as ti

from evolife import EvoLife, GENOME_BITS
from evolve import rule_to_genome, rule_str, CONWAY


def run_pair(sim, N, resident_g, invader_g, invader_frac, density, steps, rng, R=None):
    """Seed resident+invader mixture, return invader share time series."""
    alive0 = (rng.random((N, N)) < density).astype(np.int32)
    pick_inv = rng.random((N, N)) < invader_frac
    g0 = np.where(pick_inv, invader_g, resident_g).astype(np.int32)
    g0 = np.where(alive0 == 1, g0, 0).astype(np.int32)
    sim.set_from_numpy(alive0, g0)

    shares = []
    pops = []
    for t in range(steps):
        st = sim.state.to_numpy()
        gn = sim.genome.to_numpy()
        live = st == 1
        pop = int(live.sum())
        pops.append(pop)
        if pop == 0:
            shares.append(0.0)
            break
        inv = int(((gn == invader_g) & live).sum())
        shares.append(inv / pop)
        sim.step()
    return shares, pops


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    p.add_argument("--n", type=int, default=192)
    p.add_argument("--steps", type=int, default=400)
    p.add_argument("--density", type=float, default=0.3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--arch", choices=["gpu", "cpu"], default="gpu")
    p.add_argument("--law-a", default="B3/S23")
    p.add_argument("--law-b", default="B36/S23")
    p.add_argument("--engine", choices=["base", "resource"], default="base")
    p.add_argument("--R", type=float, default=8.0)
    p.add_argument("--cost", type=float, default=3.0)
    p.add_argument("--regrow", type=float, default=1.0)
    p.add_argument("--upkeep", type=float, default=1.0)
    args = p.parse_args()

    ti.init(arch=ti.gpu if args.arch == "gpu" else ti.cpu)
    os.makedirs(args.output, exist_ok=True)

    def parse_rule(s):
        b_part, s_part = s.split("/")
        b = [int(c) for c in b_part[1:]]
        surv = [int(c) for c in s_part[1:]]
        return rule_to_genome(b, surv)

    A = parse_rule(args.law_a)
    B = parse_rule(args.law_b)

    sim = EvoLife(n=args.n, mutation_rate=0.0)
    if args.engine == "resource":
        from evolife_resource import EvoLifeResource
        sim = EvoLifeResource(n=args.n, mutation_rate=0.0, R=args.R,
                              cost=args.cost, regrow=args.regrow,
                              upkeep=args.upkeep)
    fracs = [0.02, 0.1, 0.25, 0.5, 0.75, 0.9]
    results = {"law_a": args.law_a, "law_b": args.law_b, "runs": []}

    for (res, inv, res_name, inv_name) in [
        (A, B, args.law_a, args.law_b),
        (B, A, args.law_b, args.law_a),
    ]:
        for f in fracs:
            rng = np.random.default_rng(args.seed)
            shares, pops = run_pair(sim, args.n, res, inv, f,
                                    args.density, args.steps, rng)
            start = shares[0]
            end = shares[-1]
            results["runs"].append({
                "resident": res_name, "invader": inv_name,
                "invader_start_frac": f,
                "invader_share_start": start,
                "invader_share_end": end,
                "delta": end - start,
                "final_pop": pops[-1],
                "shares": shares,
            })
            print(f"resident={res_name:12s} invader={inv_name:12s} "
                  f"f0={f:.2f} -> end_share={end:.3f} "
                  f"delta={end-start:+.3f} pop={pops[-1]}")

    with open(os.path.join(args.output, "invasion.json"), "w") as fp:
        json.dump(results, fp, indent=2)

    plot(results, args.output)


def plot(results, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    a, b = results["law_a"], results["law_b"]
    for ax, invader in zip(axes, [b, a]):
        runs = [r for r in results["runs"] if r["invader"] == invader]
        for r in runs:
            ax.plot(r["shares"], label=f"f0={r['invader_start_frac']}")
        ax.set_title(f"{invader} invading {a if invader==b else b}")
        ax.set_xlabel("step")
        ax.set_ylabel(f"{invader} share")
        ax.set_ylim(0, 1)
        ax.axhline(0.5, ls=":", c="gray", lw=0.8)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(output, "invasion.png"), dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    main()

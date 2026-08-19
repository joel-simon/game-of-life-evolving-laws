"""Mutual-invasibility screen: classify law pairs by coexistence outcome.

For each unordered pair (A, B) we run two rare-invasion trials in the resource
regime (mutation OFF):
  - can A (rare, f0) invade a B-resident world?  -> A_up
  - can B (rare, f0) invade an A-resident world?  -> B_up
Classification (using the sign of the invader's share change from rare):
  - both grow  -> COEXIST (negative frequency dependence; true law ecology)
  - only one grows -> DOMINATES (competitive exclusion)
  - neither grows -> EXCLUSION (positive freq dependence; founder control)
"""

import argparse
import itertools
import json
import os
import numpy as np
import taichi as ti

from evolife_resource import EvoLifeResource
from evolve import rule_to_genome


def parse_rule(s):
    b_part, s_part = s.split("/")
    b = [int(c) for c in b_part[1:]]
    surv = [int(c) for c in s_part[1:]]
    return rule_to_genome(b, surv)


def invade(sim, N, resident_g, invader_g, f0, density, steps, rng):
    alive0 = (rng.random((N, N)) < density).astype(np.int32)
    pick = rng.random((N, N)) < f0
    g0 = np.where(pick, invader_g, resident_g).astype(np.int32)
    g0 = np.where(alive0 == 1, g0, 0).astype(np.int32)
    sim.set_from_numpy(alive0, g0)
    share_end = 0.0
    for t in range(steps):
        st = sim.state.to_numpy()
        gn = sim.genome.to_numpy()
        live = st == 1
        pop = int(live.sum())
        if pop == 0:
            return 0.0
        share_end = int(((gn == invader_g) & live).sum()) / pop
        sim.step()
    return share_end


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    p.add_argument("--n", type=int, default=160)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--density", type=float, default=0.3)
    p.add_argument("--f0", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--R", type=float, default=8.0)
    p.add_argument("--cost", type=float, default=3.0)
    p.add_argument("--regrow", type=float, default=1.0)
    p.add_argument("--upkeep", type=float, default=1.0)
    p.add_argument("--laws", nargs="+", default=[
        "B3/S23", "B13/S012345", "B13/S01234", "B13/S0123456",
        "B3/S012345", "B1/S012345", "B13/S2345",
    ])
    args = p.parse_args()

    ti.init(arch=ti.gpu)
    os.makedirs(args.output, exist_ok=True)
    sim = EvoLifeResource(n=args.n, mutation_rate=0.0, R=args.R, cost=args.cost,
                          regrow=args.regrow, upkeep=args.upkeep)

    laws = args.laws
    gmap = {s: parse_rule(s) for s in laws}
    results = []
    for a, b in itertools.combinations(laws, 2):
        rng = np.random.default_rng(args.seed)
        a_up = invade(sim, args.n, gmap[b], gmap[a], args.f0,
                      args.density, args.steps, rng)
        rng = np.random.default_rng(args.seed)
        b_up = invade(sim, args.n, gmap[a], gmap[b], args.f0,
                      args.density, args.steps, rng)
        a_grows = a_up > args.f0
        b_grows = b_up > args.f0
        if a_grows and b_grows:
            verdict = "COEXIST"
        elif a_grows and not b_grows:
            verdict = f"{a} dominates"
        elif b_grows and not a_grows:
            verdict = f"{b} dominates"
        else:
            verdict = "EXCLUSION"
        results.append({"a": a, "b": b, "a_invade_share": a_up,
                        "b_invade_share": b_up, "verdict": verdict})
        print(f"{a:14s} vs {b:14s} | a_rare->{a_up:.3f} b_rare->{b_up:.3f} "
              f"| {verdict}")

    with open(os.path.join(args.output, "screen.json"), "w") as fp:
        json.dump({"args": vars(args), "results": results}, fp, indent=2)


if __name__ == "__main__":
    main()

"""Runner for the evolving-laws Game of Life (see evolife.py).

Tracks, per step:
  - population (live fraction)
  - number of distinct genomes ("laws") present
  - the dominant law and its share
  - Shannon diversity of the law distribution

Writes:
  - final_state.png            : live cells (white on black)
  - final_laws.png             : live cells colored by genome hash (territories)
  - population.png             : population + diversity over time
  - law_share.png              : share of the top-K laws over time
  - metrics.json               : full time series + summary
  - (optionally) frames/ for a montage
"""

import argparse
import json
import os
import hashlib
import numpy as np
import taichi as ti

from evolife import EvoLife, GENOME_BITS


def rule_to_genome(birth, survive):
    """Encode B/S rule (lists of neighbor counts) into an 18-bit genome int."""
    g = 0
    for n in birth:
        g |= (1 << n)
    for n in survive:
        g |= (1 << (9 + n))
    return g


def genome_to_rule(g):
    birth = [n for n in range(9) if (g >> n) & 1]
    survive = [n for n in range(9) if (g >> (9 + n)) & 1]
    return birth, survive


def rule_str(g):
    b, s = genome_to_rule(g)
    return "B" + "".join(map(str, b)) + "/S" + "".join(map(str, s))


# Conway's Life: B3/S23
CONWAY = rule_to_genome([3], [2, 3])


def genome_color(g):
    """Deterministic pseudo-random RGB for a genome, for territory maps."""
    h = hashlib.md5(str(int(g)).encode()).digest()
    return np.array([h[0], h[1], h[2]], dtype=np.uint8)


def analyze(state, genome):
    """Return metrics dict for the current live population."""
    live = state == 1
    pop = int(live.sum())
    metrics = {"population": pop, "live_fraction": pop / state.size}
    if pop == 0:
        metrics.update({"n_laws": 0, "dominant_law": None,
                        "dominant_share": 0.0, "diversity": 0.0,
                        "law_counts": {}})
        return metrics
    genomes = genome[live].astype(np.int64)
    vals, counts = np.unique(genomes, return_counts=True)
    order = np.argsort(-counts)
    vals, counts = vals[order], counts[order]
    probs = counts / counts.sum()
    diversity = float(-(probs * np.log(probs + 1e-12)).sum())
    metrics.update({
        "n_laws": int(len(vals)),
        "dominant_law": int(vals[0]),
        "dominant_rule": rule_str(int(vals[0])),
        "dominant_share": float(counts[0] / pop),
        "diversity": diversity,
        "law_counts": {int(v): int(c) for v, c in zip(vals[:20], counts[:20])},
    })
    return metrics


def render_state(state, path):
    img = (state.astype(np.float32))
    ti.tools.imwrite(img, path)


def render_laws(state, genome, path):
    N = state.shape[0]
    rgb = np.zeros((N, N, 3), dtype=np.uint8)
    live = state == 1
    uniq = np.unique(genome[live]) if live.any() else np.array([], dtype=np.int64)
    color_map = {int(g): genome_color(g) for g in uniq}
    for g, c in color_map.items():
        mask = live & (genome == g)
        rgb[mask] = c
    # Taichi imwrite expects float in [0,1] or uint8; use PIL-like via numpy save.
    from PIL import Image
    Image.fromarray(rgb, "RGB").save(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True)
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--n", type=int, default=256)
    p.add_argument("--density", type=float, default=0.3)
    p.add_argument("--mutation", type=float, default=0.001)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--init", choices=["conway", "random", "mixture", "two"],
                   default="random")
    p.add_argument("--law-a", default="B3/S012345")
    p.add_argument("--law-b", default="B1/S012345")
    p.add_argument("--frac-a", type=float, default=0.5)
    p.add_argument("--arch", choices=["gpu", "cpu"], default="gpu")
    p.add_argument("--forbid", default="",
                   help="Comma list of birth bits mutation may never set, "
                        "e.g. '0,1' to forbid spontaneous generation.")
    p.add_argument("--engine", choices=["base", "resource"], default="base")
    p.add_argument("--R", type=float, default=8.0)
    p.add_argument("--cost", type=float, default=4.0)
    p.add_argument("--regrow", type=float, default=1.0)
    p.add_argument("--upkeep", type=float, default=1.0)
    p.add_argument("--save-frames", action="store_true")
    p.add_argument("--frame-every", type=int, default=20)
    args = p.parse_args()

    ti.init(arch=ti.gpu if args.arch == "gpu" else ti.cpu, random_seed=args.seed)
    np.random.seed(args.seed)

    allowed_mask = (1 << GENOME_BITS) - 1
    if args.forbid:
        for tok in args.forbid.split(","):
            tok = tok.strip()
            if tok != "":
                allowed_mask &= ~(1 << int(tok))

    sim = EvoLife(n=args.n, mutation_rate=args.mutation, seed=args.seed,
                  allowed_mask=allowed_mask)
    if args.engine == "resource":
        from evolife_resource import EvoLifeResource
        sim = EvoLifeResource(n=args.n, mutation_rate=args.mutation,
                              R=args.R, cost=args.cost, regrow=args.regrow,
                              upkeep=args.upkeep, allowed_mask=allowed_mask)
    rng = np.random.default_rng(args.seed)
    N = args.n
    alive0 = (rng.random((N, N)) < args.density).astype(np.int32)
    if args.init == "conway":
        g0 = np.full((N, N), CONWAY, dtype=np.int32)
    elif args.init == "mixture":
        highlife = rule_to_genome([3, 6], [2, 3])
        pick = rng.random((N, N)) < 0.5
        g0 = np.where(pick, CONWAY, highlife).astype(np.int32)
    elif args.init == "two":
        def _parse(s):
            bp, sp = s.split("/")
            return rule_to_genome([int(c) for c in bp[1:]],
                                  [int(c) for c in sp[1:]])
        ga, gb = _parse(args.law_a), _parse(args.law_b)
        pick = rng.random((N, N)) < args.frac_a
        g0 = np.where(pick, ga, gb).astype(np.int32)
    else:  # random laws
        g0 = rng.integers(0, 1 << GENOME_BITS, size=(N, N), dtype=np.int32)
    g0 = np.where(alive0 == 1, g0, 0).astype(np.int32)
    sim.set_from_numpy(alive0, g0)

    os.makedirs(args.output, exist_ok=True)
    frames_dir = os.path.join(args.output, "frames")
    if args.save_frames:
        os.makedirs(frames_dir, exist_ok=True)

    series = []
    for t in range(args.steps):
        st = sim.state.to_numpy()
        gn = sim.genome.to_numpy()
        m = analyze(st, gn)
        m["step"] = t
        series.append(m)
        if args.save_frames and t % args.frame_every == 0:
            render_laws(st, gn, os.path.join(frames_dir, f"laws_{t:05d}.png"))
        if m["population"] == 0:
            print(f"[step {t}] population extinct.")
            break
        sim.step()

    # Final snapshot.
    st = sim.state.to_numpy()
    gn = sim.genome.to_numpy()
    render_state(st, os.path.join(args.output, "final_state.png"))
    render_laws(st, gn, os.path.join(args.output, "final_laws.png"))

    with open(os.path.join(args.output, "metrics.json"), "w") as f:
        json.dump({"args": vars(args), "series": series}, f, indent=2)

    plot_metrics(series, args.output)

    last = series[-1]
    print(f"init={args.init} steps={len(series)} "
          f"final_pop={last['population']} n_laws={last['n_laws']} "
          f"dominant={last.get('dominant_rule')} "
          f"share={last['dominant_share']:.2f} div={last['diversity']:.2f}")


def plot_metrics(series, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = [s["step"] for s in series]
    pop = [s["live_fraction"] for s in series]
    div = [s["diversity"] for s in series]
    nlaws = [s["n_laws"] for s in series]
    dom = [s["dominant_share"] for s in series]

    fig, ax1 = plt.subplots(figsize=(8, 4))
    ax1.plot(steps, pop, "w-" if False else "C0-", label="live fraction")
    ax1.set_xlabel("step")
    ax1.set_ylabel("live fraction", color="C0")
    ax2 = ax1.twinx()
    ax2.plot(steps, div, "C3-", label="law diversity (Shannon)")
    ax2.set_ylabel("law diversity", color="C3")
    fig.tight_layout()
    fig.savefig(os.path.join(output, "population.png"), dpi=110)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(steps, nlaws, "C2-", label="# distinct laws")
    ax.set_xlabel("step")
    ax.set_ylabel("# distinct laws", color="C2")
    ax3 = ax.twinx()
    ax3.plot(steps, dom, "C1-", label="dominant law share")
    ax3.set_ylabel("dominant share", color="C1")
    ax3.set_ylim(0, 1)
    fig.tight_layout()
    fig.savefig(os.path.join(output, "law_share.png"), dpi=110)
    plt.close(fig)


if __name__ == "__main__":
    main()

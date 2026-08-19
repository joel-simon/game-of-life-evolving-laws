# Evolving Laws of Life

*Research lineage: parent node `N_fbdrt537xx` (Game of Life seed), idea
`I_x58z9jgkke` — "What if Life's laws could reproduce and evolve?"*

## The question

Conway's Game of Life runs under one fixed rule (B3/S23). What happens if the
**rule itself is heritable and mutable**, carried by each living cell and passed
to offspring? Instead of organisms adapting under fixed physics, rival "laws of
physics" compete for descendants. Do stable ecologies of incompatible laws
emerge? Do evolved laws outperform their ancestors?

## Model

Every **living** cell carries an 18-bit genome: a birth mask `B[0..8]` and a
survival mask `S[0..8]`.

- A living cell with `n` live neighbors survives iff **its own** `S[n] == 1`.
- A dead cell with `n` live neighbors is **born** iff a majority of its live
  neighbors have `B[n] == 1`. The newborn's genome is assembled by per-bit
  **majority vote** over its live neighbors (recombination), with a small
  chance of **point mutation** per bit.

Two engines:

- **base** (`evolife.py`): the pure rule above.
- **resource** (`evolife_resource.py`): adds a per-cell substrate `r∈[0,R]`.
  Births cost substrate; living cells pay upkeep and **starve** if it runs out
  (overriding their survival law); empty cells regrow substrate. This imposes a
  carrying capacity — being alive is no longer free.

## Findings

### 1. Without a cost, evolution collapses to space-fillers
Starting from a soup of random laws in the base engine, selection relentlessly
favors permissive birth/survival (e.g. `B01…`, `S…678`). The world saturates
into a featureless high-density soup. Diversity stays high only as noise. Even
forbidding spontaneous generation (B0/B1) doesn't help: permissive **survival**
makes cells immortal and density ratchets up. *Fecundity is free, so it always
wins.*

### 2. With a resource cost, evolution converges — repeatably — to a self-limiting law
Adding substrate upkeep changes everything. From random laws, **3/3 seeds
converge to the same dominant law `B13/S012345`**: fecund (born from 1 or 3
neighbors) but with an **evolved overpopulation death limit** (dies at 6+
neighbors), rediscovering a Conway-like self-regulation. Population settles to a
~34% equilibrium; law diversity consolidates over time (Panel A).

### 3. Evolved laws strictly dominate their ancestor
In head-to-head invasion assays, `B13/S012345` invades a Conway world from as
little as 2% and sweeps to fixation, while Conway can never invade it — even
starting at 90%, Conway goes extinct (Panel B). The evolved law is
unconditionally superior, not merely founder-favored.

### 4. A stable two-law ecology exists (negative frequency dependence)
A mutual-invasibility screen over evolved laws reveals three regimes:
**dominance**, **founder-controlled exclusion**, and — for `B3/S012345` vs
`B1/S012345` — genuine **coexistence**. Each law grows when rare, and from a
wide range of starting frequencies the system converges to an interior
equilibrium (~80% B3 / ~20% B1), guarded by a low-frequency Allee extinction
threshold (Panels C, D). The two laws remain **finely interpenetrated** rather
than segregating into territories: the B1 minority persists embedded in the B3
majority precisely because it does best when rare.

![summary](docs/summary.png)

Territory map of the coexisting mixture (green = B3/S012345, white = B1/S012345):

![coexistence](docs/coex_territories.png)

## Reproduce

```bash
uv sync --python 3.12

# 1. Convergent evolution under a resource cost (Panel A):
uv run python evolve.py --engine resource --init random --steps 800 \
    --density 0.3 --mutation 0.0008 --R 8 --cost 3 --regrow 1 --upkeep 1 \
    --seed 1 --output out_res

# 2. Evolved law vs its ancestor (Panel B):
uv run python invasion.py --engine resource --law-a "B3/S23" \
    --law-b "B13/S012345" --steps 400 --output out_inv_res

# 3. Coexistence screen (finds the frequency-dependent pair):
uv run python coexist_screen.py --output out_screen

# 4. Coexistence attractor, both directions (Panels C, D):
uv run python invasion.py --engine resource --law-a "B3/S012345" \
    --law-b "B1/S012345" --steps 400 --output out_coex

# Compose the summary figure:
uv run python summary_figure.py
```

The original Conway seed is preserved in `main.py`.

## Files
- `evolife.py` — base evolving-laws engine (Taichi).
- `evolife_resource.py` — resource/upkeep engine (carrying capacity).
- `evolve.py` — runner: seeding modes, metrics, territory maps, plots.
- `invasion.py` — two-law invasion assay across starting frequencies.
- `coexist_screen.py` — mutual-invasibility screen classifying law pairs.
- `summary_figure.py` — composes the multi-panel narrative figure.

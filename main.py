"""Conway's Game of Life in Taichi. Runs headless, writes final_state.png."""

import argparse
import os
import taichi as ti

ti.init(arch=ti.gpu)

parser = argparse.ArgumentParser()
parser.add_argument("--output", required=True, help="Output directory")
parser.add_argument("--steps", type=int, default=1000)
parser.add_argument("--density", type=float, default=0.2)
args = parser.parse_args()

N = 256
cells = ti.field(ti.i32, shape=(N, N))
nxt = ti.field(ti.i32, shape=(N, N))


@ti.kernel
def seed(density: ti.f32):
    for i, j in cells:
        cells[i, j] = 1 if ti.random() < density else 0


@ti.kernel
def step():
    for i, j in cells:
        n = 0
        for di, dj in ti.ndrange((-1, 2), (-1, 2)):
            if di or dj:
                n += cells[(i + di) % N, (j + dj) % N]
        nxt[i, j] = 1 if (cells[i, j] and 2 <= n <= 3) or n == 3 else 0
    for i, j in cells:
        cells[i, j] = nxt[i, j]


seed(args.density)
for _ in range(args.steps):
    step()

os.makedirs(args.output, exist_ok=True)
ti.tools.imwrite(cells.to_numpy().astype(float), f"{args.output}/final_state.png")

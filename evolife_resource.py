"""Evolving-laws Life with a resource/refractory cost (see evolife.py for base).

Motivation: in the base model, selection on laws relentlessly favors maximal
fecundity (permissive birth + permissive survival), so worlds saturate into a
featureless high-density soup and no interesting rule ecology forms. Real
ecosystems avoid this because reproduction has a *cost*: substrate must be
regrown before it can support new life.

We add the smallest mechanism that imposes that cost while keeping laws local
and heritable: a per-cell resource `r in [0, R]`.

  - A dead cell can only be BORN if r >= COST (enough substrate) AND its
    neighbors' birth rule fires (same majority vote as base model).
  - Being born consumes COST from the cell's resource.
  - Empty (dead) cells slowly REGROW resource (+REGROW per step, capped at R).
  - Living cells hold their resource (no regrow, no drain) and follow their own
    survival law as before.

This creates a carrying capacity and rewards laws that let substrate recover,
punishing pure space-fillers that strip-mine their neighborhood.

Genome layout and inheritance are identical to the base model.
"""

import taichi as ti

from evolife import GENOME_BITS


@ti.data_oriented
class EvoLifeResource:
    def __init__(self, n=256, mutation_rate=0.001, R=8.0, cost=4.0,
                 regrow=1.0, upkeep=1.0, allowed_mask=(1 << GENOME_BITS) - 1):
        self.N = n
        self.mutation_rate = mutation_rate
        self.R = R
        self.cost = cost
        self.regrow = regrow
        self.upkeep = upkeep
        self.allowed_mask = int(allowed_mask)
        self.state = ti.field(ti.i32, shape=(n, n))
        self.next_state = ti.field(ti.i32, shape=(n, n))
        self.genome = ti.field(ti.i32, shape=(n, n))
        self.next_genome = ti.field(ti.i32, shape=(n, n))
        self.res = ti.field(ti.f32, shape=(n, n))

    def set_from_numpy(self, state_np, genome_np):
        self.state.from_numpy(state_np.astype("int32"))
        self.genome.from_numpy(genome_np.astype("int32"))
        self.res.fill(self.R)

    @ti.func
    def birth_bit(self, g: ti.i32, n: ti.i32) -> ti.i32:
        return (g >> n) & 1

    @ti.func
    def survive_bit(self, g: ti.i32, n: ti.i32) -> ti.i32:
        return (g >> (9 + n)) & 1

    @ti.kernel
    def step(self):
        N = self.N
        for i, j in self.state:
            n = 0
            bit_votes = ti.Vector([0] * GENOME_BITS)
            for di, dj in ti.ndrange((-1, 2), (-1, 2)):
                if di != 0 or dj != 0:
                    ni = (i + di) % N
                    nj = (j + dj) % N
                    if self.state[ni, nj] == 1:
                        n += 1
                        g = self.genome[ni, nj]
                        for b in range(GENOME_BITS):
                            bit_votes[b] += (g >> b) & 1

            cur_alive = self.state[i, j]
            new_alive = 0
            new_genome = self.genome[i, j]
            new_res = self.res[i, j]

            if cur_alive == 1:
                # Living cells pay upkeep from local substrate; if exhausted,
                # they starve regardless of their survival law.
                r_after = self.res[i, j] - self.upkeep
                starved = r_after < 0.0
                if (self.survive_bit(self.genome[i, j], n) == 1) and (not starved):
                    new_alive = 1
                    new_genome = self.genome[i, j]
                    new_res = r_after
                else:
                    new_alive = 0
                    # cell died; substrate begins to regrow next steps
                    r = self.res[i, j] + self.regrow
                    new_res = r if r < self.R else self.R
            else:
                # dead cell: try to be born, else regrow substrate
                birth_yes = 0
                if n >= 1:
                    for di, dj in ti.ndrange((-1, 2), (-1, 2)):
                        if di != 0 or dj != 0:
                            ni = (i + di) % N
                            nj = (j + dj) % N
                            if self.state[ni, nj] == 1:
                                birth_yes += self.birth_bit(self.genome[ni, nj], n)
                can_afford = self.res[i, j] >= self.cost
                if n >= 1 and 2 * birth_yes > n and can_afford:
                    new_alive = 1
                    new_res = self.res[i, j] - self.cost
                    g = 0
                    for b in range(GENOME_BITS):
                        bit = 1 if 2 * bit_votes[b] > n else 0
                        if ti.random() < self.mutation_rate:
                            bit = 1 - bit
                        if bit == 1 and ((self.allowed_mask >> b) & 1) == 0:
                            bit = 0
                        if bit == 1:
                            g |= (1 << b)
                    new_genome = g
                else:
                    new_alive = 0
                    r = self.res[i, j] + self.regrow
                    new_res = r if r < self.R else self.R

            self.next_state[i, j] = new_alive
            self.next_genome[i, j] = new_genome if new_alive else 0
            self.res[i, j] = new_res

        for i, j in self.state:
            self.state[i, j] = self.next_state[i, j]
            self.genome[i, j] = self.next_genome[i, j]

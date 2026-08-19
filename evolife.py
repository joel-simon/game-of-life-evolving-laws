"""Evolving-laws Game of Life.

Every LIVING cell carries a heritable "law of physics": a birth mask B[0..8]
and a survival mask S[0..8], encoded together as an 18-bit genome.

Transition rule (per cell, given its 8 Moore neighbors):

- If the cell is currently ALIVE with `n` live neighbors, it survives iff its
  own survival bit S[n] == 1. Survivors keep their genome unchanged.
- If the cell is currently DEAD with `n` live neighbors (n >= 1), it becomes
  ALIVE (is "born") iff a *majority-vote* over the birth bits of its live
  neighbors says B[n] == 1. The newborn inherits a genome assembled from its
  live neighbors by per-bit voting (recombination), with a small chance of
  point mutation per bit.

This turns evolution inside out: the transition function is itself local,
heritable, and mutable, so rival "laws" compete for descendants across space.

The module is a self-contained Taichi engine. See evolve.py for the runner.
"""

import taichi as ti

GENOME_BITS = 18  # bits 0..8 = birth B[n], bits 9..17 = survival S[n]


@ti.data_oriented
class EvoLife:
    def __init__(self, n=256, mutation_rate=0.001, seed=0, allowed_mask=(1 << GENOME_BITS) - 1):
        self.N = n
        self.mutation_rate = mutation_rate
        # allowed_mask: bits that mutation is permitted to SET to 1. Bits not in
        # the mask can still be turned off but never on, so evolution cannot
        # discover them (e.g. forbid B0/B1 spontaneous generation).
        self.allowed_mask = int(allowed_mask)
        # State: 1 = alive, 0 = dead.
        self.state = ti.field(ti.i32, shape=(n, n))
        self.next_state = ti.field(ti.i32, shape=(n, n))
        # Genome per cell, valid only where state == 1.
        self.genome = ti.field(ti.i32, shape=(n, n))
        self.next_genome = ti.field(ti.i32, shape=(n, n))
        self._rng_seed = seed

    def set_from_numpy(self, state_np, genome_np):
        """Initialize state/genome from numpy arrays (host-controlled RNG)."""
        self.state.from_numpy(state_np.astype("int32"))
        self.genome.from_numpy(genome_np.astype("int32"))

    # ---- genome bit helpers (device functions) ----
    @ti.func
    def birth_bit(self, g: ti.i32, n: ti.i32) -> ti.i32:
        return (g >> n) & 1

    @ti.func
    def survive_bit(self, g: ti.i32, n: ti.i32) -> ti.i32:
        return (g >> (9 + n)) & 1

    @ti.kernel
    def seed_uniform(self, density: ti.f32, genome: ti.i32):
        """Seed all live cells with one identical genome (a single 'law')."""
        for i, j in self.state:
            alive = 1 if ti.random() < density else 0
            self.state[i, j] = alive
            self.genome[i, j] = genome if alive else 0

    @ti.kernel
    def seed_mixture(self, density: ti.f32, g0: ti.i32, g1: ti.i32, frac0: ti.f32):
        """Seed a spatially mixed population of two competing laws."""
        for i, j in self.state:
            alive = 1 if ti.random() < density else 0
            g = g0 if ti.random() < frac0 else g1
            self.state[i, j] = alive
            self.genome[i, j] = g if alive else 0

    @ti.kernel
    def seed_random_laws(self, density: ti.f32):
        """Seed each live cell with a fully random 18-bit genome."""
        for i, j in self.state:
            alive = 1 if ti.random() < density else 0
            g = 0
            for b in range(GENOME_BITS):
                if ti.random() < 0.5:
                    g |= (1 << b)
            self.state[i, j] = alive
            self.genome[i, j] = g if alive else 0

    @ti.kernel
    def step(self):
        N = self.N
        for i, j in self.state:
            # Count live neighbors and tally per-bit votes over neighbor genomes.
            n = 0
            bit_votes = ti.Vector([0] * GENOME_BITS)
            birth_yes = 0  # neighbors voting B[n]==1 (depends on n, computed after)
            # First pass: count neighbors and accumulate genome bit votes.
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

            if cur_alive == 1:
                # Survival is governed by the cell's OWN law.
                if self.survive_bit(self.genome[i, j], n) == 1:
                    new_alive = 1
                    new_genome = self.genome[i, j]
                else:
                    new_alive = 0
            else:
                # Birth: majority vote over live neighbors' birth bit B[n].
                if n >= 1:
                    for _ in range(1):
                        pass
                    # Count neighbors whose B[n]==1 by re-scanning (n small).
                    for di, dj in ti.ndrange((-1, 2), (-1, 2)):
                        if di != 0 or dj != 0:
                            ni = (i + di) % N
                            nj = (j + dj) % N
                            if self.state[ni, nj] == 1:
                                birth_yes += self.birth_bit(self.genome[ni, nj], n)
                    if 2 * birth_yes > n:
                        new_alive = 1
                        # Inherit genome by per-bit majority vote over neighbors.
                        g = 0
                        for b in range(GENOME_BITS):
                            bit = 1 if 2 * bit_votes[b] > n else 0
                            # Point mutation.
                            if ti.random() < self.mutation_rate:
                                bit = 1 - bit
                            # Forbidden bits may never be set to 1.
                            if bit == 1 and ((self.allowed_mask >> b) & 1) == 0:
                                bit = 0
                            if bit == 1:
                                g |= (1 << b)
                        new_genome = g

            self.next_state[i, j] = new_alive
            self.next_genome[i, j] = new_genome if new_alive else 0

        for i, j in self.state:
            self.state[i, j] = self.next_state[i, j]
            self.genome[i, j] = self.next_genome[i, j]

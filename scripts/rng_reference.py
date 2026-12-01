"""Pure-Python references of the random number generators and splits of
chemprop's training (numpy's legacy MT19937 and default_rng PCG64 with
SeedSequence, numpy's shuffle, astartes' random and scaffold-balanced
allocation). make_training_fixtures.py checks them against numpy and
astartes before writing test vectors from them.
"""

import math

M32 = 0xFFFFFFFF
M64 = (1 << 64) - 1
M128 = (1 << 128) - 1


# ---------- MT19937 (numpy legacy RandomState, used by sklearn / astartes) ----------
class MT19937:
    def __init__(self, seed):
        self.mt = [0] * 624
        s = seed & M32
        for pos in range(624):
            self.mt[pos] = s
            s = (1812433253 * (s ^ (s >> 30)) + pos + 1) & M32
        self.pos = 624

    def _gen(self):
        mt = self.mt
        for i in range(624):
            y = (mt[i] & 0x80000000) | (mt[(i + 1) % 624] & 0x7FFFFFFF)
            v = mt[(i + 397) % 624] ^ (y >> 1)
            if y & 1:
                v ^= 0x9908B0DF
            mt[i] = v
        self.pos = 0

    def next32(self):
        if self.pos == 624:
            self._gen()
        y = self.mt[self.pos]
        self.pos += 1
        y ^= y >> 11
        y ^= (y << 7) & 0x9D2C5680
        y ^= (y << 15) & 0xEFC60000
        y ^= y >> 18
        return y


# ---------- SeedSequence + PCG64 (numpy default_rng) ----------
def seed_sequence_words(seed, n_u64=4):
    """numpy SeedSequence(seed).generate_state(n_u64, uint64) for seed >= 0."""
    INIT_A, MULT_A = 0x43B0D7E5, 0x931E8875
    INIT_B, MULT_B = 0x8B51F9DD, 0x58F38DED
    MIX_L, MIX_R = 0xCA01F9DD, 0x4973F715
    XSHIFT = 16
    ent = []
    s = seed
    while True:
        ent.append(s & M32)
        s >>= 32
        if s == 0:
            break
    pool = [0] * 4
    hash_const = [INIT_A]

    def hashmix(v):
        v = (v ^ hash_const[0]) & M32
        hash_const[0] = (hash_const[0] * MULT_A) & M32
        v = (v * hash_const[0]) & M32
        return (v ^ (v >> XSHIFT)) & M32

    def mix(x, y):
        r = (MIX_L * x - MIX_R * y) & M32
        return (r ^ (r >> XSHIFT)) & M32

    for i in range(4):
        pool[i] = hashmix(ent[i] if i < len(ent) else 0)
    for i_src in range(4):
        for i_dst in range(4):
            if i_src != i_dst:
                pool[i_dst] = mix(pool[i_dst], hashmix(pool[i_src]))
    for i_src in range(4, len(ent)):
        for i_dst in range(4):
            pool[i_dst] = mix(pool[i_dst], hashmix(ent[i_src]))

    hc = INIT_B
    out32 = []
    for i in range(n_u64 * 2):
        v = pool[i % 4]
        v ^= hc
        hc = (hc * MULT_B) & M32
        v = (v * hc) & M32
        v ^= v >> XSHIFT
        out32.append(v)
    return [out32[2 * i] | (out32[2 * i + 1] << 32) for i in range(n_u64)]


class PCG64:
    MULT = (2549297995355413924 << 64) | 4865540595714422341

    def __init__(self, seed):
        w = seed_sequence_words(seed)
        initstate = (w[0] << 64) | w[1]
        initseq = (w[2] << 64) | w[3]
        self.inc = ((initseq << 1) | 1) & M128
        self.state = 0
        self._step()
        self.state = (self.state + initstate) & M128
        self._step()
        self.has32 = False
        self.buf32 = 0

    def _step(self):
        self.state = (self.state * self.MULT + self.inc) & M128

    def next64(self):
        self._step()
        hi, lo = self.state >> 64, self.state & M64
        rot = self.state >> 122
        x = hi ^ lo
        return ((x >> rot) | (x << ((64 - rot) & 63))) & M64

    def next32(self):
        if self.has32:
            self.has32 = False
            return self.buf32
        n = self.next64()
        self.has32 = True
        self.buf32 = n >> 32
        return n & M32


# ---------- shared: numpy random_interval + Fisher-Yates ----------
def random_interval(bg, mx):
    """uniform integer in [0, mx], mx <= 2^32-1: masked rejection sampling."""
    if mx == 0:
        return 0
    mask = (1 << mx.bit_length()) - 1
    while True:
        v = bg.next32() & mask
        if v <= mx:
            return v


def shuffle(bg, x):
    for i in range(len(x) - 1, 0, -1):
        j = random_interval(bg, i)
        x[i], x[j] = x[j], x[i]


# ---------- chemprop RANDOM split ----------
def random_split(n, sizes=(0.8, 0.1, 0.1), seed=0):
    perm = list(range(n))
    shuffle(MT19937(seed), perm)
    order = perm[1:] + perm[:1]  # astartes: sklearn train_size=n-1 -> rotate left by 1
    n_train = math.floor(n * sizes[0])
    n_val = math.floor(n * sizes[1])
    return order[:n_train], order[n_train : n_train + n_val], order[n_train + n_val :]


# ---------- chemprop SCAFFOLD_BALANCED (given one scaffold key per row) ----------
def scaffold_split(keys, sizes=(0.8, 0.1, 0.1), seed=0):
    n = len(keys)
    members = {}
    for i, k in enumerate(keys):  # insertion order = first appearance
        members.setdefault(k, []).append(i)
    n_val, n_test = math.floor(n * sizes[1]), math.floor(n * sizes[2])
    max_small = min(n_test, n_val)
    ordered = sorted(members, key=lambda k: len(members[k]))  # stable
    small = [k for k in ordered if len(members[k]) <= max_small]
    large = [k for k in ordered if len(members[k]) > max_small]
    shuffle(PCG64(seed), small)
    train, val, test = [], [], []
    for k in small + large:
        size = len(members[k])
        if len(test) + size <= n_test:
            test += members[k]
        elif len(val) + size <= n_val:
            val += members[k]
        else:
            train += members[k]
    return train, val, test

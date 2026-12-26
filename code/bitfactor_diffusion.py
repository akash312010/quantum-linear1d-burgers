"""Re-check of bit-factorised diffusion using 0/1 bits + negative-frequency reflection
(as in Pfeffer et al., Sci. Rep. 15, 41172 (2025)), instead of the +/-1 (Z) expansion.

Branch t = top bit of k. If t = 1, flip the lower n-1 bits (CNOT top->lower), so the
lower register holds j' = N-1-k and (k-N)^2 = (j'+1)^2. Then
  kappa^2/(2pi)^2 = sum_r 4^r b_r + sum_{r<s} 2^{r+s+1} b_r b_s + t*(2 sum_r 2^r b_r + 1)
Every coefficient is positive and every b is 0/1, so each factor exp(-beta' c b..) <= 1:
an exact damping factor applied by a (multi-)controlled Ry on the ancilla, no normalisation.
"""
import numpy as np

def check(N, beta):
    n = int(np.log2(N)); k = np.arange(N)
    kap = 2 * np.pi * np.where(k < N // 2, k, k - N)
    t = (k >> (n - 1)) & 1
    low = np.where(t == 1, (N - 1 - k), k) & ((1 << (n - 1)) - 1)
    b = [(low >> r) & 1 for r in range(n - 1)]
    bp = beta * (2 * np.pi) ** 2
    amp = np.ones(N); factors = 0; worst = 0.0
    def apply(c, mask):
        nonlocal amp, factors, worst
        fac = np.where(mask == 1, np.exp(-bp * c), 1.0); amp *= fac; factors += 1
        worst = max(worst, fac.max())
    for r in range(n - 1):
        apply(4 ** r, b[r])
    for r in range(n - 1):
        for s in range(r + 1, n - 1):
            apply(2 ** (r + s + 1), b[r] * b[s])
    for r in range(n - 1):
        apply(2 ** (r + 1), b[r] * t)
    apply(1, t)
    return np.max(np.abs(amp - np.exp(-beta * kap**2))), factors, worst

beta = 0.008 * 1e-3 / 2
print(f"{'N':>6} {'max|err|':>10} {'#factors':>9} {'max factor':>10} {'CX est (CRy=2, CCRy=8)':>24}")
for N in [16, 256, 4096, 65536]:
    e, f, w = check(N, beta); n = int(np.log2(N))
    single = (n - 1) + 1; double = f - single
    print(f"{N:6d} {e:10.1e} {f:9d} {w:10.6f} {2*single + 8*double + 2*(n-1):24d}")

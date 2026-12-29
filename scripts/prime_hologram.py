import os
import math
import time
import numpy as np
import mpmath
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

def is_prime(n: int) -> bool:
    if n < 2:
        return False
    for d in range(2, math.isqrt(n) + 1):
        if n % d == 0:
            return False
    return True

def is_prime_power(n: int) -> tuple[bool, bool]:
    """Returns (is_prime, is_higher_prime_power)."""
    if n < 2:
        return False, False
    if is_prime(n):
        return True, False
    for p in range(2, math.isqrt(n) + 1):
        if is_prime(p) and n % p == 0:
            m = n
            while m % p == 0:
                m //= p
            return False, (m == 1)
    return False, False

def main():
    K_max = 250
    t0 = time.time()
    mpmath.mp.dps = 12
    print(f"Computing first {K_max} Riemann zeta zero frequencies...")
    gammas = np.array([float(mpmath.zetazero(k).imag) for k in range(1, K_max + 1)], dtype=np.float64)
    print(f"Computed {K_max} zeros in {time.time() - t0:.2f}s (gamma_1={gammas[0]:.4f} .. gamma_{K_max}={gammas[-1]:.4f})")

    # Continuous x grid from 1.5 to 101.5 (we NEVER evaluate primality to compute the waves!)
    x = np.linspace(1.5, 101.5, 6000)
    u = np.log(x)

    # Pure wave matrix: -cos(gamma_k * ln(x))
    # Shape: (K_max, len(x))
    waves = -np.cos(np.outer(gammas, u))

    def synth(K: int) -> np.ndarray:
        # Smooth cosine taper (Hann half-window) to suppress Gibbs ringing
        w = 0.5 * (1.0 + np.cos(np.pi * np.arange(K) / K))
        val = (w[:, None] * waves[:K]).sum(axis=0) / w.sum()
        # Normalize nicely so peak height ~ 1 on the plot
        return val * np.sqrt(x)

    # Also build hologram image as K grows from 1 to K_max (on x in [1.5, 65.5])
    x_holo_mask = x <= 65.5
    x_holo = x[x_holo_mask]
    waves_holo = waves[:, x_holo_mask]
    # Unweighted cumulative mean for crisp crystal formation
    ks = np.arange(1, K_max + 1)[:, None]
    holo = np.cumsum(waves_holo, axis=0) / ks * np.sqrt(x_holo)[None, :]

    # For labeling/verification ONLY (never used in wave synthesis!)
    ints = np.arange(2, 101)
    primes_100 = [n for n in ints if is_prime_power(n)[0]]
    ppowers_100 = [n for n in ints if is_prime_power(n)[1]]

    # Check quantitative separation at K=250: value at integer positions
    y_250 = synth(250)
    int_vals = np.interp(ints, x, y_250)
    p_vals = [int_vals[n - 2] for n in primes_100]
    c_vals = [int_vals[n - 2] for n in ints if not is_prime_power(n)[0] and not is_prime_power(n)[1]]
    print(f"At K=250 across integers 2..100:")
    print(f"  Primes    median={np.median(p_vals):+.3f}, min={np.min(p_vals):+.3f}")
    print(f"  Composites median={np.median(c_vals):+.3f}, max={np.max(c_vals):+.3f}")

    # --- Sci-Fi Neon Dark Theme ---
    bg = "#0b0d17"
    panel = "#111526"
    cyan = "#00f0ff"
    magenta = "#ff2bd6"
    purple = "#9d5cff"
    gold = "#ffcf40"
    text_col = "#e6ecff"
    dim_col = "#7e8ab8"

    cmap_holo = LinearSegmentedColormap.from_list(
        "neon_holo",
        ["#070912", "#0f1430", "#3a1b7a", "#c927b5", "#00f0ff", "#ffffff"]
    )

    fig = plt.figure(figsize=(15.5, 11.8), dpi=160, facecolor=bg)
    gs = fig.add_gridspec(4, 1, height_ratios=[0.85, 0.95, 1.35, 1.35],
                          hspace=0.38, left=0.06, right=0.97, top=0.895, bottom=0.055)

    fig.suptitle(
        "PRIME HOLOGRAM  •  RECONSTRUCTING PRIMES FROM PURE COSINE WAVES  −Σ cos(γₖ ln x)",
        color=text_col, fontsize=14, fontweight="bold", y=0.962, family="monospace"
    )
    fig.text(
        0.5, 0.930,
        "Zero trial division • Zero sieving • Only summing pure frequencies γₖ from Panel 3 — primes emerge by constructive interference",
        ha="center", color=dim_col, fontsize=9.5, family="monospace"
    )

    def style_ax(ax):
        ax.set_facecolor(panel)
        ax.tick_params(colors=dim_col, labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color("#252d4a")
        ax.grid(True, color="#1a213b", lw=0.6)

    # Panel 1: K = 10 waves
    ax1 = fig.add_subplot(gs[0])
    style_ax(ax1)
    y10 = synth(10)
    ax1.plot(x, y10, color=purple, lw=1.2)
    ax1.fill_between(x, 0, np.maximum(y10, 0), color=purple, alpha=0.22)
    ax1.axhline(0, color=dim_col, lw=0.6, ls="--", alpha=0.5)
    for p in primes_100:
        ax1.axvline(p, color=cyan, lw=0.4, alpha=0.22)
    ax1.set_xlim(1.5, 101.5)
    ax1.set_title("1. SUM OF 10 COSINE WAVES  (coarse interference — bumps forming around prime clusters)",
                  color=text_col, fontsize=10, family="monospace", loc="left", pad=6)
    ax1.set_ylabel("Amp", color=dim_col, fontsize=8.5, family="monospace")

    # Panel 2: K = 40 waves
    ax2 = fig.add_subplot(gs[1])
    style_ax(ax2)
    y40 = synth(40)
    ax2.plot(x, y40, color=magenta, lw=1.15)
    ax2.fill_between(x, 0, np.maximum(y40, 0), color=magenta, alpha=0.20)
    ax2.axhline(0, color=dim_col, lw=0.6, ls="--", alpha=0.5)
    for p in primes_100:
        ax2.axvline(p, color=cyan, lw=0.4, alpha=0.22)
    ax2.set_xlim(1.5, 101.5)
    ax2.set_title("2. SUM OF 40 COSINE WAVES  (individual primes snap into focus; composites start canceling)",
                  color=text_col, fontsize=10, family="monospace", loc="left", pad=6)
    ax2.set_ylabel("Amp", color=dim_col, fontsize=8.5, family="monospace")

    # Panel 3: K = 250 waves
    ax3 = fig.add_subplot(gs[2])
    style_ax(ax3)
    ax3.fill_between(x, 0, np.maximum(y_250, 0), color=cyan, alpha=0.22)
    ax3.plot(x, y_250, color=cyan, lw=1.15, label="Pure sum of 250 cosine waves")
    ax3.axhline(0, color=dim_col, lw=0.6, ls="--", alpha=0.5)

    # Mark primes (cyan labels) and prime powers like 4,8,9,16,25,27,32,49,64,81 (gold dots)
    p_x = np.array(primes_100, dtype=float)
    p_y = np.interp(p_x, x, y_250)
    ax3.scatter(p_x, p_y, color=cyan, s=16, zorder=5, label="True primes (verification markers)")

    pp_x = np.array(ppowers_100, dtype=float)
    pp_y = np.interp(pp_x, x, y_250)
    ax3.scatter(pp_x, pp_y, color=gold, s=18, marker="^", zorder=5, label="Prime powers (4, 8, 9, 16, 25, 27, 32, 49, 64, 81)")

    for px, py in zip(primes_100, p_y):
        ax3.text(px, py + 0.04 * np.max(y_250), str(px), color=cyan,
                 fontsize=7.0, ha="center", va="bottom", family="monospace", fontweight="bold")
    for ppx, ppy in zip(ppowers_100, pp_y):
        ax3.text(ppx, ppy + 0.04 * np.max(y_250), str(ppx), color=gold,
                 fontsize=6.3, ha="center", va="bottom", family="monospace")

    ax3.set_xlim(1.5, 101.5)
    ax3.set_ylim(np.min(y_250) * 1.15, np.max(y_250) * 1.24)
    ax3.set_title("3. SUM OF 250 COSINE WAVES  —  EVERY PRIME & PRIME POWER SPIKES OUT OF FLAT ZERO (composites cancel!)",
                  color=text_col, fontsize=10, family="monospace", loc="left", pad=6)
    ax3.set_xlabel("Number line x  (2 to 100)", color=dim_col, fontsize=8.5, family="monospace")
    ax3.set_ylabel("Amp", color=dim_col, fontsize=8.5, family="monospace")
    ax3.legend(loc="upper right", facecolor="#0e1220", edgecolor="#2a3458", labelcolor=text_col, fontsize=8.0, ncol=3)

    # Panel 4: 2D Crystallization Hologram (K = 1..250 vs x = 2..65)
    ax4 = fig.add_subplot(gs[3])
    style_ax(ax4)
    vmin = np.percentile(holo, 25)
    vmax = np.percentile(holo, 99.3)
    ax4.imshow(
        holo,
        aspect="auto",
        origin="lower",
        extent=[x_holo[0], x_holo[-1], 1, K_max],
        cmap=cmap_holo,
        vmin=vmin,
        vmax=vmax,
        interpolation="bilinear",
    )
    primes_65 = [p for p in primes_100 if p <= 65]
    ax4.set_xticks(primes_65)
    ax4.set_xticklabels([str(p) for p in primes_65], fontsize=7.5, family="monospace", color=cyan)
    ax4.set_title("4. CRYSTALLIZATION MAP  —  WATCH PRIMES CONDENSE INTO VERTICAL LASER BEAMS AS WAVES K = 1 → 250 ARE ADDED",
                  color=text_col, fontsize=10, family="monospace", loc="left", pad=6)
    ax4.set_xlabel("Primes along x ∈ [2, 65]", color=dim_col, fontsize=8.5, family="monospace")
    ax4.set_ylabel("# Waves (K)", color=dim_col, fontsize=8.5, family="monospace")

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_path = os.path.join(repo_root, "assets", "prime_hologram.png")
    fig.savefig(out_path, facecolor=bg, dpi=160)
    print(f"Saved: {out_path}")

if __name__ == "__main__":
    main()

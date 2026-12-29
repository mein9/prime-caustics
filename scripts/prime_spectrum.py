import os
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

# Known first 20 nontrivial Riemann zeta zeros (imaginary parts gamma_k)
RIEMANN_ZEROS = [
    14.134725, 21.022040, 25.010858, 30.424876, 32.935062,
    37.586178, 40.918719, 43.327073, 48.005151, 49.773832,
    52.970321, 56.446248, 59.347044, 60.831779, 65.112544,
    67.079811, 69.546402, 72.067158, 75.704691, 77.144840,
]

def sieve_primes(n: int) -> np.ndarray:
    is_prime = np.ones(n + 1, dtype=bool)
    is_prime[:2] = False
    limit = int(math.isqrt(n))
    for p in range(2, limit + 1):
        if is_prime[p]:
            is_prime[p * p : n + 1 : p] = False
    return np.flatnonzero(is_prime)

def main():
    N = 10_000_000
    print(f"Sieving primes up to {N:,}...")
    primes = sieve_primes(N)
    print(f"Found {len(primes):,} primes.")

    # Build prime-power positions u = ln(p^k) and weights ln(p) / sqrt(p^k)
    u_list = [np.log(primes.astype(np.float64))]
    w_list = [np.log(primes.astype(np.float64)) / np.sqrt(primes.astype(np.float64))]

    # Add higher prime powers p^k <= N (k >= 2)
    max_p2 = int(math.isqrt(N))
    small_primes = primes[primes <= max_p2]
    for p in small_primes:
        pf = float(p)
        lp = math.log(pf)
        pk = pf * pf
        while pk <= N:
            u_list.append(np.array([math.log(pk)]))
            w_list.append(np.array([lp / math.sqrt(pk)]))
            pk *= pf

    u_all = np.concatenate(u_list)
    w_all = np.concatenate(w_list)

    # Uniform grid in u = ln(x)
    u_min = 0.0
    u_max = math.log(N)
    M = 65536
    du = (u_max - u_min) / M
    edges = np.linspace(u_min, u_max, M + 1)
    u_centers = 0.5 * (edges[:-1] + edges[1:])

    # Histogram of von Mangoldt measure Lambda(n)/sqrt(n) in u-bins
    hist, _ = np.histogram(u_all, bins=edges, weights=w_all)
    # Subtract exact expected smooth density integral_{u_j}^{u_{j+1}} e^{u/2} du
    expected = 2.0 * (np.exp(0.5 * edges[1:]) - np.exp(0.5 * edges[:-1]))
    # Signal s(u) = (prime_measure - e^{u/2}) / du  ~  -2 * sum cos(gamma_k * u)
    sig = (hist - expected) / du

    # Ignore very tiny u < 1.0 where discretization is coarse
    mask_start = int(1.0 / du)
    sig_valid = sig[mask_start:]
    u_valid = u_centers[mask_start:]

    # --- Full-span FFT (RF Spectrum Analyzer) ---
    win = np.hanning(len(sig_valid))
    n_fft = 1 << 19  # heavy zero-padding for crisp peak display
    spec = np.fft.rfft(sig_valid * win, n=n_fft)
    # Angular frequency gamma = 2 * pi * f (since signal is cos(gamma * u))
    gamma = 2.0 * np.pi * np.fft.rfftfreq(n_fft, d=du)
    # Normalize amplitude so pure -2*cos(gamma*u) has height ~ 1.0
    amp = np.abs(spec) / (0.5 * np.sum(win))

    gamma_max = 80.0
    gmask = (gamma >= 5.0) & (gamma <= gamma_max)
    g_plot = gamma[gmask]
    a_plot = amp[gmask]

    # Measure detected peaks near first 15 Riemann zeros
    print("\nDetected FFT peaks vs actual Riemann zeta zeros:")
    for idx, z in enumerate(RIEMANN_ZEROS[:15], 1):
        local = (g_plot >= z - 0.6) & (g_plot <= z + 0.6)
        peak_g = g_plot[local][np.argmax(a_plot[local])]
        peak_a = np.max(a_plot[local])
        print(f"  Zero #{idx:2d}: true={z:8.4f} | FFT peak={peak_g:8.4f} (err={peak_g-z:+.4f}, amp={peak_a:.2f})")

    # --- Short-Time FFT Waterfall (SDR Spectrogram as x grows) ---
    win_u = 7.0  # window width in log(x)
    win_len = int(win_u / du)
    step = win_len // 24
    stft_nfft = 1 << 16
    stft_gamma = 2.0 * np.pi * np.fft.rfftfreq(stft_nfft, d=du)
    sgmask = (stft_gamma >= 5.0) & (stft_gamma <= gamma_max)
    stft_g = stft_gamma[sgmask]
    stft_win = np.hanning(win_len)
    stft_norm = 0.5 * np.sum(stft_win)

    rows = []
    u_row_centers = []
    for start in range(0, len(sig_valid) - win_len, step):
        seg = sig_valid[start : start + win_len] * stft_win
        sp = np.abs(np.fft.rfft(seg, n=stft_nfft))[sgmask] / stft_norm
        rows.append(sp)
        u_row_centers.append(u_valid[start + win_len // 2])
    waterfall = np.array(rows)
    u_row_centers = np.array(u_row_centers)

    # --- Normalized Chebyshev Waveform (psi(e^u) - e^u) / e^{u/2} for visual clarity ---
    # Cumulative sum of hist*sqrt(x) is messy; compute directly on a clean log-grid up to x=100,000
    u_wave = np.linspace(1.0, math.log(500_000), 4000)
    x_wave = np.exp(u_wave)
    # Build prime power list sorted up to 500,000
    pp_mask = u_all <= math.log(500_000)
    u_sub = u_all[pp_mask]
    # Wait: w_all had ln(p)/sqrt(p^k), so Lambda(n) = w_all * exp(u/2)
    lam_sub = w_all[pp_mask] * np.exp(0.5 * u_sub)
    order = np.argsort(u_sub)
    u_sub = u_sub[order]
    cum_psi = np.cumsum(lam_sub[order])
    idx_wave = np.searchsorted(u_sub, u_wave, side="right") - 1
    psi_vals = np.where(idx_wave >= 0, cum_psi[np.maximum(idx_wave, 0)], 0.0)
    cheb_osc = (psi_vals - x_wave) / np.sqrt(x_wave)

    # --- Plotting: Antigravity Sci-Fi Neon Dark Theme ---
    bg = "#0b0d17"
    panel = "#111526"
    cyan = "#00f0ff"
    magenta = "#ff2bd6"
    purple = "#9d5cff"
    text_col = "#e6ecff"
    dim_col = "#7e8ab8"

    cmap_sdr = LinearSegmentedColormap.from_list(
        "neon_sdr",
        ["#070912", "#17113b", "#5c1b9e", "#c927b5", "#00e5ff", "#ffffff"]
    )

    fig = plt.figure(figsize=(15, 11.5), dpi=160, facecolor=bg)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.05, 1.35, 1.2], width_ratios=[1.45, 1.0],
                          hspace=0.38, wspace=0.18, left=0.06, right=0.97, top=0.885, bottom=0.06)

    fig.suptitle(
        "PRIME NUMBER SPECTRUM ANALYZER  •  FFT OF PRIMES UP TO 10,000,000 (ZERO ZETA INPUT)",
        color=text_col, fontsize=14, fontweight="bold", y=0.965, family="monospace"
    )
    fig.text(
        0.5, 0.935,
        "Input: only prime powers p^k <= 10^7 mapped to log-space u = ln(x)   |   Output: Riemann Zeta zeros emerge as RF carrier spikes",
        ha="center", color=dim_col, fontsize=9.5, family="monospace"
    )

    # Panel 1 (Top Left): Time-domain Chebyshev Prime Waveform
    ax1 = fig.add_subplot(gs[0, 0], facecolor=panel)
    ax1.plot(u_wave, cheb_osc, color=cyan, lw=1.0, alpha=0.95)
    ax1.axhline(0, color=dim_col, lw=0.6, ls="--", alpha=0.5)
    ax1.set_title("1. PRIME 'TIME-DOMAIN' WAVEFORM  (ψ(eᵘ) − eᵘ) / eᵘ/²", color=text_col, fontsize=10.5, family="monospace", loc="left", pad=8)
    ax1.set_xlabel("u = ln(x)   (x from ~3 to 500,000)", color=dim_col, fontsize=9, family="monospace")
    ax1.set_ylabel("Oscillation", color=dim_col, fontsize=9, family="monospace")
    ax1.tick_params(colors=dim_col, labelsize=8.5)
    for sp in ax1.spines.values():
        sp.set_color("#252d4a")
    ax1.grid(True, color="#1d2440", lw=0.6)

    # Panel 2 (Top Right): Polar (p, p) Galactic Prime Spiral
    ax2 = fig.add_subplot(gs[0, 1], facecolor=bg)
    p_polar = primes[:18000].astype(np.float64)
    xp = p_polar * np.cos(p_polar)
    yp = p_polar * np.sin(p_polar)
    ax2.scatter(xp, yp, s=0.35, c=p_polar, cmap="cool", alpha=0.85, linewidths=0)
    ax2.set_aspect("equal")
    ax2.set_xticks([])
    ax2.set_yticks([])
    ax2.set_title("2. POLAR (p, p) SPIRAL (first 18k primes)", color=text_col, fontsize=10.5, family="monospace", loc="center", pad=8)
    for sp in ax2.spines.values():
        sp.set_color("#252d4a")

    # Panel 3 (Middle Full Width): RF Spectrum Analyzer (FFT of Primes)
    ax3 = fig.add_subplot(gs[1, :], facecolor=panel)
    ax3.fill_between(g_plot, 0, a_plot, color=purple, alpha=0.22)
    ax3.plot(g_plot, a_plot, color=cyan, lw=1.15, label="FFT of primes only (p^k ≤ 10⁷)")

    for i, z in enumerate(RIEMANN_ZEROS):
        if z <= gamma_max:
            ax3.axvline(z, color=magenta, lw=0.85, ls="--", alpha=0.65)
            # Label first 12 zeros neatly at top
            if i < 12:
                ax3.text(z, np.max(a_plot) * 1.03, f"γ{i+1}\n{z:.2f}", color=magenta,
                         fontsize=7.2, ha="center", va="bottom", family="monospace")

    ax3.set_xlim(5.0, gamma_max)
    ax3.set_ylim(0, np.max(a_plot) * 1.24)
    ax3.set_title("3. PRIME RF SPECTRUM ANALYZER  —  FFT MAGNITUDE vs. RIEMANN ZETA ZEROS (magenta dashed lines)",
                  color=text_col, fontsize=10.5, family="monospace", loc="left", pad=8)
    ax3.set_xlabel("Frequency γ  (radians per unit ln x)", color=dim_col, fontsize=9, family="monospace")
    ax3.set_ylabel("FFT Magnitude", color=dim_col, fontsize=9, family="monospace")
    ax3.tick_params(colors=dim_col, labelsize=8.5)
    for sp in ax3.spines.values():
        sp.set_color("#252d4a")
    ax3.grid(True, color="#1d2440", lw=0.6)
    ax3.legend(loc="upper right", facecolor="#0e1220", edgecolor="#2a3458", labelcolor=text_col, fontsize=8.5)

    # Panel 4 (Bottom Full Width): SDR Waterfall Spectrogram
    ax4 = fig.add_subplot(gs[2, :], facecolor=panel)
    vmax = np.percentile(waterfall, 99.6)
    im = ax4.imshow(
        waterfall,
        aspect="auto",
        origin="lower",
        extent=[stft_g[0], stft_g[-1], u_row_centers[0], u_row_centers[-1]],
        cmap=cmap_sdr,
        vmin=0.0,
        vmax=vmax,
        interpolation="bilinear",
    )
    for z in RIEMANN_ZEROS:
        if z <= gamma_max:
            ax4.plot([z, z], [u_row_centers[-1] - 0.35, u_row_centers[-1]], color=magenta, lw=1.4)
    ax4.set_xlim(5.0, gamma_max)
    ax4.set_title("4. PRIME SDR WATERFALL  —  CARRIER LINES STAY LOCKED AS x GROWS (log-scale u = ln x)",
                  color=text_col, fontsize=10.5, family="monospace", loc="left", pad=8)
    ax4.set_xlabel("Frequency γ  (Riemann zeta zeros marked along top edge)", color=dim_col, fontsize=9, family="monospace")
    ax4.set_ylabel("Window center u = ln(x)", color=dim_col, fontsize=9, family="monospace")
    ax4.tick_params(colors=dim_col, labelsize=8.5)
    for sp in ax4.spines.values():
        sp.set_color("#252d4a")

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out_path = os.path.join(repo_root, "assets", "prime_spectrum.png")
    fig.savefig(out_path, facecolor=bg, dpi=160)
    print(f"\nSaved: {out_path}")

if __name__ == "__main__":
    main()

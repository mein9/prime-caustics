# Prime Caustics — 3D Riemann Wave Interference & Prime Spectrum Analyzer

Interactive, zero-dependency **WebGL2** 3D surface and Python scripts exploring the Fourier duality between the **prime numbers** and the **nontrivial zeros of the Riemann zeta function**.

**[Launch Interactive 3D Visualizer (GitHub Pages)](https://mein9.github.io/prime-caustics/)**

![Interactive 3D WebGL Preview](assets/webgl_preview.png)

## What You're Looking At

### 1. 3D Prime Condensation Surface (`index.html`)
Summing pure cosine waves at the Riemann zeta zero frequencies $\gamma_k$—with **zero trial division and zero sieving**—causes constructive interference ridges to crystallize directly onto the prime numbers as $K$ increases:

$$H(x, K) = -\frac{\sqrt{x}}{K} \sum_{k=1}^{K} \cos(\gamma_k \ln x)$$

- **X-axis:** Continuous number line $x \in [1.5, 65.5]$
- **Depth axis:** Number of summed Riemann frequencies $K \in [2, 250]$
- **Height:** Constructive interference (primes & prime powers condense into knife-edge ridges; composites cancel into negative diffraction canyons)
- **Controls:** Drag to orbit, scroll to zoom, right-drag to pan, scrub $K$ live (`Play K-Sweep`), boost diffraction caustics, or click **Invert Shadows** to inspect the negative interference wake.

### 2. Forward Direction — Prime RF Spectrum Analyzer (`scripts/prime_spectrum.py`)
Feed *only* prime powers $p^k \le 10^7$ into an FFT in log-space $u = \ln x$ (zero zeta math input), and the Riemann zeta zeros emerge as razor-sharp CW radio carriers on a flat noise floor—complete with heterodyne beating between closely spaced zeros on the SDR waterfall:

![Prime RF Spectrum Analyzer](assets/prime_spectrum.png)

### 3. Reverse Direction — Prime Hologram (`scripts/prime_hologram.py`)
Sum only the first 250 cosine frequencies $-\sum_{k=1}^{250} \cos(\gamma_k \ln x)$ and watch every prime (plus prime-power overtones $4, 8, 9, 16, 25, 27, 32, 49, \dots$) materialize out of flat zero:

![Prime Hologram](assets/prime_hologram.png)

## Regenerate Locally

Uses [uv](https://docs.astral.sh/uv/) (no manual virtualenv setup required):

```bash
# 1. Forward FFT spectrum + SDR waterfall of primes up to 10,000,000
uv run --with numpy --with matplotlib python3 scripts/prime_spectrum.py

# 2. Reverse synthesis hologram from first 250 Riemann zeta zeros
uv run --with numpy --with matplotlib --with mpmath python3 scripts/prime_hologram.py

# 3. Rebuild interactive WebGL2 viewer (index.html) + static 3D render
uv run --with numpy --with matplotlib --with mpmath python3 scripts/build_prime_3d.py
```

Or just open `index.html` directly in any modern browser—it's completely self-contained with zero external dependencies.

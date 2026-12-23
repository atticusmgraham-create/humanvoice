import numpy as np
import math
import inspect
import time
import wave
import subprocess
import shutil
import os
import matplotlib.pyplot as plt

# Suppress harmless math warnings (divide by zero, invalid log) in Thonny
np.seterr(divide='ignore', invalid='ignore')

# 1. Audio settings
sample_rate = 44100
duration = 5.0  # seconds
num_samples = int(sample_rate * duration)

# ==============================================================
# --- MATH & PHYSICS HELPERS (PLAIN FUNCTIONS, NO DICTIONARY) ---
# ==============================================================
pi = np.pi
e = np.e
j = 1j
hbar = 1.0  # Natural units (set to 1.054571817e-34 for SI scale)

# Basic & Trig
def sin(x): return np.sin(x)
def cos(x): return np.cos(x)
def tan(x): return np.tan(x)
def sec(x): return 1.0 / np.cos(x)
def csc(x): return 1.0 / np.sin(x)
def cot(x): return 1.0 / np.tan(x)

# Inverse Trig
def arcsin(x): return np.arcsin(x)
def arccos(x): return np.arccos(x)
def arctan(x): return np.arctan(x)

# Hyperbolic
def sinh(x): return np.sinh(x)
def cosh(x): return np.cosh(x)
def tanh(x): return np.tanh(x)

# Roots, Powers & Logs
def sqrt(x): return np.sqrt(x)
def cbrt(x): return np.cbrt(np.real(x))
def exp(x): return np.exp(x)
def log(x): return np.log10(x)
def ln(x): return np.log(x)
def log2(x): return np.log2(x)

# Rounding & Complex Parts
def floor(x): return np.floor(np.real(x))
def ceil(x): return np.ceil(np.real(x))
def round_val(x): return np.round(np.real(x))
def mod(x, y): return np.mod(np.real(x), y)
def real(x): return np.real(x)
def imag(x): return np.imag(x)
def angle(x): return np.angle(x)
def conj(x): return np.conj(x)
def prob_density(psi): return np.real(psi * np.conj(psi))  # |psi|^2

# Signal Processing, Waveforms & Time-Varying Mixing Helpers
def sinc(x): return np.sinc(np.real(x) / np.pi)
def sign(x): return np.sign(np.real(x))
def step(x): return np.where(np.real(x) >= 0, 1.0, 0.0)
def rect(x): return np.where(np.abs(x) <= 0.5, 1.0, 0.0)
def pulse(x, width=0.5): return np.where(np.abs(x) <= width / 2.0, 1.0, 0.0)
def square(x): return np.sign(np.sin(np.real(x)))
def sawtooth(x): return 2.0 * (np.real(x) / (2.0 * np.pi) - np.floor(0.5 + np.real(x) / (2.0 * np.pi)))
def triangle(x): return 2.0 * np.abs(sawtooth(x)) - 1.0
def gauss(x, mu=0.0, sigma=1.0): return np.exp(-0.5 * ((np.real(x) - mu) / sigma) ** 2)
def clamp(x, lo=-1.0, hi=1.0): return np.clip(np.real(x), lo, hi)

def ramp(t, t_start=0.0, t_end=duration):
    """Linear 0 -> 1 crossfade curve between t_start and t_end."""
    span = max(1e-9, float(t_end - t_start))
    return np.clip((np.real(t) - t_start) / span, 0.0, 1.0)

def smoothstep(t, t_start=0.0, t_end=duration):
    """Smooth S-curve 0 -> 1 transition between t_start and t_end."""
    u = ramp(t, t_start, t_end)
    return u * u * (3.0 - 2.0 * u)

def normalize(y):
    """Scales any real or complex output so its peak magnitude is 1.0."""
    arr = np.asarray(y)
    finite = np.abs(arr[np.isfinite(arr)])
    peak = np.max(finite) if finite.size > 0 else 1.0
    return arr / peak if peak > 0 else arr

def mix(a, b, blend=0.5):
    """Blends two functions together using a constant OR time-varying blend (0 -> all a, 1 -> all b)."""
    w = np.clip(np.real(blend), 0.0, 1.0)
    return (1.0 - w) * normalize(a) + w * normalize(b)

# ==============================================================
# --- MUSICAL NOTE & SCALE QUANTIZATION HELPERS ---
# ==============================================================

def midi_to_freq(midi_note):
    """Converts MIDI note number (69 = A4 = 440 Hz) to frequency in Hz."""
    return 440.0 * (2.0 ** ((np.real(midi_note) - 69.0) / 12.0))

def freq_to_midi(freq_hz):
    """Converts frequency in Hz to continuous MIDI note number."""
    return 69.0 + 12.0 * np.log2(np.maximum(np.real(freq_hz), 1e-6) / 440.0)

def _root_offset(root="C"):
    name = str(root).strip().upper()
    if name == "C": return 0
    if name in ("C#", "DB"): return 1
    if name == "D": return 2
    if name in ("D#", "EB"): return 3
    if name == "E": return 4
    if name == "F": return 5
    if name in ("F#", "GB"): return 6
    if name == "G": return 7
    if name in ("G#", "AB"): return 8
    if name == "A": return 9
    if name in ("A#", "BB"): return 10
    if name == "B": return 11
    return 0

def _scale_intervals(scale="pentatonic_minor"):
    s = str(scale).strip().lower()
    if s == "major":            return (0, 2, 4, 5, 7, 9, 11)
    if s == "minor":            return (0, 2, 3, 5, 7, 8, 10)
    if s == "harmonic_minor":   return (0, 2, 3, 5, 7, 8, 11)
    if s == "melodic_minor":    return (0, 2, 3, 5, 7, 9, 11)
    if s == "pentatonic_major": return (0, 2, 4, 7, 9)
    if s == "pentatonic_minor": return (0, 3, 5, 7, 10)
    if s == "blues":            return (0, 3, 5, 6, 7, 10)
    if s == "dorian":           return (0, 2, 3, 5, 7, 9, 10)
    if s == "phrygian":         return (0, 1, 3, 5, 7, 8, 10)
    if s == "lydian":           return (0, 2, 4, 6, 7, 9, 11)
    if s == "mixolydian":       return (0, 2, 4, 5, 7, 9, 10)
    if s == "whole_tone":       return (0, 2, 4, 6, 8, 10)
    if s == "octatonic":        return (0, 2, 3, 5, 6, 8, 9, 11)
    if s == "hirajoshi":        return (0, 2, 3, 7, 8)
    if s == "chromatic":        return tuple(range(12))
    return None  # "off" -> continuous unquantized frequencies

def quantize_scale(freq_hz, scale="pentatonic_minor", root="C"):
    """Snaps any frequency array in Hz to the nearest note of the chosen musical scale."""
    intervals = _scale_intervals(scale)
    if intervals is None:
        return np.asarray(freq_hz, dtype=float)

    root_semi = _root_offset(root)
    allowed_midi = np.array([
        octave * 12 + root_semi + step_semi
        for octave in range(0, 12)
        for step_semi in intervals
    ], dtype=float)

    midi_in = freq_to_midi(freq_hz)
    idx = np.searchsorted(allowed_midi, midi_in)
    idx_hi = np.clip(idx, 0, len(allowed_midi) - 1)
    idx_lo = np.clip(idx - 1, 0, len(allowed_midi) - 1)

    lo_val = allowed_midi[idx_lo]
    hi_val = allowed_midi[idx_hi]
    snapped_midi = np.where(np.abs(midi_in - lo_val) <= np.abs(hi_val - midi_in), lo_val, hi_val)
    return midi_to_freq(snapped_midi)

# Special Math (Gamma, Factorial, Error Function, Hermite Polynomials)
_vec_gamma = np.vectorize(math.gamma)
_vec_erf = np.vectorize(math.erf)

def gamma(x): return _vec_gamma(np.real(x))
def factorial(x): return _vec_gamma(np.real(x) + 1.0)
def erf(x): return _vec_erf(np.real(x))

def hermite(n, x):
    """Physicist's Hermite polynomial H_n(x) for quantum harmonic oscillator."""
    coeffs = [0.0] * int(n) + [1.0]
    return np.polynomial.hermite.hermval(np.real(x), coeffs)

# Calculus Helpers
def derivative(y, x, order=1):
    """Numerical derivative d^n y / dx^n across array x."""
    dx = float(np.real(x[1] - x[0]))
    out = np.asarray(y, dtype=np.complex128)
    for _ in range(order):
        out = np.gradient(out, dx)
    return out

def integral(y, x):
    """Cumulative integral of y dx."""
    dx = float(np.real(x[1] - x[0]))
    return np.cumsum(y) * dx

# ==============================================================
# --- STOCHASTIC PROCESSES & RANDOM WALK HELPERS ---
# ==============================================================

def white_noise(x, low=-1.0, high=1.0, seed=None):
    """Uniform random white noise across x (pass seed=int for repeatable runs)."""
    rng = np.random.default_rng(seed)
    return rng.uniform(low, high, size=np.shape(x))

def gaussian_noise(x, mu=0.0, sigma=1.0, seed=None):
    """Normal (Gaussian) random noise N(mu, sigma^2) across x."""
    rng = np.random.default_rng(seed)
    return rng.normal(mu, sigma, size=np.shape(x))

def random_walk_1d(x, step_size=1.0, seed=None):
    """Discrete +/- step_size symmetric random walk across x."""
    rng = np.random.default_rng(seed)
    n = np.size(x)
    steps = rng.choice([-step_size, step_size], size=n)
    steps[0] = 0.0
    return np.cumsum(steps).reshape(np.shape(x))

def brownian_motion(x, t=None, sigma=1.0, drift=0.0, seed=None):
    """Wiener process / Brownian motion W(t) with optional drift mu*t + sigma*W(t)."""
    rng = np.random.default_rng(seed)
    n = np.size(x)
    dt_step = (duration / max(1, n - 1)) if t is None else max(1e-7, float(np.max(np.real(t)) - np.min(np.real(t))) / max(1, n - 1))
    dW = rng.normal(0.0, sigma * math.sqrt(dt_step), size=n)
    dW[0] = 0.0
    W = np.cumsum(dW).reshape(np.shape(x))
    if t is not None and drift != 0.0:
        W = W + drift * np.real(t)
    return W

def levy_flight(x, alpha=1.5, scale=0.05, clip_step=8.0, seed=None):
    """Heavy-tailed Levy flight random walk (long sudden jumps mixed with local jitter)."""
    rng = np.random.default_rng(seed)
    n = np.size(x)
    u = rng.uniform(-0.5 * pi + 1e-6, 0.5 * pi - 1e-6, size=n)
    w = rng.exponential(1.0, size=n)
    if abs(alpha - 1.0) < 1e-6:
        raw = np.tan(u)
    else:
        num = np.sin(alpha * u)
        den = np.cos(u) ** (1.0 / alpha)
        frac = (np.cos((1.0 - alpha) * u) / np.maximum(w, 1e-9)) ** ((1.0 - alpha) / alpha)
        raw = (num / den) * frac
    steps = np.clip(raw * scale, -clip_step, clip_step)
    steps[0] = 0.0
    return np.cumsum(steps).reshape(np.shape(x))

def ornstein_uhlenbeck(x, t=None, theta=2.5, mu=0.0, sigma=0.8, seed=None):
    """Mean-reverting Ornstein-Uhlenbeck stochastic process dX = theta*(mu - X)dt + sigma*dW."""
    rng = np.random.default_rng(seed)
    n = np.size(x)
    dt_step = (duration / max(1, n - 1)) if t is None else max(1e-7, float(np.max(np.real(t)) - np.min(np.real(t))) / max(1, n - 1))
    noise = rng.normal(0.0, sigma * math.sqrt(dt_step), size=n)
    out = np.empty(n, dtype=float)
    val = float(mu)
    for i in range(n):
        val += theta * (mu - val) * dt_step + noise[i]
        out[i] = val
    return out.reshape(np.shape(x))

# ==============================================================
# --- STATISTICAL DISTRIBUTIONS (PDF / CDF / PMF) ---
# ==============================================================

def normal_pdf(x, mu=0.0, sigma=1.0):
    """Gaussian / Normal probability density function N(mu, sigma^2)."""
    xr = np.real(x)
    return (1.0 / (sigma * sqrt(2.0 * pi))) * exp(-0.5 * ((xr - mu) / sigma) ** 2)

def normal_cdf(x, mu=0.0, sigma=1.0):
    """Gaussian / Normal cumulative distribution function Phi((x - mu)/sigma)."""
    xr = np.real(x)
    return 0.5 * (1.0 + erf((xr - mu) / (sigma * sqrt(2.0))))

def cauchy_lorentz(x, x0=0.0, gamma_w=0.6):
    """Cauchy-Lorentz resonance curve (heavy-tailed spectral line shape)."""
    xr = np.real(x)
    return 1.0 / (pi * gamma_w * (1.0 + ((xr - x0) / gamma_w) ** 2))

def weibull_pdf(x, k=1.8, lam=2.0, shift=0.0):
    """Weibull distribution PDF on u = x - shift > 0 (k=1 exponential, k~3.4 near-normal)."""
    u = np.real(x) - shift
    pos = np.maximum(u, 1e-9)
    pdf = (k / lam) * ((pos / lam) ** (k - 1.0)) * exp(-((pos / lam) ** k))
    return np.where(u > 0.0, pdf, 0.0)

def lognormal_pdf(x, mu=0.0, sigma=0.65, shift=0.0):
    """Log-normal skewed distribution PDF on u = x - shift > 0."""
    u = np.real(x) - shift
    pos = np.maximum(u, 1e-9)
    pdf = (1.0 / (pos * sigma * sqrt(2.0 * pi))) * exp(-((ln(pos) - mu) ** 2) / (2.0 * sigma ** 2))
    return np.where(u > 0.0, pdf, 0.0)

def gamma_pdf(x, k=2.5, theta=1.0, shift=0.0):
    """Gamma distribution PDF on u = x - shift > 0."""
    u = np.real(x) - shift
    pos = np.maximum(u, 1e-9)
    norm = (pos ** (k - 1.0)) * exp(-pos / theta) / (math.gamma(k) * (theta ** k))
    return np.where(u > 0.0, norm, 0.0)

def beta_pdf(x, alpha=2.5, beta_p=5.0, low=-5.0, high=5.0):
    """Beta distribution PDF rescaled onto [low, high]."""
    xr = np.real(x)
    u = np.clip((xr - low) / max(1e-9, float(high - low)), 1e-6, 1.0 - 1e-6)
    B = math.gamma(alpha) * math.gamma(beta_p) / math.gamma(alpha + beta_p)
    pdf = (u ** (alpha - 1.0)) * ((1.0 - u) ** (beta_p - 1.0)) / B
    return np.where((xr >= low) & (xr <= high), pdf, 0.0)

def exponential_pdf(x, lam=1.0, shift=0.0):
    """Exponential decay PDF lam * exp(-lam * (x - shift)) for x >= shift."""
    u = np.real(x) - shift
    return np.where(u >= 0.0, lam * exp(-lam * np.maximum(u, 0.0)), 0.0)

def logistic_pdf(x, mu=0.0, s=0.8):
    """Logistic bell-curve PDF (heavier tails than Gaussian; derivative of sigmoid)."""
    xr = np.real(x)
    z = exp(-np.clip((xr - mu) / s, -60.0, 60.0))
    return z / (s * ((1.0 + z) ** 2))

def student_t_pdf(x, nu=2.5, mu=0.0, scale=1.0):
    """Student's t-distribution PDF with nu degrees of freedom."""
    z = (np.real(x) - mu) / scale
    coeff = math.gamma((nu + 1.0) / 2.0) / (sqrt(nu * pi) * math.gamma(nu / 2.0) * scale)
    return coeff * ((1.0 + (z ** 2) / nu) ** (-(nu + 1.0) / 2.0))

def poisson_pmf(x, lam=6.0, scale=2.5, shift=5.0):
    """Continuous-interpolated Poisson probability mass function P(K = k) across x."""
    k = np.maximum(0.0, (np.real(x) + shift) * scale)
    log_p = k * math.log(max(1e-9, lam)) - lam - np.vectorize(math.lgamma)(k + 1.0)
    return exp(log_p)

# ==============================================================
# --- POWER LAW HELPERS (TIME OPTIONAL) ---
# ==============================================================

def power_law(x, k=1.0, alpha=2.0, x0=0.0, signed=True):
    """General power law f(x) = k * |x - x0|^alpha (preserves sign if signed=True)."""
    dx = np.real(x) - x0
    mag = k * (np.abs(dx) ** alpha)
    return np.sign(dx) * mag if signed else mag

def inverse_power_law(x, k=1.0, alpha=2.0, x0=0.0, eps=0.15):
    """Softened inverse power law f(x) = k / (|x - x0| + eps)^alpha (e.g., gravity/Coulomb when alpha=2)."""
    dx = np.abs(np.real(x) - x0)
    return k / ((dx + eps) ** alpha)

def pareto_pdf(x, x_min=0.5, alpha=1.5):
    """Pareto power-law probability density: alpha * x_min^alpha / (|x| + x_min)^(alpha + 1)."""
    u = np.abs(np.real(x)) + x_min
    return (alpha * (x_min ** alpha)) / (u ** (alpha + 1.0))

def zipf_law(x, s=1.0, N=60):
    """Zipf's rank-frequency power law f(r) = 1 / r^s mapped across x."""
    xr = np.real(x)
    u = (xr - np.min(xr)) / max(1e-9, float(np.max(xr) - np.min(xr)))
    rank = np.floor(u * (N - 1)) + 1.0
    return 1.0 / (rank ** s)

def pink_noise_power_law(x, t=None, beta=1.0, harmonics=24):
    """1/f^beta power-law spectral synthesis (beta=1 is pink noise, beta=2 is Brownian motion)."""
    xr = np.real(x)
    tr = 0.0 if t is None else np.real(t)
    out = np.zeros_like(xr, dtype=float)
    for k in range(1, harmonics + 1):
        amp_k = 1.0 / (k ** (beta / 2.0))
        phase_k = 2.61803398875 * k * k
        out += amp_k * np.sin(k * xr + (0.8 * k * tr) + phase_k)
    return out

# ==============================================================
# --- COLLATZ CONJECTURE HELPERS ---
# ==============================================================
_collatz_cache = {1: (0, 1)}

def _collatz_stats_int(n, max_iter=500):
    n = max(1, int(n))
    if n in _collatz_cache:
        return _collatz_cache[n]
    curr = n
    peak = n
    steps = 0
    while curr != 1 and steps < max_iter:
        if curr % 2 == 0:
            curr //= 2
        else:
            curr = 3 * curr + 1
        steps += 1
        if curr > peak:
            peak = curr
        if curr in _collatz_cache:
            cached_steps, cached_peak = _collatz_cache[curr]
            steps += cached_steps
            if cached_peak > peak:
                peak = cached_peak
            break
    _collatz_cache[n] = (steps, peak)
    return steps, peak

def collatz_steps(n, max_iter=500):
    """Number of Collatz steps for integer n (or array of n) to reach 1."""
    arr = np.asarray(np.real(n))
    if arr.ndim == 0:
        return float(_collatz_stats_int(int(arr), max_iter=max_iter)[0])
    out = np.empty(arr.size, dtype=float)
    flat = arr.ravel()
    for i, val in enumerate(flat):
        out[i] = _collatz_stats_int(int(val), max_iter=max_iter)[0]
    return out.reshape(arr.shape)

def collatz_max_value(n, max_iter=500):
    """Peak value reached in the Collatz sequence starting at n."""
    arr = np.asarray(np.real(n))
    if arr.ndim == 0:
        return float(_collatz_stats_int(int(arr), max_iter=max_iter)[1])
    out = np.empty(arr.size, dtype=float)
    flat = arr.ravel()
    for i, val in enumerate(flat):
        out[i] = _collatz_stats_int(int(val), max_iter=max_iter)[1]
    return out.reshape(arr.shape)

def collatz_sequence_value(n, step_idx=0, max_iter=500):
    """Value of Collatz sequence starting at n after step_idx steps."""
    curr = max(1, int(np.real(n)))
    steps = max(0, int(np.real(step_idx)))
    for _ in range(min(steps, max_iter)):
        if curr == 1:
            break
        curr = (curr // 2) if (curr % 2 == 0) else (3 * curr + 1)
    return float(curr)

def collatz_wave(x, t=None, mode="steps", scale=25.0, offset=1.0, max_iter=500, step_rate=12.0):
    """Maps continuous x to Collatz integers n and returns a sonifiable array (t is optional)."""
    xr = np.real(x)
    n_vals = np.maximum(1, np.floor(np.abs(xr) * scale + offset).astype(np.int64))

    if mode == "trajectory":
        step_arr = np.zeros_like(n_vals) if t is None else np.floor(np.maximum(0.0, np.real(t)) * step_rate).astype(np.int64)
        pairs = np.column_stack((n_vals.ravel(), step_arr.ravel()))
        unique_pairs, inv = np.unique(pairs, axis=0, return_inverse=True)
        vals = np.array([
            math.log1p(collatz_sequence_value(int(n_i), step_idx=int(s_i), max_iter=max_iter))
            for n_i, s_i in unique_pairs
        ], dtype=float)
        return vals[inv].reshape(xr.shape)

    if t is not None:
        shift = np.floor(np.maximum(0.0, np.real(t)) * step_rate).astype(np.int64)
        n_vals = n_vals + shift

    unique_n, inv = np.unique(n_vals, return_inverse=True)
    if mode == "peak":
        vals = np.log1p(collatz_max_value(unique_n, max_iter=max_iter))
    else:
        vals = collatz_steps(unique_n, max_iter=max_iter)

    return vals[inv].reshape(xr.shape)

# ==============================================================
# --- SCHRODINGER & QUANTUM WAVEFUNCTIONS (TIME OPTIONAL) ---
# ==============================================================

def free_particle_wave(x, k=5.0, omega=2.0, t=0.0):
    """Plane-wave solution to free-particle Schrodinger equation: exp(i(kx - wt))."""
    xr = np.real(x)
    return exp(1j * (k * xr - omega * t))

def wave_packet(x, x0=0.0, sigma=0.7, k0=8.0, t=0.0, m=1.0):
    """Time-evolving Gaussian wave packet solving the free Schrodinger equation."""
    xr = np.real(x)
    alpha = 1.0 + (1j * hbar * t) / (2.0 * m * sigma**2)
    norm = (2.0 * pi * sigma**2) ** (-0.25) / sqrt(alpha)
    envelope = exp(-((xr - x0 - (hbar * k0 / m) * t) ** 2) / (4.0 * sigma**2 * alpha))
    carrier = exp(1j * (k0 * (xr - x0) - (hbar * k0**2 / (2.0 * m)) * t))
    return norm * envelope * carrier

def infinite_well(x, n=2, L=10.0, t=0.0, m=1.0):
    """1D Particle-in-a-Box eigenstate psi_n(x, t) centered on [-L/2, L/2]."""
    xr = np.real(x)
    u = xr + L / 2.0
    E_n = (n**2 * pi**2 * hbar**2) / (2.0 * m * L**2)
    spatial = np.where((u >= 0) & (u <= L), sqrt(2.0 / L) * sin(n * pi * u / L), 0.0)
    return spatial * exp(-1j * E_n * t / hbar)

def harmonic_oscillator(x, n=3, omega=1.0, m=1.0, t=0.0):
    """Quantum harmonic oscillator stationary state psi_n(x, t)."""
    xr = np.real(x)
    scale = sqrt(m * omega / hbar)
    xi = scale * xr
    norm = (scale / sqrt(pi)) ** 0.5 / sqrt((2.0 ** n) * math.factorial(int(n)))
    E_n = hbar * omega * (n + 0.5)
    return norm * hermite(n, xi) * exp(-0.5 * xi**2) * exp(-1j * E_n * t / hbar)

def schrodinger_residual(psi, x, V=0.0, E=1.0, m=1.0):
    """Time-independent Schrodinger operator: (-hbar^2 / 2m) d^2(psi)/dx^2 + (V - E)psi."""
    d2_psi = derivative(psi, x, order=2)
    return (-(hbar**2) / (2.0 * m)) * d2_psi + (V - E) * psi

def schrodinger_evolve(psi0_or_func, x, V_func=None, dt=0.002, steps=150, m=1.0, grid_points=2048):
    """Evolves psi0 forward by a fixed number of steps and returns psi(x) at that instant."""
    xr = np.real(x)
    x_grid = np.linspace(xr[0], xr[-1], grid_points)
    dx = float(x_grid[1] - x_grid[0])

    k = 2.0 * pi * np.fft.fftfreq(grid_points, d=dx)
    if callable(psi0_or_func):
        psi = np.asarray(psi0_or_func(x_grid), dtype=np.complex128).copy()
    else:
        psi0_arr = np.asarray(psi0_or_func, dtype=np.complex128)
        psi = np.interp(x_grid, xr, np.real(psi0_arr)) + 1j * np.interp(x_grid, xr, np.imag(psi0_arr))

    if callable(V_func):
        V = np.real(V_func(x_grid))
    elif V_func is None:
        V = np.zeros(grid_points, dtype=float)
    else:
        V_arr = np.asarray(V_func, dtype=float)
        V = np.interp(x_grid, xr, V_arr) if V_arr.ndim > 0 else float(V_arr)

    half_V = exp(-0.5j * V * dt / hbar)
    full_T = exp(-0.5j * hbar * (k**2) * dt / m)

    for _ in range(steps):
        psi *= half_V
        psi = np.fft.ifft(np.fft.fft(psi) * full_T)
        psi *= half_V

    return np.interp(xr, x_grid, np.real(psi)) + 1j * np.interp(xr, x_grid, np.imag(psi))

def schrodinger_evolve_xt(psi0_or_func, x, t=None, V_func=None, time_scale=0.15, m=1.0, grid_points=512, time_frames=240):
    """Solves i*hbar d(psi)/dt = H*psi across 2D space-time (x, t). If t is omitted, evolves to final frame."""
    if t is None:
        return schrodinger_evolve(psi0_or_func, x, V_func=V_func, dt=0.001, steps=time_frames, m=m)

    xr = np.real(x)
    tr = np.real(t) * time_scale

    x_min, x_max = float(np.min(xr)), float(np.max(xr))
    t_min, t_max = float(np.min(tr)), float(np.max(tr))
    if t_max <= t_min:
        t_max = t_min + 1e-6

    x_grid = np.linspace(x_min, x_max, grid_points)
    t_grid = np.linspace(t_min, t_max, time_frames)
    dx = float(x_grid[1] - x_grid[0])
    dt = float(t_grid[1] - t_grid[0])

    k = 2.0 * pi * np.fft.fftfreq(grid_points, d=dx)
    if callable(psi0_or_func):
        psi = np.asarray(psi0_or_func(x_grid), dtype=np.complex128).copy()
    else:
        psi0_arr = np.asarray(psi0_or_func, dtype=np.complex128)
        psi = np.interp(x_grid, xr, np.real(psi0_arr)) + 1j * np.interp(x_grid, xr, np.imag(psi0_arr))

    if callable(V_func):
        V = np.real(V_func(x_grid))
    elif V_func is None:
        V = np.zeros(grid_points, dtype=float)
    else:
        V_arr = np.asarray(V_func, dtype=float)
        V = np.interp(x_grid, xr, V_arr) if V_arr.ndim > 0 else float(V_arr)

    half_V = exp(-0.5j * V * dt / hbar)
    full_T = exp(-0.5j * hbar * (k**2) * dt / m)

    psi_xt = np.empty((time_frames, grid_points), dtype=np.complex128)
    psi_xt[0] = psi
    for step_idx in range(1, time_frames):
        psi *= half_V
        psi = np.fft.ifft(np.fft.fft(psi) * full_T)
        psi *= half_V
        psi_xt[step_idx] = psi

    ti = np.clip((tr - t_min) / dt, 0.0, time_frames - 1.0)
    xi = np.clip((xr - x_min) / dx, 0.0, grid_points - 1.0)
    t0 = np.floor(ti).astype(int)
    x0 = np.floor(xi).astype(int)
    t1 = np.minimum(t0 + 1, time_frames - 1)
    x1 = np.minimum(x0 + 1, grid_points - 1)
    wt = ti - t0
    wx = xi - x0

    return (
        (1.0 - wt) * (1.0 - wx) * psi_xt[t0, x0] +
        (1.0 - wt) * wx * psi_xt[t0, x1] +
        wt * (1.0 - wx) * psi_xt[t1, x0] +
        wt * wx * psi_xt[t1, x1]
    )

# ==============================================================
# --- MANDELBROT & JULIA FRACTAL HELPERS (TIME OPTIONAL) ---
# ==============================================================

def _escape_time_smooth(z0, c0, max_iter=80):
    """Safe, overflow-free smooth escape-time iterator for Mandelbrot and Julia sets."""
    z = np.asarray(z0, dtype=np.complex128).copy()
    c = np.broadcast_to(np.asarray(c0, dtype=np.complex128), z.shape)
    smooth = np.full(z.shape, float(max_iter), dtype=float)
    active = np.ones(z.shape, dtype=bool)

    for i in range(max_iter):
        if not np.any(active):
            break
        z_act = z[active]
        c_act = c[active]
        z_next = z_act * z_act + c_act
        mag = np.abs(z_next)

        escaped_now = mag > 4.0
        if np.any(escaped_now):
            idx = np.flatnonzero(active)[escaped_now]
            log_zn = np.log(np.maximum(mag[escaped_now], 4.0001))
            nu = np.log2(np.maximum(log_zn / math.log(2.0), 1e-6))
            smooth.ravel()[idx] = np.clip(i + 1.0 - nu, 0.0, float(max_iter))

        still_in = ~escaped_now
        z_keep = z_act.copy()
        z_keep[still_in] = z_next[still_in]
        z[active] = z_keep

        act_idx = np.flatnonzero(active)
        active.ravel()[act_idx[escaped_now]] = False

    return smooth

def mandelbrot(x, y_imag=0.15, t=None, max_iter=80):
    """Smooth escape-time iteration count for c = (0.35*x - 0.5) + i*(y_imag + 0.25*sin(1.5*t))."""
    xr = np.real(x)
    imag_c = y_imag if t is None else (y_imag + 0.25 * sin(1.5 * np.real(t)))
    c = (0.35 * xr - 0.5) + 1j * imag_c
    z0 = np.zeros_like(c, dtype=np.complex128)
    return _escape_time_smooth(z0, c, max_iter=max_iter)

def julia(x, c=-0.7269 + 0.1889j, t=None, max_iter=80):
    """Smooth escape-time iteration count for Julia set z_{n+1} = z_n^2 + c (rotates c if t is given)."""
    xr = np.real(x)
    c_val = c if t is None else (c * exp(1j * 0.6 * np.real(t)))
    z0 = (0.3 * xr) + 1j * (0.15 * sin(xr))
    return _escape_time_smooth(z0, c_val, max_iter=max_iter)

# ==============================================================
# --- LORENZ CHAOTIC ATTRACTOR HELPERS (TIME OPTIONAL) ---
# ==============================================================

def lorenz_trajectory(x, t=None, sigma=10.0, rho=28.0, beta=8.0 / 3.0, dt=0.004, steps=6000):
    """Integrates the 3D Lorenz chaotic system (X, Y, Z) and samples it across x (and optional t)."""
    xr = np.real(x)
    u = (xr - np.min(xr)) / max(1e-9, float(np.max(xr) - np.min(xr)))
    if t is not None:
        tr = np.real(t)
        u = np.mod(u + 0.25 * tr, 1.0)

    xs = np.empty(steps, dtype=float)
    ys = np.empty(steps, dtype=float)
    zs = np.empty(steps, dtype=float)
    lx, ly, lz = 0.1, 0.0, 0.0

    for i in range(steps):
        dx = sigma * (ly - lx)
        dy = lx * (rho - lz) - ly
        dz = lx * ly - beta * lz
        lx += dx * dt
        ly += dy * dt
        lz += dz * dt
        xs[i], ys[i], zs[i] = lx, ly, lz

    grid = np.linspace(0.0, 1.0, steps)
    return np.interp(u, grid, xs), np.interp(u, grid, ys), np.interp(u, grid, zs)

def lorenz_x(x, t=None, sigma=10.0, rho=28.0, beta=8.0 / 3.0):
    return lorenz_trajectory(x, t, sigma=sigma, rho=rho, beta=beta)[0]

def lorenz_y(x, t=None, sigma=10.0, rho=28.0, beta=8.0 / 3.0):
    return lorenz_trajectory(x, t, sigma=sigma, rho=rho, beta=beta)[1]

def lorenz_z(x, t=None, sigma=10.0, rho=28.0, beta=8.0 / 3.0):
    return lorenz_trajectory(x, t, sigma=sigma, rho=rho, beta=beta)[2]

# ==============================================================
# --- RIEMANN ZETA FUNCTION HELPERS (TIME OPTIONAL) ---
# ==============================================================

def riemann_zeta(s, terms=60):
    """Fast Euler-accelerated complex Riemann zeta function zeta(s) (accurate on the critical strip)."""
    s_arr = np.asarray(s, dtype=np.complex128)
    weights = np.empty(terms, dtype=np.float64)
    total_w = 2.0 ** terms
    running = 0.0
    for k in range(terms - 1, -1, -1):
        running += math.comb(terms, k + 1)
        weights[k] = running / total_w

    k_idx = np.arange(1, terms + 1, dtype=np.float64)[:, None]
    signs = (-1.0) ** (k_idx - 1.0)
    weighted_signs = signs * weights[:, None]

    flat_s = s_arr.ravel()
    out = np.empty(flat_s.shape[0], dtype=np.complex128)
    chunk = 16384
    for start in range(0, flat_s.shape[0], chunk):
        sl = flat_s[start:start + chunk][None, :]
        eta = np.sum(weighted_signs * (k_idx ** (-sl)), axis=0)
        denom = 1.0 - (2.0 ** (1.0 - sl[0]))
        out[start:start + chunk] = np.where(np.abs(denom) > 1e-9, eta / denom, np.nan + 1j * np.nan)

    return out.reshape(s_arr.shape)

def riemann_critical_line(x, t=None, scale=6.0):
    """Evaluates zeta(0.5 + i*y) along the critical line where all non-trivial zeros lie!"""
    xr = np.real(x)
    imag_axis = np.abs(xr) * scale + (4.0 * np.real(t) if t is not None else 0.0)
    return riemann_zeta(0.5 + 1j * imag_axis)

# ==============================================================
# --- STEP A: READY-TO-CALL SYSTEM FUNCTIONS (t IS OPTIONAL) ---
# ==============================================================

# 1. Stochastic & Random Walk options
def stochastic_pitch(x, t=None):
    return levy_flight(x, alpha=1.4, scale=0.05)

def stochastic_vol(x, t=None):
    return np.abs(ornstein_uhlenbeck(x, t, theta=3.0, mu=0.0, sigma=1.2))

def stochastic_pan(x, t=None):
    return brownian_motion(x, t, sigma=1.0)

# 2. Statistical Distribution options
def stats_pitch(x, t=None):
    k = 1.6 if t is None else (1.2 + 2.2 * ramp(t))
    return weibull_pdf(x, k=k, lam=2.5, shift=-4.5)

def stats_vol(x, t=None):
    x0 = 0.0 if t is None else (2.5 * sin(2.0 * np.real(t)))
    return cauchy_lorentz(x, x0=x0, gamma_w=0.55)

def stats_pan(x, t=None):
    mu = 0.0 if t is None else (-2.5 + 5.0 * ramp(t))
    return normal_cdf(x, mu=mu, sigma=1.1)

# 3. Power Law options
def power_law_pitch(x, t=None):
    alpha = 2.0 if t is None else (1.0 + 1.5 * ramp(t))
    return power_law(x, k=1.0, alpha=alpha, signed=True)

def power_law_vol(x, t=None):
    x0 = 0.0 if t is None else (2.5 * sin(2.0 * np.real(t)))
    return inverse_power_law(x, k=1.0, alpha=2.0, x0=x0, eps=0.25)

def power_law_pan(x, t=None):
    return pink_noise_power_law(x, t, beta=1.0)

# 4. Collatz Conjecture options
def collatz_pitch(x, t=None):
    return collatz_wave(x, t, mode="steps", scale=30.0)

def collatz_vol(x, t=None):
    return collatz_wave(x, t, mode="peak", scale=30.0)

def collatz_pan(x, t=None):
    return collatz_wave(x, t, mode="trajectory", scale=20.0)

# 5. Schrodinger Equation options
def schrodinger_pitch(x, t=0.0):
    psi_1 = harmonic_oscillator(x, n=1, omega=2.0, t=t)
    psi_3 = harmonic_oscillator(x, n=3, omega=2.0, t=t)
    return (psi_1 + psi_3) / sqrt(2.0)

def schrodinger_vol(x, t=0.0):
    return prob_density(wave_packet(x, x0=-2.5, sigma=0.55, k0=7.0, t=0.25 * t))

def schrodinger_pan(x, t=None):
    psi_init = lambda pos: wave_packet(pos, x0=-2.5, sigma=0.5, k0=10.0)
    barrier = lambda pos: 45.0 * rect(pos / 0.4)
    return schrodinger_evolve_xt(psi_init, x, t, V_func=barrier, time_scale=0.12)

# 6. Mandelbrot & Julia Fractal options
def mandelbrot_pitch(x, t=None):
    return mandelbrot(x, y_imag=0.15, t=t, max_iter=80)

def mandelbrot_vol(x, t=None):
    return julia(x, c=-0.7269 + 0.1889j, t=t, max_iter=80)

def mandelbrot_pan(x, t=None):
    return mandelbrot(x, y_imag=-0.55, t=t, max_iter=80)

# 7. Lorenz Chaotic Attractor options
def lorenz_pitch(x, t=None):
    return lorenz_z(x, t)

def lorenz_vol(x, t=None):
    return lorenz_x(x, t)

def lorenz_pan(x, t=None):
    return lorenz_y(x, t)

# 8. Riemann Zeta Function options
def riemann_pitch(x, t=None):
    return riemann_critical_line(x, t, scale=6.0)

def riemann_vol(x, t=None):
    return prob_density(riemann_critical_line(x, t, scale=6.0))

def riemann_pan(x, t=None):
    return angle(riemann_critical_line(x, t, scale=6.0))

# 9. Classic & Custom Math options
def damped_wave(x, t=0.0):
    return exp(-0.2 * abs(x)) * sin(4 * x - 6 * t)

def ac_impedance(x, t=0.0):
    return 1 / (1 + 1j * (x + 0.5 * sin(2 * t)))

def step_pulse(x):
    return np.where(np.real(x) < 0, sqrt(x), tan(x))

# ==============================================================
# --- STEP B: SCALE QUANTIZATION & CHANNEL FUNCTIONS ---
# ==============================================================
X_MIN = -5.0
X_MAX = 10.0

# Musical scale quantization settings:
#   Options: "pentatonic_minor", "pentatonic_major", "major", "minor", "harmonic_minor",
#            "dorian", "lydian", "mixolydian", "blues", "whole_tone", "hirajoshi",
#            "chromatic", or "off" (continuous unquantized pitch)
SCALE_NAME = "pentatonic_minor"
ROOT_NOTE  = "C"

# Available ready-to-call functions (pass (x, t) for time evolution, or (x) for static):
#   Stochastic:  stochastic_pitch(x, t)  | stochastic_vol(x, t)  | stochastic_pan(x, t)
#   Statistics:  stats_pitch(x, t)       | stats_vol(x, t)       | stats_pan(x, t)
#   Power Law:   power_law_pitch(x, t)   | power_law_vol(x, t)   | power_law_pan(x, t)
#   Schrodinger: schrodinger_pitch(x, t) | schrodinger_vol(x, t) | schrodinger_pan(x, t)
#   Collatz:     collatz_pitch(x, t)     | collatz_vol(x)        | collatz_pan(x, t)
#   Mandelbrot:  mandelbrot_pitch(x, t)  | mandelbrot_vol(x, t)  | mandelbrot_pan(x, t)
#   Lorenz:      lorenz_pitch(x, t)      | lorenz_vol(x, t)      | lorenz_pan(x, t)
#   Riemann:     riemann_pitch(x, t)     | riemann_vol(x, t)     | riemann_pan(x, t)
#   Classic:     tan(x)                  | 1 / x                 | sin(2 * x)

def pitch_func(x, t):
    return mix(stochastic_pitch(x, t), mandelbrot_pitch(x, t), smoothstep(t))  # 1. PITCH

def vol_func(x, t):
    return stats_vol(x, t)                                                     # 2. LOUDNESS

def pan_func(x, t):
    return stochastic_pan(x, t)                                                # 3. PANNING

def call_fn(fn, x_vals, t_vals):
    """Automatically passes t ONLY if the function accepts a second parameter."""
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    accepts_t = (
        len(params) >= 2
        or "t" in sig.parameters
        or any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    )
    if accepts_t:
        return fn(x_vals, t_vals)
    return fn(x_vals)

x = np.linspace(X_MIN, X_MAX, num_samples).astype(np.complex128)
t = np.linspace(0.0, duration, num_samples)

y_pitch = call_fn(damped_wave, x, t)+call_fn(wave_packet, x, t)
y_vol   = call_fn(vol_func, x, t)
y_pan   = call_fn(pan_func, x, t)

# 2. Clean complex outputs & mask asymptotes (tan(x), 1/x, log(0))
ASYMPTOTE_LIMIT = 1000.0

def clean_complex(y, limit=ASYMPTOTE_LIMIT):
    z = np.broadcast_to(np.asarray(y, dtype=np.complex128), (num_samples,))
    real_part = np.real(z).copy()
    imag_part = np.imag(z).copy()

    bad = (~np.isfinite(real_part)) | (~np.isfinite(imag_part)) | (np.abs(z) > limit)
    real_part[bad] = np.nan
    imag_part[bad] = np.nan
    return real_part, imag_part

rp_pitch, ip_pitch = clean_complex(y_pitch)
rp_vol, ip_vol = clean_complex(y_vol)
rp_pan, ip_pan = clean_complex(y_pan)

valid_mask = (
    (~np.isnan(rp_pitch)) & (~np.isnan(ip_pitch)) &
    (~np.isnan(rp_vol)) & (~np.isnan(ip_vol)) &
    (~np.isnan(rp_pan)) & (~np.isnan(ip_pan))
)

# Blend real and imaginary parts into a single signed magnitude for main controls
def blend_control(r, im):
    mag = np.hypot(r, im)
    sign = np.where(r != 0, np.sign(r), np.sign(im))
    return sign * mag

ctrl_pitch = blend_control(rp_pitch, ip_pitch)
ctrl_vol = blend_control(rp_vol, ip_vol)
ctrl_pan = blend_control(rp_pan, ip_pan)

# 3. Map blended pitch to audible frequencies (245 Hz to 16,000 Hz) + Musical Scale Quantization
min_freq, max_freq = 245.0, 16000.0
freq = np.full(num_samples, 440.0)

if np.any(valid_mask):
    yp_valid = ctrl_pitch[valid_mask]
    yp_min, yp_max = np.min(yp_valid), np.max(yp_valid)
    if yp_max - yp_min > 0:
        norm_p = (yp_valid - yp_min) / (yp_max - yp_min)
        if _scale_intervals(SCALE_NAME) is not None:
            # Map evenly in musical semitone (MIDI) space, then snap to scale notes
            midi_min = freq_to_midi(min_freq)
            midi_max = freq_to_midi(max_freq)
            raw_freq = midi_to_freq(midi_min + norm_p * (midi_max - midi_min))
            freq[valid_mask] = quantize_scale(raw_freq, scale=SCALE_NAME, root=ROOT_NOTE)
        else:
            freq[valid_mask] = min_freq + norm_p * (max_freq - min_freq)

# 4. Map blended volume to safe loudness/amplitude (0.05 to 0.80)
min_amp, max_amp = 0.05, 0.80
amp = np.zeros(num_samples)

if np.any(valid_mask):
    yv_valid = ctrl_vol[valid_mask]
    yv_min, yv_max = np.min(yv_valid), np.max(yv_valid)
    if yv_max - yv_min > 0:
        amp[valid_mask] = min_amp + ((yv_valid - yv_min) / (yv_max - yv_min)) * (max_amp - min_amp)
    else:
        amp[valid_mask] = 0.5

# 5. Map blended pan to stereo balance (0.0 = 100% Left ear, 1.0 = 100% Right ear)
pan = np.full(num_samples, 0.5)

if np.any(valid_mask):
    ypan_valid = ctrl_pan[valid_mask]
    ypan_min, ypan_max = np.min(ypan_valid), np.max(ypan_valid)
    if ypan_max - ypan_min > 0:
        pan[valid_mask] = (ypan_valid - ypan_min) / (ypan_max - ypan_min)

# 6. Complex AC Analysis Layer: active ONLY when imaginary components appear
total_real = np.hypot(np.hypot(rp_pitch, rp_vol), rp_pan)
total_imag = np.hypot(np.hypot(ip_pitch, ip_vol), ip_pan)
total_mag = np.hypot(total_real, total_imag)

imag_ratio = np.zeros(num_samples)
active_complex = valid_mask & (total_imag > 1e-9) & (total_mag > 0)
imag_ratio[active_complex] = total_imag[active_complex] / total_mag[active_complex]

ac_phase_shift = np.zeros(num_samples)
ac_phase_shift[active_complex] = np.arctan2(total_imag[active_complex], total_real[active_complex])

# Generate fundamental (real) wave + reactive (imaginary) AC harmonic wave
phase = 2 * np.pi * np.cumsum(freq) / sample_rate
harmonic_gain = np.clip((20000.0 - 2.0 * freq) / 4000.0, 0.0, 1.0)
real_wave = np.sin(phase)
imag_wave = 0.65 * np.cos(phase + ac_phase_shift) + 0.35 * harmonic_gain * np.sin(2 * phase + ac_phase_shift)

base_wave = amp * ((1.0 - 0.5 * imag_ratio) * real_wave + (0.5 * imag_ratio) * imag_wave)
base_wave[~valid_mask] = 0.0

# Equal-power stereo panning
left_channel = base_wave * np.cos(pan * np.pi / 2)
right_channel = base_wave * np.sin(pan * np.pi / 2)

stereo_wave = np.column_stack((left_channel, right_channel))
audio_data = np.int16(stereo_wave * 32767)

# ==============================================================
# --- 7. LIVE MATPLOTLIB PLOT + SYNCHRONIZED AUDIO PLAYBACK ---
# ==============================================================
def play_with_live_plot():
    step = max(1, num_samples // 2500)
    t_plot = t[::step]
    freq_plot = np.where(valid_mask[::step], freq[::step], np.nan)
    amp_plot = np.where(valid_mask[::step], amp[::step], np.nan)
    pan_plot = np.where(valid_mask[::step], pan[::step], np.nan)
    left_plot = left_channel[::step]
    right_plot = right_channel[::step]

    plt.ion()
    fig, axes = plt.subplots(4, 1, figsize=(10, 7.5), sharex=True)
    fig.canvas.manager.set_window_title("Math & Quantum Audio Sonifier (Live)")

    # Panel 1: Pitch (Hz)
    axes[0].plot(t_plot, freq_plot, color="#2563eb", lw=1.2)
    axes[0].set_ylabel("Pitch (Hz)")
    axes[0].set_ylim(0, max_freq * 1.05)
    axes[0].grid(True, alpha=0.3)
    scale_label = "Off (Continuous)" if _scale_intervals(SCALE_NAME) is None else f"{ROOT_NOTE} {SCALE_NAME}"
    axes[0].set_title(f"Live Sonification Curves (x ∈ [{X_MIN}, {X_MAX}], t ∈ [0, {duration}s] | Scale: {scale_label})")

    # Panel 2: Volume / Amplitude
    axes[1].plot(t_plot, amp_plot, color="#16a34a", lw=1.2)
    axes[1].set_ylabel("Volume")
    axes[1].set_ylim(0, 1.0)
    axes[1].grid(True, alpha=0.3)

    # Panel 3: Stereo Panning (0 = Left, 1 = Right)
    axes[2].plot(t_plot, pan_plot, color="#d97706", lw=1.2)
    axes[2].set_ylabel("Pan (L→R)")
    axes[2].set_ylim(-0.05, 1.05)
    axes[2].grid(True, alpha=0.3)

    # Panel 4: Stereo Output Waveform
    axes[3].plot(t_plot, left_plot, color="#7c3aed", lw=0.7, alpha=0.75, label="Left")
    axes[3].plot(t_plot, right_plot, color="#db2777", lw=0.7, alpha=0.75, label="Right")
    axes[3].set_ylabel("Audio")
    axes[3].set_xlabel("Time t (seconds)")
    axes[3].set_ylim(-1.05, 1.05)
    axes[3].legend(loc="upper right", fontsize=8)
    axes[3].grid(True, alpha=0.3)

    cursors = [ax.axvline(0.0, color="#ef4444", lw=1.6) for ax in axes]
    plt.tight_layout()
    fig.canvas.draw()
    fig.canvas.flush_events()

    wav_file = "temp_function.wav"
    proc = None
    try:
        with wave.open(wav_file, "w") as f:
            f.setnchannels(2)
            f.setsampwidth(2)
            f.setframerate(sample_rate)
            f.writeframes(audio_data.tobytes())

        if shutil.which("aplay"):
            proc = subprocess.Popen(["aplay", "-q", wav_file])
        elif shutil.which("afplay"):
            proc = subprocess.Popen(["afplay", wav_file])
        else:
            print(f"No CLI audio player found; saved output to {wav_file}")

        start_time = time.perf_counter()
        while True:
            elapsed = time.perf_counter() - start_time
            if elapsed > duration or not plt.fignum_exists(fig.number):
                break
            for c_line in cursors:
                c_line.set_xdata([elapsed, elapsed])
            fig.canvas.draw_idle()
            fig.canvas.flush_events()
            plt.pause(0.02)
            if proc is not None:
                proc.wait()
            if plt.fignum_exists(fig.number):
                for c_line in cursors:
                    c_line.set_xdata([duration, duration])
                fig.canvas.draw_idle()
                plt.ioff()
                plt.show()
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
        if os.path.exists(wav_file) and (shutil.which("aplay") or shutil.which("afplay")):
            os.remove(wav_file)
play_with_live_plot()

            ### Supported Scales (`SCALE_NAME`)


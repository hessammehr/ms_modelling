# /// script
# dependencies = [
#     "advion-io",
#     "flax==0.12.12",
#     "jax[cuda13]==0.12.0.1",
#     "marimo>=0.26.0",
#     "matplotlib==3.11.2",
#     "numpy==2.5.5",
#     "numpyro==0.22.0",
#     "optax==0.2.9",
#     "scipy==1.18.1",
#     "seaborn==0.13.2",
# ]
#
# [tool.uv.sources]
# advion-io = { git = "https://github.com/MehrResearch/advion_io" }
# ///

import marimo

__generated_with = "0.25.2"
app = marimo.App()

with app.setup(hide_code=True):
    import functools
    import math
    import pickle
    import time
    from functools import partial
    from pathlib import Path
    from typing import Any

    import flax.linen as nn
    import jax
    import jax.nn as jnn
    import jax.numpy as jnp
    import marimo as mo
    import numpy as np
    import numpyro
    import numpyro.distributions as dist
    import optax
    from advion_io import DataReader
    from flax.traverse_util import flatten_dict, unflatten_dict
    from numpyro import deterministic, plate, sample
    from numpyro.distributions import constraints
    from numpyro.handlers import block, condition, seed, substitute, trace
    from numpyro.infer import SVI, Trace_ELBO
    from numpyro.infer.autoguide import AutoNormal
    from numpyro.infer.initialization import init_to_value
    from numpyro.infer.svi import SVIState
    from numpyro.infer.util import unconstrain_fn

    # Common 1-Da m/z grid & detector constants (Advion Expression CMS, APCI+)
    MZ_LO = 50
    MZ_HI = 1000
    CELL_MZ = np.arange(MZ_LO, MZ_HI + 1)
    N_CELLS = len(CELL_MZ)
    INTENSITY_UNIT = 1e6
    Y_MIN = 0.13
    CLIP_LEVEL = 2124.989013671875

    # Hierarchical generative model constants
    K_SLOTS = 8
    OFF = (-15.0, 1.0)
    SWITCH_MID = -11.0
    N_WAVES = 6
    AMP_CAP = 5e5
    MZ_BIN_EDGES = np.r_[np.arange(MZ_LO - 0.5, MZ_HI - 49, 50.0), MZ_HI + 0.5]
    N_MZ_BINS = len(MZ_BIN_EDGES) - 1
    CELL_BIN = np.searchsorted(MZ_BIN_EDGES, CELL_MZ, side="right") - 1
    CELL_LOG_WIDTH = np.log(np.diff(MZ_BIN_EDGES))[CELL_BIN]

    # NPE architecture & target constants
    A_EPS = 0.01
    LOG_A_MAX = float(np.log(8e5))
    MEMBER_MIN = 0.01
    FOREST_MIN = 1e-6
    SNR_MIN = 20.0
    NPE_F = 32
    NPE_D = 160
    NPE_HEADS = 8
    NPE_LAYERS = 6
    NPE_PAIR = 32
    REL_MAX = 64
    NPE_LOSS_WEIGHTS = {
        "count": 2.0,
        "presence": 1.0,
        "membership": 10.0,
        "rel": 2.0,
        "forest": 2.0,
        "abundance": 2.0,
    }

    # Initial values for SVI global sites (pure Python/NumPy so import is device-free)
    GLOBAL_INIT_VALUES = {
        "noise_sigma_m": 0.1,
        "noise_sigma_a": 1.2,
        "noise_rho": 0.1,
        "noise_lam_down": 4.0,
        "noise_lam_up": 4.0,
        "noise_tau": 1.0,
        "noise_kappa": 0.7,
        "noise_p_floor": 0.07,
        "noise_tau_b": 0.3,
        "decay_loc": math.log(20.0),
        "decay_scale": 0.7,
        "hold_loc": math.log(60.0),
        "hold_scale": 1.0,
        "creep_loc": math.log(0.1),
        "creep_scale": 0.7,
        "on_scale": 0.8,
        "hold_slope": 0.0,
        "duty_a": 0.5,
        "duty_b": 0.5,
        "amp_loc": math.log(1e4),
        "amp_scale": 1.5,
        "wander_scale": 0.05,
        "wander_period": 1800.0,
        "spec_scale": 3.0,
        "spec_spread": 0.2,
        "env_scale": 0.5,
        "mz_logits": np.zeros(N_MZ_BINS, dtype=np.float32),
    }

    DEFAULT_SVI_STEPS = 100

    JIT_CACHE = {}



@app.function(hide_code=True)
def bin_datx(
    source,
    *,
    mz_lo: int = MZ_LO,
    n_cells: int = N_CELLS,
    intensity_unit: float = INTENSITY_UNIT,
    clip_level: float = CLIP_LEVEL,
    compute_shape: bool = False,
):
    """Bin an Advion `.datx` file (path) or `(masses, times, intensities)` tuple into 1-Da cells.

    Returns a dict with `t` (s), `Y` (T x n_cells, units of `intensity_unit`), `cell_mask`,
    `dt` (median scan interval, s), `height` (max profile sample per cell), and `clip` (bool).
    When `compute_shape=True`, also returns per-cell peak `shape` and `shape_n` for simulation.
    """
    if isinstance(source, (str, Path)):
        dx = DataReader(str(source))
        try:
            m = np.asarray(dx.get_masses(), dtype=np.float64)
            t = np.asarray(dx.get_retention_times(), dtype=np.float64)
            X = np.asarray(dx.get_intensities(), dtype=np.float32)
        finally:
            dx.close()
    else:
        masses, times, intensities = source
        m = np.asarray(masses, dtype=np.float64)
        t = np.asarray(times, dtype=np.float64)
        X = np.asarray(intensities, dtype=np.float32)

    if m.size == 0 or t.size < 2:
        raise ValueError("Chromatogram must have at least 2 scans and a non-empty m/z axis.")
    if not np.all(np.diff(m) >= 0):
        order = np.argsort(m)
        m, X = m[order], X[:, order]

    cell_mz = np.arange(mz_lo, mz_lo + n_cells, dtype=np.float64)
    idx = np.round(m).astype(int) - mz_lo
    keep = (idx >= 0) & (idx < n_cells)
    if not np.any(keep):
        raise ValueError(f"m/z axis [{m[0]:.1f}, {m[-1]:.1f}] does not overlap [{mz_lo}, {mz_lo + n_cells - 1}].")

    idx_k = idx[keep]
    X_k = np.maximum(X[:, keep], np.float32(0.0))
    starts = np.flatnonzero(np.r_[True, np.diff(idx_k) != 0])
    Y = np.zeros((X.shape[0], n_cells), dtype=np.float32)
    Y[:, idx_k[starts]] = np.add.reduceat(X_k, starts, axis=1) / np.float32(intensity_unit)
    height = np.zeros_like(Y)
    height[:, idx_k[starts]] = np.maximum.reduceat(X_k, starts, axis=1) / np.float32(intensity_unit)
    cell_mask = (cell_mz - 0.5 >= m[0] - 0.026) & (cell_mz + 0.5 <= m[-1] + 0.026)
    clip = (height >= np.float32(0.99 * clip_level)) & cell_mask[None, :]
    dt = max(float(np.median(np.diff(t))), 1e-3)
    out = {
        "t": t,
        "Y": Y * cell_mask[None, :],
        "cell_mask": cell_mask,
        "dt": np.float64(dt),
        "height": height,
        "clip": clip,
    }
    if compute_shape:
        n = np.diff(np.r_[starts, X_k.shape[1]])
        P = np.zeros((X_k.shape[0], len(starts), int(n.max())), dtype=np.float32)
        for j, (s, k) in enumerate(zip(starts, n)):
            P[:, j, :k] = X_k[:, s : s + k]
        x_max = float(X_k.max())
        strong = (P.max(-1) > 0.3 * x_max) & (P.max(-1) < 0.9 * x_max)
        shape = np.zeros((n_cells, int(n.max())), dtype=np.float32)
        shape_n = np.zeros(n_cells, dtype=int)
        shape[idx_k[starts]] = (
            (P / np.maximum(P.sum(-1, keepdims=True), 1.0) * strong[..., None]).sum(0)
            / np.maximum(strong.sum(0), 1)[:, None]
        )
        shape_n[idx_k[starts]] = strong.sum(0)
        out["shape"] = shape
        out["shape_n"] = shape_n
    return out


@app.function(hide_code=True)
def clip_cells(y, shapes, clip_level: float = CLIP_LEVEL):
    """Apply per-profile-sample detector clipping at `clip_level` to cell areas `y` (... x N_CELLS)."""
    s = jnp.where(shapes > 0, y[..., None] * shapes, 0.0)
    return jnp.minimum(s, clip_level).sum(-1), (s >= clip_level).any(-1)


@app.class_definition(hide_code=True)
class HurdleLogNormal(dist.Distribution):
    """Detector likelihood for 1-Da cell-integrated intensity y >= 0 with hurdle zero-inflation,
    lower truncation at Y_MIN, two-state quiet/disturbed two-piece log-normal variance, and
    right-censoring on profile-clipped cells."""

    arg_constraints = {}
    support = constraints.nonnegative
    pytree_data_fields = ("mu", "noise", "clipped")

    def __init__(self, mu, noise, clipped=None, validate_args=None):
        self.mu, self.noise, self.clipped = mu, noise, clipped
        super().__init__(batch_shape=jnp.shape(mu), validate_args=validate_args)

    def _parts(self):
        n = self.noise
        loc = jnp.log(self.mu + n["tau_b"])
        z = (jnp.log(self.mu + 1e-6) - jnp.log(n["tau"])) / n["kappa"]
        log_keep = jnp.log1p(-n["p_floor"])
        log_pos = jnp.logaddexp(jnp.log(n["p_floor"]), log_keep + jnn.log_sigmoid(z))
        log_zero = log_keep + jnn.log_sigmoid(-z)
        scale = jnp.sqrt(n["sigma_m"] ** 2 + n["sigma_a"] ** 2 / (self.mu + n["tau_b"]))
        return loc, scale, log_pos, log_zero

    def _states(self):
        n = self.noise
        add = n["sigma_a"] ** 2 / (self.mu + n["tau_b"])
        return tuple(jnp.sqrt((k * n["sigma_m"]) ** 2 + add) for k in (1.0, n["lam_down"], n["lam_up"]))

    def _log_density(self, e):
        (q, lo, hi), norm, rho = self._states(), jax.scipy.stats.norm, self.noise["rho"]
        disturbed = jnp.log(2.0) + norm.logpdf(e / jnp.where(e < 0, lo, hi)) - jnp.log(lo + hi)
        return jnp.logaddexp(jnp.log1p(-rho) + norm.logpdf(e / q) - jnp.log(q), jnp.log(rho) + disturbed)

    def _log_sf(self, e):
        (q, lo, hi), norm, rho = self._states(), jax.scipy.stats.norm, self.noise["rho"]
        above = jnp.log(2 * hi / (lo + hi)) + norm.logsf(jnp.maximum(e, 0.0) / hi)
        below = jnp.log1p(-jnp.minimum(2 * lo / (lo + hi) * norm.cdf(jnp.minimum(e, 0.0) / lo), 1.0 - 1e-7))
        return jnp.logaddexp(jnp.log1p(-rho) + norm.logsf(e / q), jnp.log(rho) + jnp.where(e < 0, below, above))

    def sample(self, key, sample_shape=()):
        loc, _, log_pos, _ = self._parts()
        (q, lo, hi), shape = self._states(), sample_shape + self.batch_shape
        k1, k2 = jax.random.split(key)

        def draw(k):
            ka, kb, kc = jax.random.split(k, 3)
            z = jax.random.normal(kc, shape)
            up = jax.random.bernoulli(kb, hi / (lo + hi), shape)
            return jnp.where(jax.random.bernoulli(ka, self.noise["rho"], shape), jnp.abs(z) * jnp.where(up, hi, -lo), q * z)

        e_min, e = jnp.log(Y_MIN) - loc, draw(k2)
        for i in range(6):
            e = jnp.where(e < e_min, draw(jax.random.fold_in(k2, i)), e)
        detected = jax.random.bernoulli(k1, jnp.exp(log_pos), shape)
        return jnp.where(detected, jnp.exp(loc + jnp.maximum(e, e_min)), 0.0)

    def log_prob(self, y):
        @jax.checkpoint
        def _eval(mu, noise, clipped):
            d = HurdleLogNormal(mu, noise, clipped)
            loc, _, log_pos, log_zero = d._parts()
            pos = y > 0
            ly = jnp.log(jnp.where(pos, y, 1.0))
            log_sf = d._log_sf(jnp.log(Y_MIN) - loc)
            lt = d._log_density(ly - loc) - ly - log_sf
            if clipped is not None:
                lt = jnp.where(clipped, d._log_sf(ly - loc) - log_sf, lt)
            return jnp.where(pos, log_pos + lt, log_zero)

        if self.mu.ndim == y.ndim + 1:
            return jax.lax.map(lambda m: _eval(m, self.noise, self.clipped), self.mu)
        return _eval(self.mu, self.noise, self.clipped)


@app.class_definition(hide_code=True)
class SwitchPath(dist.Distribution):
    """Two-state (on/off) switching process for log-odds analyte source level with strictly
    monotone logistic on/off boundary around SWITCH_MID and Gaussian drift while holding."""

    arg_constraints = {}
    support = constraints.real_vector
    pytree_data_fields = ("duty", "turn_on", "turn_off", "creep", "on", "off")
    pytree_aux_fields = ("n_scans",)

    def __init__(self, duty, turn_on, turn_off, creep, on, off, n_scans, validate_args=None):
        self.duty, self.turn_on, self.turn_off, self.creep = jnp.broadcast_arrays(duty, turn_on, turn_off, creep)
        self.on, self.off, self.n_scans = on, off, n_scans
        super().__init__(batch_shape=jnp.shape(self.duty), event_shape=(n_scans,), validate_args=validate_args)

    def _on_logits(self, x):
        return 2.0 * (x - SWITCH_MID)

    def is_on(self, x):
        return jnn.sigmoid(self._on_logits(x))

    def sample(self, key, sample_shape=()):
        shape = sample_shape + self.batch_shape
        level = lambda k, on: jnp.where(on, self.on[0], self.off[0]) + jnp.where(on, self.on[1], self.off[1]) * jax.random.normal(k, shape)

        def step(x, k):
            k1, k2, k3, k4 = jax.random.split(k, 4)
            on = jax.random.bernoulli(k1, self.is_on(x), shape)
            switch = jax.random.bernoulli(k2, jnp.where(on, self.turn_off, self.turn_on), shape)
            x = jnp.where(switch, level(k3, ~on), x + self.creep * jax.random.normal(k4, shape))
            return x, x

        k0, k1, k2 = jax.random.split(key, 3)
        first = level(k1, jax.random.bernoulli(k0, self.duty, shape))
        _, path = jax.lax.scan(step, first, jax.random.split(k2, self.n_scans - 1))
        return jnp.moveaxis(jnp.concatenate([first[None], path]), 0, -1)

    def log_prob(self, x):
        on, off = dist.Normal(*self.on).log_prob(x), dist.Normal(*self.off).log_prob(x)
        was = self._on_logits(x[..., :-1])
        ton = jnp.clip(self.turn_on, 1e-6, 1.0 - 1e-6)[..., None]
        toff = jnp.clip(self.turn_off, 1e-6, 1.0 - 1e-6)[..., None]
        duty = jnp.clip(self.duty, 1e-6, 1.0 - 1e-6)
        hold = dist.Normal(x[..., :-1], self.creep[..., None]).log_prob(x[..., 1:])
        from_on = jnp.logaddexp(jnp.log1p(-toff) + hold, jnp.log(toff) + off[..., 1:])
        from_off = jnp.logaddexp(jnp.log1p(-ton) + hold, jnp.log(ton) + on[..., 1:])
        first = jnp.logaddexp(jnp.log(duty) + on[..., 0], jnp.log1p(-duty) + off[..., 0])
        return first + jnp.logaddexp(jnn.log_sigmoid(was) + from_on, jnn.log_sigmoid(-was) + from_off).sum(-1)


@app.function(hide_code=True)
def ar1(u, rho):
    """Parallel associative scan for c_t = rho * c_{t-1} + u_t along the last axis."""
    def combine(a, b):
        return a[0] * b[0], b[1] + b[0] * a[1]

    r = jnp.broadcast_to(rho[..., None], u.shape)
    return jax.lax.associative_scan(combine, (r, u), axis=-1)[1]


@app.function(hide_code=True)
def count_logliks(a, S, gain, Y, mask, noise_r, clip):
    """Exact detector log-likelihood (K+1, R) for analyte counts c = 0..K via checkpointed scan."""
    R, K, T = a.shape
    C = S.shape[-1]

    @jax.checkpoint
    def eval_mu(mu):
        lp = HurdleLogNormal(mu[:, None], noise_r, None if clip is None else clip[:, None]).log_prob(Y[:, None])
        return (lp * mask).sum((-3, -2, -1))

    ll0 = eval_mu(jnp.zeros((R, T, C), a.dtype))

    def step(mu, k):
        mu = mu + jnp.einsum("rt,rc->rtc", a[:, k], S[:, k]) * gain
        return mu, eval_mu(mu)

    _, lls = jax.lax.scan(step, jnp.zeros((R, T, C), a.dtype), jnp.arange(K))
    return jnp.concatenate([ll0[None], lls], axis=0)


@app.function(hide_code=True)
def ms_model(
    Y=None,
    tmask=None,
    cmask=None,
    dt=None,
    clip=None,
    *,
    n_runs=None,
    n_scans=None,
    K: int = K_SLOTS,
    marginalise_count: bool = False,
):
    """Hierarchical NumPyro generative model of R chromatograms (R x T x N_CELLS):
    instrument -> population -> run -> analyte -> detector."""
    R, T = Y.shape[:2] if Y is not None else (n_runs, n_scans)
    dt = jnp.broadcast_to(jnp.asarray(dt, jnp.float32), (R,))[:, None]
    tmask = jnp.ones((R, T), bool) if tmask is None else tmask
    cmask = jnp.ones((R, N_CELLS), bool) if cmask is None else cmask

    noise = {
        "sigma_m": sample("noise_sigma_m", dist.HalfNormal(0.3)),
        "sigma_a": sample("noise_sigma_a", dist.LogNormal(0.0, 1.0)),
        "rho": sample("noise_rho", dist.Beta(1.0, 4.0)),
        "lam_down": sample("noise_lam_down", dist.LogNormal(jnp.log(4.0), 1.0)),
        "lam_up": sample("noise_lam_up", dist.LogNormal(jnp.log(4.0), 1.0)),
        "tau": sample("noise_tau", dist.LogNormal(0.0, 1.0)),
        "kappa": sample("noise_kappa", dist.LogNormal(jnp.log(0.7), 0.5)),
        "p_floor": sample("noise_p_floor", dist.Beta(1.0, 20.0)),
        "tau_b": sample("noise_tau_b", dist.LogNormal(jnp.log(0.3), 1.0)),
    }
    wander_scale = sample("wander_scale", dist.HalfNormal(0.3))
    wander_period = sample("wander_period", dist.LogNormal(jnp.log(1800.0), 1.0))

    decay_loc = sample("decay_loc", dist.Normal(jnp.log(20.0), 1.5))
    decay_scale = sample("decay_scale", dist.HalfNormal(1.0))
    on_scale = sample("on_scale", dist.HalfNormal(1.5))
    duty_a = sample("duty_a", dist.LogNormal(0.0, 1.0))
    duty_b = sample("duty_b", dist.LogNormal(0.0, 1.0))
    hold_loc = sample("hold_loc", dist.Normal(jnp.log(60.0), 2.0))
    hold_slope = sample("hold_slope", dist.Normal(0.0, 1.0))
    hold_scale = sample("hold_scale", dist.HalfNormal(1.5))
    creep_loc = sample("creep_loc", dist.Normal(jnp.log(0.1), 2.0))
    creep_scale = sample("creep_scale", dist.HalfNormal(1.5))
    amp_loc = sample("amp_loc", dist.Normal(jnp.log(1e4), 2.5))
    amp_scale = sample("amp_scale", dist.HalfNormal(2.0))
    mz_logits = sample("mz_logits", dist.Normal(0.0, 2.0).expand((N_MZ_BINS,)).to_event(1))
    spec_scale = sample("spec_scale", dist.LogNormal(jnp.log(3.0), 0.5))
    spec_spread = sample("spec_spread", dist.HalfNormal(0.5))
    env_scale = sample("env_scale", dist.HalfNormal(2.0))
    base = jnn.log_softmax(mz_logits)[CELL_BIN] - CELL_LOG_WIDTH

    with plate("runs", R, dim=-2):
        noise_run = sample("noise_run", dist.LogNormal(0.0, 0.3))
        waves = sample("wander", dist.Normal(0.0, 1.0).expand((N_CELLS, 2 * N_WAVES)).to_event(2))
        if not marginalise_count:
            count = sample("count", dist.Categorical(probs=jnp.full(K + 1, 1.0 / (K + 1))))
            presence = deterministic("presence", (jnp.arange(K) < count).astype(jnp.float32))
        with plate("slots", K, dim=-1):
            tau = sample("decay", dist.LogNormal(decay_loc, decay_scale))
            duty = sample("duty", dist.Beta(duty_a, duty_b))
            hold = sample("hold", dist.LogNormal(hold_loc + hold_slope * (jnp.log(duty) - jnp.log1p(-duty)), hold_scale))
            creep = sample("creep", dist.LogNormal(creep_loc, creep_scale))
            amp = jnp.minimum(sample("amp", dist.LogNormal(amp_loc, amp_scale)), AMP_CAP)
            turn_off = jnp.clip(-jnp.expm1(-dt / hold), 1e-6, 1.0 - 1e-6)
            turn_on = jnp.clip(-jnp.expm1(-dt / hold * duty / (1.0 - duty)), 1e-6, 1.0 - 1e-6)
            switch = sample("switch", SwitchPath(duty, turn_on, turn_off, creep * jnp.sqrt(dt), (0.0, on_scale), OFF, T))
            envelope = sample("envelope", dist.Normal(0.0, env_scale).expand((N_MZ_BINS,)).to_event(1))
            spread = sample("spread", dist.LogNormal(jnp.log(spec_scale), spec_spread))
            eta = sample("spectrum_logits", dist.Normal(base + envelope[..., CELL_BIN], spread[..., None]).to_event(1))

    rho = jnp.exp(-dt / tau)
    target = amp[..., None] * jnn.sigmoid(switch)
    a = ar1((target * (1 - rho)[..., None]).at[..., 0].add(rho * target[..., 0]), rho)
    a = a * tmask[:, None, :]
    S = jnn.softmax(eta, -1)
    angle = 2 * jnp.pi * (dt * jnp.arange(T))[..., None] * jnp.arange(1, N_WAVES + 1) / wander_period
    basis = jnp.concatenate([jnp.cos(angle), jnp.sin(angle)], -1) / jnp.sqrt(N_WAVES)
    gain = jnp.exp(wander_scale * jnp.einsum("rcj,rtj->rtc", waves[:, 0], basis))
    noise_r = noise | {"sigma_a": noise["sigma_a"] * noise_run[..., None, None]}
    mask = tmask[:, None, :, None] & cmask[:, None, None, :]

    if marginalise_count:
        lls = count_logliks(a, S, gain, Y, mask, noise_r, clip)
        log_prior = jnp.full((K + 1, 1), -jnp.log(K + 1.0))
        log_marg = jax.scipy.special.logsumexp(log_prior + lls, axis=0)
        numpyro.factor("Y_marginal", log_marg.sum())
        return log_marg

    mu = deterministic("mu", jnp.einsum("...kt,...kc->...tc", a * presence[..., None], S) * gain)
    seen = S * jnp.einsum("rkt,rtc->rkc", a, gain) / (a.sum(-1, keepdims=True) + 1e-30)
    a = deterministic("abundance", a * jnp.einsum("rkc,rtc->rkt", S, gain) * presence[..., None])
    S = deterministic("spectra", seen / (seen.sum(-1, keepdims=True) + 1e-30))
    with plate("runs", R, dim=-2):
        return sample(
            "Y",
            HurdleLogNormal(mu[..., None, :, :], noise_r, None if clip is None else clip[:, None]).mask(mask).to_event(2),
            obs=None if Y is None else Y[:, None],
        )


@app.function(hide_code=True)
def model_state(tr):
    """Extract expected intensities, abundances, spectra, presence, and detector distribution from a trace."""
    noise, clipped = (getattr(tr["Y"]["fn"].base_dist.base_dist, k) for k in ("noise", "clipped"))
    return {
        "mu": tr["mu"]["value"],
        "abundance": tr["abundance"]["value"],
        "spectra": tr["spectra"]["value"],
        "presence": tr["presence"]["value"],
        "detector": HurdleLogNormal(
            tr["mu"]["value"],
            noise | {"sigma_a": noise["sigma_a"][..., 0]},
            None if clipped is None else clipped[:, 0],
        ),
    }


@app.function(hide_code=True)
def analyte_information(mu, sig, noise):
    """Expected log-likelihood ratio (nats) per cell for adding analyte contribution `sig` to `mu`."""
    loc1, s1, lp1, lz1 = HurdleLogNormal(mu, noise)._parts()
    loc0, s0, lp0, lz0 = HurdleLogNormal(jnp.maximum(mu - sig, 0.0), noise)._parts()
    p1 = jnp.exp(lp1)
    kl_detect = p1 * (lp1 - lp0) + jnp.exp(lz1) * (lz1 - lz0)
    kl_value = jnp.log(s0 / s1) + (s1 ** 2 + (loc1 - loc0) ** 2) / (2 * s0 ** 2) - 0.5
    return kl_detect + p1 * kl_value


@app.function(hide_code=True)
def npe_targets(tr, design):
    """Compute observed chromatogram and supervised NPE targets for one simulated run trace."""
    tmask, cmask = design["tmask"][0], design["cmask"][0]
    st = model_state(tr)
    mu, a, S = st["mu"][0], st["abundance"][0], st["spectra"][0]
    noise = jax.tree.map(jnp.squeeze, st["detector"].noise)
    s_vis = (S * cmask).sum(-1)
    S_vis = S * cmask / (s_vis[:, None] + 1e-12)
    a_vis = a * s_vis[:, None]
    w_obs = tmask[:, None] & cmask[None]
    info = jax.lax.map(
        lambda k: (analyte_information(mu, a_vis[k][:, None] * S_vis[k], noise) * w_obs).sum(),
        jnp.arange(a_vis.shape[0]),
    )
    snr = jnp.sqrt(2.0 * jnp.maximum(info, 0.0))
    present = snr >= SNR_MIN
    base, total, idx = jnp.argmax(S_vis, -1), a_vis.sum(-1), jnp.arange(a_vis.shape[0])
    same = (base[:, None] == base[None, :]) & present[None, :] & present[:, None]
    bigger = (total[None, :] > total[:, None]) | ((total[None, :] == total[:, None]) & (idx[None] < idx[:, None]))
    slot = (same & bigger).sum(-1)
    valid = present & (slot < 2)
    grid = jnp.zeros((N_CELLS, 2)).at[base, jnp.minimum(slot, 1)].max(valid.astype(jnp.float32))
    return {
        "Y": tr["Y"]["value"][0, 0] * w_obs,
        "tmask": tmask,
        "cmask": cmask,
        "dt": design["dt"],
        "presence": grid,
        "cell": base,
        "slot": jnp.minimum(slot, 1),
        "valid": valid,
        "present": present,
        "rel": S_vis / (S_vis.max(-1, keepdims=True) + 1e-12),
        "abund": a_vis,
        "snr": snr,
    }


@app.function(hide_code=True)
def simulate_batch(
    key,
    n: int,
    draw_globals,
    peak_shapes,
    *,
    dt_range=(0.4, 2.2),
    mz_hi_range=(600, 1000),
    T: int = 256,
    min_valid: int = 96,
):
    """Simulate a batch of `n` clipped chromatograms and NPE targets from `ms_model`."""
    shapes_j = jnp.asarray(peak_shapes)
    cell_mz_j = jnp.asarray(CELL_MZ)

    def _one(k):
        k_design, k_glob, k_model, k_shape = jax.random.split(k, 4)
        kd1, kd2, kd3 = jax.random.split(k_design, 3)
        dt = jnp.exp(jax.random.uniform(kd1, minval=jnp.log(dt_range[0]), maxval=jnp.log(dt_range[1])))
        n_valid = jax.random.randint(kd2, (), min_valid, T + 1)
        mz_hi = jax.random.randint(kd3, (), mz_hi_range[0], mz_hi_range[1] + 1)
        design = {"dt": dt, "tmask": (jnp.arange(T) < n_valid)[None], "cmask": (cell_mz_j <= mz_hi)[None]}
        model = condition(ms_model, data=draw_globals(k_glob))
        out = npe_targets(trace(seed(model, k_model)).get_trace(n_runs=1, n_scans=T, **design), design)
        Y, clip = clip_cells(out["Y"], shapes_j[jax.random.randint(k_shape, (N_CELLS,), 0, len(shapes_j))])
        return out | {"Y": Y, "clip": clip}

    return jax.vmap(_one)(jax.random.split(key, n))


@app.class_definition(hide_code=True)
class LocalEncoder(nn.Module):
    """Dilated 2D convolutional encoder over (scan, m/z) chromatogram maps."""

    compute_dtype: Any = jnp.float32

    @nn.remat
    @nn.compact
    def __call__(self, Z, nz, clip):
        dt = self.compute_dtype
        x = nn.Conv(NPE_F, (5, 3), padding="SAME", dtype=dt)(jnp.stack([Z / 5.0, nz], -1))
        x = x + nn.Conv(NPE_F, (5, 3), padding="SAME", dtype=dt, kernel_init=nn.initializers.zeros, name="clipped")(clip[..., None])
        for d in (1, 2, 4, 8):
            h = nn.Conv(NPE_F, (5, 3), kernel_dilation=(d, 1), padding="SAME", dtype=dt)(jnn.gelu(x))
            x = x + nn.Conv(NPE_F, (1, 1), dtype=dt)(jnn.gelu(h))
        return x.astype(jnp.float32)


@app.class_definition(hide_code=True)
class Block(nn.Module):
    """Pair-biased multi-head self-attention Transformer block over m/z tokens."""

    @nn.remat
    @nn.compact
    def __call__(self, h, E, kmask):
        dh = NPE_D // NPE_HEADS
        x = nn.LayerNorm()(h)
        q, k, v = (nn.DenseGeneral((NPE_HEADS, dh))(x) for _ in range(3))
        logits = jnp.einsum("bqhd,bkhd->bhqk", q, k) / jnp.sqrt(dh) + jnp.moveaxis(nn.Dense(NPE_HEADS)(E), -1, 1)
        att = jnn.softmax(jnp.where(kmask[:, None, None, :], logits, -1e9), -1)
        h = h + nn.DenseGeneral(NPE_D, axis=(-2, -1))(jnp.einsum("bhqk,bkhd->bqhd", att, v))
        return h + nn.Dense(NPE_D)(jnn.gelu(nn.Dense(4 * NPE_D)(nn.LayerNorm()(h))))


@app.class_definition(hide_code=True)
class NPENet(nn.Module):
    """Factorised + trace-refined neural posterior estimator for online-MS chromatograms."""

    compute_dtype: Any = jnp.float32

    def setup(self):
        dt = self.compute_dtype
        zeros = nn.initializers.zeros
        self.local = LocalEncoder(compute_dtype=dt)
        self.pool_att = nn.Dense(1)
        self.tok = nn.Dense(NPE_D)
        self.rel_emb = nn.Embed(2 * REL_MAX + 3, 16)
        self.pair1, self.pair2 = nn.Dense(64, dtype=dt), nn.Dense(NPE_PAIR, dtype=dt)
        self.blocks = [Block() for _ in range(NPE_LAYERS)]
        self.ln_out = nn.LayerNorm()
        self.presence = nn.Dense(2)
        self.slot_emb = self.param("slot_emb", nn.initializers.normal(0.02), (2, NPE_D))
        self.q_proj = nn.Dense(NPE_D)
        self.mem_q, self.mem_k = nn.Dense(NPE_D), nn.Dense(NPE_D)
        self.rel_q, self.rel_k = nn.Dense(NPE_D), nn.Dense(NPE_D)
        self.slot_pair = nn.Dense(3)
        self.rel_scale_q = nn.Dense(1)
        self.forest_q, self.forest_k, self.forest_pair = nn.Dense(NPE_D), nn.Dense(NPE_D), nn.Dense(2)
        self.ab_in = nn.Dense(64)
        self.ab_convs = [nn.Conv(64, (5,), kernel_dilation=(d,), padding="SAME") for d in (1, 2, 4, 8)]
        self.ab_out = nn.Dense(3)
        self.ab_skew = nn.Dense(2, kernel_init=zeros)
        self.ab_tic = nn.Dense(64, use_bias=False, kernel_init=zeros)
        self.count_att, self.count_hidden, self.count_out = nn.Dense(1), nn.Dense(NPE_D), nn.Dense(K_SLOTS + 1)
        self.ev_in, self.ev_h, self.ev_q, self.ev_mid = nn.Dense(64), nn.Dense(64), nn.Dense(64), nn.Dense(64)
        self.ev_out = nn.Dense(5, kernel_init=zeros)

    def encode(self, inp):
        cell_mz = jnp.arange(MZ_LO, MZ_LO + N_CELLS, dtype=jnp.float32)
        mz_freq = 2 * jnp.pi / jnp.geomspace(2.0, 2000.0, 16)
        mz_emb = jnp.concatenate([jnp.sin(cell_mz[:, None] * mz_freq), jnp.cos(cell_mz[:, None] * mz_freq)], -1)
        rel_idx = jnp.clip(jnp.arange(N_CELLS)[None, :] - jnp.arange(N_CELLS)[:, None], -REL_MAX - 1, REL_MAX + 1) + REL_MAX + 1

        F = self.local(inp["Z"], inp["nz"], inp["clip"])
        tm = inp["tmask"][:, :, None, None]
        w = jnn.softmax(jnp.where(tm, self.pool_att(F), -1e9), axis=1)
        pooled = (w * F).sum(1)
        maxp = jnp.where(tm, F, -1e9).max(1)
        B, C = pooled.shape[0], pooled.shape[1]
        tok = jnp.concatenate(
            [
                pooled,
                maxp,
                inp["stats"],
                jnp.broadcast_to(mz_emb, (B, C, 32)),
                jnp.broadcast_to(inp["log_dt"][:, None, None], (B, C, 1)),
            ],
            -1,
        )
        h = self.tok(tok)
        rel = jnp.broadcast_to(self.rel_emb(rel_idx), (B, C, C, 16))
        E = self.pair2(jnn.gelu(self.pair1(jnp.concatenate([inp["pair"], rel], -1)))).astype(jnp.float32)
        for blk in self.blocks:
            h = blk(h, E, inp["cmask"])
        h = self.ln_out(h)
        presence = self.presence(h)
        km = inp["cmask"][..., None]
        a = jnn.softmax(jnp.where(km, self.count_att(h), -1e9), axis=1)
        g = jnp.concatenate(
            [
                (a * h).sum(1),
                (h * km).sum(1) / jnp.maximum(km.sum(1), 1.0),
                jnp.log1p((jnn.sigmoid(presence) * km).sum((1, 2)))[:, None],
            ],
            -1,
        )
        return {"F": F, "h": h, "E": E, "presence": presence, "count": self.count_out(jnn.gelu(self.count_hidden(g)))}

    def query(self, enc, cells, slots):
        return self.q_proj(jnn.gelu(enc["h"][jnp.arange(enc["h"].shape[0])[:, None], cells] + self.slot_emb[slots]))

    def decode(self, enc, inp, cells, slots):
        h, q = enc["h"], self.query(enc, cells, slots)
        Eq = enc["E"][jnp.arange(h.shape[0])[:, None], cells]
        pt, pf = self.slot_pair(Eq), self.forest_pair(Eq)
        dot = lambda fq, fk: jnp.einsum("bsd,bcd->bsc", fq(q), fk(h)) / jnp.sqrt(NPE_D)
        mem = dot(self.mem_q, self.mem_k) + pt[..., 0]
        alpha = jnn.softmax(jnp.where(inp["cmask"][:, None, :], mem, -1e9), -1)
        return {
            "mem": mem,
            "rel_loc": dot(self.rel_q, self.rel_k) + pt[..., 1],
            "rel_scale": jnn.softplus(pt[..., 2] + self.rel_scale_q(q)) + 0.05,
            "forest_loc": dot(self.forest_q, self.forest_k) + pf[..., 0] - 7.0,
            "forest_scale": jnn.softplus(pf[..., 1] + 1.5) + 0.05,
        } | self.abundance(q, enc, inp, alpha, cells)

    def abundance(self, q, enc, inp, alpha, cells):
        F = enc["F"]
        bidx = jnp.arange(F.shape[0])[:, None]
        pooled = jnp.einsum("bsc,btcf->bstf", alpha, F)
        Fa = F[bidx, :, cells]
        Za = inp["Z"][bidx, :, cells][..., None]
        Ca = inp["clip"][bidx, :, cells][..., None]
        T = F.shape[1]
        w = inp["tmask"].astype(jnp.float32)[:, :, None] * inp["cmask"][:, None, :]
        tic = (Y_MIN * jnp.expm1(inp["Z"]) * w).sum(-1)
        log_tic = jnp.broadcast_to((jnp.log1p(tic / Y_MIN) / 10.0)[:, None, :, None], Za.shape)
        any_clip = jnp.broadcast_to(inp["clip"].max(-1)[:, None, :, None], Za.shape)
        x = self.ab_in(jnp.concatenate([Fa, pooled, Za / 5.0, jnp.broadcast_to(q[:, :, None], q.shape[:2] + (T, NPE_D))], -1))
        x = x + self.ab_tic(jnp.concatenate([log_tic, any_clip, Ca], -1))
        Bs = x.shape[:2]
        x = x.reshape((-1,) + x.shape[2:])
        for conv in self.ab_convs:
            x = x + conv(jnn.gelu(x))
        x = jnn.gelu(x)
        out, skew = self.ab_out(x).reshape(Bs + (T, 3)), self.ab_skew(x).reshape(Bs + (T, 2))
        return {
            "ab_loc": LOG_A_MAX - jnn.softplus(LOG_A_MAX - out[..., 0]),
            "ab_scale": jnn.softplus(out[..., 1]) + 0.02,
            "ab_scale_up": 0.02 + 0.65 * jnn.sigmoid(skew[..., 0] - 1.0),
            "ab_knee": 4.0 * jnp.tanh(skew[..., 1] / 4.0),
            "ab_on": out[..., 2],
        }

    def refine(self, enc, out, cells, slots, ev):
        base = jnp.stack([out["mem"], out["rel_loc"], jnp.log(out["rel_scale"]), out["forest_loc"] / 5.0, jnp.log(out["forest_scale"])], -1)
        x = self.ev_in(jnp.concatenate([ev, base], -1)) + self.ev_h(enc["h"])[:, None] + self.ev_q(self.query(enc, cells, slots))[:, :, None]
        d = self.ev_out(jnn.gelu(self.ev_mid(jnn.gelu(x))))
        shrink = lambda v: jnp.exp(4.0 * jnp.tanh(v / 4.0))
        return out | {
            "mem": out["mem"] + d[..., 0],
            "rel_loc": out["rel_loc"] + d[..., 1],
            "rel_scale": jnp.maximum(out["rel_scale"] * shrink(d[..., 2]), 0.02),
            "forest_loc": out["forest_loc"] + d[..., 3],
            "forest_scale": jnp.maximum(out["forest_scale"] * shrink(d[..., 4]), 0.02),
        }


@app.function(hide_code=True)
def npe_inputs(Y, tmask, cmask, dt, clip=None):
    """Build encoder feature maps, cell statistics, and pairwise correlations for one chromatogram."""
    def _corr(X, w):
        mean = (X * w).sum(0) / jnp.maximum(w.sum(0), 1.0)
        Xc = (X - mean) * w
        Xn = Xc / jnp.sqrt((Xc ** 2).sum(0) + 1e-3)
        return Xn.T @ Xn

    tm = tmask[:, None].astype(jnp.float32)
    cm_ = cmask[None, :].astype(jnp.float32)
    Y = Y * tm * cm_
    Z = jnp.log1p(Y / Y_MIN)
    n_t = jnp.maximum(tm.sum(), 1.0)
    dmask = tm * jnp.concatenate([jnp.zeros((1, 1)), tm[:-1]], 0)
    dZ = (Z - jnp.concatenate([Z[:1], Z[:-1]], 0)) * dmask
    pair = jnp.stack([_corr(Z, tm), _corr(jnp.sqrt(Y / Y_MIN), tm), _corr(dZ, dmask)], -1)
    pair = pair * (cmask[:, None] & cmask[None, :])[..., None]
    nz = (Y > 0).astype(jnp.float32)
    zmax = jnp.where(tm > 0, Z, 0.0).max(0)
    zmean = Z.sum(0) / n_t
    zstd = jnp.sqrt(((Z - zmean) ** 2 * tm).sum(0) / n_t)
    stats = jnp.stack([zmean / 5, zstd / 3, zmax / 10, nz.sum(0) / n_t], -1) * cm_.T
    clip_arr = jnp.zeros_like(Y) if clip is None else clip.astype(jnp.float32) * tm * cm_
    return {"Z": Z, "nz": nz, "clip": clip_arr, "pair": pair, "stats": stats, "tmask": tmask, "cmask": cmask, "log_dt": jnp.log(dt)}


@app.function(hide_code=True)
def mean_abundance(out):
    """Posterior mean abundance per scan under the two-piece log-normal hurdle head."""
    lo, up, c = jnp.minimum(out["ab_scale"], 2.0), jnp.minimum(out["ab_scale_up"], 2.0), out["ab_knee"]
    cdf = jax.scipy.stats.norm.cdf
    level = jnp.exp(out["ab_loc"]) * (jnp.exp(0.5 * lo ** 2 - lo * c) * cdf(c - lo) + jnp.exp(0.5 * up ** 2 - up * c) * cdf(up - c))
    return jnn.sigmoid(out["ab_on"]) * level


@app.function(hide_code=True)
def mean_spectrum(out, cells, cmask):
    """Posterior mean spectrum of decoded anchors, normalised over observed m/z cells."""
    p = jnn.sigmoid(out["mem"])
    member = jnn.sigmoid(out["rel_loc"] / jnp.sqrt(1.0 + jnp.pi / 8 * out["rel_scale"] ** 2))
    m, s, lc = out["forest_loc"], out["forest_scale"], jnp.log(MEMBER_MIN)
    lnd = jax.scipy.special.log_ndtr
    forest = jnp.exp(jnp.clip(m + 0.5 * s ** 2 + lnd((lc - m - s ** 2) / s) - lnd((lc - m) / s), -30.0, lc))
    rel = jnp.where(jnn.one_hot(cells, N_CELLS) > 0, 1.0, p * member + (1 - p) * forest) * cmask[..., None, :]
    return rel / jnp.maximum(rel.sum(-1, keepdims=True), 1e-12)


@app.function(hide_code=True)
def sample_abundance(out, key):
    """Exact inverse-CDF draw of right-truncated two-piece log-normal hurdle abundance traces."""
    key, k_on = jax.random.split(key)
    z_max = out["ab_knee"] + (LOG_A_MAX - out["ab_loc"]) / out["ab_scale_up"]
    p_max = jax.scipy.special.ndtr(z_max)
    u = jax.random.uniform(key, out["ab_loc"].shape, minval=1e-6, maxval=1.0 - 1e-6)
    z = jax.scipy.special.ndtri(jnp.clip(u * p_max, 1e-6, 1.0 - 1e-6))
    e = z - out["ab_knee"]
    level = jnp.exp(jnp.minimum(out["ab_loc"] + jnp.where(e > 0, out["ab_scale_up"], out["ab_scale"]) * e, LOG_A_MAX))
    return level * jax.random.bernoulli(k_on, jnn.sigmoid(out["ab_on"]))


@app.function(hide_code=True)
def sample_spectrum(out, cells, cmask, key):
    """One draw of decoded anchor spectra from the member + truncated-normal forest posterior."""
    k1, k2, k3 = jax.random.split(key, 3)
    member = jax.random.bernoulli(k1, jnn.sigmoid(out["mem"]))
    rel = jnn.sigmoid(out["rel_loc"] + out["rel_scale"] * jax.random.normal(k2, out["mem"].shape))
    weak = jnp.exp(
        jnp.clip(
            dist.TruncatedNormal(out["forest_loc"], out["forest_scale"], high=jnp.log(MEMBER_MIN)).sample(k3),
            -30.0,
            jnp.log(MEMBER_MIN),
        )
    )
    S = jnp.where(jnn.one_hot(cells, N_CELLS) > 0, 1.0, jnp.where(member, rel, weak)) * cmask[..., None, :]
    return S / jnp.maximum(S.sum(-1, keepdims=True), 1e-12)


@app.function(hide_code=True)
def trace_features(inp, mu, A, cells):
    """Per-cell residual regression and detection features conditioning the spectrum refinement head."""
    tm = inp["tmask"].astype(jnp.float32)
    w = tm[:, :, None] * inp["cmask"][:, None, :]
    nz = inp["nz"] * w
    Yr = jnp.maximum(Y_MIN * jnp.expm1(inp["Z"]) - mu, 0.0) * w
    a = jnp.maximum(A, 0.0) * tm[:, None]
    proj = lambda u, v: jnp.einsum("bst,btc->bsc", u, v)
    at_anchor = lambda x: jnp.take_along_axis(x, cells[..., None], -1)
    ls = jnp.log(proj(a, Yr) / jnp.maximum((a ** 2).sum(-1), 1e-12)[..., None] + 1e-8)
    hi = a / jnp.maximum(a.max(-1, keepdims=True), 1e-12)
    lo = (1.0 - hi) * tm[:, None]
    n_det = proj(hi, nz)
    la = jnp.log(a + A_EPS) * tm[:, None]
    lr = (proj(hi, jnp.log(jnp.maximum(Yr, Y_MIN)) * nz) - proj(hi * la, nz)) / jnp.maximum(n_det, 1e-6)
    lr_rel = jnp.where(n_det > 0.5, (lr - at_anchor(lr)) / 5.0, -2.0)
    Zr = jnp.log1p(Yr / Y_MIN)
    n_t = jnp.maximum(tm.sum(-1), 1.0)[:, None, None]
    lac = (la - la.sum(-1, keepdims=True) / n_t) * tm[:, None]
    Zrc = (Zr - Zr.sum(1, keepdims=True) / n_t) * w
    rho = proj(lac, Zrc) / jnp.sqrt((lac ** 2).sum(-1)[..., None] * (Zrc ** 2).sum(1)[:, None] + 1e-6)
    det_hi = n_det / jnp.maximum(hi.sum(-1), 1e-6)[..., None]
    det_lo = proj(lo, nz) / jnp.maximum(lo.sum(-1), 1e-6)[..., None]
    ev = jnp.stack([(ls + 7.0) / 5.0, (ls - at_anchor(ls)) / 5.0, lr_rel, jnp.log1p(n_det) / 5.0, det_hi, det_lo, rho], -1)
    return jax.lax.stop_gradient(ev * inp["cmask"][:, None, :, None])


@app.function(hide_code=True)
def default_asset_path(filename: str) -> Path:
    """Resolve a bundled artifact in `results/` for both installed package and notebook checkouts."""
    candidates = []
    if "__file__" in globals():
        candidates.append(Path(__file__).resolve().parent / "results" / filename)
    try:
        candidates.append(Path(mo.notebook_dir()) / "results" / filename)
    except Exception:
        pass
    candidates.append(Path.cwd() / "results" / filename)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


@app.function(hide_code=True)
def save_weights(path, params, *, clip_level: float = CLIP_LEVEL, extra_meta: dict | None = None):
    """Save factorised NPENet weights and model constants to a portable, pickle-free `.npz` archive."""
    drop = ("ab_ev/", "explained_tok/", "explained_pair/", "to_come_emb/", "local/explained/")
    root = params["params"] if "params" in params else params
    flat = {
        "/".join(k): np.asarray(v, dtype=np.float32)
        for k, v in flatten_dict(root).items()
        if not "/".join(k).startswith(drop)
    }
    meta = {
        "meta/CLIP_LEVEL": np.float64(clip_level),
        "meta/Y_MIN": np.float64(Y_MIN),
        "meta/MZ_LO": np.int64(MZ_LO),
        "meta/MZ_HI": np.int64(MZ_HI),
        "meta/N_CELLS": np.int64(N_CELLS),
        "meta/INTENSITY_UNIT": np.float64(INTENSITY_UNIT),
        "meta/K_SLOTS": np.int64(K_SLOTS),
        "meta/A_EPS": np.float64(A_EPS),
        "meta/LOG_A_MAX": np.float64(LOG_A_MAX),
        "meta/MEMBER_MIN": np.float64(MEMBER_MIN),
        "meta/FOREST_MIN": np.float64(FOREST_MIN),
    }
    if extra_meta:
        meta |= {f"meta/{k}": np.asarray(v) for k, v in extra_meta.items()}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **flat, **meta)
    return path


@app.function(hide_code=True)
def load_weights(path=None):
    """Load factorised NPENet weights from `.npz` (default: bundled `npe_factorised.npz`) or legacy `.pkl`."""
    drop = ("ab_ev/", "explained_tok/", "explained_pair/", "to_come_emb/", "local/explained/")
    path = default_asset_path("npe_factorised.npz") if path is None else Path(path)
    if path.suffix == ".npz":
        params_flat, meta = {}, {}
        with np.load(path) as archive:
            for key in archive.files:
                if key.startswith("meta/"):
                    meta[key[5:]] = archive[key].item()
                elif not key.startswith(drop):
                    params_flat[tuple(key.split("/"))] = jnp.asarray(archive[key], dtype=jnp.float32)
        return {"params": unflatten_dict(params_flat)}, meta
    with open(path, "rb") as f:
        obj = pickle.load(f)
    raw = obj[0] if isinstance(obj, (tuple, list)) else obj
    root = raw["params"] if "params" in raw else raw
    kept = {
        k: jnp.asarray(v, dtype=jnp.float32)
        for k, v in flatten_dict(root).items()
        if not "/".join(k).startswith(drop)
    }
    meta = {
        "CLIP_LEVEL": CLIP_LEVEL,
        "Y_MIN": Y_MIN,
        "MZ_LO": MZ_LO,
        "MZ_HI": MZ_HI,
        "N_CELLS": N_CELLS,
        "INTENSITY_UNIT": INTENSITY_UNIT,
        "K_SLOTS": K_SLOTS,
        "A_EPS": A_EPS,
        "LOG_A_MAX": LOG_A_MAX,
        "MEMBER_MIN": MEMBER_MIN,
        "FOREST_MIN": FOREST_MIN,
    }
    return {"params": unflatten_dict(kept)}, meta


@app.function(hide_code=True)
def save_svi(path, params, losses, names, globals_fit=None):
    """Save calibrated SVI guide parameters, loss trace, and median globals to a portable `.npz` archive."""
    payload = {f"param/{k}": np.asarray(v, dtype=np.float32) for k, v in params.items()}
    if globals_fit:
        payload |= {f"global/{k}": np.asarray(v, dtype=np.float32) for k, v in globals_fit.items()}
    payload["meta/losses"] = np.asarray(losses, dtype=np.float32)
    payload["meta/names"] = np.asarray(tuple(names), dtype=str)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **payload)
    return path


@app.function(hide_code=True)
def load_svi(path=None):
    """Load calibrated SVI parameters and median globals from `.npz` (default: bundled `svi_train.npz`) or `.pkl`."""
    path = default_asset_path("svi_train.npz") if path is None else Path(path)
    if path.suffix == ".npz":
        params, globals_fit = {}, {}
        with np.load(path) as archive:
            for key in archive.files:
                if key.startswith("param/"):
                    params[key[6:]] = jnp.asarray(archive[key], dtype=jnp.float32)
                elif key.startswith("global/"):
                    globals_fit[key[7:]] = jnp.asarray(archive[key], dtype=jnp.float32)
            losses = np.asarray(archive["meta/losses"], dtype=np.float32)
            names = tuple(str(x) for x in archive["meta/names"])
        return {"params": params, "losses": losses, "names": names, "globals_fit": globals_fit}
    with open(path, "rb") as f:
        saved = pickle.load(f)
    return {
        "params": {k: jnp.asarray(v, dtype=jnp.float32) for k, v in saved["params"].items()},
        "losses": np.asarray(saved["losses"], dtype=np.float32),
        "names": tuple(saved["names"]),
        "globals_fit": {},
    }


@app.function(hide_code=True)
def factorised_posterior(params, Y, tmask, cmask, dt, clip=None, *, max_slots: int = 32, compute_dtype=jnp.float32):
    """Run one forward pass of factorised + trace-refined NPENet on a single chromatogram."""
    cache_key = ("posterior", int(max_slots), compute_dtype)
    fn = JIT_CACHE.get(cache_key)
    if fn is None:
        net = NPENet(compute_dtype=compute_dtype)

        @jax.jit
        def fn(p, y, tm, cm, d, cl):
            inp = jax.tree.map(lambda a: a[None], npe_inputs(y, tm, cm, d, cl))
            enc = net.apply(p, inp, method=NPENet.encode)
            prob = jnn.sigmoid(enc["presence"][0]) * cm[:, None]
            top = jnp.argsort(-prob.reshape(-1))[:max_slots]
            cells, slots = top // 2, top % 2
            out0 = net.apply(p, enc, inp, cells[None], slots[None], method=NPENet.decode)
            ev_s = trace_features(inp, jnp.zeros((1,) + y.shape, y.dtype), mean_abundance(out0), cells[None])
            out1 = net.apply(p, enc, out0, cells[None], slots[None], ev_s, method=NPENet.refine)
            out = jax.tree.map(lambda a: a[0], out1)
            return {
                "count_probs": jnn.softmax(enc["count"][0]),
                "prob_grid": prob,
                "cells": cells,
                "p": prob[cells, slots],
                "spectrum": mean_spectrum(out, cells, cm),
                "mean_ab": mean_abundance(out),
                "q": out,
            }

        JIT_CACHE[cache_key] = fn

    clip_arr = jnp.zeros(jnp.shape(Y), bool) if clip is None else jnp.asarray(clip, bool)
    return fn(
        params, jnp.asarray(Y, jnp.float32), jnp.asarray(tmask, bool), jnp.asarray(cmask, bool), jnp.float32(dt), clip_arr
    )


@app.function(hide_code=True)
def anchor_clusters(post, merge_cos: float = 0.95):
    """Merge duplicate anchors whose spectra and log-abundance traces coincide above `merge_cos`."""
    p = np.asarray(post["p"])
    S = np.asarray(post["spectrum"])
    A = np.log1p(np.asarray(post["mean_ab"] if "mean_ab" in post else mean_abundance(post["q"])))
    norm = np.linalg.norm(S, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cc = np.nan_to_num(np.corrcoef(A), nan=0.0)
    same = (S @ S.T / (norm[:, None] * norm[None] + 1e-12) > merge_cos) & (cc > merge_cos)
    cluster = -np.ones(len(p), int)
    for i in np.argsort(-p):
        if cluster[i] < 0:
            cluster[np.flatnonzero(same[i] & (cluster < 0))] = i
    heads = np.unique(cluster)
    return heads, np.array([min(1.0 - 1e-6, float(p[cluster == c].sum())) for c in heads])


@app.function(hide_code=True)
def count_pmf(cp, unresolved: float):
    """Poisson-binomial + Poisson(unresolved) distribution over analyte counts 0..K_SLOTS."""
    k = np.arange(K_SLOTS + 1, dtype=np.float64)
    if unresolved > 0:
        f = np.exp(
            -unresolved
            + k * math.log(max(unresolved, 1e-30))
            - np.array([math.lgamma(i + 1) for i in range(K_SLOTS + 1)])
        )
    else:
        f = np.eye(1, K_SLOTS + 1)[0]
    for qi in cp:
        f = f * (1.0 - qi) + np.r_[0.0, f[:-1]] * qi
    return f


@app.function(hide_code=True)
def factorised_draws(
    params,
    Y,
    tmask,
    cmask,
    dt,
    clip=None,
    *,
    n_draws: int = 100,
    seed_value: int = 0,
    max_slots: int = 32,
    compute_dtype=jnp.float32,
):
    """Draw `n_draws` posterior samples `(count, cells, mz, A, S, unlocalised)` from factorised NPENet."""
    sample_batch = JIT_CACHE.get("sample_batch")
    if sample_batch is None:
        @jax.jit
        def sample_batch(q, cells, cm, keys):
            def _one(k):
                k_a, k_s = jax.random.split(k)
                return sample_abundance(q, k_a), sample_spectrum(q, cells, cm, k_s)

            return jax.vmap(_one)(keys)

        JIT_CACHE["sample_batch"] = sample_batch

    cm_j = jnp.asarray(cmask, bool)
    post = factorised_posterior(params, Y, tmask, cm_j, dt, clip, max_slots=max_slots, compute_dtype=compute_dtype)
    heads, cp = anchor_clusters(post)
    heads_j = jnp.asarray(heads)
    q_heads = jax.tree.map(lambda v: v[heads_j], post["q"])
    cells_heads = post["cells"][heads_j]
    key = jax.random.PRNGKey(seed_value)
    A_all, S_all = sample_batch(q_heads, cells_heads, cm_j, jax.random.split(key, n_draws))
    count_probs, prob_sum, p_sum, cells_h, A_all, S_all = jax.device_get(
        (post["count_probs"], post["prob_grid"].sum(), post["p"].sum(), cells_heads, A_all, S_all)
    )
    unresolved = max(0.0, float(prob_sum - p_sum))
    count_probs = np.asarray(count_probs, dtype=np.float64)
    count_probs = count_probs / count_probs.sum()
    rng = np.random.default_rng(seed_value)

    def _choose(n):
        chosen = []
        for j in range(len(cp)):
            here, rest = count_pmf(cp[j:], unresolved), count_pmf(cp[j + 1 :], unresolved)
            if n > 0 and rng.uniform() * here[n] < cp[j] * rest[n - 1]:
                chosen.append(j)
                n -= 1
        return chosen, n

    draws = []
    for d, cnt in enumerate(rng.choice(K_SLOTS + 1, size=n_draws, p=count_probs)):
        chosen, left = _choose(int(cnt))
        idx = np.asarray(chosen, int)
        Ad, Sd, cd = A_all[d][idx], S_all[d][idx], cells_h[idx]
        if len(idx):
            order = np.argsort(-Ad.sum(1))
            Ad, Sd, cd = Ad[order], Sd[order], cd[order]
        draws.append({"count": int(cnt), "cells": cd, "mz": CELL_MZ[cd], "A": Ad, "S": Sd, "unlocalised": int(left)})
    return draws, count_probs


@app.function(hide_code=True)
def summarise_analytes(draws, min_share: float = 0.2):
    """Group posterior draws by base-peak m/z for analytes appearing in >= `min_share` of draws."""
    out = []
    for m in np.unique(np.concatenate([d["mz"] for d in draws] + [np.zeros(0, int)])):
        hits = [(d["A"][k[0]], d["S"][k[0]]) for d in draws for k in [np.flatnonzero(d["mz"] == m)] if len(k)]
        if len(hits) >= min_share * len(draws):
            A, S = (np.stack(x) for x in zip(*hits))
            out.append({
                "mz": int(m),
                "share": len(hits) / len(draws),
                "abundance": np.quantile(A, [0.05, 0.5, 0.95], axis=0),
                "spectrum": S.mean(0),
            })
    return sorted(out, key=lambda a: -a["abundance"][1].sum())


@app.function(hide_code=True)
def deconvolve(
    source,
    weights=None,
    *,
    n_draws: int = 100,
    seed_value: int = 0,
    min_share: float = 0.2,
    window=None,
    compute_dtype=jnp.float32,
):
    """High-level one-call deconvolution: pass a `.datx` path, `(masses, times, intensities)`,
    or pre-binned dict plus optional weights (path, loaded params dict, or None for bundled weights)."""
    params, meta = load_weights(weights) if weights is None or isinstance(weights, (str, Path)) else (weights, {})
    clip_level = float(meta.get("CLIP_LEVEL", CLIP_LEVEL))
    binned = source if isinstance(source, dict) and "Y" in source else bin_datx(source, clip_level=clip_level)
    t = binned["t"]
    sel = np.ones(len(t), bool) if window is None else (t >= window[0]) & (t < window[1])
    t0 = time.perf_counter()
    draws, count_probs = factorised_draws(
        params,
        binned["Y"][sel] * binned["cell_mask"],
        np.ones(int(sel.sum()), bool),
        binned["cell_mask"],
        float(binned["dt"]),
        binned["clip"][sel],
        n_draws=n_draws,
        seed_value=seed_value,
        compute_dtype=compute_dtype,
    )
    return {
        "binned": binned | {"t": t[sel], "Y": binned["Y"][sel], "clip": binned["clip"][sel]},
        "count_probs": count_probs,
        "draws": draws,
        "analytes": summarise_analytes(draws, min_share=min_share),
        "elapsed_s": time.perf_counter() - t0,
    }


@app.function(hide_code=True)
def latents_from_traces(A, S, dt, globals_, n_valid=None, K: int = K_SLOTS):
    """Invert wash-out and map `(A, S)` traces to initial run-level latents of `ms_model`."""
    A, S = np.asarray(A, np.float64), np.asarray(S, np.float64)
    tau = float(np.exp(float(globals_["decay_loc"])))
    nv = A.shape[1] if n_valid is None else n_valid
    idx = np.minimum(np.arange(K), len(A) - 1)
    A, S = A[idx], S[idx]
    rho = np.exp(-dt / tau)
    level = np.maximum(
        (A - rho * np.concatenate([A[:, :1], A[:, :-1]], 1)) / (1 - rho),
        1e-4 * A.max(1, keepdims=True) + 1e-6,
    )
    level = np.stack([np.convolve(np.pad(l, 2, mode="edge"), np.ones(5) / 5, mode="valid") for l in level[:, :nv]])
    high = level > 0.02 * level.max(1, keepdims=True)
    amp = np.maximum(2 * np.array([np.median(l[h]) if np.any(h) else 1.0 for l, h in zip(level, high)]), 1.05 * level.max(1))
    switch = np.where(high, np.log(np.clip(level / np.maximum(amp[:, None] - level, 1e-9), 1e-9, 1e9)), OFF[0])
    duty = np.clip(high.mean(1), 0.03, 0.97)
    hold = dt * high.sum(1) / np.maximum((high[:, 1:] & ~high[:, :-1]).sum(1) + high[:, 0], 1)
    creep = np.maximum(1.4826 * np.median(np.abs(np.diff(switch, axis=1)), 1), 0.01) / np.sqrt(dt)
    switch = np.concatenate([switch, np.repeat(switch[:, -1:], A.shape[1] - nv, 1)], 1)
    f = lambda x: jnp.asarray(x, jnp.float32)[None]
    return {
        "spectrum_logits": f(np.log(S / np.maximum(S.sum(1, keepdims=True), 1e-12) + 1e-6)),
        "amp": f(np.clip(amp, 1.0, AMP_CAP * 0.99)),
        "duty": f(duty),
        "hold": f(np.maximum(hold, dt)),
        "creep": f(creep),
        "switch": f(switch),
        "decay": f(np.full(K, tau)),
        "envelope": jnp.zeros((1, K, N_MZ_BINS)),
        "spread": f(np.full(K, float(globals_["spec_scale"]))),
        "noise_run": jnp.ones((1, 1)),
        "wander": jnp.zeros((1, 1, N_CELLS, 2 * N_WAVES)),
    }


@app.function(hide_code=True)
def nmf_init(batch, key, K: int = K_SLOTS):
    """Initialise run-level latents for a stacked batch of runs via per-run KL-NMF."""
    @partial(jax.jit, static_argnames=("k", "iters"))
    def _nmf_kl(V, k_rng, k, iters=600):
        k1, k2 = jax.random.split(k_rng)
        scale = jnp.sqrt(V.mean() / k)
        W = scale * (0.5 + jax.random.uniform(k1, (V.shape[0], k)))
        H = scale * (0.5 + jax.random.uniform(k2, (k, V.shape[1])))

        def body(_, wh):
            W_, H_ = wh
            H_ = H_ * (W_.T @ (V / (W_ @ H_ + 1e-9))) / (W_.sum(0)[:, None] + 1e-9)
            W_ = W_ * ((V / (W_ @ H_ + 1e-9)) @ H_.T) / (H_.sum(1)[None, :] + 1e-9)
            return W_, H_

        return jax.lax.fori_loop(0, iters, body, (W, H))

    R, T, _ = batch["Y"].shape
    parts = []
    for i in range(R):
        nt = int(batch["tmask"][i].sum())
        W, H = map(np.asarray, _nmf_kl(batch["Y"][i, :nt], jax.random.fold_in(key, i), K))
        order = np.argsort(-(W * H.sum(1)).sum(0))
        A = np.zeros((K, T))
        A[:, :nt] = (W * H.sum(1)).T[order]
        parts.append(latents_from_traces(A, H[order], float(batch["dt"][i]), GLOBAL_INIT_VALUES, nt, K))
    return {k: jnp.concatenate([p[k] for p in parts]) for k in parts[0]}


@app.function(hide_code=True)
def fit_svi(
    runs_dict,
    names,
    save_path=None,
    *,
    steps: int = 25000,
    seed_value: int = 0,
    fixed=None,
    lr: float = 5e-3,
    warm: int = 5000,
):
    """Calibrate `ms_model` on `names` from `runs_dict` with exact count marginalisation.
    Loads cached params from `save_path` (`.npz` or legacy `.pkl`) if present."""
    T = max(runs_dict[n]["Y"].shape[0] for n in names)
    Y = np.zeros((len(names), T, N_CELLS), np.float32)
    tmask, clip = np.zeros((len(names), T), bool), np.zeros((len(names), T, N_CELLS), bool)
    for i, n in enumerate(names):
        y = runs_dict[n]["Y"] * runs_dict[n]["cell_mask"][None]
        Y[i, : y.shape[0]] = y
        tmask[i, : y.shape[0]] = True
        clip[i, : y.shape[0]] = runs_dict[n]["clip"]
    batch = {
        "names": tuple(names),
        "Y": jnp.asarray(Y),
        "tmask": jnp.asarray(tmask),
        "clip": jnp.asarray(clip),
        "cmask": jnp.asarray(np.stack([runs_dict[n]["cell_mask"] for n in names])),
        "dt": jnp.asarray([runs_dict[n]["dt"] for n in names], jnp.float32),
    }
    args = {k: batch[k] for k in ("Y", "tmask", "cmask", "dt", "clip")}
    obs = batch["tmask"][:, :, None] & batch["cmask"][:, None, :]
    model = ms_model if fixed is None else condition(ms_model, data=fixed)
    marg_model = partial(model, marginalise_count=True)
    global_init = {k: jnp.asarray(v, jnp.float32) for k, v in GLOBAL_INIT_VALUES.items()}
    init = {
        k: v
        for k, v in (nmf_init(batch, jax.random.PRNGKey(seed_value)) | global_init).items()
        if fixed is None or k not in fixed
    }
    guide = AutoNormal(block(model, hide=["count"]), init_loc_fn=init_to_value(values=init), init_scale=0.01)
    sched = optax.warmup_cosine_decay_schedule(1e-4, lr, 500, steps, lr / 50)
    opt = numpyro.optim.optax_to_numpyro(optax.apply_if_finite(optax.chain(optax.clip_by_global_norm(1e3), optax.adam(sched)), 50))
    key = jax.random.PRNGKey(seed_value + 1)
    draw_count = lambda k: jax.random.randint(k, (len(names), 1), 0, K_SLOTS + 1)
    svi = SVI(marg_model, guide, opt, Trace_ELBO())
    svi_warm = SVI(lambda count, **kw: condition(model, data={"count": count})(**kw), lambda count, **kw: guide(**kw), opt, Trace_ELBO())
    state = svi.init(key, **args)
    svi_warm.init(key, draw_count(key), **args)

    path = Path(save_path) if save_path is not None else None
    loaded = False
    if path is not None and path.exists():
        saved = load_svi(path)
        params, losses = saved["params"], saved["losses"]
        loaded = True
    else:
        steps_of = lambda update: jax.jit(lambda s, i0: jax.lax.scan(update, s, i0 + jnp.arange(500)))
        warm_block = steps_of(lambda s, i: svi_warm.update(s, draw_count(jax.random.fold_in(key, i)), **args))
        exact_block = steps_of(lambda s, i: svi.update(s, **args))
        losses = []
        for i0 in range(0, steps, 500):
            state, l = (warm_block if i0 < warm else exact_block)(state, i0)
            losses.append(l)
        params = jax.device_get(svi.get_params(state))
        losses = np.concatenate(jax.device_get(losses)) / float(obs.sum())

    median = {k: v for k, v in guide.median(params).items() if guide.prototype_trace[k]["type"] == "sample"}
    if not loaded and path is not None:
        proto = trace(seed(ms_model, 0)).get_trace(Y=jnp.zeros((1, 1, N_CELLS)), dt=1.0)
        gsites = {n for n, s in proto.items() if s["type"] == "sample" and not s["is_observed"] and all(f.name != "runs" for f in s["cond_indep_stack"])}
        gfit = {k: median[k] for k in median if k in gsites}
        if path.suffix == ".npz":
            save_svi(path, params, losses, names, globals_fit=gfit)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "wb") as f:
                pickle.dump({"params": params, "losses": losses, "names": tuple(names)}, f)

    return {"names": tuple(names), "batch": batch, "args": args, "model": model, "guide": guide, "params": params, "losses": losses, "median": median}


@app.function(hide_code=True)
def npe_loss(
    params,
    key,
    draw_globals,
    peak_shapes,
    *,
    batch_size: int = 8,
    T: int = 256,
    min_valid: int = 48,
    dt_range=(0.4, 2.2),
    mz_hi_range=(600, 1000),
    compute_dtype=jnp.bfloat16,
):
    """Exact proper scoring rule (-log q) for the factorised + trace-refined NPENet."""
    net = NPENet(compute_dtype=compute_dtype)
    sims = simulate_batch(key, batch_size, draw_globals, peak_shapes, dt_range=dt_range, mz_hi_range=mz_hi_range, T=T, min_valid=min_valid)
    inp = jax.vmap(npe_inputs)(sims["Y"], sims["tmask"], sims["cmask"], sims["dt"], sims["clip"])
    enc = net.apply(params, inp, method=NPENet.encode)
    out0 = net.apply(params, enc, inp, sims["cell"], sims["slot"], method=NPENet.decode)
    ev_s = trace_features(inp, jnp.zeros_like(sims["Y"]), jax.lax.stop_gradient(mean_abundance(out0)), sims["cell"])
    out1 = net.apply(params, enc, out0, sims["cell"], sims["slot"], ev_s, method=NPENet.refine)

    # Abundance log q (hurdle + right-truncated two-piece log-normal)
    abund, tmask = sims["abund"], sims["tmask"]
    on = abund >= Y_MIN
    la = jnp.minimum(jnp.log(jnp.maximum(abund, Y_MIN)), LOG_A_MAX - 1e-4)
    x = la - out1["ab_loc"]
    scale = jnp.where(x > 0, out1["ab_scale_up"], out1["ab_scale"])
    z = jnp.where(on, out1["ab_knee"] + x / scale, 0.0)
    z_max = out1["ab_knee"] + (LOG_A_MAX - out1["ab_loc"]) / out1["ab_scale_up"]
    lp_ab = -jnp.log(scale) - 0.5 * jnp.log(2 * jnp.pi) - 0.5 * z ** 2 - jax.scipy.special.log_ndtr(z_max)
    lp_ab = jnp.where(on, jnn.log_sigmoid(out1["ab_on"]) + lp_ab, jnn.log_sigmoid(-out1["ab_on"]))
    ab_nll = -(lp_ab * tmask[:, None]).sum(-1)

    # Left-censored weak-ion forest log q
    l_hi, l_lo, lnd = jnp.log(MEMBER_MIN), jnp.log(FOREST_MIN), jax.scipy.special.log_ndtr
    loc_f, sc_f = out1["forest_loc"], out1["forest_scale"]
    log_Z = lnd((l_hi - loc_f) / sc_f)
    zf = (jnp.log(jnp.clip(sims["rel"], FOREST_MIN, MEMBER_MIN)) - loc_f) / sc_f
    lp_forest = jnp.where(
        sims["rel"] >= FOREST_MIN,
        -0.5 * zf ** 2 - jnp.log(sc_f) - 0.5 * jnp.log(2 * jnp.pi) - log_Z,
        lnd((l_lo - loc_f) / sc_f) - log_Z,
    )

    cm_ = sims["cmask"].astype(jnp.float32)[:, None] * (1.0 - jnn.one_hot(sims["cell"], N_CELLS))
    n_c = jnp.maximum(sims["cmask"].sum(-1), 1.0)[:, None]
    n_t = jnp.maximum(tmask.sum(-1), 1.0)[:, None]
    member = (sims["rel"] >= MEMBER_MIN) * cm_
    z_rel = jax.scipy.special.logit(jnp.clip(sims["rel"], 1e-4, 1 - 1e-4))
    near = ((sims["rel"] >= 0.5) & sims["present"][..., None]).any(1) & (sims["presence"].sum(-1) == 0)
    w_pres = sims["cmask"] * (1.0 - near)
    w_val = sims["valid"].astype(jnp.float32)

    terms = {
        "count": optax.softmax_cross_entropy_with_integer_labels(enc["count"], sims["present"].sum(-1)).mean(),
        "presence": ((optax.sigmoid_binary_cross_entropy(enc["presence"], sims["presence"]) * w_pres[..., None]).sum((1, 2))).mean(),
        "membership": (((optax.sigmoid_binary_cross_entropy(out1["mem"], member) * cm_).sum(-1) / n_c) * w_val).sum(-1).mean(),
        "rel": (((-dist.Normal(out1["rel_loc"], out1["rel_scale"]).log_prob(z_rel) * member).sum(-1) / 50.0) * w_val).sum(-1).mean(),
        "forest": (((-lp_forest * (cm_ - member)).sum(-1) / n_c) * w_val).sum(-1).mean(),
        "abundance": ((ab_nll / n_t) * w_val).sum(-1).mean(),
    }
    return sum(NPE_LOSS_WEIGHTS[k] * v for k, v in terms.items()), terms


@app.function(hide_code=True)
def train_npe(
    steps: int,
    save_path,
    draw_globals,
    peak_shapes,
    *,
    seed_value: int = 0,
    peak_lr: float = 5e-4,
    ckpt_every: int = 2000,
    log_every: int = 100,
    init=None,
    lengths=((256, 8, 48, 2),),
    dt_range=(0.4, 2.2),
    mz_hi_range=(600, 1000),
    compute_dtype=jnp.bfloat16,
    verbose: bool = False,
):
    """Train factorised + trace-refined NPENet on fresh simulations; saves portable `.npz` weights."""
    path = Path(save_path)
    if path.exists():
        params, _ = load_weights(path)
        return params, []

    key = jax.random.PRNGKey(seed_value)
    net = NPENet(compute_dtype=compute_dtype)
    sims0 = simulate_batch(key, 2, draw_globals, peak_shapes, dt_range=dt_range, mz_hi_range=mz_hi_range, T=lengths[0][0], min_valid=48)
    inp0 = jax.vmap(npe_inputs)(sims0["Y"], sims0["tmask"], sims0["cmask"], sims0["dt"], sims0["clip"])

    def _init_all(m):
        enc = m.encode(inp0)
        out0 = m.decode(enc, inp0, sims0["cell"], sims0["slot"])
        ev_s = trace_features(inp0, jnp.zeros_like(sims0["Y"]), mean_abundance(out0), sims0["cell"])
        return m.refine(enc, out0, sims0["cell"], sims0["slot"], ev_s)

    params = net.init(jax.random.fold_in(key, 1), method=_init_all)
    if init is not None:
        old = flatten_dict(init)
        fits = lambda o, v: o.ndim == v.ndim and all(a <= b for a, b in zip(o.shape, v.shape))
        corner = lambda o, v: v.at[tuple(slice(n) for n in o.shape)].set(o) if fits(o, v) else v
        params = unflatten_dict({k: corner(jnp.asarray(old[k]), v) if k in old else v for k, v in flatten_dict(params).items()})

    sched = optax.warmup_cosine_decay_schedule(1e-5, peak_lr, min(1000, max(steps // 10, 1)), steps, 1e-5)
    opt = optax.apply_if_finite(optax.chain(optax.clip_by_global_norm(2.0), optax.adamw(sched, weight_decay=1e-4)), 20)
    ost, start, hist = opt.init(params), 0, []
    ckpt = Path(str(path) + ".ckpt")
    if ckpt.exists():
        with open(ckpt, "rb") as f:
            params, ost, start, hist = pickle.load(f)

    @partial(jax.jit, static_argnums=(3,))
    def step(p, o, k, shape):
        T_, n_, mv_, m_ = shape
        grad_one = lambda kk: jax.grad(npe_loss, has_aux=True)(
            p, kk, draw_globals, peak_shapes, batch_size=n_ // m_, T=T_, min_valid=mv_,
            dt_range=dt_range, mz_hi_range=mz_hi_range, compute_dtype=compute_dtype,
        )
        keys = jax.random.split(k, m_)
        (g, aux), _ = jax.lax.scan(lambda c, kk: (jax.tree.map(jnp.add, c, grad_one(kk)), None), grad_one(keys[0]), keys[1:])
        g, aux = jax.tree.map(lambda x: x / m_, (g, aux))
        u, o = opt.update(g, o, p)
        return optax.apply_updates(p, u), o, aux

    buf, t0 = [], time.perf_counter()
    for i in range(start, steps):
        params, ost, aux = step(params, ost, jax.random.fold_in(key, 10_000 + i), lengths[i % len(lengths)])
        buf.append(aux)
        if (i + 1) % log_every == 0:
            row = {k: float(np.mean([b[k] for b in buf])) for k in buf[0]} | {"step": i + 1, "skipped": int(ost.total_notfinite)}
            hist.append(row)
            buf = []
            if verbose and (i + 1) % 500 == 0:
                el = (time.perf_counter() - t0) / 60.0
                print(
                    f"  [{path.stem}] step {i+1:5d}/{steps} ({el:5.1f}m) | "
                    + ", ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items() if k != "step"),
                    flush=True,
                )
        if (i + 1) % ckpt_every == 0 or i + 1 == steps:
            with open(ckpt, "wb") as f:
                pickle.dump(jax.device_get((params, ost, i + 1, hist)), f)
    params_host = jax.device_get(params)
    if path.suffix == ".npz":
        save_weights(path, params_host)
    else:
        with open(path, "wb") as f:
            pickle.dump((params_host, hist), f)
    return params_host, hist


@app.function(hide_code=True)
def refine_draw(run, draw, globals_fit, *, steps: int = DEFAULT_SVI_STEPS, lr: float = 0.03):
    """Refine one posterior draw's continuous latents under `ms_model` for `steps` SVI iterations
    (keeping the network's analyte count and identities fixed; NaN-safe via clipped Adam)."""
    if not len(draw["A"]):
        return draw
    steps = max(1, int(steps))
    nt = run["Y"].shape[0]
    n_on = len(draw["A"])
    args = dict(
        Y=jnp.asarray(run["Y"] * run["cell_mask"][None])[None],
        tmask=jnp.ones((1, nt), bool),
        cmask=jnp.asarray(run["cell_mask"])[None],
        dt=jnp.asarray([run["dt"]], jnp.float32),
        clip=jnp.asarray(run["clip"])[None],
    )
    model = condition(ms_model, data=globals_fit | {"count": jnp.full((1, 1), n_on)})
    guide = AutoNormal(model, init_scale=0.01)
    sched = optax.cosine_decay_schedule(lr, steps, alpha=0.1)
    opt = numpyro.optim.optax_to_numpyro(optax.apply_if_finite(optax.chain(optax.clip_by_global_norm(1e3), optax.adam(sched)), 20))
    svi = SVI(model, guide, opt, Trace_ELBO())
    state0 = svi.init(jax.random.PRNGKey(0), **args)
    init = latents_from_traces(draw["A"], draw["S"], float(run["dt"]), globals_fit)
    loc = unconstrain_fn(model, (), args, init)
    raw = svi.optim.get_params(state0.optim_state) | {f"{k}_auto_loc": v for k, v in loc.items()}
    state = SVIState(svi.optim.init(raw), state0.mutable_state, state0.rng_key)

    run_steps = jax.jit(lambda s, n: jax.lax.fori_loop(0, n, lambda _, s_: svi.update(s_, **args)[0], s))
    final_state = run_steps(state, steps)

    @jax.jit
    def _extract(s):
        st = model_state(trace(substitute(model, data=guide.median(svi.get_params(s)))).get_trace(**args))
        return st["mu"][0], st["abundance"][0, :n_on, :nt], st["spectra"][0, :n_on]

    mu, A_ref, S_ref = jax.device_get(_extract(final_state))
    cm_ = run["cell_mask"]
    s_vis = (S_ref * cm_).sum(-1)
    S_vis = S_ref * cm_ / (s_vis[:, None] + 1e-12)
    A_vis = A_ref * s_vis[:, None]
    o = np.argsort(-A_vis.sum(1))
    mz_ref = CELL_MZ[np.argmax(S_vis[o], -1)]
    noise = {k[len("noise_") :]: globals_fit[k] for k in globals_fit if k.startswith("noise_")}
    ll_fn = lambda m_: float(
        HurdleLogNormal(jnp.asarray(m_)[:nt][:, cm_], noise, jnp.asarray(run["clip"])[:nt][:, cm_])
        .log_prob(jnp.asarray(run["Y"])[:nt][:, cm_])
        .mean()
    )
    raw_ll = ll_fn(draw["A"].T @ draw["S"])
    return draw | {
        "A": A_vis[o],
        "S": S_vis[o],
        "mz": mz_ref,
        "mu": mu,
        "loglik": ll_fn(mu),
        "rigid_loglik": ll_fn(A_vis.T @ S_vis),
        "raw_loglik": raw_ll,
        "refined_steps": steps,
    }


@app.cell(hide_code=True)
def intro():
    mo.md(r"""
    # Online-MS Generative Model & Amortised Deconvolution (`model.py`)

    Single source of truth for the calibrated Advion APCI+ hierarchical generative model (`ms_model`) and the
    **factorised + trace-refined NPE** (`NPENet`), usable **both as an interactive notebook and as an importable Python library** (`ms-modelling`).

    ### Library usage (zero notebook side effects on import)
    ```python
    from ms_modelling import deconvolve, load_svi, refine_draw  # or `from model import ...`

    res = deconvolve("data/ZL-09G.datx", n_draws=100)  # uses bundled results/npe_factorised.npz
    print(res["count_probs"])                          # posterior over 0..8 analytes
    for a in res["analytes"]:                          # analytes appearing in >= 20% of draws
        print(a["mz"], f"{a['share']:.0%}")

    # Optional SVI refinement of a draw using bundled results/svi_train.npz
    globals_fit = load_svi()["globals_fit"]
    refined = refine_draw(res["binned"], res["draws"][0], globals_fit, steps=100)
    ```

    - **Library core (above):** `default_asset_path`, `bin_datx`, `HurdleLogNormal`, `SwitchPath`, `ms_model`, `simulate_batch`,
      `NPENet`, `save_weights` / `load_weights`, `save_svi` / `load_svi`, `factorised_posterior`, `factorised_draws`,
      `summarise_analytes`, `deconvolve`, `fit_svi`, `npe_loss`, `train_npe`, and `refine_draw`.
    - **Interactive notebook (below):** dataset cache, SVI calibration summary, `.npz` checkpoint loader,
      held-out diagnostics, and interactive chromatogram posterior explorer.
    """)
    return


@app.cell(hide_code=True)
def dataset_and_runs():
    import matplotlib.pyplot as plt

    ROOT_DIR = Path(mo.notebook_dir())
    DATA_DIR = ROOT_DIR / "data"
    RESULTS_DIR = ROOT_DIR / "results"
    CACHE_DIR = RESULTS_DIR / "cache"
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    RUNS = {
        "ZL-09G": "macrocycle", "ZL-09H": "macrocycle", "ZL-09K": "macrocycle",
        "ZL-10c": "macrocycle + TsOH", "ZL-11a": "macrocycle (pre-mixed)",
        "ZL-25a": "macrocycle", "ZL-25c": "macrocycle (0.4 s scans)",
        "ZL-11": "MeOH blank",
        "ZL-30a": "ECA polymerisation", "ZL-30c": "ECA polymerisation", "ZL-30d": "ECA polymerisation",
        "ZL-40a": "COF precursors", "ZL-40d": "COF precursors", "ZL-40h": "COF precursors",
    }
    HOLDOUT = ("ZL-09G", "ZL-30d", "ZL-40h", "ZL-11")
    TRAIN = tuple(r for r in RUNS if r not in HOLDOUT)


    def _load_cached_run(name):
        cache = CACHE_DIR / f"{name}_profile.npz"
        if cache.exists():
            with np.load(cache) as z:
                r = {k: z[k] for k in z.files}
            if "clip" not in r:
                r["clip"] = (r["height"] >= np.float32(0.99 * CLIP_LEVEL)) & r["cell_mask"][None, :]
            return r | {"name": name}
        r = bin_datx(DATA_DIR / f"{name}.datx", compute_shape=True)
        np.savez_compressed(cache, **r)
        return r | {"name": name}


    runs = {name: _load_cached_run(name) for name in RUNS}


    def _peak_centres(r):
        m = np.pad(r["Y"].mean(0), 1)
        return (m[1:-1] >= m[:-2]) & (m[1:-1] >= m[2:])


    PEAK_SHAPES = np.concatenate([
        runs[n]["shape"][(runs[n]["shape_n"] >= 8) & runs[n]["cell_mask"] & _peak_centres(runs[n])]
        for n in TRAIN
    ])

    mo.md(
        "### Calibration & held-out runs\n"
        + "\n".join(
            f"- **{n}** ({RUNS[n]}{', held out' if n in HOLDOUT else ''}): "
            f"{r['Y'].shape[0]} scans × {int(r['cell_mask'].sum())} cells, "
            f"dt = {float(r['dt']):.2f} s, clipped cells = {int(r['clip'].sum())}"
            for n, r in runs.items()
        )
    )
    return HOLDOUT, RESULTS_DIR, RUNS, TRAIN, plt, runs


@app.cell(hide_code=True)
def svi_calibration(RESULTS_DIR, TRAIN, runs):
    SVI_NPZ = RESULTS_DIR / "svi_train.npz"
    SVI_PKL = RESULTS_DIR / "svi_train.pkl"
    _svi_src = SVI_NPZ if SVI_NPZ.exists() else SVI_PKL
    svi_train = fit_svi(runs, TRAIN, _svi_src)

    _proto = trace(seed(ms_model, 0)).get_trace(Y=jnp.zeros((1, 1, N_CELLS)), dt=1.0)
    GLOBAL_SITES = tuple(
        n for n, s in _proto.items()
        if s["type"] == "sample" and not s["is_observed"] and all(f.name != "runs" for f in s["cond_indep_stack"])
    )
    GLOBALS_FIT = {k: svi_train["median"][k] for k in GLOBAL_SITES if k in svi_train["median"]}

    if not SVI_NPZ.exists():
        save_svi(SVI_NPZ, svi_train["params"], svi_train["losses"], svi_train["names"], globals_fit=GLOBALS_FIT)


    def _draw_globals_sampler(fit, n_draws=512, seed_value=0):
        @jax.jit
        def _sample_all(keys):
            def _one(k):
                g = trace(seed(fit["guide"], k)).get_trace(**fit["args"])
                return {s: g[s]["value"] for s in GLOBAL_SITES if s in g}

            return jax.vmap(_one)(keys)

        draws = _sample_all(jax.random.split(jax.random.PRNGKey(seed_value), n_draws))
        return lambda key: jax.tree.map(lambda v: v[jax.random.randint(key, (), 0, n_draws)], draws)


    fitted_globals = _draw_globals_sampler(svi_train)

    _summary_keys = [
        ("noise_sigma_m", "Multiplicative noise σ_m"),
        ("noise_sigma_a", "Additive noise σ_a"),
        ("noise_rho", "Disturbed-state probability ρ"),
        ("noise_tau", "Detection threshold τ"),
        ("noise_tau_b", "Baseline floor τ_b"),
        ("wander_scale", "Gain wander scale"),
        ("decay_loc", "Log wash-out time (s)"),
        ("amp_loc", "Log full abundance"),
    ]
    _svi_mb = SVI_NPZ.stat().st_size / 1e6 if SVI_NPZ.exists() else 0.0
    mo.md(
        f"### Calibrated SVI globals (`{SVI_NPZ.name}`, `{_svi_mb:.2f} MB`)\n"
        "| Parameter | Median |\n| --- | ---: |\n"
        + "\n".join(f"| {label} | `{float(GLOBALS_FIT[k]):.4f}` |" for k, label in _summary_keys if k in GLOBALS_FIT)
    )
    return (GLOBALS_FIT,)


@app.cell(hide_code=True)
def npe_checkpoint(RESULTS_DIR):
    NPE_WEIGHTS_NPZ = RESULTS_DIR / "npe_factorised.npz"
    NPE_WEIGHTS_PKL = RESULTS_DIR / "npe_factorised.pkl"

    if NPE_WEIGHTS_NPZ.exists():
        npe_params, npe_meta = load_weights(NPE_WEIGHTS_NPZ)
        _source_note = f"Loaded portable weights from `{NPE_WEIGHTS_NPZ.name}`"
    elif NPE_WEIGHTS_PKL.exists():
        npe_params, npe_meta = load_weights(NPE_WEIGHTS_PKL)
        save_weights(NPE_WEIGHTS_NPZ, npe_params, clip_level=float(npe_meta.get("CLIP_LEVEL", CLIP_LEVEL)))
        _source_note = f"Imported `{NPE_WEIGHTS_PKL.name}` and exported canonical `{NPE_WEIGHTS_NPZ.name}`"
    else:
        npe_params, npe_meta = None, {}
        _source_note = "No trained weights found in `results/` — call `train_npe(...)` to train."

    _n_params = sum(int(v.size) for v in flatten_dict(npe_params).values()) if npe_params is not None else 0
    _size_mb = NPE_WEIGHTS_NPZ.stat().st_size / 1e6 if NPE_WEIGHTS_NPZ.exists() else 0.0
    mo.md(
        f"### NPE weights\n"
        f"{_source_note} — **{_n_params:,} parameters** (`{_size_mb:.2f} MB` compressed `.npz`)."
    )
    return (npe_params,)


@app.cell(hide_code=True)
def heldout_diagnostics(HOLDOUT, RUNS, npe_params, runs):
    mo.stop(npe_params is None, mo.callout("Load or train NPE weights first.", kind="warn"))

    _diag_rows = []
    for _name in HOLDOUT:
        _r = runs[_name]
        _res = deconvolve(_r, npe_params, n_draws=100, seed_value=0, min_share=0.2)
        _cp = _res["count_probs"]
        _map_k = int(np.argmax(_cp))
        _exp_k = float(np.dot(np.arange(K_SLOTS + 1), _cp))
        _seen = _r["cell_mask"][None, :] & ~_r["clip"]
        _obs = (_r["Y"] * _seen).sum(1)
        _base = _obs <= np.quantile(_obs, 0.4)
        _recs = np.array([
            ((_d["A"].T @ _d["S"]) * _seen).sum(1) if len(_d["A"]) else np.zeros_like(_obs)
            for _d in _res["draws"]
        ])
        _peak_ratio = float(_recs.max() / max(_obs.max(), 1e-9))
        _base_med = float(np.median(_recs[:, _base].mean(1) / max(_obs[_base].mean(), 1e-9)))
        _an_txt = ", ".join(f"{_a['mz']} ({_a['share']:.0%})" for _a in _res["analytes"][:6]) or "—"
        _diag_rows.append(
            f"| **{_name}** ({RUNS[_name]}) | {_map_k} ({100 * _cp[_map_k]:.0f}%) | {_exp_k:.2f} "
            f"| {_peak_ratio:.2f}× | {_base_med:.2f}× | {_res['elapsed_s']:.2f} s | {_an_txt} |"
        )

    mo.md(
        "### Held-out real-run checks (100 posterior draws)\n"
        "| Run | MAP count | E[K] | Max peak rec/obs | Med baseline rec/obs | Time | Discovered analytes (≥20%) |\n"
        "| --- | ---: | ---: | ---: | ---: | ---: | --- |\n"
        + "\n".join(_diag_rows)
    )
    return


@app.cell(hide_code=True)
def explorer_controls(HOLDOUT, RUNS, npe_params):
    mo.stop(npe_params is None)
    _run_labels = {f"{n}: {d}" + (" (held out)" if n in HOLDOUT else ""): n for n, d in RUNS.items()}
    explorer_run = mo.ui.dropdown(_run_labels, value=next(k for k, n in _run_labels.items() if n == "ZL-09G"), label="Run")
    explorer_n_draws = mo.ui.slider(20, 200, step=20, value=100, show_value=True, label="Posterior draws")
    explorer_scale = mo.ui.radio(["log", "linear"], value="log", label="Abundance axis")
    explorer_refine = mo.ui.checkbox(value=False, label="Refine draw (SVI)")
    explorer_svi_steps = mo.ui.number(10, 1000, step=10, value=DEFAULT_SVI_STEPS, label="SVI iterations")
    mo.vstack([
        mo.md("## Interactive posterior explorer"),
        mo.hstack([explorer_run, explorer_n_draws, explorer_scale, explorer_refine, explorer_svi_steps], justify="start", align="end", wrap=True),
    ])
    return (
        explorer_n_draws,
        explorer_refine,
        explorer_run,
        explorer_scale,
        explorer_svi_steps,
    )


@app.cell(hide_code=True)
def explorer_draws(RUNS, explorer_n_draws, explorer_run, npe_params, runs):
    _run_obj = runs[explorer_run.value]
    explorer_result = deconvolve(_run_obj, npe_params, n_draws=int(explorer_n_draws.value), seed_value=0, min_share=0.05)
    explorer_slider = mo.ui.slider(
        0, len(explorer_result["draws"]) - 1, value=0, label="Posterior draw #", show_value=True, full_width=True
    )
    mo.vstack([
        mo.md(
            f"**{explorer_run.value}** ({RUNS[explorer_run.value]}) · "
            f"computed {len(explorer_result['draws'])} draws in `{explorer_result['elapsed_s']:.2f} s` · "
            "Analytes (≥5%): "
            + (", ".join(f"{a['mz']} ({a['share']:.0%})" for a in explorer_result["analytes"]) or "none")
        ),
        explorer_slider,
    ])
    return explorer_result, explorer_slider


@app.cell(hide_code=True)
def explorer_view(
    GLOBALS_FIT,
    RUNS,
    explorer_refine,
    explorer_result,
    explorer_run,
    explorer_scale,
    explorer_slider,
    explorer_svi_steps,
    plt,
    runs,
):
    _r = runs[explorer_run.value]
    _draws = explorer_result["draws"]
    _idx = int(explorer_slider.value)
    _d = _draws[_idx]
    _note_md = ""
    if explorer_refine.value and len(_d["A"]):
        _d = refine_draw(_r, _d, GLOBALS_FIT, steps=int(explorer_svi_steps.value), lr=0.03)
        _note_md = (
            f"_SVI refinement ({_d['refined_steps']} iterations):_ "
            f"log-likelihood **{_d['raw_loglik']:.3f} → {_d['loglik']:.3f}** nats/cell "
            f"(rigid A@S: {_d['rigid_loglik']:.3f})"
        )

    _t, _cm = _r["t"], _r["cell_mask"]
    _fig = plt.figure(figsize=(14.5, 6.8))
    _gs = _fig.add_gridspec(3, 3, width_ratios=[2.4, 1.6, 0.8])

    _ax0 = _fig.add_subplot(_gs[0, 0])
    _mz_vis = CELL_MZ[_cm]
    _ax0.imshow(
        np.log1p(_r["Y"][:, _cm] / Y_MIN).T,
        aspect="auto", origin="lower", cmap="magma",
        extent=(_t[0], _t[-1], _mz_vis[0], _mz_vis[-1]), interpolation="nearest",
    )
    _ax0.set(ylabel="m/z", title=f"{explorer_run.value} ({RUNS[explorer_run.value]}) — draw #{_idx} ({_d['count']} analytes)")

    _ax1 = _fig.add_subplot(_gs[1, 0], sharex=_ax0)
    _ax1.plot(_t, _r["Y"][:, _cm].sum(1), color="k", lw=0.7, label="observed")
    _rec_tic = ((_d["A"].T @ _d["S"])[:, _cm].sum(1)) if len(_d["A"]) else np.zeros_like(_t)
    _ax1.plot(_t, _rec_tic, color="C3", lw=0.9, label="this draw")
    _ax1.set_ylabel("TIC")
    _ax1.legend(fontsize=7.5)

    _ax2 = _fig.add_subplot(_gs[2, 0], sharex=_ax0)
    _ax_s = _fig.add_subplot(_gs[:, 1])
    for _j, (_a, _s, _m) in enumerate(zip(_d["A"], _d["S"], _d["mz"])):
        _ax2.plot(_t, _a, color=f"C{_j % 10}", lw=0.9, label=f"m/z {_m}")
        _ax_s.vlines(CELL_MZ, _j, _j + 0.9 * _s / max(float(_s.max()), 1e-12), color=f"C{_j % 10}", lw=0.9)
    _ax2.set_yscale(explorer_scale.value)
    _ax2.set_ylim(bottom=0.05 if explorer_scale.value == "log" else 0)
    _ax2.set(xlabel="time (s)", ylabel="abundance")
    if len(_d["mz"]):
        _ax2.legend(fontsize=6.5, ncol=2)
    _ax_s.set(xlabel="m/z", yticks=[], title="spectra in this draw")

    _ax_c = _fig.add_subplot(_gs[:, 2])
    _cp = explorer_result["count_probs"]
    _ax_c.bar(np.arange(K_SLOTS + 1), _cp, color=["C3" if _k == _d["count"] else "0.6" for _k in range(K_SLOTS + 1)])
    _ax_c.set(xlabel="number of analytes", title="count posterior")
    _fig.tight_layout()
    mo.vstack([*([mo.md(_note_md)] if _note_md else []), _fig])
    return


if __name__ == "__main__":
    app.run()

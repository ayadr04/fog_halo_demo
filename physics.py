"""Physics part: fog drop sizes -> halo profile (single scattering, Lorenz-Mie).

Forward model
-------------
1. Drop size distribution (DSD): modified gamma law, usual for fog
       n(r) ~ r^alpha * exp(-alpha * r / r_mode)
   r_mode = most common radius (um), alpha = shape (large alpha = narrow DSD).
2. Lorenz-Mie theory gives, for each radius r, the phase function p(r, theta)
   (where light goes) and the scattering efficiency Q_sca(r).
3. Halo profile = phase function of the whole fog, averaged over drops,
   weighted by how much light each drop scatters (n(r) * pi r^2 * Q_sca(r)).
   We keep only small angles (0.5 to 20 deg): that is the visible halo.

The Mie part is precomputed once on a radius grid (a lookup table), so the
forward model is a simple weighted sum. Written in torch, it is differentiable:
the network can be trained to "re-render" the halo (physics loss).
"""
import os
import numpy as np
import torch

WAVELENGTH = 0.55          # um, green light
M_WATER = 1.333            # refractive index of water (no absorption at 550 nm)
R_GRID = np.geomspace(0.3, 40.0, 220)           # drop radii, um
THETA_DEG = np.geomspace(0.5, 20.0, 48)         # halo angles, degrees

# parameter ranges of the fogs we simulate
R_MODE_RANGE = (1.0, 12.0)   # um
ALPHA_RANGE = (1.0, 8.0)

_CACHE = os.path.join(os.path.dirname(__file__), "mie_table.npz")


def mie_table():
    """p_one[r, theta] (phase function, integral = 1) and q_sca[r]."""
    if os.path.exists(_CACHE):
        d = np.load(_CACHE)
        return d["p_one"], d["q_sca"]
    import miepython          # only needed once, to build the table
    mu = np.cos(np.radians(THETA_DEG))
    p_one = np.zeros((len(R_GRID), len(THETA_DEG)))
    q_sca = np.zeros(len(R_GRID))
    for i, r in enumerate(R_GRID):
        x = 2 * np.pi * r / WAVELENGTH
        p_one[i] = miepython.i_unpolarized(M_WATER, x, mu, norm="one")
        _, qsca, _, _ = miepython.efficiencies_mx(M_WATER, x)
        q_sca[i] = qsca
    np.savez(_CACHE, p_one=p_one, q_sca=q_sca)
    return p_one, q_sca


class HaloForward(torch.nn.Module):
    """Differentiable forward model: (r_mode, alpha) -> centred log halo profile."""

    def __init__(self):
        super().__init__()
        p_one, q_sca = mie_table()
        r = torch.tensor(R_GRID, dtype=torch.float32)
        dlogr = float(np.log(R_GRID[1] / R_GRID[0]))
        self.register_buffer("r", r)
        self.register_buffer("log_r", torch.log(r))
        # constant part of log weight: cross-section pi r^2 * Q_sca * dr (dr = r dlogr)
        const = torch.log(torch.tensor(q_sca, dtype=torch.float32)) + 3 * torch.log(r) + np.log(np.pi * dlogr)
        self.register_buffer("log_w_const", const)
        self.register_buffer("p_one", torch.tensor(p_one, dtype=torch.float32))

    def forward(self, r_mode, alpha):
        r_mode = r_mode[:, None]
        alpha = alpha[:, None]
        log_n = alpha * self.log_r - alpha * self.r / r_mode       # gamma DSD (unnormalised)
        w = torch.softmax(log_n + self.log_w_const, dim=1)          # light-weighted drop share
        halo = w @ self.p_one                                       # (batch, n_theta)
        log_h = torch.log(halo)
        return log_h - log_h.mean(dim=1, keepdim=True)              # brightness unknown -> centre


def dsd(r, r_mode, alpha):
    """Normalised DSD on a radius array (for plots)."""
    log_n = alpha * np.log(r) - alpha * r / r_mode
    n = np.exp(log_n - log_n.max())
    return n / np.trapezoid(n, r)


def sample_params(n, rng):
    r_mode = rng.uniform(*R_MODE_RANGE, n)
    alpha = rng.uniform(*ALPHA_RANGE, n)
    return r_mode, alpha


def simulate(n, rng, noise=0.05):
    """Fake 'camera' halo profiles with 5 % multiplicative noise."""
    r_mode, alpha = sample_params(n, rng)
    fwd = HaloForward()
    with torch.no_grad():
        y = fwd(torch.tensor(r_mode, dtype=torch.float32),
                torch.tensor(alpha, dtype=torch.float32)).numpy()
    y = y + noise * rng.standard_normal(y.shape)
    y = y - y.mean(axis=1, keepdims=True)
    return y.astype(np.float32), r_mode.astype(np.float32), alpha.astype(np.float32)

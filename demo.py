"""Inverse problem: halo profile -> (r_mode, alpha) with error bars.

Two networks, same architecture, same labelled data:
  * data-only        : learns only from the few labelled fogs (Gaussian NLL loss)
  * physics-informed : + a physics loss on many UNlabelled halos:
                       predicted DSD -> forward model -> must re-draw the observed halo

"Labelled" = halo + measured DSD (rare, needs a drop-size sensor, as in PAVIN).
"Unlabelled" = halo image only (cheap: just a camera).

Run:  python demo.py      (about 10 min on a laptop CPU)
"""
import json
import numpy as np
import torch
import physics as P

torch.set_num_threads(4)
LO = torch.tensor([P.R_MODE_RANGE[0], P.ALPHA_RANGE[0]])
HI = torch.tensor([P.R_MODE_RANGE[1], P.ALPHA_RANGE[1]])


class Inverse(torch.nn.Module):
    """MLP: halo -> mean and variance of (r_mode, alpha), in [0,1] units."""

    def __init__(self, n_in):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(n_in, 64), torch.nn.SiLU(),
            torch.nn.Linear(64, 64), torch.nn.SiLU(),
            torch.nn.Linear(64, 4))

    def forward(self, y):
        o = self.net(y)
        mean = torch.sigmoid(o[:, :2])                 # stays inside the allowed range
        log_var = o[:, 2:].clamp(-12, 2)
        return mean, log_var


def to_unit(r_mode, alpha):
    return (torch.stack([r_mode, alpha], 1) - LO) / (HI - LO)


def train(y_lab, r_lab, a_lab, y_unlab=None, physics_weight=0.0, steps=2500, seed=0):
    torch.manual_seed(seed)
    model = Inverse(y_lab.shape[1])
    fwd = P.HaloForward()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-4)
    target = to_unit(r_lab, a_lab)
    noise_var = 0.05 ** 2
    for _ in range(steps):
        mean, log_var = model(y_lab)
        loss = torch.nn.functional.gaussian_nll_loss(mean, target, log_var.exp())
        if physics_weight > 0:
            y_all = torch.cat([y_lab, y_unlab])
            m_all, _ = model(y_all)
            p = LO + m_all * (HI - LO)
            y_hat = fwd(p[:, 0], p[:, 1])
            loss = loss + physics_weight * ((y_hat - y_all) ** 2).mean() / noise_var
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


def evaluate(model, y, r_true, a_true):
    with torch.no_grad():
        mean, log_var = model(y)
    scale = HI - LO
    mu = LO + mean * scale
    sd = (0.5 * log_var).exp() * scale
    true = torch.stack([r_true, a_true], 1)
    inside = ((true - mu).abs() <= 1.96 * sd).float().mean(0)
    mae = (true - mu).abs().mean(0)
    return dict(mae_r=float(mae[0]), mae_alpha=float(mae[1]),
                cover_r=float(inside[0]), cover_alpha=float(inside[1])), mu.numpy(), sd.numpy()


def T(a):
    return torch.tensor(a)


def main():
    rng = np.random.default_rng(0)
    y_test, r_test, a_test = map(T, P.simulate(1000, rng))
    y_unlab, _, _ = P.simulate(4000, rng)          # halos only, sizes thrown away
    y_unlab = T(y_unlab)
    y_pool, r_pool, a_pool = map(T, P.simulate(1000, rng))

    sizes = [10, 30, 100, 300, 1000]
    seeds = [0, 1, 2]
    results = {"data-only": {}, "physics-informed": {}}
    examples = {}
    for n in sizes:
        for name in results:
            runs = []
            for s in seeds:
                idx = np.random.default_rng(100 + s).choice(1000, n, replace=False)
                w = 1.0 if name == "physics-informed" else 0.0
                model = train(y_pool[idx], r_pool[idx], a_pool[idx], y_unlab, w, seed=s)
                metrics, mu, sd = evaluate(model, y_test, r_test, a_test)
                runs.append(metrics)
                if n == 30 and s == 0:
                    examples[name] = dict(mu=mu.tolist(), sd=sd.tolist())
            results[name][n] = {k: float(np.mean([r[k] for r in runs])) for k in runs[0]}
            print(f"N={n:5d} {name:17s} " + "  ".join(f"{k}={v:.3f}" for k, v in results[name][n].items()), flush=True)

    out = dict(sizes=sizes, results=results, examples=examples,
               test=dict(r=r_test.tolist(), alpha=a_test.tolist()))
    with open("results.json", "w") as f:
        json.dump(out, f)


if __name__ == "__main__":
    main()

"""Train the two networks used by the app (30 labelled fogs) and save them.
Run: python train_models.py   (about 1 min)"""
import os
import numpy as np
import torch
import physics as P
import demo as D

N_LABELLED = 30


def main():
    rng = np.random.default_rng(0)
    _ = P.simulate(1000, rng)                       # same test set as demo.py (kept aside)
    y_unlab = D.T(P.simulate(4000, rng)[0])
    y_pool, r_pool, a_pool = map(D.T, P.simulate(1000, rng))
    idx = np.random.default_rng(100).choice(1000, N_LABELLED, replace=False)
    os.makedirs("models", exist_ok=True)
    for name, w in [("data_only", 0.0), ("physics_informed", 1.0)]:
        model = D.train(y_pool[idx], r_pool[idx], a_pool[idx], y_unlab, w, seed=0)
        torch.save(model.state_dict(), f"models/{name}.pt")
        print("saved", name)


if __name__ == "__main__":
    main()

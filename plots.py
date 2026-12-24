"""Génère les 3 figures à partir de results.json. Lancer : python plots.py"""
import json
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import physics as P

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
NOM = {"data-only": "données seules", "physics-informed": "guidé par la physique"}
COLOR = {"physics-informed": BLUE, "data-only": ORANGE}

plt.rcParams.update({
    "font.size": 10, "text.color": TEXT, "axes.labelcolor": TEXT,
    "axes.edgecolor": "#bbbbbb", "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.spines.top": False, "axes.spines.right": False,
    "lines.linewidth": 2, "savefig.dpi": 160, "figure.facecolor": "white",
})


def fig_simulator():
    fwd = P.HaloForward()
    r = np.linspace(0.1, 30, 600)
    cases = [(2.0, BLUE, "petites gouttes (2 µm)"), (6.0, ORANGE, "moyennes (6 µm)"), (12.0, AQUA, "grosses (12 µm)")]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    for rm, c, lab in cases:
        n = P.dsd(r, rm, 4.0)
        a1.plot(r, n, color=c)
        k = np.argmax(n)
        a1.annotate(lab, (r[k], n[k]), xytext=(6, 2), textcoords="offset points", color=TEXT, fontsize=9)
        with torch.no_grad():
            y = fwd(torch.tensor([rm]), torch.tensor([4.0]))[0].numpy()
        a2.plot(P.THETA_DEG, y, color=c, label=lab)
    a2.legend(frameon=False, loc="upper right")
    a2.set_xticks([0.5, 1, 2, 5, 10, 20], ["0,5", "1", "2", "5", "10", "20"])
    a1.set(xlabel="rayon des gouttes (µm)", ylabel="part des gouttes", title="1. Brouillard : distribution de tailles")
    a2.set(xscale="log", xlabel="angle par rapport à la lampe (degrés)", ylabel="log luminance (centrée)",
           title="2. Halo produit (Lorenz-Mie, diffusion simple)")
    fig.suptitle("Modèle direct : grosses gouttes → halo plus brillant et plus serré", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig("fig1_fog_and_halo.png")


def fig_predictions(res):
    r_true = np.array(res["test"]["r"])
    sel = np.random.default_rng(1).choice(len(r_true), 120, replace=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3), sharey=True)
    for ax, name in zip(axes, ["data-only", "physics-informed"]):
        ex = res["examples"][name]
        mu = np.array(ex["mu"])[sel, 0]
        sd = np.array(ex["sd"])[sel, 0]
        rt = r_true[sel]
        ax.plot([1, 12], [1, 12], color=TEXT2, lw=1, ls="--", zorder=1)
        ax.errorbar(rt, mu, yerr=1.96 * sd, fmt="o", ms=4, color=COLOR[name], ecolor=COLOR[name],
                    elinewidth=1, alpha=0.75, mec="white", mew=0.6, zorder=2)
        m = res["results"][name]["30"]
        ax.set(title=f"{NOM[name]}\nerreur {m['mae_r']:.2f} µm · vérité dans la barre d'erreur {m['cover_r']*100:.0f} % (cible 95 %)".replace(".", ","),
               xlabel="vraie taille r_mode (µm)")
        ax.title.set_fontsize(9.5)
    axes[0].set_ylabel("r_mode estimé (µm) ± 95 %")
    fig.suptitle("3. Modèle inverse : halo → taille, appris sur seulement 30 brouillards étiquetés (données simulées)",
                 x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig("fig2_predictions.png")


def fig_efficiency(res):
    sizes = res["sizes"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 3.8))
    for name, c in COLOR.items():
        mae = [res["results"][name][str(n)]["mae_r"] for n in sizes]
        cov = [res["results"][name][str(n)]["cover_r"] * 100 for n in sizes]
        a1.plot(sizes, mae, "o-", color=c, ms=7, mec="white", mew=1.5, label=NOM[name])
        a2.plot(sizes, cov, "o-", color=c, ms=7, mec="white", mew=1.5, label=NOM[name])
    a2.axhline(95, color=TEXT2, lw=1, ls="--")
    a2.annotate("cible 95 %", (sizes[0], 95), xytext=(0, 4), textcoords="offset points", fontsize=9, color=TEXT2)
    a1.set(xscale="log", xlabel="brouillards étiquetés (halo + tailles mesurées)", ylabel="erreur moyenne sur r_mode (µm)",
           title="Précision", ylim=(0, None), xlim=(7, 1400))
    a1.legend(frameon=False, loc="upper right")
    a2.set(xscale="log", xlabel="brouillards étiquetés", ylabel="% des tests dans la barre d'erreur 95 %",
           title="Fiabilité des barres d'erreur", ylim=(0, 100))
    a2.legend(frameon=False, loc="lower right")
    for ax in (a1, a2):
        ax.set_xticks(sizes, [str(n) for n in sizes])
        ax.minorticks_off()
    fig.suptitle("4. Quand la physique aide-t-elle ? (données simulées, moyenne de 3 entraînements)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    fig.savefig("fig3_data_efficiency.png")


if __name__ == "__main__":
    fig_simulator()
    with open("results.json") as f:
        res = json.load(f)
    fig_predictions(res)
    fig_efficiency(res)
    print("saved 3 figures")

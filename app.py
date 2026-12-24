"""Démo interactive : que peut révéler un halo sur le brouillard ?
Run: streamlit run app.py
"""
import os
import json
import numpy as np
import torch
import streamlit as st
import plotly.graph_objects as go
from plotly.subplots import make_subplots

import physics as P
import demo as D

HERE = os.path.dirname(os.path.abspath(__file__))   # find models/ and results.json from anywhere

BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#666666"
MODELS = {"data-only": ("data_only", ORANGE), "physics-informed": ("physics_informed", BLUE)}

st.set_page_config(page_title="Halo et brouillard · démo PIML", page_icon="🌫️", layout="wide")


# ---------- cached resources ----------
@st.cache_resource
def load():
    fwd = P.HaloForward()
    models = {}
    for label, (fname, _) in MODELS.items():
        m = D.Inverse(len(P.THETA_DEG))
        m.load_state_dict(torch.load(os.path.join(HERE, "models", f"{fname}.pt"), map_location="cpu"))
        m.eval()
        models[label] = m
    with open(os.path.join(HERE, "results.json")) as f:
        results = json.load(f)
    return fwd, models, results


@st.cache_data
def misfit_grid(n=70):
    fwd, _, _ = load()
    rr = np.linspace(*P.R_MODE_RANGE, n)
    aa = np.linspace(*P.ALPHA_RANGE, n)
    R, A = np.meshgrid(rr, aa)
    with torch.no_grad():
        Y = fwd(torch.tensor(R.ravel(), dtype=torch.float32),
                torch.tensor(A.ravel(), dtype=torch.float32)).numpy()
    return rr, aa, Y


fwd, models, results = load()


def render(r_mode, alpha):
    with torch.no_grad():
        return fwd(torch.tensor([float(r_mode)]), torch.tensor([float(alpha)]))[0].numpy()


def predict(y):
    out = {}
    with torch.no_grad():
        for label, m in models.items():
            mean, log_var = m(torch.tensor(y[None], dtype=torch.float32))
            mu = (D.LO + mean * (D.HI - D.LO))[0].numpy()
            sd = ((0.5 * log_var).exp() * (D.HI - D.LO))[0].numpy()
            out[label] = (mu, sd)
    return out


def halo_image(y, size=300, fov=20.0, tint=(1.0, 0.86, 0.62)):
    """Turn a 1-D halo profile into the picture a camera would see around a street light."""
    c = (size - 1) / 2
    yy, xx = np.mgrid[:size, :size]
    theta = np.hypot(xx - c, yy - c) / c * fov
    logt = np.log(np.clip(theta, P.THETA_DEG[0], P.THETA_DEG[-1]))
    log_i = np.interp(logt, np.log(P.THETA_DEG), y)
    v = np.clip((log_i - y.max() + 7.0) / 7.0, 0, 1)        # camera with ~7 e-folds of dynamic range
    img = v ** 2.2                                          # back to linear-ish display
    img[theta < 0.35] = 1.0                                 # the lamp itself
    rgb = np.clip(img[..., None] * np.array(tint), 0, 1)
    return (rgb * 255).astype(np.uint8)



NOM = {"data-only": "données seules", "physics-informed": "guidé par la physique"}
N_PARAMS = sum(p.numel() for p in models["data-only"].parameters())


def random_fog():
    rng = np.random.default_rng()
    st.session_state.r_mode = round(float(rng.uniform(*P.R_MODE_RANGE)), 1)
    st.session_state.alpha = round(float(rng.uniform(*P.ALPHA_RANGE)), 1)
    st.session_state.seed = int(rng.integers(1_000_000))


for k, v in {"r_mode": 6.0, "alpha": 4.0, "noise": 0.05, "seed": 0}.items():
    st.session_state.setdefault(k, v)

# ---------- barre latérale ----------
with st.sidebar:
    st.header("🌫️ Créer un brouillard")
    st.slider("Rayon de gouttelette le plus fréquent r_mode (µm)", *P.R_MODE_RANGE, step=0.1, key="r_mode",
              help="Petites gouttes → halo large et doux. Grosses gouttes → halo serré et brillant.")
    st.slider("Forme α (dispersion des tailles)", *P.ALPHA_RANGE, step=0.1, key="alpha",
              help="α petit = tailles très variées. α grand = gouttes presque toutes de la même taille.")
    st.slider("Bruit de la caméra", 0.0, 0.20, step=0.01, key="noise",
              help="Les réseaux ont été entraînés avec 0,05. Augmentez-le pour les sortir de leur zone de confort.")
    st.button("🎲 Brouillard aléatoire", on_click=random_fog, width="stretch")
    st.caption("✓/✗ sous chaque estimation : la vraie taille est-elle dans la barre d'erreur à 95 % ?")
    st.caption("Toutes les données sont simulées : loi gamma des tailles + théorie de Lorenz-Mie, "
               "diffusion simple, λ = 550 nm.")

r_true, a_true, noise = st.session_state.r_mode, st.session_state.alpha, st.session_state.noise
clean = render(r_true, a_true)
rng = np.random.default_rng(st.session_state.seed)
obs = clean + noise * rng.standard_normal(clean.shape)
obs = (obs - obs.mean()).astype(np.float32)
preds = predict(obs)

# ---------- en-tête ----------
st.title("Que peut révéler un halo sur le brouillard ?")
st.markdown(
    "La nuit, le brouillard crée un halo lumineux autour des lampadaires. Sa forme dépend de la "
    "**taille des gouttelettes d'eau**. Cette démo **estime la distribution de tailles à partir du halo**, "
    "avec des **barres d'erreur**, et compare un réseau de neurones classique à un réseau "
    "**guidé par la physique** (PIML). Les deux ont appris avec les mêmes **30 brouillards dont les "
    "tailles de gouttes sont connues** ; le second utilise en plus 4 000 halos sans étiquette.")

tab1, tab2, tab3, tab4 = st.tabs(["🔦 Essayer", "📊 Quand la physique aide-t-elle ?",
                                  "🧠 Réseau de neurones", "⚙️ Fonctionnement"])

# ---------- onglet 1 ----------
with tab1:
    cols = st.columns(3)
    cols[0].metric("Vrai rayon des gouttes", f"{r_true:.1f} µm", help=f"forme α = {a_true:.1f}")
    for col, (label, (mu, sd)) in zip(cols[1:], preds.items()):
        err = mu[0] - r_true
        inside = abs(err) <= 1.96 * sd[0]
        col.metric(f"Estimation : {NOM[label]}", f"{mu[0]:.1f} ± {1.96 * sd[0]:.1f} µm",
                   delta=f"{err:+.2f} µm {'✓ dedans' if inside else '✗ dehors'}",
                   delta_color="off")

    left, right = st.columns([1, 2])
    with left:
        st.image(halo_image(obs), caption="Ce que voit la caméra (lampadaire simulé dans ce brouillard)",
                 width="stretch")
    with right:
        r = np.linspace(0.1, 35, 500)
        fig = make_subplots(rows=1, cols=2, subplot_titles=("Distribution de tailles", "Profil du halo"))
        fig.add_trace(go.Scatter(x=r, y=P.dsd(r, r_true, a_true), name="vrai brouillard",
                                 line=dict(color=GRAY, width=3, dash="dot")), 1, 1)
        fig.add_trace(go.Scatter(x=P.THETA_DEG, y=obs, name="halo observé (bruité)", mode="markers",
                                 marker=dict(color=GRAY, size=6)), 1, 2)
        for label, (mu, _) in preds.items():
            c = MODELS[label][1]
            fig.add_trace(go.Scatter(x=r, y=P.dsd(r, mu[0], mu[1]), name=f"estimation {NOM[label]}",
                                     line=dict(color=c, width=2), legendgroup=label), 1, 1)
            fig.add_trace(go.Scatter(x=P.THETA_DEG, y=render(mu[0], mu[1]),
                                     name=f"halo redessiné ({NOM[label]})",
                                     line=dict(color=c, width=2), legendgroup=label, showlegend=False), 1, 2)
        fig.update_xaxes(title_text="rayon des gouttes (µm)", row=1, col=1)
        fig.update_yaxes(title_text="part des gouttes", row=1, col=1)
        fig.update_xaxes(title_text="angle par rapport à la lampe (°)", type="log",
                         tickvals=[0.5, 1, 2, 5, 10, 20], ticktext=["0,5", "1", "2", "5", "10", "20"], row=1, col=2)
        fig.update_yaxes(title_text="log luminance", row=1, col=2)
        fig.update_layout(template="plotly_white", height=380, margin=dict(t=40, b=10, l=10, r=10),
                          legend=dict(orientation="h", y=-0.25), hovermode="x unified")
        st.plotly_chart(fig, width="stretch")

    st.subheader("Pourquoi des barres d'erreur ? Des brouillards différents donnent presque le même halo")
    st.markdown(
        "Chaque point de cette carte est un brouillard possible. La couleur indique l'écart entre son halo et "
        "le halo observé (plus foncé = plus proche). La **vallée** foncée montre que des brouillards très "
        "différents produisent des halos presque identiques : le problème inverse est *mal posé*. "
        "Un bon modèle doit dire *à quel point il est sûr*, pas seulement donner un nombre.")
    rr, aa, Y = misfit_grid()
    mis = ((Y - obs) ** 2).mean(1).reshape(len(aa), len(rr)) / max(noise, 0.01) ** 2
    hm = go.Figure(go.Heatmap(x=rr, y=aa, z=np.log10(mis + 1e-3), colorscale="Blues_r",
                              colorbar=dict(title="log10 écart"),
                              hovertemplate="r_mode %{x:.1f} µm<br>α %{y:.1f}<br>log10 écart %{z:.2f}<extra></extra>"))
    hm.add_trace(go.Scatter(x=[r_true], y=[a_true], mode="markers", name="vrai brouillard",
                            marker=dict(symbol="star", size=18, color="white", line=dict(color="black", width=1.5))))
    for label, (mu, sd) in preds.items():
        c = MODELS[label][1]
        hm.add_trace(go.Scatter(x=[mu[0]], y=[mu[1]], mode="markers", name=f"{NOM[label]} (barres d'erreur 95 %)",
                                marker=dict(size=12, color=c, line=dict(color="white", width=2)),
                                error_x=dict(array=[1.96 * sd[0]], color=c, thickness=2),
                                error_y=dict(array=[1.96 * sd[1]], color=c, thickness=2)))
    hm.update_layout(template="plotly_white", height=460, xaxis_title="r_mode (µm)", yaxis_title="forme α",
                     margin=dict(t=10, b=10), legend=dict(orientation="h", y=-0.18), separators=", ")
    st.plotly_chart(hm, width="stretch")

# ---------- onglet 2 ----------
with tab2:
    st.markdown(
        "Même réseau, entraîné avec **N** brouillards étiquetés (halo + tailles de gouttes mesurées). "
        "Le réseau guidé par la physique reçoit en plus **4 000 halos sans étiquette** et une règle physique : "
        "*les tailles estimées doivent permettre de redessiner le halo observé.* "
        "Test sur 1 000 nouveaux brouillards, moyenne de 3 entraînements.")
    sizes = results["sizes"]
    metric_names = {"mae_r": "Erreur moyenne sur r_mode (µm)", "mae_alpha": "Erreur moyenne sur α",
                    "cover_r": "% dans la barre d'erreur 95 %"}
    fig = make_subplots(rows=1, cols=3, subplot_titles=list(metric_names.values()))
    for i, (key, title) in enumerate(metric_names.items(), start=1):
        for label, (_, c) in MODELS.items():
            vals = [results["results"][label][str(n)][key] * (100 if key.startswith("cover") else 1) for n in sizes]
            fig.add_trace(go.Scatter(x=sizes, y=vals, name=NOM[label], mode="lines+markers",
                                     line=dict(color=c, width=2),
                                     marker=dict(size=9, line=dict(color="white", width=1.5)),
                                     legendgroup=label, showlegend=(i == 1)), 1, i)
        fig.update_xaxes(type="log", title_text="brouillards étiquetés N", tickvals=sizes, row=1, col=i)
    fig.add_hline(y=95, line_dash="dash", line_color=GRAY, annotation_text="cible 95 %", row=1, col=3)
    fig.update_yaxes(rangemode="tozero")
    fig.update_layout(template="plotly_white", height=400, legend=dict(orientation="h", y=-0.25),
                      margin=dict(t=40, b=10), separators=", ")
    st.plotly_chart(fig, width="stretch")

    rows = []
    for n in sizes:
        row = {"brouillards étiquetés": n}
        for label in MODELS:
            m = results["results"][label][str(n)]
            row[f"{NOM[label]} : erreur r (µm)"] = f"{m['mae_r']:.2f}".replace(".", ",")
            row[f"{NOM[label]} : couverture"] = f"{m['cover_r'] * 100:.0f} %"
        rows.append(row)
    st.dataframe(rows, hide_index=True, width="stretch")
    st.info(
        "**Ce que j'en retiens.** Avec peu d'étiquettes, la règle physique rend les estimations plus précises : "
        "les halos non étiquetés, peu coûteux, deviennent utiles. Avec beaucoup d'étiquettes, les données seules "
        "rattrapent leur retard. Avec peu de données, les barres d'erreur des deux réseaux sont trop confiantes "
        "(bien en dessous de la cible de 95 %) ; elles ne deviennent fiables qu'avec des centaines d'étiquettes. "
        "Obtenir une incertitude fiable avec peu de données réelles reste le problème ouvert, au cœur du stage.")

# ---------- onglet 3 : architecture ----------
with tab3:
    st.markdown(
        f"Les deux réseaux ont **exactement la même architecture** : un petit perceptron multicouche (MLP) "
        f"de **{N_PARAMS:,} paramètres**".replace(",", " ") +
        ". Seule la **fonction de perte** change : c'est là qu'entre la physique.")
    st.graphviz_chart("""
digraph G {
  rankdir=TB; bgcolor="transparent"; nodesep=0.5; ranksep=0.4;
  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#bbbbbb", fillcolor="#ffffff"];
  edge [color="#666666", fontname="Helvetica", fontsize=10];
  x  [label="Profil du halo\\n48 angles (0,5° → 20°)\\nlog luminance centrée", fillcolor="#f2f2f2"];
  h1 [label="Dense 48 → 64\\n+ SiLU"];
  h2 [label="Dense 64 → 64\\n+ SiLU"];
  o  [label="Dense 64 → 4"];
  mu [label="Moyenne μ (r_mode, α)\\nsigmoïde → plage physique", fillcolor="#e3efff", color="#257de0"];
  lv [label="Variance σ² (r_mode, α)\\nlog σ² borné → incertitude", fillcolor="#e3efff", color="#257de0"];
  nll [label="Perte de vraisemblance gaussienne\\n(brouillards étiquetés)", shape=note, fillcolor="#fff1e8", color="#f47230"];
  fwd [label="Modèle direct physique\\n(Lorenz-Mie, différentiable)", shape=box3d, fillcolor="#e6f7f2", color="#00b894"];
  phy [label="Perte physique\\n‖halo redessiné − halo observé‖²\\n(halos sans étiquette)", shape=note, fillcolor="#e6f7f2", color="#00b894"];
  x -> h1 -> h2 -> o;
  o -> mu; o -> lv;
  mu -> nll; lv -> nll;
  mu -> fwd [label=" guidé par la physique", fontcolor="#00a888"];
  fwd -> phy;
}
""")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
**Couches**

| Couche | Taille | Paramètres |
|---|---|---:|
| Entrée : profil du halo | 48 | – |
| Dense + SiLU | 48 → 64 | 3 136 |
| Dense + SiLU | 64 → 64 | 4 160 |
| Dense (sortie) | 64 → 4 | 260 |
| **Total** | | **7 556** |

Les 4 sorties : **moyenne** et **log-variance** pour `r_mode` et `α`.
La moyenne passe par une sigmoïde, ce qui la garde dans la plage physique (1–12 µm, α de 1 à 8).
""")
    with c2:
        st.markdown("""
**Fonctions de perte**

- **Données seules** : vraisemblance gaussienne négative (NLL)
  `½ log σ² + (y − μ)² / 2σ²` sur les brouillards étiquetés.
  Le réseau apprend une estimation **et** sa propre incertitude.
- **Guidé par la physique** : NLL **+** perte physique.
  L'estimation μ passe dans le modèle direct (Mie), qui redessine le halo ;
  on pénalise l'écart avec le halo observé, normalisé par le bruit.
  Cette perte **n'a pas besoin d'étiquettes** : 4 000 halos sans mesure suffisent.

**Entraînement** : Adam, lr = 3·10⁻³, weight decay = 10⁻⁴, 2 500 itérations en batch complet, sur CPU.
""")
    st.caption("Pourquoi un si petit réseau ? Avec 30 exemples étiquetés, un gros réseau sur-apprendrait. "
               "La physique fournit la structure, le réseau n'a qu'à apprendre l'inversion.")

# ---------- onglet 4 ----------
with tab4:
    st.markdown("""
**Modèle direct (physique → image)**
1. Brouillard = distribution de tailles de gouttelettes, loi gamma modifiée : `n(r) ∝ r^α · exp(−α r / r_mode)`.
2. La **théorie de Lorenz-Mie** donne la façon dont chaque goutte diffuse la lumière selon l'angle (fonction de phase).
3. Halo = fonction de phase moyenne du brouillard, pondérée par la lumière diffusée par chaque goutte
   (diffusion simple, de 0,5° à 20°). Le calcul de Mie est fait une seule fois (table), le reste est écrit en
   PyTorch : le modèle est **différentiable**.

**Modèle inverse (image → physique)**
- Un petit réseau de neurones lit le profil du halo (48 points) et donne une **moyenne et une variance**
  pour (r_mode, α). Détails dans l'onglet *Réseau de neurones*.
- **Version guidée par la physique** : l'estimation est renvoyée dans le modèle direct, et le halo redessiné
  doit correspondre au halo observé. Pas besoin d'étiquettes, donc on peut apprendre sur des images bon marché.

**Limites (et ce qu'ajouterait le vrai projet)**
- Diffusion simple uniquement. Un brouillard dense demande la **diffusion multiple** (transfert radiatif,
  par exemple un simulateur Monte-Carlo comme SWEET).
- Données simulées uniquement. Étape suivante : de vrais halos avec des tailles mesurées
  (chambre à brouillard comme PAVIN).
- Barres d'erreur pas encore calibrées → ensembles profonds, inversion bayésienne ou calibration conforme.
- Une seule longueur d'onde. Plusieurs couleurs (multispectral) lèveraient une partie de l'ambiguïté.

Inspiré de PEACE (Zhang et al., *Nature Communications*, 2023) : un modèle physique et un réseau de neurones
pour retrouver la taille de particules à partir de la lumière diffusée.
""")

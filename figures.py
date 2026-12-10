import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
(ROOT / "figures").mkdir(exist_ok=True)
R = json.load(open(ROOT / "results" / "results.json"))
COL = {"S": "#257de0", "B": "#f47230", "R": "#00b894"}
LAB = {"S": "Nageur (Wellbrock)", "B": "Cycliste (Evenepoel)", "R": "Coureur (Sawe)"}
TXT, TXT2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TXT2,
                     "xtick.color": TXT2, "ytick.color": TXT, "font.family": "DejaVu Sans"})

# --- Figure 1 : probabilites de victoire par format ---------------------------
rows = [(k.split(" (")[0], v["P"]) for k, v in R["formats"].items()]
rob = R["robust"]
rows.append((f"Équitable 2 h ({rob['2.0']['d'][0]:.1f}/{rob['2.0']['d'][1]:.0f}/{rob['2.0']['d'][2]:.1f})", rob["2.0"]["P"]))
rows.append((f"Équitable 8 h ({rob['8.0']['d'][0]:.1f}/{rob['8.0']['d'][1]:.0f}/{rob['8.0']['d'][2]:.1f})", rob["8.0"]["P"]))
fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=200)
y = np.arange(len(rows))[::-1]
h = 0.26
for i, k in enumerate("SBR"):
    vals = [r[1][k] for r in rows]
    ax.barh(y + (1 - i) * h, vals, height=h - 0.03, color=COL[k], label=LAB[k])
    for yy, v in zip(y + (1 - i) * h, vals):
        ax.text(v + 0.01, yy, f"{v:.0%}", va="center", fontsize=7.5, color=TXT2)
ax.set_yticks(y)
ax.set_yticklabels([r[0] for r in rows])
ax.axvline(1 / 3, color=TXT2, lw=1, ls="--")
ax.text(1 / 3 + 0.005, y[0] + 0.55, "1/3", color=TXT2, fontsize=8)
ax.set_xlim(0, 0.75)
ax.set_xlabel("Probabilité de victoire (Monte Carlo, 20 000 tirages)")
ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.legend(frameon=False, loc="lower right", fontsize=8)
ax.set_title("Probabilité de victoire de chaque spécialiste selon le format", loc="left", color=TXT, fontsize=11)
fig.text(0.01, 0.01, "Hypothèses : eau calme, parcours plats, sans drafting. Distances en km (nage/vélo/course).",
         fontsize=7, color=TXT2)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(ROOT / "figures" / "fig1_probabilites.png")

# --- Figure 2 : sensibilite de la distance velo (H = 8 h) --------------------
base = R["fair"]["8.0"]["d"][1]
sens = {}
for name, lab, val, d in R["sensitivity"]:
    sens.setdefault(name, {})[lab] = (val, d[1])
items = sorted(sens.items(), key=lambda kv: -abs(kv[1]["max"][1] - kv[1]["min"][1]))
pretty = {"tau_SB": "τ nageur→vélo", "tau_SR": "τ nageur→course", "tau_BS": "τ cycliste→nage",
          "tau_BR": "τ cycliste→course", "tau_RS": "τ coureur→nage", "tau_RB": "τ coureur→vélo",
          "beta_S": "β nage", "beta_B": "β vélo", "beta_R": "β course", "gamma": "γ fatigue"}
fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=200)
for i, (name, v) in enumerate(items[::-1]):
    lo, hi = v["min"][1], v["max"][1]
    ax.barh(i, lo - base, left=base, color="#9dc8f7", height=0.6)
    ax.barh(i, hi - base, left=base, color="#1b64be", height=0.6)
ax.set_yticks(range(len(items)))
ax.set_yticklabels([pretty[n] for n, _ in items[::-1]])
ax.axvline(base, color=TXT, lw=1)
ax.set_xlabel("Distance vélo équitable (km) — valeur centrale %.0f km" % base)
ax.xaxis.grid(True, color=GRID); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color="#9dc8f7", label="paramètre au minimum"),
                   Patch(color="#1b64be", label="paramètre au maximum")], frameon=False, fontsize=8, loc="lower right")
ax.set_title("Sensibilité de la distance vélo équitable (format 8 h)", loc="left", color=TXT, fontsize=11)
fig.tight_layout()
fig.savefig(ROOT / "figures" / "fig2_sensibilite.png")
print("ok")

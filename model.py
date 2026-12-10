"""
Triathlon equitable : quelles distances donnent a chaque specialiste
(nageur, cycliste, coureur) la meme probabilite de gagner ?

Modele :
  T_kj(d) = T_ref_j * (d / d_ref_j) ** beta_j / (tau_kj * exp(-gamma * t_start_h))
  - T_ref_j, d_ref_j : performance de reference du meilleur specialiste j
  - beta_j           : exposant de Riegel (perte de vitesse avec la distance)
  - tau_kj           : vitesse relative du specialiste k dans la discipline j
                       (tau_kk = 1), matrice de transfert entre disciplines
  - gamma            : fatigue cumulee (par heure deja courue avant le segment)
Temps total du specialiste k : somme sur j = nage, velo, course (dans cet ordre).
Equite deterministe : T_S = T_B = T_R = H (H = duree cible de la course).
Equite probabiliste : P(victoire) = 1/3 pour chacun sous incertitude (Monte Carlo).
"""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares, minimize

ROOT = Path(__file__).resolve().parent

DISC = ["S", "B", "R"]  # nage, velo, course
NAMES = {"S": "Nageur (Wellbrock)", "B": "Cycliste (Evenepoel)", "R": "Coureur (Sawe)"}

# --- Performances de reference (meilleurs specialistes actuels) -------------
REF = {
    # Florian Wellbrock, champion du monde 10 km eau libre, Singapour 2025
    "S": dict(d=10.0, T=1 * 3600 + 59 * 60 + 55.5),
    # Remco Evenepoel, champion olympique CLM Paris 2024 (32,4 km, 36:12), parcours quasi plat
    "B": dict(d=32.4, T=36 * 60 + 12.16),
    # Sabastian Sawe, record du monde marathon, Londres 2026
    "R": dict(d=42.195, T=1 * 3600 + 59 * 60 + 30),
}
# Exposants de Riegel (central, min, max)
BETA = {"S": (1.05, 1.02, 1.10), "B": (1.05, 1.03, 1.08), "R": (1.072, 1.06, 1.08)}
# beta_R calibre : semi 56:51 (Kejelcha 2026) vs marathon 1:59:30 -> ln(7170/3411)/ln 2 = 1.072

# --- Matrice de transfert tau_kj (mode, min, max) : ligne = specialiste, colonne = discipline
TAU = {
    "S": {"S": (1, 1, 1), "B": (0.84, 0.78, 0.89), "R": (0.56, 0.48, 0.64)},
    "B": {"S": (0.58, 0.50, 0.66), "B": (1, 1, 1), "R": (0.74, 0.66, 0.82)},
    "R": {"S": (0.55, 0.47, 0.63), "B": (0.87, 0.82, 0.92), "R": (1, 1, 1)},
}
GAMMA = (0.035, 0.02, 0.05)       # perte de vitesse par heure ecoulee avant le segment
CV_OWN, CV_OFF = 0.02, 0.04        # variabilite le jour J (discipline maitrisee / non maitrisee)


def central():
    return dict(
        beta={j: BETA[j][0] for j in DISC},
        tau={k: {j: TAU[k][j][0] for j in DISC} for k in DISC},
        gamma=GAMMA[0],
    )


def seg_time_elite(j, d, beta):
    return REF[j]["T"] * (d / REF[j]["d"]) ** beta


def totals(d, p):
    """Temps total (s) de chaque specialiste pour les distances d = (dS, dB, dR) en km."""
    out = {}
    for k in DISC:
        t = 0.0
        for idx, j in enumerate(DISC):
            if d[idx] <= 0:
                continue
            fat = np.exp(-p["gamma"] * t / 3600.0)
            t += seg_time_elite(j, d[idx], p["beta"][j]) / (p["tau"][k][j] * fat)
        out[k] = t
    return out


def splits(d, p):
    res = {}
    for k in DISC:
        t, row = 0.0, []
        for idx, j in enumerate(DISC):
            fat = np.exp(-p["gamma"] * t / 3600.0)
            s = seg_time_elite(j, d[idx], p["beta"][j]) / (p["tau"][k][j] * fat)
            row.append(s)
            t += s
        res[k] = row
    return res


def solve_fair(H_hours, p, d0=(10, 100, 20)):
    """Distances telles que les 3 specialistes finissent tous en H heures."""
    H = H_hours * 3600.0

    def f(x):
        d = np.exp(x)
        T = totals(d, p)
        return [(T[k] - H) / H for k in DISC]

    sol = least_squares(f, np.log(d0), xtol=1e-12, ftol=1e-12)
    return np.exp(sol.x), sol


# --- Monte Carlo ------------------------------------------------------------
def tri(rng, mode, lo, hi, n):
    if hi <= lo:
        return np.full(n, mode)
    return rng.triangular(lo, mode, hi, n)


def draw_params(n, seed=1):
    rng = np.random.default_rng(seed)
    beta = {j: tri(rng, *BETA[j], n) for j in DISC}
    tau = {k: {j: tri(rng, *TAU[k][j], n) for j in DISC} for k in DISC}
    gamma = tri(rng, *GAMMA, n)
    noise = {k: {j: rng.normal(1, CV_OWN if k == j else CV_OFF, n) for j in DISC} for k in DISC}
    return dict(beta=beta, tau=tau, gamma=gamma, noise=noise)


def mc_totals(d, P):
    T = {}
    for k in DISC:
        t = np.zeros_like(P["gamma"])
        for idx, j in enumerate(DISC):
            fat = np.exp(-P["gamma"] * t / 3600.0)
            s = REF[j]["T"] * (d[idx] / REF[j]["d"]) ** P["beta"][j]
            t = t + s * P["noise"][k][j] / (P["tau"][k][j] * fat)
        T[k] = t
    return T


def win_probs(d, P):
    T = mc_totals(d, P)
    M = np.vstack([T[k] for k in DISC])
    w = np.argmin(M, axis=0)
    return {k: float(np.mean(w == i)) for i, k in enumerate(DISC)}, np.median(M.min(axis=0))


def solve_robust(H_hours, P, d0):
    """Distances qui egalisent les probabilites de victoire (1/3 chacune) sous incertitude,
    avec un temps median du vainqueur egal a H."""
    H = H_hours * 3600.0

    def obj(x):
        d = np.exp(x)
        pr, tw = win_probs(d, P)
        return sum((pr[k] - 1 / 3) ** 2 for k in DISC) + 0.05 * (tw / H - 1) ** 2

    r = minimize(obj, np.log(d0), method="Nelder-Mead",
                 options=dict(xatol=1e-4, fatol=1e-7, maxiter=600))
    d = np.exp(r.x)
    return d, win_probs(d, P)


def hms(s):
    s = int(round(s))
    return f"{s // 3600}:{(s % 3600) // 60:02d}:{s % 60:02d}"


if __name__ == "__main__":
    p = central()
    P = draw_params(20000, seed=42)
    out = {}

    formats = {
        "Sprint (0,75/20/5)": (0.75, 20, 5),
        "Olympique (1,5/40/10)": (1.5, 40, 10),
        "Ironman 70.3 (1,9/90/21,1)": (1.9, 90, 21.0975),
        "Ironman (3,8/180/42,2)": (3.8, 180, 42.195),
    }
    print("=== Formats existants : temps deterministes et probabilites de victoire ===")
    out["formats"] = {}
    for name, d in formats.items():
        T = totals(d, p)
        pr, _ = win_probs(d, P)
        out["formats"][name] = dict(T={k: T[k] for k in DISC}, P=pr)
        print(name, {k: hms(T[k]) for k in DISC}, {k: round(pr[k], 3) for k in DISC})

    print("\n=== Format equitable (deterministe) ===")
    out["fair"] = {}
    for H in (2.0, 4.0, 8.0):
        d, _ = solve_fair(H, p, d0=(5 * H, 40 * H, 8 * H))
        T = totals(d, p)
        sp = splits(d, p)
        pr, _ = win_probs(d, P)
        share = [d_ / sum(d) for d_ in d]
        out["fair"][H] = dict(d=list(d), T=T, splits=sp, P=pr)
        print(f"H={H}h  d = {d.round(2)} km  P={ {k: round(pr[k], 3) for k in DISC} }")
        for k in DISC:
            print("   ", NAMES[k], [hms(x) for x in sp[k]], "total", hms(T[k]))

    print("\n=== Format equitable robuste (P = 1/3 chacun sous incertitude) ===")
    out["robust"] = {}
    for H in (2.0, 8.0):
        d0 = out["fair"][H]["d"]
        d, (pr, tw) = solve_robust(H, P, d0)
        out["robust"][H] = dict(d=list(d), P=pr, median_winner=tw)
        print(f"H={H}h  d = {d.round(2)} km  P={ {k: round(pr[k], 3) for k in DISC} } winner median {hms(tw)}")

    print("\n=== Sensibilite (H = 8 h) : distances equitables quand un parametre passe a min/max ===")
    base_d = np.array(out["fair"][8.0]["d"])
    sens = []
    for k in DISC:
        for j in DISC:
            if k == j:
                continue
            for lab, val in (("min", TAU[k][j][1]), ("max", TAU[k][j][2])):
                q = central(); q["tau"][k][j] = val
                d, _ = solve_fair(8.0, q, d0=base_d)
                sens.append((f"tau_{k}{j}", lab, val, list(d)))
    for j in DISC:
        for lab, val in (("min", BETA[j][1]), ("max", BETA[j][2])):
            q = central(); q["beta"][j] = val
            d, _ = solve_fair(8.0, q, d0=base_d)
            sens.append((f"beta_{j}", lab, val, list(d)))
    for lab, val in (("min", GAMMA[1]), ("max", GAMMA[2])):
        q = central(); q["gamma"] = val
        d, _ = solve_fair(8.0, q, d0=base_d)
        sens.append(("gamma", lab, val, list(d)))
    for s in sens:
        print(s[0], s[1], s[2], np.round(s[3], 1))
    out["sensitivity"] = sens

    # Format "equi-temps" : chaque segment prend le meme temps au meilleur specialiste
    print("\n=== Format equi-temps (comparaison) ===")
    from scipy.optimize import brentq
    for H in (2.0, 8.0):
        def dist(x):
            return [REF[j]["d"] * (x / REF[j]["T"]) ** (1 / p["beta"][j]) for j in DISC]
        x = brentq(lambda x: min(totals(dist(x), p).values()) - H * 3600, 600, 20000)
        d = dist(x)
        pr, _ = win_probs(d, P)
        print(f"H={H}h d = {np.round(d, 2)} km  P={ {k: round(pr[k], 3) for k in DISC} }")

    # Validation : triathlete elite (Laidlow, Roth 2026) vs predictions specialistes
    print("\n=== Validation : Laidlow, Challenge Roth 2026 ===")
    lw = dict(S=46 * 60 + 57, B=3 * 3600 + 54 * 60 + 58, R=2 * 3600 + 36 * 60 + 53)
    for idx, j in enumerate(DISC):
        el = seg_time_elite(j, formats["Ironman (3,8/180/42,2)"][idx], p["beta"][j])
        print(j, "specialiste frais", hms(el), "Laidlow", hms(lw[j]), "ratio vitesse", round(el / lw[j], 3))

    (ROOT / "results").mkdir(exist_ok=True)
    with open(ROOT / "results" / "results.json", "w") as f:
        json.dump(out, f, indent=1, default=float)

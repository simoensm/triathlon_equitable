"""
Triathlon equitable - programme lineaire resolu avec FICO Xpress (API Python).

Meme modele que optimisation/triathlon_equitable.mos, mais les allures p(k,j) sont
recalculees automatiquement a partir de model.py (Riegel + transfert + fatigue).
On resout une suite de programmes lineaires (programmation lineaire successive) :
  1. allures p(k,j) evaluees aux distances courantes
  2. PL : min z  s.c.  T_k - T_l <= z,  moyenne des T_k = H,  dmin <= d <= dmax
  3. on recommence avec les nouvelles distances jusqu'a convergence

Utilisation :
  pip install xpress            (inclut la licence Community, gratuite)
  python optimisation/triathlon_lp.py --hours 8 --community
  python optimisation/triathlon_lp.py --hours 2 --solver scipy   (sans Xpress)
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from model import DISC, NAMES, central, splits, totals, hms  # noqa: E402

DMIN = {"S": 0.75, "B": 20.0, "R": 5.0}     # au moins un format sprint
DMAX = {"S": 15.0, "B": 250.0, "R": 60.0}   # limites de securite / organisation


def paces(d, p):
    """Allure (s/km) de chaque specialiste dans chaque discipline, aux distances d."""
    sp = splits([d[j] for j in DISC], p)
    return {k: {j: sp[k][i] / d[j] for i, j in enumerate(DISC)} for k in DISC}


def solve_lp_xpress(pace, H):
    import xpress as xp
    prob = xp.problem("triathlon_equitable")
    prob.setControl("outputlog", 0)
    d = {j: prob.addVariable(name=f"d_{j}", lb=DMIN[j], ub=DMAX[j]) for j in DISC}
    z = prob.addVariable(name="z", lb=0)
    T = {k: xp.Sum(pace[k][j] * d[j] for j in DISC) for k in DISC}
    prob.addConstraint([T[k] - T[l] <= z for k in DISC for l in DISC if k != l])
    prob.addConstraint(xp.Sum(T[k] for k in DISC) / 3 == H)
    prob.setObjective(z, sense=xp.minimize)
    if hasattr(prob, "optimize"):   # Xpress >= 9.4
        prob.optimize()
    else:                           # versions plus anciennes
        prob.solve()
    sol = prob.getSolution([d[j] for j in DISC] + [z])
    return {j: sol[i] for i, j in enumerate(DISC)}, sol[-1]


def solve_lp_scipy(pace, H):
    import numpy as np
    from scipy.optimize import linprog
    P = np.array([[pace[k][j] for j in DISC] for k in DISC])
    A, b = [], []
    for k in range(3):
        for l in range(3):
            if k != l:
                A.append(list(P[k] - P[l]) + [-1.0])
                b.append(0.0)
    r = linprog([0, 0, 0, 1], A_ub=A, b_ub=b, A_eq=[list(P.sum(0) / 3) + [0]], b_eq=[H],
                bounds=[(DMIN[j], DMAX[j]) for j in DISC] + [(0, None)], method="highs")
    if not r.success:
        raise RuntimeError(r.message)
    return {j: r.x[i] for i, j in enumerate(DISC)}, r.x[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=8.0, help="duree cible H (heures)")
    ap.add_argument("--solver", choices=["xpress", "scipy"], default="xpress")
    ap.add_argument("--tol", type=float, default=1e-6)
    ap.add_argument("--community", action="store_true",
                    help="utiliser la licence Community fournie avec le paquet pip (ignore XPAUTH_PATH)")
    args = ap.parse_args()

    if args.community:
        # A faire AVANT d'importer xpress : il lit XPAUTH_PATH au chargement.
        import importlib.util
        import os
        spec = importlib.util.find_spec("xpresslibs")
        lic = Path(next(iter(spec.submodule_search_locations))) / "bin" / "community-xpauth.xpr" if spec else None
        if lic and lic.exists():
            os.environ["XPAUTH_PATH"] = str(lic)
            print(f"Licence Community : {lic}\n")
        else:
            print("Licence Community introuvable (paquet xpresslibs absent).\n")

    H = args.hours * 3600
    lp = solve_lp_scipy
    if args.solver == "xpress":
        try:
            import xpress as xp
            xp.problem("test_licence")   # echoue tout de suite si la licence est absente ou expiree
            lp = solve_lp_xpress
        except Exception as e:  # ImportError ou erreur de licence Xpress
            print(f"Xpress indisponible ({e}).\nRepli sur SciPy (HiGHS) : meme programme lineaire.\n")
            args.solver = "scipy"
    p = central()
    scale = args.hours / 8.0
    d = {"S": 3.8 * scale, "B": 180 * scale, "R": 42.195 * scale}  # depart : Ironman mis a l'echelle

    for it in range(1, 51):
        d_new, z = lp(paces(d, p), H)
        step = max(abs(d_new[j] - d[j]) / d[j] for j in DISC)
        print(f"iteration {it:2d} : nage {d_new['S']:6.2f} km  velo {d_new['B']:7.2f} km  "
              f"course {d_new['R']:6.2f} km  ecart PL {z:8.2f} s  variation {step:.2e}")
        d = d_new
        if step < args.tol:
            break

    T = totals([d[j] for j in DISC], p)
    print(f"\nDistances equitables pour H = {args.hours:g} h ({args.solver}) :")
    for j, lab in zip(DISC, ("Nage", "Velo", "Course")):
        print(f"  {lab:6s} {d[j]:7.2f} km")
    print("Temps (modele non lineaire) :")
    for k in DISC:
        print(f"  {NAMES[k]:22s} {hms(T[k])}")


if __name__ == "__main__":
    main()

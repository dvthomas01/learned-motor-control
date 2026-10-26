"""M3 diagnostic: are oracle gains stable on the linear plant, or does the nonlinear plant
(current saturation, tanh friction) hold an otherwise unstable loop together?

Linear plant = saturation and Coulomb friction off, compliance and viscous damping kept
(same as B1 tuning). Spectral radius of the full discrete PID loop; > 1 means unstable.
Covers every oracle result saved so far: the gain-range check (200 random cases), the
light-load check, and the B2 table at its bins' lower edge, center, and upper edge.
Writes experiments/results/m3_linear_stability.csv.

    python scripts/m3_linear_stability_check.py
"""

from __future__ import annotations

import csv
import subprocess
from pathlib import Path

import numpy as np
import yaml

from gaingen.baselines.zn import linear_zn_config, pid_closed_loop_radius
from gaingen.config import compliance_mode, load_config

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "results"
UNSTABLE = 1.0 + 1e-9


def _read(name):
    with (RESULTS / name).open() as f:
        return list(csv.DictReader(line for line in f if not line.startswith("#")))


def main() -> None:
    cfg = load_config()
    lin = linear_zn_config(cfg)
    rows = []
    for r in _read("m3_gain_range_check.csv"):
        rows.append(("range_check", float(r["J_L"]), [float(r[k]) for k in ("K_p", "K_i", "K_d")], r["passed"] == "True"))
    for r in _read("m3_light_load.csv"):
        rows.append((f"light_load/{r['spec']}", float(r["J_L"]), [float(r[k]) for k in ("K_p", "K_i", "K_d")], r["passed"] == "True"))
    table = yaml.safe_load((RESULTS / "m3_b2_table.yaml").read_text())
    for b in table["bins"]:
        lo, hi = b["J_L_lo"], b["J_L_hi"]
        for J in (lo, np.sqrt(lo * hi), hi):
            rows.append((f"b2/bin{b['bin']}", float(J), b["gains"], bool(b["passed"])))

    out_rows = []
    for source, J, g, passed in rows:
        rad = pid_closed_loop_radius(lin, J, np.array(g))
        out_rows.append({"source": source, "J_L": J, "K_p": g[0], "K_i": g[1], "K_d": g[2], "oracle_passed": passed,
                         "radius": rad, "unstable": rad > UNSTABLE, "compliance_omega": compliance_mode(cfg.plant, J)[0]})

    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    with (RESULTS / "m3_linear_stability.csv").open("w", newline="") as f:
        f.write(f"# commit {commit}; linear plant = saturation and Coulomb friction off\n")
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)

    print(f"{'source':>22} {'n':>4} {'passed':>6} {'unstable':>8} {'unstable & passed':>17}")
    for src in dict.fromkeys(r["source"] for r in out_rows):
        s = [r for r in out_rows if r["source"] == src]
        print(f"{src:>22} {len(s):4d} {sum(r['oracle_passed'] for r in s):6d} {sum(r['unstable'] for r in s):8d} "
              f"{sum(r['unstable'] and r['oracle_passed'] for r in s):17d}")
    rc = [r for r in out_rows if r["source"] == "range_check" and r["oracle_passed"]]
    J = np.array([r["J_L"] for r in rc])
    u = np.array([r["unstable"] for r in rc])
    edges = np.geomspace(cfg.load.J_L_train_min, cfg.load.J_L_train_max, 6)
    print("\nrange-check passing cases, unstable share by load bin:")
    for a, b in zip(edges[:-1], edges[1:]):
        m = (J >= a) & (J <= b)
        print(f"  [{a:.4g}, {b:.4g}]: {u[m].sum()}/{m.sum()}")
    radii = np.array([r["radius"] for r in rc])
    print(f"radius of passing range-check cases: median {np.median(radii):.4f}, max {radii.max():.4f}")


if __name__ == "__main__":
    main()

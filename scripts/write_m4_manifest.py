"""Write experiments/results/m4_3m/MANIFEST.csv for every best and final checkpoint."""

from __future__ import annotations

from pathlib import Path

from gaingen.checkpoints import manifest_row, write_manifest

ROOT = Path(__file__).resolve().parents[1]
M4 = ROOT / "experiments" / "results" / "m4_3m"
VARIANTS = ("pass_fail", "graded")
SEEDS = range(5)
KINDS = ("best", "final")


def main() -> None:
    rows = []
    for variant in VARIANTS:
        for seed in SEEDS:
            run = M4 / variant / f"seed{seed}"
            ev = run / "eval.csv"
            for kind in KINDS:
                z = run / f"{kind}.zip"
                if not z.is_file() or not ev.is_file():
                    raise FileNotFoundError(z if not z.is_file() else ev)
                rows.append(manifest_row(variant, seed, kind, ev, z, ROOT))
    dest = write_manifest(rows, M4 / "MANIFEST.csv")
    print(f"wrote {len(rows)} rows -> {dest.relative_to(ROOT)}")
    for r in rows:
        print(
            f"  {r['variant']:10s} seed{r['seed']} {r['kind']:5s} "
            f"t={r['episodes']:>8s} feas={float(r['success_feasible']):.4f}"
        )


if __name__ == "__main__":
    main()

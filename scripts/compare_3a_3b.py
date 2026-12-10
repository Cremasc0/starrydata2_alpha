"""Phase 3A vs Phase 3B comparison table (reads only results/*.json)."""
import json
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[1] / "results"


def fmt(x, n=4):
    return "n/a" if x is None else f"{x:.{n}f}"


def best_of(entry, key="best"):
    return (entry or {}).get(key)


def main():
    v1 = json.loads((R / "pysr_results_v1.json").read_text())
    v2 = json.loads((R / "pysr_results_v2.json").read_text())

    print("=" * 78)
    print("PHASE 3A  (niterations=80,  raw units, maxsize=12)")
    print("=" * 78)
    for t in ["A", "B"]:
        e = v1["tracks"].get(t)
        if not e:
            continue
        print(f"Track {t}: runtime={e['runtime_s']}s  pareto={e['n_pareto_equations']}")
        for c in (e.get("candidates") or [])[:3]:
            print(f"  cx={c['complexity']:2d} MAE={c['oof']['MAE']:.4f} "
                  f"R2={c['oof']['R2']:+.4f} gain={c['oof']['gain_pct_vs_train_mean']:+.2f}% "
                  f"| {c['sympy']}")

    print()
    print("=" * 78)
    print("PHASE 3B  (niterations=1200, O(1) units, maxsize=14)")
    print("=" * 78)
    print(f"dev rows={v2['dev_rows']}  with 300K={v2['n_with_kappa300']}")
    for t in ["A", "B"]:
        e = v2["tracks"].get(t)
        if not e:
            continue
        print(f"\nTrack {t}: runtime={e['runtime_s']}s  pareto={e['n_pareto']}  "
              f"n={e['n_rows']}")
        print(f"  train_mean MAE={e['baseline_train_mean']['MAE']:.4f} "
              f"R2={e['baseline_train_mean']['R2']:+.4f}")
        for c in (e.get("candidates") or []):
            print(f"  cx={c['complexity']:2d} MAE={c['oof']['MAE']:.4f} "
                  f"RMSE={c['oof']['RMSE']:.4f} R2={c['oof']['R2']:+.4f} "
                  f"gain={c['oof']['gain_pct_vs_train_mean']:+.2f}% "
                  f"sanity={c['sanity']['pass']} "
                  f"pos={c['stability']['folds_with_positive_R2']}/5 "
                  f"consts={c['n_free_constants']}")
            print(f"      {c['sympy']}")
        b12 = e.get("best_le12")
        b14 = e.get("best_le14")
        if b12:
            print(f"  BEST<=12: cx={b12['complexity']} MAE={b12['oof']['MAE']:.4f} "
                  f"gain={b12['oof']['gain_pct_vs_train_mean']:+.2f}%")
        if b14:
            print(f"  BEST<=14: cx={b14['complexity']} MAE={b14['oof']['MAE']:.4f} "
                  f"gain={b14['oof']['gain_pct_vs_train_mean']:+.2f}%")
        fb = e.get("fallback_composite")
        if fb:
            print(f"  COMPOSITE (B where anchor, A otherwise): "
                  f"MAE={fb['oof']['MAE']:.4f} R2={fb['oof']['R2']:+.4f} "
                  f"gain={fb['oof']['gain_pct_vs_train_mean']:+.2f}%  "
                  f"[{fb['n_from_B']} from B, {fb['n_from_A']} from A]")

    print()
    print("VERDICT:", json.dumps(v2.get("verdict"), indent=2))
    print("errors:", json.dumps(v2.get("errors", {})))


if __name__ == "__main__":
    main()

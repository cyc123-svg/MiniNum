"""Print the n=2000 naive-vs-optimized table and fitted slopes from the last benchmark run.

Run after `python -m benchmarks.run`:  python -m benchmarks.summary
Use the output to refresh the numbers in docs/COMPLEXITY_REPORT.md and the slides.
"""
import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "benchmarks"

# (problem, naive algorithm, optimized algorithm)
PAIRS = [
    ("duplicates", "nested", "hash"),
    ("pair_sum", "nested", "hash"),
    ("range_queries", "scan", "prefix"),
    ("moving_sum", "scan", "sliding"),
    ("sorting", "bubble", "merge"),
    ("frequency", "nested", "hash"),
    ("median", "sort", "quickselect"),
    ("top_k", "sort", "heap"),
]


def main():
    with (OUT / "measurements.csv").open() as f:
        rows = list(csv.DictReader(f))
    cell = {(r["problem"], r["algorithm"], int(r["n"])): r for r in rows}
    n = max(int(r["n"]) for r in rows if r["problem"] == "sorting")

    print(f"| Problem (n={n:,}) | Naive ms | Optimized ms | Speedup | Naive peak bytes | Optimized peak bytes |")
    print("|---|---:|---:|---:|---:|---:|")
    for problem, naive, fast in PAIRS:
        a, b = cell[(problem, naive, n)], cell[(problem, fast, n)]
        ta, tb = float(a["seconds"]) * 1e3, float(b["seconds"]) * 1e3
        print(f"| {problem} ({naive} → {fast}) | {ta:.3f} | {tb:.3f} | {ta / tb:.1f}× "
              f"| {int(a['peak_bytes']):,} | {int(b['peak_bytes']):,} |")

    m = max(int(r["n"]) for r in rows if r["problem"] == "matrix")
    times = ", ".join(f"{alg} {float(cell[('matrix', alg, m)]['seconds']) * 1e3:.3f} ms"
                      for alg in ("ijk", "ikj", "blocked"))
    print(f"\nMatrix order {m}: {times}")

    print("\n| Problem | Algorithm | Theory | Measured log-log slope |")
    print("|---|---|---|---:|")
    with (OUT / "slopes.csv").open() as f:
        for r in csv.DictReader(f):
            print(f"| {r['problem']} | {r['algorithm']} | {r['theory']} | {r['measured_slope']} |")


if __name__ == "__main__":
    main()

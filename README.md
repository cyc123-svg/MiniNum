# MiniNum

**An educational numerical computing engine built in Python, with explicit algorithm design, complexity analysis and reproducible experiments.**

![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white) ![Project version 1.0.0](https://img.shields.io/badge/version-1.0.0-555) ![Core-implementation](https://img.shields.io/badge/core-pure%20Python-555)

MiniNum implements a small NumPy-inspired array abstraction using ordinary Python lists, shape metadata and row-major strides. It connects data structures and algorithmic reasoning to a complete scientific data-analysis workflow, with baseline/optimized implementations, correctness tests, runtime and memory measurements, and an application to historical sunspot observations.

This is an individual M1 engineering project by **Yuchen Cai**, developed in the International Track in Electrical Engineering (E3A), Université Paris-Saclay / Université d'Évry. It is an educational implementation, not a production replacement for NumPy. The numerical algorithms do not call NumPy; Matplotlib is used for rendering and NumPy is an optional test oracle (Matplotlib itself depends on NumPy).

## Highlights

- **Array engine:** multidimensional flat storage, negative indexing, slicing, reshaping, broadcasting and elementwise arithmetic.
- **Numerical methods:** axis reductions, Welford population variance, dot products and three classical matrix multiplication kernels.
- **Algorithm engineering:** merge sort, randomized three-way quicksort and quickselect, a hand-written binary heap, hashing, prefix sums, difference arrays and sliding windows.
- **Scientific workflow:** CSV import/export, missing-value handling, normalization, descriptive statistics and four types of visualizations.
- **Evaluation:** 22 test cases, eight baseline/optimized comparisons, 98 archived benchmark measurements and ten runtime plots.

## Quick start

From the cloned or extracted repository root, using Python 3.10 or later:

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -e '.[test]'
python -m pytest -q
```

```python
from mininum import Array
from mininum.ranges import moving_average, range_sums

x = Array([[1, 2, 3], [4, 5, 6]])
y = x + Array([10, 20, 30])

print(y.to_list())                # [[11, 22, 33], [14, 25, 36]]
print(y.mean(axis=0).to_list())    # [12.5, 23.5, 34.5]
print((x @ x.T).to_list())         # [[14, 32], [32, 77]]
print(moving_average([2, 4, 6, 8], 2))  # [3.0, 5.0, 7.0]
print(range_sums([2, 4, 6, 8], [(0, 2), (1, 4)]))  # [6, 18]
```

See the [API reference](docs/API.md) for supported operations, validation rules and complexity bounds.

## Architecture

```mermaid
flowchart TD
    U[User code / scientific example] --> A[Array API]
    A --> S[Flat storage / shape / strides]
    A --> O[Broadcasting and statistics]
    A --> L[Linear algebra and selection]
    U --> R[Range algorithms and hashing]
    U --> I[CSV cleaning and normalization]
    U --> P[Plot data and Matplotlib rendering]
    T[Tests and benchmarks] -. validate .-> A
    T -. validate .-> R
    T -. validate .-> L
```

The central storage invariant is `prod(shape) == len(data)`. Right-aligned broadcasting uses zero strides for singleton axes rather than replicating the input. Slices and reshapes return independent copies, simplifying ownership at the cost of allocations.

## Algorithm performance

| Problem | Baseline → optimized technique | Time complexity (baseline → optimized) | Measured speedup at n=2,000 |
|---|---|---|---:|
| Duplicate detection | Nested comparisons → hash set | O(n²) → expected O(n) | 1,252.3× |
| Pair sum | Nested pairs → complement dictionary | O(n²) → expected O(n) | 429.6× |
| Range queries | Repeated scans → prefix sums | O(nq) → O(n+q) | 41.9× |
| Moving sum | Repeated windows → rolling update | O((n-w+1)w) → O(n) | 30.5× |
| Sorting | Bubble sort → merge sort | O(n²) → O(n log n) | 32.8× |
| Frequency count | Nested counts → hash map | O(nu) → expected O(n) | 988.0× |
| Median | Full sort → quickselect | O(n log n) → expected O(n) | 3.8× |
| Top-k | Full sort → size-k min-heap | O(n log n) → O(n log(k+1)) | 35.4× |

Here q is the number of range queries, w the window width, u the number of unique values, and k the number of retained items. The archived experiments use q=n, w=floor(n/4), u=n and k=10 where applicable. Hashing and randomized selection bounds are expected, not worst-case guarantees.

<p align="center">
  <img src="results/benchmarks/moving_sum.png" width="48%" alt="Log-log runtime comparison of scanning and sliding-window moving sums">
  <img src="results/benchmarks/range_queries.png" width="48%" alt="Log-log runtime comparison of scanning and prefix-sum range queries">
</p>

The values above come from the supplied archived benchmark run on macOS ARM / Python 3.10.22; each algorithm was warmed up and timed three times (median), with peak Python allocations measured separately by `tracemalloc`. Inputs are generated outside the timing interval. Speedups compare the project's educational baselines on specific workloads, not NumPy or optimized native libraries. Hashing may use more memory; matrix loop reorderings and blocking do not change cubic asymptotic complexity.

Reproduce the experiments locally (this overwrites the bundled benchmark outputs with your machine's results):

```bash
python -m benchmarks.run
python -m benchmarks.summary
```

Read the [complexity report](docs/COMPLEXITY_REPORT.md), [raw measurements](results/benchmarks/measurements.csv), [fitted slopes](results/benchmarks/slopes.csv) and [original environment](results/benchmarks/environment.json).

## Scientific case study: historical sunspot activity

The integrated example processes 309 annual observations from 1700–2008. It validates the original data, demonstrates median imputation on a separately corrupted copy, and computes descriptive statistics, unusual observations and an 11-year trailing mean from the original observations. The underlying data are public domain according to the upstream metadata; see [dataset attribution](data/README.md).

<p align="center">
  <img src="results/demo/01_trend.png" width="90%" alt="Annual sunspot activity and 11-year trailing moving average from 1700 to 2008">
</p>

<p align="center">
  <img src="results/demo/02_histogram.png" width="48%" alt="Histogram of annual sunspot activity">
  <img src="results/demo/03_lag_scatter.png" width="48%" alt="Adjacent-year sunspot activity scatter plot">
</p>

```bash
python -m examples.sunspots
```

The archived run reports mean activity 49.75, median 40.0 and maximum 190.2 (1957). These are descriptive statistics for the bundled historical series, not a forecasting model or a new scientific discovery. See [summary JSON](results/demo/summary.json) and [all demo outputs](results/demo/).

## Repository structure

```text
mininum/           Core library: arrays, statistics, algorithms, I/O, plotting
benchmarks/        Runtime, peak-allocation and scaling experiments
examples/          End-to-end sunspot analysis
tests/            Automated correctness and edge-case tests
data/             Historical data and attribution
docs/             API, design, complexity analysis and phase guide
phases/           Script to regenerate cumulative learning checkpoints
results/          Archived benchmark and application outputs
.github/workflows/ Continuous integration
```

| Documentation | Purpose |
|---|---|
| [Design](docs/DESIGN.md) | Architecture, ownership and data contracts |
| [API reference](docs/API.md) | Operations, exceptions and complexity |
| [Complexity report](docs/COMPLEXITY_REPORT.md) | Correctness arguments and empirical evaluation |
| [Phase guide](docs/PHASE_GUIDE.md) | Fifteen reconstructed development stages (00–14) |
| [Engineering reflection](docs/REFLECTION_AND_LOG.md) | Implementation decisions, trade-offs and contributions |

Generate the optional cumulative learning snapshots with `python phases/build_checkpoints.py`. The generated directories are excluded from version control to avoid duplicating the source; they are reconstructed from the final code, not an original chronological Git history.

## Limitations and future work

MiniNum uses Python objects rather than a contiguous native numeric buffer. No views, in-place mutation, general advanced indexing, scalar arrays, complex data types, GPU acceleration or complete NumPy compatibility are provided. Floating-point rounding can affect results; nonfinite inputs should be cleaned before numerical operations. Future directions include shared-storage views, a native array backend, and more comprehensive numerical and property-based tests.

## Author and licensing

Yuchen Cai · Educational engineering project, 2026.

The repository is intended for portfolio and educational review. No open-source license has been assigned to the project code in this distribution. Public visibility alone does not grant permission to reuse or redistribute it. The bundled public-domain dataset has separate attribution in `data/README.md`.

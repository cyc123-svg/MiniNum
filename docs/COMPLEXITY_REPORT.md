# MiniNum — Algorithm correctness, complexity and empirical evaluation

## Abstract
MiniNum implements a row-major numeric array with fixed-rank constant-time indexing, broadcasting, reductions, classical matrix algorithms, range operations, CSV cleaning and four plot types using pure Python. Eight naive/optimized pairs are compared empirically; all tested outputs agree with baseline implementations. The integrated example analyzes 309 annual sunspot observations from 1700–2008.

## Architecture and representation
The source follows a layered architecture: user program → public Array API → flat storage, shape and strides → algorithms/statistics/linalg/io/plot. Python lists own numeric references; arrays and slices are copies. The invariant product(shape)=length(data) is enforced at construction, so row-major offset is in bounds for validated indices. At fixed rank, computing offset is constant time; a copied slice is linear in its output. Broadcasting uses stride zero along expanded dimensions, avoiding a replicated input. Arbitrary rank has additional O(d) index mapping and O(d²) stride computation. See DESIGN.md and API.md for contracts and full complexity bounds.

## Correctness and complexity of optimization pairs
| Problem | Naive / optimized | Time (naive → optimized) | Extra space (excluding returned output) |
|---|---|---|---|
| Duplicates | nested comparisons / set | O(n²) → expected O(n) | O(1) → O(u) |
| Pair sum | nested pairs / complement dict | O(n²) → expected O(n) | O(1) → O(u) |
| Range queries | slice+sum / prefix | O(nq) → O(n+q) | O(n) slice → O(n) prefix |
| Moving sum | rescan / sliding update | O((n-w+1)w) → O(n) | O(w) slice → O(w) initial slice; O(1) rolling state |
| Sorting | bubble / merge | O(n²) → O(n log n) | O(n) copies → O(n) peak |
| Frequency | nested counts / dictionary | O(nu) → expected O(n) | O(u) dictionary output in both; optimized O(1) scalar state aside from output |
| Median | merge sort / quickselect | O(n log n) → expected O(n) | O(n) → O(n) working copy |
| Top-k | merge sort / size-k heap | O(n log n) → O(n log k) | O(n) → O(k) |

1. **Duplicates.** Before iteration j, the set contains precisely the values at indices < j. A membership hit is equivalent to a previous equal value. At most n insertions/lookups. Hash collisions are resolved by Python's hash table through probing and equality comparisons; expected O(1) lookup does not guarantee worst-case O(1).
2. **Pair sum.** At j the dictionary holds earliest indices of values encountered before j. If target−x[j] exists, a valid pair with i<j exists; if a valid pair exists, it is discovered at its later endpoint. This exact algebra assumes exact arithmetic (integer benchmark); floating-point subtraction can round.
3. **Range queries.** Inductively P[i]=sum(A[0:i]). Subtraction cancels the shared prefix, yielding sum(A[l:r]); the empty interval gives zero. O(n) preprocessing and O(1) per query. Floating-point sums can differ slightly from direct accumulation.
4. **Moving sum.** First window is correct by direct sum. Replacing outgoing with incoming value maintains the invariant S_i = sum(A[i:i+w]); induction gives every window. Floating-point roundoff may accumulate; test integer equality and approximate floats.
5. **Sorting.** Bubble moves the largest unsorted element to the end each pass; merge sort recursively sorts both halves, then removes the smaller front element while preserving sorted prefix and stability for ties. Recurrence T(n)=2T(n/2)+O(n) gives O(n log n). Quicksort's three-way partition establishes less/equal/greater regions; expected balanced splits give O(n log n), pathological pivot sequences O(n²). Quickselect discards the region not containing rank k, expected O(n) and worst O(n²). Heap top-k (hand-written binary min-heap, `_sift_up`/`_sift_down`) keeps the invariant that the heap holds the k largest values seen so far with the smallest of them at the root; if the next x exceeds the root, it replaces the root and sifts down. Each step costs O(log k), so O(n log(k+1)) for k≥1 and O(k) storage, versus O(n log n) for the sort-based baseline `top_k_sort`.
6. **Median.** The baseline sorts with MiniNum merge sort and reads the middle element(s). Quickselect partitions around a random pivot and recurses only into the side containing rank n//2, so expected work is n + n/2 + n/4 + … = O(n); an unlucky pivot sequence gives O(n²).
7. **Frequency.** After processing j values, dictionary count for v equals its occurrences among first j values. Increment one entry per observation. Nested scans count each distinct key independently; sort-and-scan groups equal keys contiguously, O(n log n). Both comparisons are measured.

## Numerical stability and matrix locality
Population variance E[X²]−E[X]² loses precision when large nearly equal terms cancel. Welford maintains a running mean and centered M2, avoiding that subtraction; for [10^12+1,10^12+2,10^12+3], Welford yields 2/3. Both are linear time, constant auxiliary state. Matrix multiplication `ijk`, `ikj`, and blocked kernels accumulate each required product exactly once; O(mkn) time and O(mn) result. ikj accesses B row-contiguously and reuses A[i,r]. Blocking may improve locality in contiguous storage, but Python list/object overhead means it is not guaranteed to win. At matrix order 64 the measured median times were 31.177 ms (ijk), 31.283 ms (ikj), and 37.907 ms (blocked): in pure Python the three kernels are within noise of each other, because list indexing and interpreter overhead dominate over cache effects.

## Benchmark protocol and results
`python -m benchmarks.run` generates inputs outside timed regions, verifies equality before measuring, warms up once, times three trials with perf_counter and reports median. A separate tracemalloc trial measures peak Python allocations, not total process RSS. Seed 123; unique shuffled integers for full duplicate scans and impossible target −1 for full pair scans; range q=n, window floor(n/4), top-k with k=10. Quadratic methods use 100, 300, 1,000, 2,000 to bound runtime; linear scaling through 1,000,000 and matrix orders 8–64. Environment and raw 98 cases are in `results/benchmarks/environment.json` and `measurements.csv`. Ten log-log figures accompany the CSV; each shows a dashed theoretical curve (O(n), O(n log n), O(n²) or O(n³)) anchored at the largest measured size, and the legend gives the least-squares log-log slope of the measured points (`slopes.csv`). `python -m benchmarks.summary` prints the tables below from the CSV files.

| Problem (n=2,000) | Naive ms | Optimized ms | Speedup | Naive peak bytes | Optimized peak bytes |
|---|---:|---:|---:|---:|---:|
| duplicates (nested → hash) | 58.857 | 0.047 | 1252.3× | 372 | 164,104 |
| pair_sum (nested → hash) | 44.535 | 0.104 | 429.6× | 292 | 141,812 |
| range_queries (scan → prefix) | 9.619 | 0.230 | 41.9× | 80,204 | 144,488 |
| moving_sum (scan → sliding) | 2.480 | 0.081 | 30.5× | 59,020 | 54,804 |
| sorting (bubble → merge) | 92.776 | 2.830 | 32.8× | 16,284 | 80,636 |
| frequency (nested → hash) | 69.033 | 0.070 | 988.0× | 110,736 | 110,696 |
| median (sort → quickselect) | 2.870 | 0.753 | 3.8× | 80,636 | 18,972 |
| top_k (sort → heap) | 2.874 | 0.081 | 35.4× | 80,636 | 224 |

In the bundled benchmark snapshot, the quadratic baselines have fitted slopes of 1.76–2.03; hash, prefix, sliding-window and quickselect variants have slopes of 0.90–0.97. Merge sort and quicksort measure 1.12 and 1.07, while the matrix kernels measure 2.88–2.95. Heap top-k has a slope of 0.51 over this limited input range with k=10; this is not evidence of sublinear asymptotic complexity. Fixed overhead and the number of heap replacements affect these fits. At matrix order 64, ijk, ikj and blocked measure 22.101, 16.738 and 19.365 ms respectively. These values refer to the archived macOS/ARM run, not the CI environment or a new timing run.

The results support the expected direction on these workloads, not universal speedup guarantees: duplicates and pair sum can exit early; hash maps allocate more memory; small inputs are influenced by overhead. Median and top-k gain less than the quadratic pairs because their baselines are already O(n log n). Built-in Python sorting is included as a reference and is much faster than the educational pure-Python sorting implementations. Compare runtime growth and measured memory, not only a single speedup. Curves: `duplicates.png`, `pair_sum.png`, `range_queries.png`, `moving_sum.png`, `sorting.png`, `frequency.png`, `median.png`, `top_k.png`, `linear_scaling.png`, `matrix.png`.

## Testing
22 pytest cases passed in the original recorded run, covering all modules, negative and invalid indexes, ragged/incompatible shapes, division by zero, empty/singleton arrays, sorted/reverse input, duplicates, missing values, plot boundary, 100,000 elements, randomized algebraic identities, heap top-k checked against the sort baseline for every k, and an optional NumPy oracle. No NumPy is imported by library modules. C allocation failures do not apply. Tests are finite and do not guarantee exhaustive behavior; nonfinite data must be cleaned before numerical algorithms.

## Integrated application
Dataset: annual sunspot activity 1700–2008, 309 observations, from statsmodels' bundled NOAA-attributed data (see data/README.md). Original data contains no invalid observations. A separate fault-injected copy contains two deliberately corrupted values; median imputation is demonstrated and written to CSV. The substantive analysis uses original valid observations. Mean 49.752, median 40, population variance 1631.117, std 40.387, min 0, max 190.2 (1957), 123 observations above mean, 18 flagged by |z|>2. These flags are not necessarily erroneous. Four plots show trend and 11-year trailing mean, histogram, adjacent-year scatter and above-mean counts by decade. Sorting is O(n log n), cleaning/statistics/filtering/moving averages O(n) except sort-based median, and histogram O(n+k); working output storage O(n+k). The demo compares moving-window sums directly on the data; results agree within 1e-8; raw times recorded in summary.json. No causal conclusions are drawn from descriptive statistics.

## Limitations and reproducibility
Python floats have rounding limits; nonfinite input must be cleaned; this project is an educational subset, not a drop-in NumPy replacement. No in-place mutation, C core, general advanced indexing, scalar arrays, views, GPU, or full dtype support. Benchmarks are machine-specific, and short runtime samples can vary. The individual reflection and contribution log are in `REFLECTION_AND_LOG.md`.

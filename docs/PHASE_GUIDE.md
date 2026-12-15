# Phase guide

Generate the cumulative learning checkpoints locally with `python phases/build_checkpoints.py` from the repository root. Each generated `phases/checkpoints/phase_XX/` contains the modules available at that phase. Run an individual checkpoint from its own directory, e.g. `cd phases/checkpoints/phase_07 && python demo.py`. These are reconstructed snapshots of the final code, not original Git commit history. Generated copies and transient logs are intentionally excluded from the public repository.

| Phase | Adds | Code | What the demo checks |
|---|---|---|---|
| 0 | Scope, data contract, API, architecture, plan | `docs/DESIGN.md` | Design document present |
| 1 | Flat storage + shape, nested-input flattening, validation, `reshape`, `flatten`, `copy`, `repr` | `array.py` (Phase 1 block) | Construction and reshape; incompatible shape rejected |
| 2 | Row-major strides, int/negative/tuple indexing, slicing, bounds checks | `array.py` (Phase 2 block) | Shape (2,3,4) → strides (12,4,1), index (1,2,3) → 23 |
| 3 | Element-wise arithmetic and comparisons, scalars, right-aligned broadcasting | `operations.py` | (2,2) + (2,) broadcast, scalar ops, comparisons |
| 4 | Reductions with `axis`, median, Welford variance, unique | `statistics.py` (+ `algorithms.py`, because the median sorts with `merge_sort`) | Axis mean; naive variance vs Welford on 10¹²+i |
| 5 | Linear/binary search, bubble/merge/quick sort, quickselect, duplicates, heap top-k | `algorithms.py` | Sorts agree, quickselect, top-k, binary search |
| 6 | Dot, transpose, identity, diagonal, mat-vec and mat-mat (`ijk`, `ikj`, `blocked`) | `linalg.py` | Product, transpose, diagonal; three kernels agree |
| 7 | Prefix sums, range sums, difference arrays, moving sum/average | `ranges.py` | Half-open range sum; sliding = naive moving sum |
| 8 | Frequency (nested/hash/sort-scan), contains, group_by, pair sum | `hashing.py` | Hash frequency = sort-scan frequency; pair sum |
| 9 | CSV load/save, missing mask, drop/fill, filter, map, min–max, L2, z-score | `io.py` | Invalid field → NaN → median fill; z-score |
| 10 | Histogram bins computed locally, axis ranges, line/scatter/bar/histogram | `plot.py` | Bin edges and counts; histogram figure |
| 11 | Naive vs optimized pairs | all modules | Duplicates, pair sum, ranges, moving sum, sorting, median, top-k agree |
| 12 | Automated tests | `tests/test_core.py` | Full pytest suite |
| 13 | Benchmarks with reference curves and fitted slopes | `benchmarks/run.py`, `benchmarks/summary.py` | 98 measured cases, 10 plots |
| 14 | Integrated analysis of real data | `examples/sunspots.py`, `data/sunspots.csv` | Cleaning, statistics, outliers, moving average, 4 plots |

The `# Phase N` comments in `array.py` mark where each phase's methods begin; the build script cuts the file at those markers.

# Phase 0 — MiniNum design proposal

**Goal:** build an educational numerical array engine and real-data analysis tool, not a full NumPy clone. Option A (pure Python). Python ≥3.10; Matplotlib for rendering only; NumPy only as optional test oracle.

**Data contract:** numeric Python real values (including bool), rank ≥1 with arbitrary practical dimensionality, nonnegative integer shape. Invariant `prod(shape) == len(flat_storage)`. NaN/nonfinite values may enter CSV arrays; clean them before numerical/sort/hash/plot operations. Scalar arrays, advanced indexing, mutation, views, complex values, dtype casting, GPU and C extensions are outside scope. Shape is immutable through public API; all returned arrays own a new flat list. Public `data` returns a copy. Negative indices and slices follow Python; indexing returns a scalar if every axis is indexed by integer. Arithmetic returns new arrays, broadcasting aligns trailing dimensions. Invalid shapes/axes/windows and unsupported types raise ValueError/TypeError; out-of-bounds raises IndexError; division by zero raises ZeroDivisionError. Empty sums/counts are zero; other empty reductions fail. Variance is population variance; unique preserves first occurrence; argmin/argmax return first index in the relevant flat/axis sequence.

**Architecture:**
```
examples/sunspots.py  /  user program
             |
         mininum.Array (public API)
             |
   array.py  (flat list, shape, strides, ownership)
             |
 operations | statistics | algorithms | linalg
 ranges | hashing | io | plot (local calculations)
             |
 Python list/dict/set, csv, math  | Matplotlib renderer
```

**Algorithm set:** linear/binary search, bubble/merge/randomized quicksort, quickselect, hand-written binary-heap top-k, hashing, prefix sums, difference arrays, sliding windows, matrix loop orders and blocking. Four or more optimization pairs validated before timing. Plots: line, scatter, bar, histogram. CSV: single numeric column, malformed or nonfinite field -> NaN; drop/fill; L2 normalization, min–max and z-score, constant scale output zero. No silent row alignment after independent drops; paired data uses a shared mask.

**Quality plan:** per-phase executable assertions, full pytest suite and optional NumPy comparisons; randomized identities; sorted/reverse input; empty/invalid/missing data; large arrays. Benchmark warmup, 3 repetitions median, separately measured tracemalloc peak, deterministic data outside timer. Cap quadratic sizes at 2,000, linear cases through 1,000,000. Objectives: linear hashing/ranges/windows, n log n sorting, cubic classical matrix multiplication; no absolute speed guarantee.

**Schedule (12 milestones):** 1 plan; 2 construction; 3 indexing; 4 arithmetic; 5 stats; 6 algorithms; 7 matrices; 8 prefix/hash; 9 cleaning; 10 plots; 11 optimization/testing/benchmark; 12 integrated demo/report/defense. Roles: array engine, algorithms, numerical/graphics, quality/integration. Individual project: all four roles are covered by one student (see REFLECTION_AND_LOG.md).

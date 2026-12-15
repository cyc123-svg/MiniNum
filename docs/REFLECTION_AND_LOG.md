# Individual reflection and contribution log

Yuchen Cai — engineering reflection and project contributions

## 1. Individual reflection

### The data structure is simpler than it looks

The core idea of MiniNum is that a multidimensional array is just a flat Python list plus a shape tuple. Everything else follows from one invariant, `prod(shape) == len(data)`, which is checked once in the constructor. After that, an index `(i0, …, id-1)` maps to the flat offset `Σ ik·sk`, where the row-major stride of an axis is the product of all the dimensions after it. For shape (2, 3, 4) this gives strides (12, 4, 1), and `strides` is a single line in `array.py`.

Broadcasting was the part I expected to be hardest, but it reduces to one observation: a dimension of size 1 can be read with stride 0. In `operations.py` the expanded strides are built with `0 if n==1 else s`, and then the same offset formula reads the "repeated" element without ever copying the smaller array. The rules (right-align the shapes, sizes must be equal or 1) fit in a ten-line `broadcast_shape`.

### Algorithms that look complicated but have very short code

Several algorithms in this project needed a page of explanation in the course notes but only a few lines of code once I understood the invariant behind them:

- **Prefix sums.** Building is `p.append(p[-1] + x)`; answering a half-open range query is `p[r] - p[l]`. The whole optimization from O(nq) to O(n + q) is that subtraction.
- **Sliding window.** The moving sum keeps one running value and updates it with `s += xs[i] - xs[i-w]`: add the element that enters, subtract the one that leaves. This turns O(nw) into O(n).
- **Pair sum.** Instead of testing all pairs, the loop asks whether `target - x` has already been seen, using a dictionary. Proving it correct only needs the invariant "the dictionary contains exactly the values before position j".
- **Welford variance.** The numerically stable version is three lines inside the loop (`delta`, update `mean`, update `m2`). The naive formula E[X²] − E[X]² gave 134217728 instead of 2/3 on 10¹²+1, 10¹²+2, 10¹²+3, which showed me that two formulas that are equal in algebra can behave very differently in floating point.
- **Quicksort and quickselect share one partition.** `_partition` is a three-way (less / equal / greater) partition. Quicksort pushes both sides on an explicit stack; quickselect keeps only the side that contains rank k. The difference between expected O(n log n) and expected O(n) is literally which sides are kept. Using an explicit stack instead of recursion also means an unlucky pivot sequence cannot hit Python's recursion limit.
- **Heap top-k.** I wrote the binary min-heap myself with `_sift_up` and `_sift_down` (children of i are 2i+1 and 2i+2). The heap keeps only the k best candidates, so each element costs O(log k) instead of sorting all n.
- **Histogram bins.** The bin index is `int((x - a) / w)`; the only subtle case is the maximum value, which would fall into bin k, so it is clamped with `min(bins-1, …)`. One pass over the data gives O(n + k) instead of scanning once per bin.

### Where short code hides cost

Short code is not always cheap code. Some lines look O(1) but are not: `sum(xs[l:r])` copies a slice and loops over it, `x in seen` is only *expected* O(1) because of hashing and can degrade with many collisions, and every returned `Array` owns a new list, so slicing costs O(k) memory. Writing the complexity table in `API.md` forced me to look at each line and ask what it really costs.

The benchmarks also showed the limits of Big-O alone. The three matrix kernels (`ijk`, `ikj`, `blocked`) all measured a log-log slope close to 3 and similar times, because in pure Python interpreter overhead dominates the cache effects that loop reordering and blocking are designed to exploit. Heap top-k with k = 10 measured a slope below 1 at small n because fixed overhead dominates. The fitted slopes (about 2 for the nested baselines, about 1 for the hash, prefix, sliding-window and quickselect versions) were the most convincing evidence that the optimizations change the growth rate and not just the constant.

### Correctness before speed

For every naive/optimized pair the benchmark first asserts that both versions return the same result, and only then times them. The tests check edge cases (empty and single-element arrays, sorted and reverse-sorted input, duplicates, invalid indexes, division by zero, missing CSV values) and properties such as `sum(a + b) = sum(a) + sum(b)` and `sort(sort(a)) = sort(a)`.

### Difficulties: understanding the array operations

At the start of the project I spent a lot of time understanding the array operations themselves, before writing any algorithm. The idea "flat list + shape" is easy to state, but it took me a while to see how every operation is a translation between the logical index and the flat offset. Indexing such as `a[1, :, 2]` on shape (2, 3, 4) only became clear when I worked through it by hand: each axis becomes a set of positions (`(1,)`, `range(3)`, `(2,)`), `itertools.product` enumerates every combination, and each combination is turned into an offset with the strides (12, 4, 1), giving the elements 14, 18 and 22. Once I understood this, slicing, negative indexes (add the axis length) and bounds checks were small additions to the same loop.

Reductions with `axis` were the next difficulty. The trick in `aggregate` is to loop over every index of the *output* shape and insert `slice(None)` at the reduced axis, so that `a[key]` returns exactly the line of values to reduce. Broadcasting needed the same kind of thinking: I first had to convince myself on paper that setting the stride of a size-1 dimension to 0 really reads the same element again, before I could trust the code.

### Difficulties: recursion and the return path

The part that took the most time was the recursive code. The logic of divide and conquer was clear to me on paper (split, solve the smaller problems, combine), but implementing it was slower, because the important work happens when the recursive calls *return*: I had to be precise about the base case, about what each call returns, and about how the returned results are combined on the way back up.

- **Nested-input flattening (`_unpack`).** The base case is a single number, which returns `([value], ())`. For a list, every child is unpacked first; then all children must have the same shape (otherwise the input is ragged), their flat lists are concatenated, and the shape is built on the way back as `(len(value),) + child_shape`. Understanding that the shape is constructed from the innermost level outwards, as the calls return, was the key step.
- **`to_list`.** This is the same recursion in the opposite direction: `build(axis, offset)` goes one axis deeper at each call, advances the offset by `i * stride`, and returns a scalar when every axis has been fixed. Writing `_unpack` and `to_list` as a pair helped me check each one against the other.
- **Merge sort.** The recursive call sorts the two halves; the real work is the merge that runs after both calls have returned, taking the smaller front element each time (and `<=` to keep the sort stable). Tracing a small list such as [5, 2, 3, 1] through the calls and the merges is what made the recurrence T(n) = 2T(n/2) + O(n) concrete for me.
- **Quicksort and quickselect without recursion.** After understanding the recursive version, I implemented quicksort with an explicit stack of `(lo, hi)` intervals. This made me see that the stack is exactly what the recursion was doing implicitly, and that quickselect is the same loop where only one interval is ever kept.

What helped most in both cases was working through very small examples by hand and writing a test for each one before moving on.

### What I would improve

- View-based slicing that shares storage with the original array, with explicit ownership rules, instead of copying every slice.
- An `axis` argument for `sort` (it currently sorts the flattened data and keeps the shape), and `-1` inference in `reshape`.
- More readable formatting and docstrings on every public function, so that the code can be followed without the API document.
- A C core for contiguous storage (Option B), to see whether loop reordering and cache blocking in matrix multiplication give the speedup that pure Python hides.

## 2. Contribution log

This is an individual project: I covered all four technical areas.

| Role | Work | Files |
|---|---|---|
| Array-engine developer | Flat storage, shape validation, strides, indexing, slicing, broadcasting | `array.py`, `operations.py` |
| Algorithm developer | Search, sorting, selection, heap top-k, hashing, prefix sums, sliding windows | `algorithms.py`, `hashing.py`, `ranges.py` |
| Numerical/graphics developer | Statistics, Welford variance, matrix kernels, CSV cleaning, plot calculations | `statistics.py`, `linalg.py`, `io.py`, `plot.py` |
| Quality/integration developer | Tests, benchmarks, documentation, sunspot demo, checkpoints | `tests/`, `benchmarks/`, `docs/`, `examples/`, `phases/` |

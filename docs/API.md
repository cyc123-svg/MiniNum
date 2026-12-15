# MiniNum API and complexity reference

Notation: n = input elements, d = rank, N = output elements, k = selection/slice/bin size as applicable, q = range queries, w = window length, u = unique keys. Bounds assume fixed rank and constant-cost numeric operations, comparisons and hashes. Auxiliary space excludes returned results unless noted; Python objects and arbitrary-precision integer costs are not modeled. The implementation uses copying, no mutation API. Internal underscore-prefixed helpers are not public. Inputs to numerical algorithms are finite real values unless explicitly documented otherwise; CSV can contain NaN until cleaned. Functions in algorithm modules take Python sequences (use `a.data`); Array methods accept Array or real scalar where appropriate.

## `mininum.Array`
| Public API | Contract | Time | Space / output |
|---|---|---|---|
| `Array(data, shape=None)` | Rectangular list/tuple or Array, infer or validate shape; rank ≥1; ragged/non-numeric invalid | O(n) fixed d | O(n) owning list |
| `shape`, `size`, `ndim`, `len(a)` | Tuple dimensions, element count, rank, first dimension | O(1) | O(1) |
| `strides` | Row-major stride tuple | O(d²) | O(d) |
| `data`, `copy()`, `flatten()` | Copy flat list, independent Array, 1-D copy | O(n) | O(n) |
| `to_list()`, `repr(a)` | Nested logical data / printable representation | O(n) fixed rank, plus empty-axis containers | O(n) plus containers/text |
| `reshape(*shape)` | Copy with compatible element count; tuple accepted, no -1 inference | O(n) | O(n) |
| `a[key]` | int/tuple/slice; negative indices and steps; scalar for all-int, otherwise copy | O(1) scalar fixed rank; O(k) slice | O(1) scalar; O(k) slice |
| `+,-,*,/,==,!=,<,<=,>,>=` | Array/scalar, right-aligned broadcast; reverse scalar arithmetic; result new Array; division by zero raises | O(N) fixed rank | O(N) |
| `bool(a)` | Always raises ValueError; use explicit reduction | O(1) | O(1) |
| `sum,min,max,mean,count,argmin,argmax(axis=None)` | Global or one axis; first tie index; count counts all elements; global sum/count empty zero; other empty reductions invalid | O(n) fixed rank | O(axis length) temporary if axis set; output O(N) |
| `variance,standard_deviation(axis=None)` | Population moments, Welford; empty invalid | O(n) | O(1) global; axis slice temporary |
| `median(axis=None)` | Merge-sort based, average middle two for even n; empty invalid | O(n log(n+1)) upper bound | O(n) global; axis temporary |
| `unique()` | First-occurrence order, finite hashable real values | expected O(n) | O(u) |
| `sort()` | Stable flattened ascending sort, preserves shape | O(n log(n+1)) | O(n) |
| `argsort()` | Stable flat indices of sorted values | O(n log(n+1)) | O(n) |
| `top_k(k)` | Descending k largest, 0 ≤ k ≤ n | O(n log(k+1)) for k≥1; O(1) k=0 | O(k) |
| `transpose()`, `T` | Rank-2 only | O(n) | O(n) |
| `dot(b)` | Same-length rank-1 vectors | O(n) | O(1) |
| `a @ b` | Rank-2 left; rank-1 or rank-2 right; matching inner size | O(mkn) for m×k × k×n | O(mn) |
| `from_csv(path,column)`, `to_csv(path,column='value')` | Read single numeric column / save rank-1 data | O(file length), O(n) output | O(n) read; O(1) save excluding I/O buffers |

## `operations`
- `broadcast_shape(a,b)`: right-align dimension tuples, one or equality required, otherwise ValueError. O(d) time/space.
- `elementwise(a,b,fn,reverse=False)`: call binary function per output element. O(N) time/output at fixed rank, plus function cost.

## `statistics`
- `aggregate(a,name,axis=None)`: same contracts and bounds as Array reductions above.
- `variance_naive(xs)`: E[X²]−E[X]², pedagogical baseline, O(n) time, O(1) auxiliary; empty invalid. `variance(xs)`: Welford, same asymptotic bounds with improved stability.
- `median(xs)`: uses MiniNum `merge_sort`, O(n log n) time/O(n) space (baseline for `median_select`). `unique(xs)`: first occurrences, expected O(n) time/O(u) space.

## `algorithms`
| Function | Result | Time | Auxiliary space (including input copy where relevant) |
|---|---|---|---|
| `linear_search(xs,target)` | First index or -1 | O(n) | O(1) |
| `binary_search(xs,target)` | First index or -1, sorted ascending input required | O(log n) | O(1) |
| `bubble_sort(xs)` | Sorted copy, early exit | O(n²) worst, O(n) best | O(n) copy |
| `merge_sort(xs,key=None)` | Stable sorted copy; optional comparison key | O(n log n) | O(n) peak |
| `quicksort(xs,seed=42)` | Random-pivot 3-way sorted copy | Expected O(n log n), worst O(n²) | O(n) copy + O(n) worst stack |
| `quickselect(xs,k,seed=42)` | Zero-based rank, invalid raises IndexError | Expected O(n), worst O(n²) | O(n) copy |
| `median_select(xs)` | Middle order statistic(s), empty invalid | Expected O(n), worst O(n²) | O(n) |
| `argsort(xs)` | Sorted index list | O(n log n) | O(n) |
| `duplicates_naive(xs)` | Whether repeated value exists | O(n²) worst | O(1) |
| `duplicates(xs)` | Same with set | Expected O(n), worst O(n²) | O(u) |
| `top_k_sort(xs,k)` | Baseline: merge sort, reverse, keep k | O(n log n) | O(n) |
| `top_k(xs,k)` | k largest in descending order using a hand-written size-k binary min-heap (`_sift_up`/`_sift_down`), range checked | O(n log(k+1)), O(1) if k=0 | O(k) |

## `linalg`
- `dot(a,b)` equal vectors, O(n)/O(1). `matrix_add(a,b)` equal rank-2 shapes, O(mn) time/output.
- `transpose(a)`, `identity(n)`, `diagonal(a)`: matrix transpose O(mn), identity O(n²), diagonal O(min(m,n)), output size same as time. Invalid dimensions raise ValueError.
- `matmul(a,b,method='ikj',block=16)`: rank-2 × rank-1/2, methods `ijk`, `ikj`, `blocked`, positive block size; O(mkn) time and O(mn) output/temporary; m or n zero allowed. Same arithmetic order per output element. No recursive optional variant.

## `ranges`
- `prefix_sums(xs)`: length n+1 including leading zero, O(n) time/output. `cumulative_sum(xs)`: n elements, O(n) time/output.
- `range_sum(p,l,r)`: half-open bounds 0≤l≤r≤n, O(1) time/space given prefix array. `range_sums(xs,queries)`: O(n+q) time, O(n) auxiliary, O(q) result. `range_sums_naive`: O(nq) worst and O(n) slice temporary, O(q) output.
- `difference_array(xs)`: first value then differences, O(n) time/output. `apply_range_updates(xs,updates)`: `(l,r,value)` adds to half-open interval; O(n+q) time/O(n) storage.
- `moving_sum_naive(xs,w)`: O((n-w+1)w) time/O(w) temporary. `moving_sum(xs,w)`, `moving_average(xs,w)`: O(n) time, O(w) initial slice temporary (O(1) rolling state); O(n-w+1) output. Window must be integer in [1,n].

## `hashing`
- `unique`, `duplicates`, `duplicates_naive`: imported functions as above.
- `frequency(xs)`, `histogram_count(xs)`: dict of exact discrete values/counts, expected O(n) time/O(u) storage. `frequency_naive`: O(nu) expected plus dict lookups, O(u); `frequency_sorted`: O(n log n) time/O(n+u) space.
- `contains(xs,target)`: build set then membership, expected O(n) time/O(u) storage.
- `group_by(xs,key)`: dict of key→list, expected O(n) excluding key-function cost, O(n) storage.
- `pair_sum_naive(xs,target)`: first found `(i,j)`, i<j, or None, O(n²)/O(1). `pair_sum`: expected O(n)/O(u), keeps earliest prior index. Worst-case hashing may be quadratic; finite integer/exactly represented values are preferred because subtraction can round in floating-point pair sums.

## `io`
- `load_csv(path,column)`, `save_csv(a,path,column='value')`: see Array CSV methods; invalid/malformed row → NaN, unknown column → ValueError, file errors propagate.
- `missing_mask(a)`, `drop_missing(a)`, `fill_missing(a,method='constant',value=0)`: nonfinite numbers treated as missing; rank 1; O(n) time/storage except median fill O(n log n); mean/median if no valid values raise ValueError.
- `filter_values(a,predicate)`, `map_values(a,fn)`: rank 1, O(n) time/output excluding callback cost.
- `minmax_scale(a)`, `normalize(a)`, `zscore(a)`: rank 1 nonempty finite; min–max, L2, population z-score respectively; constant denominator zero → zeros; O(n) time/output.

## `plot`
- `axis_range(xs)`: finite nonempty numeric list; 5% padding (constant: at least 1), O(n) time, O(1) auxiliary.
- `histogram_data(values,bins=10,density=False)`: returns `(edges,counts)` (or density), max value in last bin; constant range expanded; O(n+k) time/O(n+k) including conversion; O(k) bin arrays.
- `line(x,y=None,ax=None,**kwargs)` / `plot` alias, `scatter(x,y,ax=None,**kwargs)`, `bar(categories,frequencies,ax=None,**kwargs)`: Array or sequences, x optional for line; equal lengths; O(n) preparation and storage, backend rendering cost separate.
- `histogram(values,bins=10,density=False,ax=None,**kwargs)`: invokes local histogram_data, renders bars; O(n+k) preparation/space; returns Matplotlib Axes. All plot functions return Axes, accept optional existing axes, and do not call show; save with `ax.figure.savefig(...)`.

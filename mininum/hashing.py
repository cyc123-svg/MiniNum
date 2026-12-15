"""Phase 8: expected linear-time hash algorithms."""
from .algorithms import duplicates,duplicates_naive,merge_sort
from .statistics import unique

def frequency(xs):
    out={}
    for x in xs: out[x]=out.get(x,0)+1
    return out

def frequency_naive(xs):
    out={}
    for x in xs:
        if x not in out: out[x]=sum(y==x for y in xs)
    return out

def frequency_sorted(xs):
    out={}; prev=None; count=0
    for x in merge_sort(xs):
        if count and x!=prev: out[prev]=count; count=0
        prev=x; count+=1
    if count: out[prev]=count
    return out

def contains(xs,target): return target in set(xs)

def group_by(xs,key):
    out={}
    for x in xs: out.setdefault(key(x),[]).append(x)
    return out

def pair_sum_naive(xs,target):
    for j,x in enumerate(xs):
        for i in range(j):
            if xs[i]+x==target: return i,j
    return None

def pair_sum(xs,target):
    seen={}
    for j,x in enumerate(xs):
        if target-x in seen: return seen[target-x],j
        seen.setdefault(x,j)
    return None

def histogram_count(xs): return frequency(xs)

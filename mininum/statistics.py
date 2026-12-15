"""Phase 4: population statistics, Welford variance, axis reductions."""
from math import sqrt
from itertools import product
from .array import Array
from .algorithms import merge_sort

def unique(xs):
    seen=set(); out=[]
    for x in xs:
        if x not in seen: seen.add(x); out.append(x)
    return out

def variance_naive(xs):
    if not xs: raise ValueError('empty data')
    return sum(x*x for x in xs)/len(xs)-(sum(xs)/len(xs))**2

def variance(xs):
    if not xs: raise ValueError('empty data')
    mean=m2=0.0
    for i,x in enumerate(xs,1):
        delta=x-mean; mean+=delta/i; m2+=delta*(x-mean)
    return m2/len(xs)

def median(xs):
    if not xs: raise ValueError('empty data')
    s=merge_sort(xs); n=len(s)  # own O(n log n) sort; median_select is the expected O(n) version
    return s[n//2] if n%2 else (s[n//2-1]+s[n//2])/2

def _reduce(xs,name):
    if name=='sum': return sum(xs)
    if name=='count': return len(xs)
    if not xs: raise ValueError('empty reduction')
    if name=='min': return min(xs)
    if name=='max': return max(xs)
    if name=='mean': return sum(xs)/len(xs)
    if name=='median': return median(xs)
    if name=='variance': return variance(xs)
    if name=='standard_deviation': return sqrt(variance(xs))
    if name=='argmin': return min(range(len(xs)),key=xs.__getitem__)
    if name=='argmax': return max(range(len(xs)),key=xs.__getitem__)
    raise ValueError('unknown reduction')

def aggregate(a,name,axis=None):
    if axis is None: return _reduce(a._data,name)
    if not isinstance(axis,int) or not -a.ndim<=axis<a.ndim: raise ValueError('invalid axis')
    axis%=a.ndim; shape=a.shape[:axis]+a.shape[axis+1:]
    out=[]
    for idx in product(*(range(n) for n in shape)):
        key=idx[:axis]+(slice(None),)+idx[axis:]
        out.append(_reduce(a[key]._data,name))
    return Array(out,shape) if shape else out[0]

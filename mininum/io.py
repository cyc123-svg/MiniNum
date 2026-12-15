"""Phase 9: numeric CSV columns and explicit missing-data policy."""
import csv
import math
from .array import Array
from .statistics import median,variance

def _values(a):
    if a.ndim!=1: raise ValueError('one-dimensional data required')
    return a._data

def _valid(x): return math.isfinite(x)

def load_csv(path,column):
    with open(path,newline='',encoding='utf-8-sig') as f:
        reader=csv.DictReader(f)
        if not reader.fieldnames or column not in reader.fieldnames: raise ValueError('unknown CSV column')
        out=[]
        for row in reader:
            try:
                if None in row or any(v is None for v in row.values()): raise ValueError('malformed row')
                x=float(row[column]); out.append(x if _valid(x) else math.nan)
            except (TypeError,ValueError): out.append(math.nan)
    return Array(out)

def save_csv(a,path,column='value'):
    with open(path,'w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow([column]); w.writerows([x] if _valid(x) else [''] for x in _values(a))

def missing_mask(a): return Array([not _valid(x) for x in _values(a)])
def drop_missing(a): return Array([x for x in _values(a) if _valid(x)])

def fill_missing(a,method='constant',value=0):
    xs=_values(a); clean=drop_missing(a)._data
    if method=='constant': v=value
    elif method=='mean':
        if not clean: raise ValueError('no valid data')
        v=sum(clean)/len(clean)
    elif method=='median': v=median(clean)
    else: raise ValueError('unknown fill method')
    if not _valid(v): raise ValueError('nonfinite replacement')
    return Array([x if _valid(x) else v for x in xs])

def filter_values(a,predicate): return Array([x for x in _values(a) if predicate(x)])
def map_values(a,fn): return Array([fn(x) for x in _values(a)])

def _clean(a):
    xs=_values(a)
    if not xs or any(not _valid(x) for x in xs): raise ValueError('nonempty finite data required')
    return xs

def minmax_scale(a):
    xs=_clean(a); lo,hi=min(xs),max(xs)
    return Array([(x-lo)/(hi-lo) if hi!=lo else 0.0 for x in xs])

def normalize(a):
    xs=_clean(a); norm=math.hypot(*xs)
    return Array([x/norm if norm else 0.0 for x in xs])

def zscore(a):
    xs=_clean(a); mu=sum(xs)/len(xs); sigma=math.sqrt(variance(xs))
    return Array([(x-mu)/sigma if sigma else 0.0 for x in xs])

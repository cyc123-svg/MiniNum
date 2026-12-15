"""Phase 7: half-open range queries and sliding windows."""
def prefix_sums(xs):
    p=[0]
    for x in xs: p.append(p[-1]+x)
    return p

def cumulative_sum(xs): return prefix_sums(xs)[1:]

def range_sum(p,l,r):
    if not 0<=l<=r<len(p): raise IndexError('invalid range')
    return p[r]-p[l]

def range_sums_naive(xs,queries):
    out=[]
    for l,r in queries:
        if not 0<=l<=r<=len(xs): raise IndexError('invalid range')
        out.append(sum(xs[l:r]))
    return out

def range_sums(xs,queries):
    p=prefix_sums(xs); return [range_sum(p,l,r) for l,r in queries]

def difference_array(xs):
    return [x-(xs[i-1] if i else 0) for i,x in enumerate(xs)]

def apply_range_updates(xs,updates):
    d=difference_array(xs)+[0]
    for l,r,v in updates:
        if not 0<=l<=r<=len(xs): raise IndexError('invalid range')
        d[l]+=v; d[r]-=v
    return cumulative_sum(d[:-1])

def _window(xs,w):
    if type(w) is not int or not 1<=w<=len(xs): raise ValueError('invalid window')

def moving_sum_naive(xs,w):
    _window(xs,w); return [sum(xs[i:i+w]) for i in range(len(xs)-w+1)]

def moving_sum(xs,w):
    _window(xs,w); s=sum(xs[:w]); out=[s]
    for i in range(w,len(xs)):
        s+=xs[i]-xs[i-w]; out.append(s)
    return out

def moving_average(xs,w): return [v/w for v in moving_sum(xs,w)]

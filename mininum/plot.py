"""Phase 10: compute plot data locally; Matplotlib only renders."""
import math
from .array import Array

def _seq(x):
    if isinstance(x,Array):
        if x.ndim!=1: raise ValueError('one-dimensional plot data required')
        return x.data
    return list(x)

def axis_range(xs):
    if not xs or any(not math.isfinite(x) for x in xs): raise ValueError('finite nonempty data required')
    a,b=min(xs),max(xs); pad=(b-a)*.05 if a!=b else max(1,abs(a)*.05)
    return a-pad,b+pad

def histogram_data(values,bins=10,density=False):
    xs=_seq(values)
    if type(bins) is not int or bins<=0: raise ValueError('positive integer bins required')
    axis_range(xs); a,b=min(xs),max(xs)
    if a==b: a-=.5; b+=.5
    w=(b-a)/bins; edges=[a+i*w for i in range(bins)]+[b]; counts=[0]*bins
    for x in xs: counts[min(bins-1,max(0,int((x-a)/w)))]+=1
    if density: counts=[c/(len(xs)*w) for c in counts]
    return edges,counts

def _axes(ax):
    if ax is not None: return ax
    import matplotlib.pyplot as plt
    return plt.subplots()[1]

def _xy(x,y):
    if y is None: y=_seq(x); x=list(range(len(y)))
    else: x,y=_seq(x),_seq(y)
    if len(x)!=len(y): raise ValueError('length mismatch')
    return x,y

def line(x,y=None,ax=None,**kwargs):
    x,y=_xy(x,y); ax=_axes(ax); ax.plot(x,y,**kwargs); ax.set_xlim(axis_range(x)); ax.set_ylim(axis_range(y)); return ax
plot=line

def scatter(x,y,ax=None,**kwargs):
    x,y=_xy(x,y); ax=_axes(ax); ax.scatter(x,y,**kwargs); ax.set_xlim(axis_range(x)); ax.set_ylim(axis_range(y)); return ax

def bar(categories,frequencies,ax=None,**kwargs):
    x,y=_seq(categories),_seq(frequencies)
    if len(x)!=len(y): raise ValueError('length mismatch')
    ax=_axes(ax); ax.bar(range(len(x)),y,**kwargs); ax.set_xticks(range(len(x)),[str(v) for v in x]); ax.set_xlim(-.6,len(x)-.4); ax.set_ylim(axis_range(y+[0])); return ax

def histogram(values,bins=10,density=False,ax=None,**kwargs):
    edges,counts=histogram_data(values,bins,density); ax=_axes(ax)
    ax.bar(edges[:-1],counts,width=[b-a for a,b in zip(edges,edges[1:])],align='edge',**kwargs); ax.set_xlim(edges[0],edges[-1]); ax.set_ylim(0,max(counts)*1.05); return ax

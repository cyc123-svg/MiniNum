"""Phase 3: element-wise operations and right-aligned broadcasting."""
from itertools import product
from numbers import Real
from .array import Array

def broadcast_shape(a,b):
    d=max(len(a),len(b)); a=(1,)*(d-len(a))+a; b=(1,)*(d-len(b))+b
    result=[]
    for x,y in zip(a,b):
        if x==y: result.append(x)
        elif x==1: result.append(y)
        elif y==1: result.append(x)
        else: raise ValueError('incompatible broadcast shapes')
    return tuple(result)

def elementwise(a,b,fn,reverse=False):
    if isinstance(b,Real):
        return Array([fn(b,x) if reverse else fn(x,b) for x in a._data],a.shape)
    if not isinstance(b,Array): raise TypeError('Array or scalar required')
    if a.shape==b.shape: return Array([fn(y,x) if reverse else fn(x,y) for x,y in zip(a._data,b._data)],a.shape)
    shape=broadcast_shape(a.shape,b.shape)
    def strides(x): return (0,)*(len(shape)-x.ndim)+tuple(0 if n==1 else s for n,s in zip(x.shape,x.strides))
    sa,sb=strides(a),strides(b); out=[]
    for idx in product(*(range(n) for n in shape)):
        x=a._data[sum(i*s for i,s in zip(idx,sa))]; y=b._data[sum(i*s for i,s in zip(idx,sb))]
        out.append(fn(y,x) if reverse else fn(x,y))
    return Array(out,shape)

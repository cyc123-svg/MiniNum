"""Owning row-major arrays; slices and reshapes copy, never alias."""
from math import prod
from itertools import product
from numbers import Real

# Phase 1

def _unpack(value):
    if isinstance(value, (list, tuple)):
        if not value: return [], (0,)
        children = [_unpack(v) for v in value]
        shape = children[0][1]
        if any(s != shape for _, s in children): raise ValueError('ragged input')
        return [v for row, _ in children for v in row], (len(value),) + shape
    if not isinstance(value, Real): raise TypeError('numeric elements required')
    return [value], ()

def _shape(shape):
    shape = tuple(shape)
    if not shape or any(type(n) is not int or n < 0 for n in shape):
        raise ValueError('shape must contain nonnegative integers')
    return shape

class Array:
    """Numeric N-dimensional array, rank >= 1; owns a flat Python list."""
    def __init__(self, data, shape=None):
        if isinstance(data, Array):
            flat, inferred = data._data.copy(), data.shape
        else:
            flat, inferred = _unpack(data)
        if shape is None: shape = inferred
        self._shape = _shape(shape)
        if prod(self.shape) != len(flat): raise ValueError('incompatible shape')
        self._data = flat
    @property
    def shape(self): return self._shape
    @property
    def size(self): return len(self._data)
    @property
    def ndim(self): return len(self.shape)
    @property
    def data(self): return self._data.copy()
    def to_list(self):
        def build(axis, offset):
            if axis == self.ndim: return self._data[offset]
            stride = prod(self.shape[axis+1:])
            return [build(axis+1, offset+i*stride) for i in range(self.shape[axis])]
        return build(0, 0)
    def reshape(self, *shape):
        if len(shape)==1 and isinstance(shape[0], (tuple,list)): shape=shape[0]
        return Array(self._data, shape)
    def flatten(self): return Array(self._data)
    def copy(self): return Array(self)
    def __repr__(self): return f'Array({self.to_list()!r}, shape={self.shape})'
    def __len__(self): return self.shape[0]
    # Phase 2
    @property
    def strides(self): return tuple(prod(self.shape[i+1:]) for i in range(self.ndim))
    def __getitem__(self, key):
        keys = key if isinstance(key, tuple) else (key,)
        if len(keys)>self.ndim: raise IndexError('too many indices')
        keys += (slice(None),)*(self.ndim-len(keys))
        ranges, shape = [], []
        for k,n in zip(keys,self.shape):
            if isinstance(k,int):
                if k<0: k+=n
                if not 0<=k<n: raise IndexError('index out of bounds')
                ranges.append((k,))
            elif isinstance(k,slice):
                r=range(*k.indices(n)); ranges.append(r); shape.append(len(r))
            else: raise TypeError('integer or slice required')
        strides=self.strides
        if not shape: return self._data[sum(r[0]*s for r,s in zip(ranges,strides))]
        return Array([self._data[sum(i*s for i,s in zip(idx,strides))] for idx in product(*ranges)],shape)
    # Phase 3
    def _op(self, other, fn, reverse=False):
        from .operations import elementwise
        return elementwise(self,other,fn,reverse)
    def __add__(self,b): return self._op(b,lambda x,y:x+y)
    __radd__=__add__
    def __sub__(self,b): return self._op(b,lambda x,y:x-y)
    def __rsub__(self,b): return self._op(b,lambda x,y:x-y,True)
    def __mul__(self,b): return self._op(b,lambda x,y:x*y)
    __rmul__=__mul__
    def __truediv__(self,b): return self._op(b,lambda x,y:x/y)
    def __rtruediv__(self,b): return self._op(b,lambda x,y:x/y,True)
    def __eq__(self,b): return self._op(b,lambda x,y:x==y)
    def __ne__(self,b): return self._op(b,lambda x,y:x!=y)
    def __lt__(self,b): return self._op(b,lambda x,y:x<y)
    def __le__(self,b): return self._op(b,lambda x,y:x<=y)
    def __gt__(self,b): return self._op(b,lambda x,y:x>y)
    def __ge__(self,b): return self._op(b,lambda x,y:x>=y)
    def __bool__(self): raise ValueError('ambiguous array truth value')
    # Phase 4
    def _stat(self,name,axis=None):
        from .statistics import aggregate
        return aggregate(self,name,axis)
    def sum(self,axis=None): return self._stat('sum',axis)
    def min(self,axis=None): return self._stat('min',axis)
    def max(self,axis=None): return self._stat('max',axis)
    def mean(self,axis=None): return self._stat('mean',axis)
    def median(self,axis=None): return self._stat('median',axis)
    def variance(self,axis=None): return self._stat('variance',axis)
    def standard_deviation(self,axis=None): return self._stat('standard_deviation',axis)
    def argmin(self,axis=None): return self._stat('argmin',axis)
    def argmax(self,axis=None): return self._stat('argmax',axis)
    def count(self,axis=None): return self._stat('count',axis)
    def unique(self):
        from .statistics import unique
        return Array(unique(self._data))
    # Phase 5
    def sort(self):
        from .algorithms import merge_sort
        return Array(merge_sort(self._data),self.shape)
    def argsort(self):
        from .algorithms import argsort
        return Array(argsort(self._data))
    def top_k(self,k):
        from .algorithms import top_k
        return Array(top_k(self._data,k))
    # Phase 6
    def transpose(self):
        from .linalg import transpose
        return transpose(self)
    @property
    def T(self): return self.transpose()
    def dot(self,b):
        from .linalg import dot
        return dot(self,b)
    def __matmul__(self,b):
        from .linalg import matmul
        return matmul(self,b)
    # Phase 9
    @classmethod
    def from_csv(cls,path,column):
        from .io import load_csv
        return load_csv(path,column)
    def to_csv(self,path,column='value'):
        from .io import save_csv
        return save_csv(self,path,column)

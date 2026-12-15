"""Phase 6: vector and matrix kernels (no NumPy)."""
from .array import Array

def dot(a,b):
    if a.ndim!=1 or b.ndim!=1 or a.shape!=b.shape: raise ValueError('equal vectors required')
    return sum(x*y for x,y in zip(a._data,b._data))

def transpose(a):
    if a.ndim!=2: raise ValueError('matrix required')
    m,n=a.shape
    return Array([a._data[i*n+j] for j in range(n) for i in range(m)],(n,m))

def identity(n):
    if type(n) is not int or n<0: raise ValueError('invalid order')
    return Array([int(i==j) for i in range(n) for j in range(n)],(n,n))

def diagonal(a):
    if a.ndim!=2: raise ValueError('matrix required')
    return Array([a._data[i*a.shape[1]+i] for i in range(min(a.shape))])

def matrix_add(a,b):
    if a.ndim!=2 or a.shape!=b.shape: raise ValueError('equal matrices required')
    return a+b

def matmul(a,b,method='ikj',block=16):
    if a.ndim!=2 or b.ndim not in (1,2) or a.shape[1]!=b.shape[0]: raise ValueError('incompatible matrix dimensions')
    m,k=a.shape; vector=b.ndim==1; n=1 if vector else b.shape[1]
    x,y=a._data,b._data; out=[0]*(m*n)
    if method=='ijk':
        for i in range(m):
            for j in range(n):
                for r in range(k): out[i*n+j]+=x[i*k+r]*y[r*n+j]
    elif method=='ikj':
        for i in range(m):
            for r in range(k):
                v=x[i*k+r]
                for j in range(n): out[i*n+j]+=v*y[r*n+j]
    elif method=='blocked':
        if type(block) is not int or block<=0: raise ValueError('invalid block size')
        for ii in range(0,m,block):
            for rr in range(0,k,block):
                for jj in range(0,n,block):
                    for i in range(ii,min(ii+block,m)):
                        for r in range(rr,min(rr+block,k)):
                            v=x[i*k+r]
                            for j in range(jj,min(jj+block,n)): out[i*n+j]+=v*y[r*n+j]
    else: raise ValueError('unknown method')
    return Array(out,(m,) if vector else (m,n))

"""Phase 5: comparison-based sorting, searching, and order statistics."""
import random

def linear_search(xs,target):
    for i,x in enumerate(xs):
        if x==target: return i
    return -1

def binary_search(xs,target):
    """First matching index in sorted ascending input, or -1."""
    lo,hi=0,len(xs)
    while lo<hi:
        mid=(lo+hi)//2
        if xs[mid]<target: lo=mid+1
        else: hi=mid
    return lo if lo<len(xs) and xs[lo]==target else -1

def bubble_sort(xs):
    a=list(xs)
    for end in range(len(a)-1,0,-1):
        changed=False
        for i in range(end):
            if a[i]>a[i+1]: a[i],a[i+1]=a[i+1],a[i]; changed=True
        if not changed: break
    return a

def merge_sort(xs,key=None):
    key=key or (lambda x:x); a=list(xs)
    def rec(a):
        if len(a)<2: return a
        m=len(a)//2; l,r=rec(a[:m]),rec(a[m:]); i=j=0; out=[]
        while i<len(l) and j<len(r):
            if key(l[i])<=key(r[j]): out.append(l[i]); i+=1
            else: out.append(r[j]); j+=1
        return out+l[i:]+r[j:]
    return rec(a)

def _partition(a,lo,hi,pivot):
    i=lt=lo; gt=hi
    while i<=gt:
        if a[i]<pivot: a[lt],a[i]=a[i],a[lt]; lt+=1; i+=1
        elif a[i]>pivot: a[gt],a[i]=a[i],a[gt]; gt-=1
        else: i+=1
    return lt,gt

def quicksort(xs,seed=42):
    a=list(xs); rng=random.Random(seed); stack=[(0,len(a)-1)]
    while stack:
        lo,hi=stack.pop()
        if lo>=hi: continue
        l,r=_partition(a,lo,hi,a[rng.randint(lo,hi)])
        stack.extend([(lo,l-1),(r+1,hi)])
    return a

def quickselect(xs,k,seed=42):
    a=list(xs)
    if not 0<=k<len(a): raise IndexError('invalid rank')
    rng=random.Random(seed); lo,hi=0,len(a)-1
    while True:
        l,r=_partition(a,lo,hi,a[rng.randint(lo,hi)])
        if k<l: hi=l-1
        elif k>r: lo=r+1
        else: return a[k]

def median_select(xs):
    n=len(xs)
    if not n: raise ValueError('empty data')
    return quickselect(xs,n//2) if n%2 else (quickselect(xs,n//2-1)+quickselect(xs,n//2))/2

def argsort(xs): return merge_sort(range(len(xs)),key=lambda i:xs[i])

def duplicates_naive(xs):
    return any(xs[i]==xs[j] for i in range(len(xs)) for j in range(i))

def duplicates(xs):
    seen=set()
    for x in xs:
        if x in seen: return True
        seen.add(x)
    return False

def _sift_up(heap,i):
    """Move heap[i] up until its parent is not larger (binary min-heap)."""
    while i>0:
        parent=(i-1)//2
        if heap[parent]<=heap[i]: break
        heap[parent],heap[i]=heap[i],heap[parent]
        i=parent

def _sift_down(heap,i):
    """Move heap[i] down until both children are not smaller."""
    n=len(heap)
    while True:
        smallest=i
        for child in (2*i+1,2*i+2):
            if child<n and heap[child]<heap[smallest]: smallest=child
        if smallest==i: return
        heap[i],heap[smallest]=heap[smallest],heap[i]
        i=smallest

def _check_k(xs,k):
    if type(k) is not int or not 0<=k<=len(xs): raise ValueError('invalid k')

def top_k_sort(xs,k):
    """Baseline: sort descending with merge sort, keep the first k. O(n log n)."""
    _check_k(xs,k)
    return merge_sort(xs)[::-1][:k]

def top_k(xs,k):
    """k largest values, descending. Size-k min-heap: O(n log k) time, O(k) space.
    Invariant: after each step the heap holds the k largest values seen so far,
    and heap[0] is the smallest of them."""
    _check_k(xs,k)
    if k==0: return []
    heap=[]
    for x in xs:
        if len(heap)<k:
            heap.append(x); _sift_up(heap,len(heap)-1)
        elif x>heap[0]:
            heap[0]=x; _sift_down(heap,0)
    result=[]
    while heap:
        result.append(heap[0])
        last=heap.pop()
        if heap: heap[0]=last; _sift_down(heap,0)
    return result[::-1]

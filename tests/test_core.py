import math,random
import pytest
from mininum import Array
from mininum import algorithms as alg, linalg as la, ranges as rg, hashing as hs, io, statistics as st
from mininum.plot import histogram_data,line,scatter,bar,histogram

@pytest.mark.parametrize('shape',[(2,3),(3,2),(1,6),(2,1,3)])
def test_phase1_shape(shape):
    a=Array([[1,2,3],[4,5,6]]); b=a.reshape(shape)
    assert b.shape==shape and b.size==6 and b.flatten().data==list(range(1,7))
    data=b.data; data[0]=99; assert b.flatten()[0]==1

def test_phase1_invalid():
    for x in ([[1],[2,3]],['x']):
        with pytest.raises((TypeError,ValueError)): Array(x)
    with pytest.raises(ValueError): Array([1,2],(3,))
    assert Array([]).shape==(0,) and Array([7]).ndim==1
    assert Array([], (2,0)).to_list()==[[],[]]

def test_phase2_index():
    a=Array(list(range(24)),(2,3,4)); assert a.strides==(12,4,1) and a[1,2,3]==23 and a[-1,-1,-1]==23
    assert a[1,:,2].data==[14,18,22]; assert a[0,::-1,1].data==[9,5,1]
    assert a[:,0,0].data==[0,12]; assert a[:0].shape==(0,3,4)
    with pytest.raises(IndexError): a[2]
    with pytest.raises(IndexError): a[-3]
    with pytest.raises(ValueError): a[::0]

def test_phase3_operations():
    a=Array([[1,2],[3,4]]); b=Array([10,20]); assert (a+b).to_list()==[[11,22],[13,24]]
    assert (10-a).data==[9,8,7,6]; assert (a*2/2).data==a.data; assert (a>2).data==[False,False,True,True]
    assert (a-Array([[1],[2]])).data==[0,1,1,2]
    assert (Array([], (0,2))+Array([1,2])).shape==(0,2)
    with pytest.raises(ValueError): a+Array([1,2,3])
    with pytest.raises(ZeroDivisionError): a/0

def test_phase4_stats():
    a=Array([[1,2],[3,4]]); assert a.sum()==10 and a.min()==1 and a.max()==4 and a.mean()==2.5 and a.median()==2.5
    assert a.variance()==1.25 and a.standard_deviation()==pytest.approx(math.sqrt(1.25))
    assert a.argmin()==0 and a.argmax()==3 and a.count()==4
    assert a.mean(axis=0).data==[2,3] and a.sum(axis=-1).data==[3,7]
    assert Array([2,1,2]).unique().data==[2,1]; assert Array([]).sum()==0
    with pytest.raises(ValueError): Array([]).mean()
    assert st.variance([1e12+1,1e12+2,1e12+3])==pytest.approx(2/3)

@pytest.mark.parametrize('xs',[[],[1],[1,1,1],[-3,2,0,-3],list(range(100)),list(range(99,-1,-1))])
def test_phase5_sort(xs):
    for fn in (alg.bubble_sort,alg.merge_sort,alg.quicksort): assert fn(xs)==sorted(xs)
    assert [xs[i] for i in alg.argsort(xs)]==sorted(xs)
    assert alg.duplicates(xs)==alg.duplicates_naive(xs)
    if xs:
        for k in (0,len(xs)//2,len(xs)-1): assert alg.quickselect(xs,k)==sorted(xs)[k]
        assert alg.top_k(xs,1)==[max(xs)]
        assert alg.top_k(xs,len(xs))==sorted(xs,reverse=True)
        for k in range(len(xs)+1): assert alg.top_k(xs,k)==alg.top_k_sort(xs,k)==sorted(xs,reverse=True)[:k]
    assert alg.top_k(xs,0)==[]
    assert alg.binary_search(sorted(xs),999)==-1
    assert alg.linear_search(xs,999)==-1

def test_phase5_search():
    assert alg.binary_search([1,2,2,3],2)==1 and alg.linear_search([3,2,2],2)==1
    with pytest.raises(IndexError): alg.quickselect([],0)
    with pytest.raises(ValueError): alg.top_k([1],2)
    with pytest.raises(ValueError): alg.top_k_sort([1],-1)

def test_phase6_matrix():
    a=Array([[1,2,3],[4,5,6]]); b=Array([[7,8],[9,10],[11,12]])
    for method in ('ijk','ikj','blocked'): assert la.matmul(a,b,method,2).data==[58,64,139,154]
    assert (a@Array([1,2,3])).data==[14,32]; assert a.T.shape==(3,2); assert la.diagonal(a).data==[1,5]
    assert (a@la.identity(3)).data==a.data; assert la.matrix_add(a,a).data==(a*2).data
    assert Array([1,2]).dot(Array([3,4]))==11
    with pytest.raises(ValueError): a@a

def test_phase7_ranges():
    x=[2,4,6,8]; p=rg.prefix_sums(x); assert p==[0,2,6,12,20]; assert rg.range_sum(p,1,3)==10
    assert rg.range_sums(x,[(0,4),(2,2)])==rg.range_sums_naive(x,[(0,4),(2,2)])
    assert rg.cumulative_sum(x)==[2,6,12,20]; assert rg.difference_array(x)==[2,2,2,2]
    assert rg.apply_range_updates(x,[(1,3,5)])==[2,9,11,8]
    assert rg.moving_sum(x,2)==rg.moving_sum_naive(x,2)==[6,10,14]; assert rg.moving_average(x,2)==[3,5,7]
    with pytest.raises(ValueError): rg.moving_sum(x,0)
    with pytest.raises(IndexError): rg.range_sum(p,0,5)

def test_phase8_hash():
    x=[3,1,3,2]; assert hs.frequency(x)==hs.frequency_naive(x)==hs.frequency_sorted(x)=={3:2,1:1,2:1}
    assert hs.group_by(x,lambda v:v%2)=={1:[3,1,3],0:[2]}; assert hs.contains(x,2)
    assert hs.pair_sum(x,6)==hs.pair_sum_naive(x,6)==(0,2); assert hs.pair_sum([3],6) is None
    assert hs.histogram_count(x)==hs.frequency(x)

def test_phase9_io(tmp_path):
    p=tmp_path/'x.csv'; p.write_text('v,y\n1,2\n,3\ninvalid,4\ninf,5\n3,6\n7\n')
    a=Array.from_csv(p,'v'); assert io.missing_mask(a).sum()==4; assert io.drop_missing(a).data==[1,3]
    assert io.fill_missing(a,'mean').data==[1,2,2,2,3,2]; assert io.fill_missing(a,'median').data==[1,2,2,2,3,2]
    assert io.fill_missing(a,value=0).data==[1,0,0,0,3,0]
    b=io.drop_missing(a); b.to_csv(p); assert Array.from_csv(p,'value').data==[1,3]
    assert io.minmax_scale(b).data==[0,1] and io.zscore(b).data==[-1,1]
    assert io.normalize(Array([3,4])).data==[.6,.8]; assert io.zscore(Array([1,1])).data==[0,0]
    assert io.map_values(b,lambda x:x*2).data==[2,6]; assert io.filter_values(b,lambda x:x>1).data==[3]
    with pytest.raises(ValueError): io.minmax_scale(Array([]))
    with pytest.raises(ValueError): Array.from_csv(p,'missing')

def test_phase10_plot():
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    edges,c=histogram_data(Array([0,1,2,3,4]),2); assert edges==[0,2,4] and c==[2,3]
    assert sum(histogram_data([5,5],4)[1])==2
    edges,c=histogram_data([0,1,2,3,4],2,True); assert sum(c)*(edges[1]-edges[0])==pytest.approx(1)
    for ax in (line(Array([1,2])),scatter([1,2],[3,4]),bar(['a','b'],[1,2]),histogram([1,2,3])): assert ax.figure is not None
    plt.close('all')
    with pytest.raises(ValueError): histogram_data([],2)

def test_phase12_properties():
    rng=random.Random(123)
    for n in range(1,60):
        a=[rng.randint(-20,20) for _ in range(n)]; b=[rng.randint(-20,20) for _ in range(n)]
        assert (Array(a)+Array(b)).sum()==sum(a)+sum(b)
        assert alg.merge_sort(alg.merge_sort(a))==alg.merge_sort(a)
        s=sorted(a); expected=s[n//2] if n%2 else (s[n//2-1]+s[n//2])/2
        assert alg.median_select(a)==st.median(a)==expected
        k=rng.randint(0,n); assert alg.top_k(a,k)==sorted(a,reverse=True)[:k]
        assert rg.moving_sum(a,min(5,n))==rg.moving_sum_naive(a,min(5,n))
    assert Array(list(range(100000))).sum()==4999950000

def test_numpy_oracle():
    np=pytest.importorskip('numpy'); a=Array([[1,2,3],[4,5,6]]); b=Array([2,4,6])
    assert (a+b).to_list()==(np.array(a.to_list())+np.array(b.data)).tolist()
    assert a.variance(axis=0).data==pytest.approx(np.var(a.to_list(),axis=0).tolist())
    assert (a@a.T).to_list()==(np.array(a.to_list())@np.array(a.to_list()).T).tolist()

"""Phases 11/13: reproducible runtime and separate peak-memory benchmark."""
import csv,json,math,platform,random,statistics,sys,time,tracemalloc
from pathlib import Path
from mininum import Array
from mininum import algorithms as a,ranges as r,hashing as h,linalg as l,statistics as st
# Theoretical growth used for the dashed reference curves (q=n queries, w=n/4 window, u=n keys, k=10).
N2=('O(n²)',lambda n:n*n); NLOGN=('O(n log n)',lambda n:n*math.log2(n)); N1=('O(n)',lambda n:n); N3=('O(n³)',lambda n:n**3)
THEORY={'duplicates':{'nested':N2,'hash':N1},'pair_sum':{'nested':N2,'hash':N1},
 'range_queries':{'scan':N2,'prefix':N1},'moving_sum':{'scan':N2,'sliding':N1},
 'sorting':{'bubble':N2,'merge':NLOGN,'quicksort':NLOGN,'builtin':NLOGN},
 'frequency':{'nested':N2,'hash':N1,'sort_scan':NLOGN},'median':{'sort':NLOGN,'quickselect':N1},
 'top_k':{'sort':NLOGN,'heap':('O(n log k), k=10',lambda n:n)},'linear_scaling':{'prefix':N1,'hash_frequency':N1},
 'matrix':{'ijk':N3,'ikj':N3,'blocked':N3}}
K=10

def loglog_slope(ns,ts):
    """Least-squares slope of log(time) against log(n): about 1 for O(n), 2 for O(n²)."""
    xs=[math.log(n) for n in ns]; ys=[math.log(t) for t in ts]; mx=sum(xs)/len(xs); my=sum(ys)/len(ys)
    return sum((x-mx)*(y-my) for x,y in zip(xs,ys))/sum((x-mx)**2 for x in xs)
ROOT=Path(__file__).resolve().parents[1]
def measure(fn,reps=3):
    fn(); samples=[]
    for _ in range(reps):
        t=time.perf_counter(); fn(); samples.append(time.perf_counter()-t)
    tracemalloc.start(); fn(); _,peak=tracemalloc.get_traced_memory(); tracemalloc.stop()
    return statistics.median(samples),peak

def main():
    out=ROOT/'results'/'benchmarks'; out.mkdir(parents=True,exist_ok=True); rng=random.Random(123); rows=[]
    def run(group,n,funcs):
        for name,fn in funcs.items():
            sec,peak=measure(fn); rows.append(dict(problem=group,n=n,algorithm=name,seconds=sec,peak_bytes=peak,repetitions=3))
    for n in (100,300,1000,2000):
        x=list(range(n)); rng.shuffle(x); q=[(0,n-i%(n//2)) for i in range(n)]; w=n//4
        assert a.duplicates_naive(x)==a.duplicates(x); assert h.pair_sum_naive(x,-1)==h.pair_sum(x,-1)
        assert r.range_sums_naive(x,q)==r.range_sums(x,q); assert r.moving_sum_naive(x,w)==r.moving_sum(x,w)
        assert a.bubble_sort(x)==a.merge_sort(x)==a.quicksort(x)==sorted(x); assert h.frequency_naive(x)==h.frequency(x)==h.frequency_sorted(x)
        assert st.median(x)==a.median_select(x); assert a.top_k_sort(x,K)==a.top_k(x,K)
        run('duplicates',n,{'nested':lambda:a.duplicates_naive(x),'hash':lambda:a.duplicates(x)})
        run('pair_sum',n,{'nested':lambda:h.pair_sum_naive(x,-1),'hash':lambda:h.pair_sum(x,-1)})
        run('range_queries',n,{'scan':lambda:r.range_sums_naive(x,q),'prefix':lambda:r.range_sums(x,q)})
        run('moving_sum',n,{'scan':lambda:r.moving_sum_naive(x,w),'sliding':lambda:r.moving_sum(x,w)})
        run('sorting',n,{'bubble':lambda:a.bubble_sort(x),'merge':lambda:a.merge_sort(x),'quicksort':lambda:a.quicksort(x),'builtin':lambda:sorted(x)})
        run('frequency',n,{'nested':lambda:h.frequency_naive(x),'hash':lambda:h.frequency(x),'sort_scan':lambda:h.frequency_sorted(x)})
        run('median',n,{'sort':lambda:st.median(x),'quickselect':lambda:a.median_select(x)})
        run('top_k',n,{'sort':lambda:a.top_k_sort(x,K),'heap':lambda:a.top_k(x,K)})
    for n in (100,1000,10000,100000,1000000):
        x=list(range(n)); run('linear_scaling',n,{'prefix':lambda:r.prefix_sums(x),'hash_frequency':lambda:h.frequency(x)})
    for n in (8,16,32,64):
        x=Array([rng.randrange(10) for _ in range(n*n)],(n,n)); y=x.copy()
        assert l.matmul(x,y,'ijk').data==l.matmul(x,y,'ikj').data==l.matmul(x,y,'blocked').data
        run('matrix',n,{m:lambda m=m:l.matmul(x,y,m) for m in ('ijk','ikj','blocked')})
    with (out/'measurements.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    env=dict(python=sys.version,platform=platform.platform(),processor=platform.processor(),timer='perf_counter',memory='tracemalloc peak Python allocations; separate trial',seed=123,protocol='1 warm-up, median of 3 timed trials; input generation excluded')
    (out/'environment.json').write_text(json.dumps(env,indent=2))
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    slopes=[]
    for group in dict.fromkeys(r['problem'] for r in rows):
        fig,ax=plt.subplots(figsize=(7,4.5)); subset=[r for r in rows if r['problem']==group]
        for name in dict.fromkeys(r['algorithm'] for r in subset):
            data=[r for r in subset if r['algorithm']==name]; ns=[r['n'] for r in data]; ts=[r['seconds'] for r in data]
            label,f=THEORY[group][name]; slope=loglog_slope(ns,ts); slopes.append(dict(problem=group,algorithm=name,theory=label,measured_slope=round(slope,2)))
            line,=ax.plot(ns,ts,marker='o',label=f'{name}: slope {slope:.2f}, theory {label}')
            c=ts[-1]/f(ns[-1]); ax.plot(ns,[c*f(n) for n in ns],linestyle='--',color=line.get_color(),alpha=.45)
        xlabel='Matrix order n' if group=='matrix' else 'Input size n'
        ax.set(xscale='log',yscale='log',xlabel=xlabel,ylabel='Median runtime (seconds)',title=group.replace('_',' ').title()+'  (dashed: theoretical growth)')
        ax.grid(True,which='both',alpha=.2); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(out/(group+'.png'),dpi=150); plt.close(fig)
    with (out/'slopes.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(slopes[0])); w.writeheader(); w.writerows(slopes)
    print(f'{len(rows)} measured cases, {len(set(r["problem"] for r in rows))} plots')
if __name__=='__main__': main()

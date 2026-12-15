"""Phase 14: end-to-end analysis of real yearly sunspot observations."""
from pathlib import Path
import csv,json,time
from mininum import Array
from mininum.io import missing_mask,fill_missing,drop_missing,filter_values,zscore,save_csv
from mininum.ranges import moving_average,moving_sum,moving_sum_naive
from mininum.plot import line,scatter,bar,histogram
from mininum.hashing import frequency
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]

def main():
    out=ROOT/'results'/'demo'; out.mkdir(parents=True,exist_ok=True)
    source=ROOT/'data'/'sunspots.csv'; years=Array.from_csv(source,'YEAR'); raw=Array.from_csv(source,'SUNACTIVITY')
    original_missing=missing_mask(raw).sum()
    with source.open() as f: rows=list(csv.reader(f))
    rows[11][1]=''; rows[51][1]='invalid'
    faulty=out/'sunspots_fault_injection.csv'
    with faulty.open('w',newline='') as f: csv.writer(f).writerows(rows)
    dirty=Array.from_csv(faulty,'SUNACTIVITY'); cleaned=fill_missing(dirty,'median')
    save_csv(cleaned,out/'cleaned_activity.csv','SUNACTIVITY')
    # Use original measurements after validating and cleaning; do not contaminate real analysis with synthetic faults.
    valid_pairs=[(y,x) for y,x,m in zip(years.data,raw.data,missing_mask(raw).data) if not m]
    years=Array([y for y,x in valid_pairs]); values=drop_missing(raw); z=zscore(values)
    unusual=[{'year':int(y),'activity':x,'z':round(s,3)} for y,x,s in zip(years.data,values.data,z.data) if abs(s)>2]
    top=values.top_k(5).data; sorted_values=values.sort()
    mu=values.mean(); above=filter_values(values,lambda x:x>mu)
    ma=moving_average(values.data,11)
    def save(ax,name,xlabel,ylabel,title):
        ax.set(xlabel=xlabel,ylabel=ylabel,title=title); ax.figure.tight_layout(); ax.figure.savefig(out/name,dpi=150); plt.close(ax.figure)
    ax=line(years,values,label='Annual observations',alpha=.55); line(years[10:],ma,ax=ax,label='11-year trailing mean'); ax.set_xlim(1695,2013); ax.set_ylim(0, max(values.max(),max(ma))*1.05); ax.legend(); save(ax,'01_trend.png','Year','Sunspot activity','Annual sunspots and moving average')
    save(histogram(values,bins=15),'02_histogram.png','Sunspot activity','Count','Distribution of annual activity')
    save(scatter(values[:-1],values[1:],alpha=.65),'03_lag_scatter.png','Activity in year t','Activity in year t+1','Adjacent-year relationship')
    groups=frequency([int(y)//10*10 for y,x in valid_pairs if x>mu]); decades=sorted(groups)
    ax=bar([f'{d}s' for d in decades],[groups[d] for d in decades]); ax.tick_params(axis='x',labelrotation=90,labelsize=8)
    save(ax,'04_decades.png','Decade','Above-mean years','High-activity counts by decade')
    # Compare on original series. Repeated timing; data creation excluded.
    import statistics
    xs=values.data; times={}
    for fn in (moving_sum_naive,moving_sum):
        fn(xs,11); samples=[]
        for _ in range(20):
            t=time.perf_counter(); result=fn(xs,11); samples.append(time.perf_counter()-t)
        times[fn.__name__]=statistics.median(samples)
    assert all(abs(x-y)<1e-8 for x,y in zip(moving_sum_naive(xs,11),moving_sum(xs,11)))
    summary=dict(observations=values.size,original_missing=original_missing,injected_missing=missing_mask(dirty).sum(),mean=mu,median=values.median(),variance=values.variance(),std=values.standard_deviation(),minimum=values.min(),maximum=values.max(),maximum_year=int(years[values.argmax()]),above_mean=above.size,top5=top,unusual=unusual,sorted_min=sorted_values[0],sorted_max=sorted_values[-1],moving_window=11,moving_sum_median_seconds=times)
    (out/'summary.json').write_text(json.dumps(summary,indent=2)); print(json.dumps(summary,indent=2))
if __name__=='__main__': main()

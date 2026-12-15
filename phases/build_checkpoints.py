"""Build cumulative source checkpoints: each phase includes only modules available by then."""
from pathlib import Path
import shutil,re
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'phases'/'checkpoints'
MODULES={1:['array.py','__init__.py'],3:['operations.py'],4:['statistics.py','algorithms.py'],6:['linalg.py'],7:['ranges.py'],8:['hashing.py'],9:['io.py'],10:['plot.py']}
DEMOS={
0:"print('Phase 0: read DESIGN.md; confirm scope, API and ownership.')",
1:"a=Array([[1,2,3],[4,5,6]]); print(a.shape,a.size,a.ndim,a.reshape(3,2)); assert a.flatten().data==[1,2,3,4,5,6]\ntry: a.reshape(4,2)\nexcept ValueError: print('Invalid shape rejected')\nelse: raise AssertionError('invalid reshape accepted')",
2:"a=Array(list(range(24)),(2,3,4)); print(a.strides,a[1,2,3],a[-1,:,2]); assert a[1,2,3]==23",
3:"a=Array([[1,2],[3,4]]); b=Array([10,20]); print(a+b,a*2,a>2); assert (a+b).data==[11,22,13,24]",
4:"from mininum.statistics import variance_naive,variance\na=Array([[1,2],[3,4]]); print(a.mean(axis=0),a.median(),a.variance()); print('naive vs Welford:',variance_naive([1e12+1,1e12+2,1e12+3]),variance([1e12+1,1e12+2,1e12+3])); assert a.sum()==10",
5:"from mininum.algorithms import *\nx=[5,2,3,2,1]; print(merge_sort(x),quicksort(x),quickselect(x,2),top_k(x,2)); assert binary_search(merge_sort(x),2)==1",
6:"from mininum.linalg import *\na=Array([[1,2],[3,4]]); b=Array([[5,6],[7,8]]); print(a@b,a.T,diagonal(a)); assert matmul(a,b,'ijk').data==matmul(a,b,'blocked').data",
7:"from mininum.ranges import *\nx=[2,4,6,8]; p=prefix_sums(x); print(p,range_sum(p,1,3),moving_average(x,2)); assert moving_sum(x,2)==moving_sum_naive(x,2)",
8:"from mininum.hashing import *\nx=[1,3,1,5]; print(frequency(x),pair_sum(x,6),group_by(x,lambda v:v%2)); assert frequency(x)==frequency_sorted(x)",
9:"from mininum.io import *\nfrom pathlib import Path\np=Path('sample.csv'); p.write_text('value\\n1\\ninvalid\\n3\\n'); a=Array.from_csv(p,'value'); print(missing_mask(a),fill_missing(a,'median'),zscore(drop_missing(a))); p.unlink(); assert drop_missing(a).data==[1,3]",
10:"import matplotlib; matplotlib.use('Agg')\nfrom mininum.plot import *\nimport matplotlib.pyplot as plt\na=Array([1,2,3,4,5]); print(histogram_data(a,3)); histogram(a,3).figure.savefig('phase10_histogram.png'); plt.close('all')",
11:"from mininum.algorithms import duplicates,duplicates_naive,bubble_sort,merge_sort,median_select,top_k,top_k_sort\nfrom mininum.statistics import median\nfrom mininum.hashing import pair_sum,pair_sum_naive,frequency,frequency_naive\nfrom mininum.ranges import moving_sum,moving_sum_naive,range_sums,range_sums_naive\nx=list(range(100)); q=[(0,90),(10,100)]; assert duplicates(x)==duplicates_naive(x); assert pair_sum(x,-1)==pair_sum_naive(x,-1); assert moving_sum(x,10)==moving_sum_naive(x,10); assert range_sums(x,q)==range_sums_naive(x,q); assert bubble_sort(x[::-1])==merge_sort(x[::-1]); assert frequency(x)==frequency_naive(x); assert median_select(x)==median(x); assert top_k(x,10)==top_k_sort(x,10); print('Eight optimization pairs agree; run full benchmarks in Phase 13.')",
12:"import pytest\nraise SystemExit(pytest.main(['-q','tests']))",
13:"from benchmarks.run import main\nmain()",
14:"from examples.sunspots import main\nmain()"}
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    for phase in range(15):
        dest=OUT/f'phase_{phase:02d}'; dest.mkdir(exist_ok=True)
        if phase==0: shutil.copy(ROOT/'docs'/'DESIGN.md',dest/'DESIGN.md')
        else:
            pkg=dest/'mininum'; pkg.mkdir(exist_ok=True)
            for p,files in MODULES.items():
                if p<=phase:
                    for f in files:
                        text=(ROOT/'mininum'/f).read_text()
                        if f=='array.py':
                            markers=list(re.finditer(r'^    # Phase (\d+)',text,re.M)); stop=next((m.start() for m in markers if int(m.group(1))>phase),len(text)); text=text[:stop]
                        (pkg/f).write_text(text)
            shutil.copy(ROOT/'pyproject.toml',dest/'pyproject.toml')
        if phase>=11: shutil.copytree(ROOT/'benchmarks',dest/'benchmarks',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
        if phase>=12: shutil.copytree(ROOT/'tests',dest/'tests',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
        if phase>=14:
            for d in ('examples','data'): shutil.copytree(ROOT/d,dest/d,dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
        (dest/'demo.py').write_text(("from mininum import Array\n" if phase else '')+DEMOS[phase]+'\n')
        (dest/'README.md').write_text(f'# Phase {phase}\nRun `python demo.py` from this directory. See the main project `docs/PHASE_GUIDE.md` for the rationale and changes.\n')
if __name__=='__main__': main()

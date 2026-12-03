from collections import Counter
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json
from sympy import Matrix, Rational as R, eye, zeros
from analysis.history_interface import profile
from analysis.uniform_study import study as panel_study
from analysis.packed import PackedSampler
from analysis.uniform_cost import SignedSampler

ROOT = Path(__file__).resolve().parent
def read(name):
    return json.loads((ROOT/"analysis"/name).read_bytes())

def binary_oracle():
    # ------------------- Independent affine extension and endpoint test on a one-coin segment -------------------
    grid=[R(i,4) for i in range(5)]
    categories=Counter()
    for a,b,v,w in product(grid,repeat=4):
        g=Matrix([[1-a,1-b],[a,b]])
        t=Matrix([[1-v,1-w],[v,w]])
        answer=profile([g],t)
        if a==b:
            identified=as_exact=finite=v==w
        else:
            identified=True
            def permitted(start,end,x,z):
                return start!=0 or end==0 or (x==0 and z>0) or (x==1 and z<1)
            as_exact=all(permitted(s,e,x,z) for s,e,x,z in [(v,w,a,b),(w,v,b,a),(1-v,1-w,a,b),(1-w,1-v,b,a)])
            slope=(w-v)/(b-a)
            extrap=[v-a*slope,v+(1-a)*slope]
            finite=min(extrap)>=0 and max(extrap)<=1
        assert [answer[k] for k in ("identifiable","almost_sure_exact","uniform_mean_exact","finite_state_exact")]==[identified,as_exact,as_exact,finite]
        categories[tuple(map(bool,(identified,as_exact,finite)))]+=1
    assert sum(categories.values())==625
    # ---- Signed coefficients implement a stochastic law on the physical segment only
    g=Matrix([[3,1],[1,3]])/4
    t=Matrix([[7,1],[1,7]])/8
    b=t*g.inv()
    assert b==Matrix([[5,-1],[-1,5]])/4
    h=Matrix([3,-1])
    assert min(g*h)>=0 and min(t*h)<0
    base=SignedSampler([g],t)
    fast=PackedSampler([g],t)
    assert base.total_query_bound==231 and fast.bound==F(383,2)
    assert profile([],Matrix([[R(1,2)]*2,[R(1,2)]*2]))["required_queries"]==0
    assert not profile([],eye(2))["identifiable"]
    assert profile([zeros(1,2).col_join(eye(2))],eye(2))["hard_cap_exact"]
    return {str(k):v for k,v in sorted(categories.items())}

def verify():
    results={"binary_single_channel_cases":binary_oracle()}
    assert panel_study()==read("uniform-results.json")
    results["archive_reads"]=read("uniform-results.json")["total_source_calls"]
    print(results)

if __name__ == '__main__':
    verify()

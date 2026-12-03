from fractions import Fraction as F
from itertools import combinations,product
import random
from sympy import Matrix,eye
from .channels import classify,deterministic
from .finite_memory import cone
from .uniform_cost import SignedSampler,hard_worlds,solve
from .io import HERE,dump,read


def study():
    states=list(product(range(2),repeat=3))
    pairs=list(combinations(range(3),2))
    t=deterministic([int(sum(w)<=1) for w in states])
    base=[deterministic([w[i] if w[i]==w[j] else 2 for w in states]) for i,j in pairs]
    extra=[deterministic([w[i] for w in states]) for i in range(3)]
    extra+=[deterministic([int(w==(v,v,v)) for w in states]) for v in (0,1)]
    extra+=[eye(8)]
    cost=[1,1,1,1,1,3]
    designs={}
    for mode in ("almost sure","uniform mean","finite memory"):
        feasible=[]
        for mask in product((False,True),repeat=len(extra)):
            price=sum(c for c,v in zip(cost,mask) if v)
            if feasible and price>min(x[0] for x in feasible):
                continue
            menu=base+[m for m,v in zip(extra,mask) if v]
            if mode=="almost sure":
                ok=classify(menu,t)["kind"]=="sequentially exact"
            elif mode=="uniform mean":
                ok=solve(menu,t)["possible"]
            else:
                ok=cone(menu,t)["possible"]
            if ok:
                feasible.append((price,[i for i,v in enumerate(mask) if v]))
        best=min(x[0] for x in feasible)
        designs[mode]=dict(cost=best,choices=[ids for v,ids in feasible if v==best])
    assert [v["cost"] for v in designs.values()]==[1,2,3]
    one=base+[extra[3]]
    obstruction=solve(one,t)
    assert not obstruction["possible"]
    hard=hard_worlds(one,t,obstruction)
    eps_bounds={str(e):str(hard["factor"]*(1-e)/e) for e in (F(1,10),F(1,100),F(1,1000),F(1,10000))}
    sampler=SignedSampler(base+extra[3:5],t)
    archive=read(HERE/"panel-codes.json")
    rng=random.Random(26120371)
    table=[[list(m.col(s)).index(1) for s in range(len(states))] for m in base+extra[3:5]]
    calls=0
    def observe(i):
        nonlocal calls
        calls+=1
        return table[i][rng.choice(archive)]
    logs=[];outputs=0
    for _ in range(1000):
        before=calls
        outputs+=sampler.sample(rng,observe)
        logs.append(calls-before)
    hard_record={k:[str(v) for v in data] if isinstance(data,Matrix) else str(data) for k,data in hard.items()}
    return dict(designs=designs,source_order=["vote0","vote1","vote2","all0","all1","joint"],lower_worlds=hard_record,
                finite_mean_lower_bound=eps_bounds,archived_episodes=len(archive),target="126/250",seed=26120371,
                outputs=1000,majority_first=outputs,total_source_calls=calls,max_source_calls=max(logs),
                uniform_expected_call_bound=str(sampler.total_query_bound))


if __name__=="__main__":
    d=study()
    dump(HERE/"uniform-results.json",d)
    print(d)

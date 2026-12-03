from bisect import bisect_right
from fractions import Fraction as F
from itertools import accumulate
from math import lcm
from sympy import Matrix, zeros
from .margin_factory import scaled


def solve(instruments,target):
    # ------------------- Supported signed representations, or a boundary perturbation witness
    g=Matrix.vstack(*instruments)
    full=[]
    for y in range(target.rows):
        t=target.row(y)
        pure=[j for j in range(g.rows) if all(not g[j,x] or t[x] for x in range(g.cols))]
        sub=g[pure,:] if pure else zeros(0,g.cols)
        bad=next((v for v in sub.nullspace() if (t*v)[0]!=0),None)
        if bad is not None:
            return dict(possible=False,label=y,pure=pure,direction=list(bad))
        coeff=zeros(g.rows,1)
        if pure:
            a,params=sub.T.gauss_jordan_solve(t.T)
            fixed=a.subs({v:0 for v in params})
            for j,v in zip(pure,fixed):
                coeff[j]=v
        assert coeff.T*g==t
        full.append([F(v) for v in coeff])
    return dict(possible=True,coefficients=full)


def hard_worlds(instruments,target,failure):
    y=failure["label"]
    row=target.row(y)
    n=target.cols
    empty=[i for i in range(n) if row[i]==0]
    if not empty:
        raise ValueError("A full-support target row outside the source span is unidentifiable")
    base=Matrix([F(int(i in empty),len(empty)) for i in range(n)])
    h=Matrix(failure["direction"])
    h-=sum(h)*base
    assert sum(h)==0 and (row*h)[0]!=0
    pos=h.applyfunc(lambda z:max(0,z)); neg=h.applyfunc(lambda z:max(0,-z))
    smooth=Matrix([F(1,n)]*n)
    a=(pos/sum(pos)+smooth)/2
    b=(neg/sum(neg)+smooth)/2
    alpha,beta=(row*a)[0],(row*b)[0]
    assert alpha>0 and beta>0 and alpha!=beta
    information=[]
    for m in instruments:
        origin=m*base
        diff=m*(a-b)
        assert all(v or diff[j]==0 for j,v in enumerate(origin))
        information.append(sum(d*d/v for v,d in zip(origin,diff) if v))
    c=max(information)
    factor=(alpha-beta)**2/(2*(alpha+beta)*c) if c else None
    return dict(zero=base,plus=a,minus=b,target_plus=alpha,target_minus=beta,chi_bound=c,factor=factor)


class WeightedChoice:
    def __init__(self,items):
        self.items=[i for i,_ in items]
        den=lcm(*(q.denominator for _,q in items))
        self.end=list(accumulate(int(q*den) for _,q in items))

    def pick(self,rng):
        return self.items[bisect_right(self.end,rng.randrange(self.end[-1]))]


class SignedSampler:
    def __init__(self,instruments,target):
        cert=solve(instruments,target)
        if not cert["possible"]:
            raise ValueError("A target row lacks a supported signed lift")
        labels=[];bounds=[]
        self.inner={};self.gap={}
        coords=[(i,o) for i,m in enumerate(instruments) for o in range(m.rows)]
        g=Matrix.vstack(*instruments)
        for y,coeff in enumerate(cert["coefficients"]):
            local=[((i,o,w<0),abs(w)) for w,(i,o) in zip(coeff,coords) if w]
            if not local:
                continue
            mass=sum(w for _,w in local)
            for info,w in local:
                labels.append(((y,*info),w))
            self.inner[y]=WeightedChoice(local)
            absolute=Matrix([abs(v) for v in coeff]).T*g
            k=max(F(v/target[y,s]) for s,v in enumerate(absolute) if target[y,s])
            assert k>=1
            self.gap[y]=None if all(w>=0 for w in coeff) else min(F(1,2),1/k)
            bounds.append(mass*(1+19/self.gap[y]) if self.gap[y] else mass)
        self.total_query_bound=sum(bounds)
        self.outer=WeightedChoice(labels)

    def sample(self,rng,observe):
        while True:
            y,i,o,_=self.outer.pick(rng)
            if observe(i)!=o:
                continue
            gap=self.gap[y]
            if gap is None:
                return y
            def signed_coin():
                while True:
                    i,o,negative=self.inner[y].pick(rng)
                    if observe(i)==o:
                        return negative
            if not scaled(rng,signed_coin,F(2),gap):
                return y

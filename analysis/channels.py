from fractions import Fraction as F
import numpy as np
from scipy.optimize import linprog
from sympy import Matrix, ones, zeros


def deterministic(labels):
    return Matrix([[int(v == label) for v in labels] for label in sorted(set(labels))])


def stochastic(m):
    if min(m) < 0 or ones(1, m.rows)*m != ones(1, m.cols):
        raise ValueError("Each latent state needs one probability distribution")


def classify(instruments, target):
    if not instruments or any(m.cols != target.cols for m in instruments):
        raise ValueError("All instruments need the declared latent states")
    for m in [*instruments, target]:
        stochastic(m)
    g = Matrix.vstack(*instruments)
    supports = [{x for x in range(g.cols) if g[j,x]} for j in range(g.rows)]
    markers, failures = {}, []
    for y, row in enumerate(target.tolist()):
        active = {x for x,p in enumerate(row) if p}
        for x in sorted(active):
            j = next((j for j,s in enumerate(supports) if x in s and s <= active), None)
            if j is None:
                failures.append((y, x))
            else:
                markers[y,x] = j
    for v in g.nullspace():
        contrast = target*v
        if contrast == zeros(target.rows,1):
            continue
        pos = v.applyfunc(lambda z: max(z,0))
        neg = v.applyfunc(lambda z: max(-z,0))
        assert sum(pos) == sum(neg) and sum(pos)>0
        a, b = pos/sum(pos), neg/sum(neg)
        assert g*a == g*b and target*a != target*b
        return dict(kind="unidentified", worlds=[list(a),list(b)], failures=failures)
    if failures:
        y, x = failures[0]
        zero = [s for s,p in enumerate(target.row(y)) if p==0]
        a = Matrix([int(s==x) for s in range(g.cols)])
        b = Matrix([F(int(s in zero),len(zero)) for s in range(g.cols)])
        assert (target*a)[y]>0 and (target*b)[y]==0
        assert all(not value or (g*b)[j]>0 for j,value in enumerate(g*a))
        return dict(kind="approximation only", worlds=[list(a),list(b)], failures=failures)
    return dict(kind="sequentially exact", markers=markers, failures=[])


def restart(instruments, target):
    # ------------------- One record per attempt, known acceptance probability across all worlds
    entries=[(i,o,y) for i,m in enumerate(instruments) for o in range(m.rows) for y in range(target.rows)]
    weights=len(entries)
    size=weights+len(instruments)+1
    equalities, inequalities=[],[]
    for x in range(target.cols):
        for y in range(target.rows):
            row=[instruments[i][o,x] if out==y else 0 for i,o,out in entries]
            equalities.append(row+[0]*len(instruments)+[-target[y,x]])
    equalities.append([0]*weights+[1]*len(instruments)+[0])
    for i,m in enumerate(instruments):
        for o in range(m.rows):
            row=[int((j,z)==(i,o)) for j,z,_ in entries]+[-int(j==i) for j in range(len(instruments))]+[0]
            inequalities.append(row)
    cost=[0]*(size-1)+[-1]
    rhs=[0]*(len(equalities)-1)+[1]
    opt=linprog(cost,A_ub=np.asarray(inequalities,float),b_ub=np.zeros(len(inequalities)),
                A_eq=np.asarray(equalities,float),b_eq=rhs,bounds=(0,None),method="highs")
    if not opt.success:
        raise ValueError(opt.message)
    a=Matrix(equalities)
    b=Matrix(inequalities)
    coef=Matrix([F(float(v)).limit_denominator(10**7) for v in opt.x])
    assert min(coef)>=0 and a*coef==Matrix(rhs) and max(b*coef)<=0
    dual=Matrix([F(float(v)).limit_denominator(10**7) for v in opt.eqlin.marginals])
    slack=Matrix([F(float(v)).limit_denominator(10**7) for v in opt.ineqlin.marginals])
    assert max(slack)<=0 and max(a.T*dual+b.T*slack-Matrix(cost))<=0
    assert (Matrix(rhs).T*dual)[0]==-coef[-1]
    return dict(accept=coef[-1],weights=list(coef[weights:-1]),
                events=[(e,p) for e,p in zip(entries,coef) if p])

from fractions import Fraction as F
import numpy as np
from scipy.optimize import linprog
from sympy import Matrix
from .channels import stochastic


def rational(values):
    return Matrix([F(float(x)).limit_denominator(10**7) for x in values])


def cone(instruments,target):
    # ------------------- Positive lifts or signed latent states certifying impossibility
    for m in [*instruments,target]:
        stochastic(m)
    g=Matrix.vstack(*instruments)
    rays=np.asarray(g,float)
    lift=[]
    for y in range(target.rows):
        t=target.row(y)
        fit=linprog(np.zeros(g.rows),A_eq=rays.T,b_eq=np.asarray(t,float).ravel(),
                    bounds=(0,None),method="highs")
        if fit.success:
            b=rational(fit.x)
            if min(b)>=0 and b.T*g==t:
                lift.append(list(b))
                continue
        elif fit.status==2:
            sep=linprog(np.zeros(g.cols),A_ub=np.vstack([-rays,np.asarray(t,float)]),
                        b_ub=[0]*g.rows+[-1],bounds=(None,None),method="highs")
            if sep.success:
                h=rational(sep.x)
                if min(g*h)>=0 and (t*h)[0]<0:
                    return dict(possible=False,label=y,signed=list(h))
        from .exact_cone import solve_row
        inside,cert=solve_row(g,t)
        if not inside:
            return dict(possible=False,label=y,signed=list(cert))
        lift.append(list(cert))
    return dict(possible=True,lift=lift)


def hard_deterministic(instruments,target):
    if any(v not in (0,1) for v in target) or any(sum(target.col(i))!=1 for i in range(target.cols)):
        raise ValueError("The fixed-horizon theorem requires a deterministic target")
    labels=[list(target.col(x)).index(1) for x in range(target.cols)]
    good=[]
    for i,channel in enumerate(instruments):
        if all(len({labels[x] for x in range(target.cols) if channel[j,x]})<=1 for j in range(channel.rows)):
            good.append(i)
    return good


def hierarchy(instruments,target):
    from .history_interface import profile
    result=profile(instruments,target)
    for field,name in (("hard_cap_exact","one record"),("finite_state_exact","finite memory"),
                       ("uniform_mean_exact","uniform mean"),("almost_sure_exact","sequentially exact"),
                       ("identifiable","approximation only")):
        if result[field]:
            return name
    return "unidentified"

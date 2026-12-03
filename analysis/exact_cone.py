from itertools import combinations
from sympy import Matrix, zeros


def solve_row(g,t):
    # ------------------- Exact rational certificate when floating feasibility is inconclusive
    for v in g.nullspace():
        contrast=(t*v)[0]
        if contrast:
            return False,-v/contrast
    pivots=list(g.rref()[1])
    rank=len(pivots)
    reduced=g[:,pivots]
    row=t[:,pivots]
    unique=list(dict.fromkeys(tuple(w) for w in reduced.tolist()))
    sources=[next(j for j in range(g.rows) if tuple(reduced.row(j))==u) for u in unique if any(u)]
    for choose in combinations(sources,rank):
        basis=reduced[list(choose),:]
        if basis.det()==0:
            continue
        weights=basis.T.inv()*row.T
        if min(weights)>=0:
            b=zeros(g.rows,1)
            for i,v in zip(choose,weights):
                b[i]=v
            if b.T*g!=t:
                raise ArithmeticError("Cone certificate failed in original coordinates")
            return True,b
    # ---- The pointed dual cone has an extreme separating ray with rank minus one active rows
    for choose in combinations(sources,rank-1):
        active=reduced[list(choose),:] if choose else zeros(0,rank)
        basis=active.nullspace()
        if len(basis)!=1:
            continue
        contrast=(row*basis[0])[0]
        if contrast:
            v=-basis[0]/contrast
            if min(reduced*v)>=0:
                h=zeros(g.cols,1)
                for i,x in zip(pivots,v):
                    h[i]=x
                if min(g*h)<0 or (t*h)[0]>=0:
                    raise ArithmeticError("Separating certificate failed in original coordinates")
                return False,h
    raise ArithmeticError("No exact cone certificate recovered")

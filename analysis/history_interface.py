from decimal import Decimal
from fractions import Fraction
import json
from pathlib import Path
import sys
from sympy import Matrix
from .channels import classify
from .finite_memory import cone,hard_deterministic
from .uniform_cost import hard_worlds,solve


def profile(instruments,target):
    # ------------------- One owned logging interface, four resource guarantees and their witnesses
    if not instruments:
        from .channels import stochastic
        stochastic(target)
        missing=next((x for x in range(1,target.cols) if target.col(x)!=target.col(0)),None)
        possible=missing is None
        empty=dict(identifiable=possible,almost_sure_exact=possible,uniform_mean_exact=possible,
                   finite_state_exact=possible,hard_cap_exact=possible)
        if possible:
            empty.update(constant_law=list(target.col(0)),required_queries=0)
        else:
            empty["indistinguishability"]=[[int(s==x) for s in range(target.cols)] for x in (0,missing)]
        return empty
    access=classify(instruments,target)
    identified=access["kind"]!="unidentified"
    exact=access["kind"]=="sequentially exact"
    mean=solve(instruments,target)
    memory=cone(instruments,target)
    deterministic=all(v in (0,1) for v in target)
    deadline=hard_deterministic(instruments,target) if deterministic else None
    if (exact and not identified) or (mean["possible"] and not exact) or (memory["possible"] and not mean["possible"]):
        raise ArithmeticError("Sampling certificates contradict the required resource inclusions")
    report=dict(identifiable=identified,almost_sure_exact=exact,uniform_mean_exact=mean["possible"],
                finite_state_exact=memory["possible"],hard_cap_exact=bool(deadline) if deterministic else None)
    if deadline is not None:
        report["hard_cap_decoding_instruments"]=deadline
    if "worlds" in access:
        report["indistinguishability" if not identified else "one_way_support"]=access["worlds"]
    elif exact:
        report["support_witnesses"]=[dict(label=k[0],state=k[1],row=j) for k,j in access["markers"].items()]
    if mean["possible"]:
        report["supported_signed_coefficients"]=mean["coefficients"]
    elif identified:
        report["rare_population_obstruction"]={k:list(v) if isinstance(v,Matrix) else v
                                               for k,v in hard_worlds(instruments,target,mean).items()}
    report["positive_lift" if memory["possible"] else "finite_memory_separation"]=memory
    return report


def table(rows):
    if not isinstance(rows,list) or not rows or not all(isinstance(row,list) and row for row in rows):
        raise ValueError("A channel needs nonempty rows of probabilities")
    return Matrix([[Fraction(p) for p in row] for row in rows])


if __name__=="__main__":
    spec=json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"),parse_float=Decimal)
    result=profile([table(m) for m in spec["instruments"]],table(spec["target"]))
    print(json.dumps(result,default=str,indent=2))

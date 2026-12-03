import argparse
import json
from fractions import Fraction as F
from pathlib import Path
from random import Random
import gymnasium as gym
from sympy import Matrix, eye
from analysis.history_interface import profile
from analysis.uniform_cost import SignedSampler
from analysis.packed import PackedSampler


def run():
    # ------------------- Predeclared interfaces and certificate generation -------------------
    noise = Matrix([[3,1],[1,3]]) / 4
    gate = Matrix([[7,1],[1,7]]) / 8
    censor = Matrix([[2,0],[0,1],[1,2]]) / 3
    specs = {"noisy_identity":(noise, eye(2)), "erasure":(censor, eye(2)),
             "full":(eye(2), eye(2)), "noisy_gate":(noise, gate)}
    certificates = {k:profile([g],t) for k,(g,t) in specs.items()}
    for key, expected in {"noisy_identity":(True,False,False,False,False),
                          "erasure":(True,True,True,True,False), "full":(True,)*5,
                          "noisy_gate":(True,True,True,False,None)}.items():
        fields = ("identifiable","almost_sure_exact","uniform_mean_exact","finite_state_exact","hard_cap_exact")
        assert tuple(certificates[key][f] for f in fields) == expected
    samplers = [SignedSampler([noise],gate), PackedSampler([noise],gate)]
    env = gym.make("Blackjack-v1", natural=False, sab=False)
    results = {}
    for arm, name in enumerate(("control","erasure","full","signed","packed")):
        records = []
        for rep in range(2000 if arm==0 else 400):
            seed = 17311 + 100000 * arm + rep
            aux, logger = Random(4*seed+1), Random(4*seed+2)
            reads = 0
            def episode():
                nonlocal reads
                state, _ = env.reset(seed=4*seed if reads==0 else None)
                reads += 1
                while True:
                    state, reward, terminated, truncated, _ = env.step(int(state[0]<20))
                    if terminated or truncated:
                        assert terminated and not truncated
                        return int(reward > 0)
            def observe(_):
                return episode() ^ int(logger.randrange(4)==0)
            if name in ("control","full"):
                out = episode()
            elif name == "erasure":
                while True:
                    bit = episode()
                    if logger.randrange(3) < (1 if bit else 2) and (bit or aux.randrange(2)==0):
                        out = bit
                        break
            else:
                out = samplers[arm-3].sample(aux, observe)
            records.append([out,reads])
        results[name] = records
    env.close()
    return dict(certificates=certificates, bounds=[str(samplers[0].total_query_bound),str(samplers[1].bound)],
                measurements=results)


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("output",type=Path)
    target=parser.parse_args().output
    result=json.dumps(run(),default=str,sort_keys=True,separators=(",",":"))+"\n"
    target.write_bytes(result.encode())

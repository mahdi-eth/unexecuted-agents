from fractions import Fraction as F
from sympy import Matrix
from .uniform_cost import WeightedChoice, solve
from .margin_factory import scaled


class Proposal:
    # ------------------- Share the sampled instrument across mutually exclusive symbols -------------------
    def __init__(self, blocks):
        active = []
        self.after = {}
        for i, block in enumerate(blocks):
            cap = max(sum(weight for _, weight in options) for options in block)
            if not cap:
                continue
            active.append((i, cap))
            for o, options in enumerate(block):
                slack = cap - sum(weight for _, weight in options)
                choices = options + ([(None, slack)] if slack else [])
                self.after[i, o] = WeightedChoice(choices)
        self.total = sum(weight for _, weight in active)
        self.before = WeightedChoice(active)

    def draw(self, rng, observe):
        i = self.before.pick(rng)
        return self.after[i, observe(i)].pick(rng)


class PackedSampler:
    def __init__(self, instruments, target):
        lift = solve(instruments, target)
        if not lift["possible"]:
            raise ValueError("A target lacks a supported signed lift")
        blocks = [[[] for _ in range(m.rows)] for m in instruments]
        coords = [(i,o) for i,m in enumerate(instruments) for o in range(m.rows)]
        self.check = {}
        self.bound = F(0)
        for y, row in enumerate(lift["coefficients"]):
            if not any(row):
                continue
            sign = [[[] for _ in range(m.rows)] for m in instruments]
            for (i,o), c in zip(coords, row):
                if c:
                    blocks[i][o].append((y, abs(c)))
                    sign[i][o].append((c < 0, abs(c)))
            if min(row) < 0:
                absolute = Matrix([abs(c) for c in row]).T * Matrix.vstack(*instruments)
                gap = min(F(1,2), min(F(t/m) for t,m in zip(target.row(y), absolute) if t))
                prop = Proposal(sign)
                self.check[y] = prop, gap
                self.bound += 19 * prop.total / gap
        self.outer = Proposal(blocks)
        self.bound += self.outer.total

    def sample(self, rng, observe):
        while True:
            y = self.outer.draw(rng, observe)
            if y is None:
                continue
            if y not in self.check:
                return y
            prop, gap = self.check[y]
            def sign():
                while True:
                    outcome = prop.draw(rng, observe)
                    if outcome is not None:
                        return outcome
            if not scaled(rng, sign, F(2), gap):
                return y

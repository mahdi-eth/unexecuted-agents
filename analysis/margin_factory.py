from fractions import Fraction as F


def coin(rng,p):
    return rng.randrange(p.denominator)<p.numerator


def scaled(rng,draw,scale,gap):
    if not (scale>1 and 0<gap<=F(1,2)):
        raise ValueError("This implementation requires scale > 1 and slack in (0,1/2]")
    # ------------------- Huber's linear factory with exact auxiliary coins
    level=1
    threshold=F(23,5)/gap
    while True:
        while 0<level<threshold:
            if draw():
                level-=1
            else:
                while coin(rng,1/scale):
                    level+=1
        if not level:
            return 1
        boost=1+gap/2
        # ---- A geometric product gives boost**(-level) without large powers
        if not all(coin(rng,1/boost) for _ in range(level)):
            return 0
        scale*=boost
        gap/=2
        threshold*=2


def noisy_reversal(rng, observation):
    # ---- For noisy bit frequency p the new output probability is 5/4 - 3p/2
    inner=lambda: 1-scaled(rng,observation,F(6,5),F(1,10))
    return scaled(rng,inner,F(5,4),F(1,8))

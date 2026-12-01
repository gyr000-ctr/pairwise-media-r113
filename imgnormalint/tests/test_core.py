import math

import pytest

import imgnormalint

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

N = [[(0.0, 0.0, 1.0), (0.0, 0.0, 1.0)], [(0.0, 0.0, 1.0), (0.0, 0.0, 1.0)]]


def _n():
    return imgnormalint.NormalInt(2)

CASES = [
    ("integrate", lambda: isinstance(_n().integrate(N), list)),
    ("flat", lambda: all(abs(v) < 1e-6 for row in _n().integrate(N) for v in row)),
    ("shape", lambda: len(_n().integrate(N)) == 2),
    ("residual", lambda: (_n().integrate(N), _n().residual() >= 0.0)[1]),
    ("levels", lambda: isinstance(_n().levels_used(), int)),
    ("bad_levels", lambda: _raises(lambda: imgnormalint.NormalInt(0))),
    ("bad_normal", lambda: _raises(lambda: _n().integrate([[(0.0, 0.0, 0.0)]]))),
    ("bad_image", lambda: _raises(lambda: _n().integrate([]))),
    ("type", lambda: isinstance(_n().integrate(N), list)),
    ("det", lambda: _n().integrate(N) == _n().integrate(N)),
    ("nan", lambda: _raises(lambda: _n().integrate([[(float('nan'), 0.0, 1.0)]]))),
    ("no_mut", lambda: _n().integrate([r[:] for r in N]) is not None),
    ("res_type", lambda: (_n().integrate(N), isinstance(_n().residual(), float))[1]),
    ("grad", lambda: isinstance(_n().gradient_error(N), float)),
    ("float", lambda: isinstance(_n().integrate(N)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True

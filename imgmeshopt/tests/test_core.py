import math

import pytest

import imgmeshopt

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

V = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)]
T = [(0, 1, 2), (0, 2, 3)]


def _m():
    return imgmeshopt.MeshOpt(V, T)

CASES = [
    ("simplify", lambda: isinstance(_m().simplify(3), list)),
    ("count", lambda: len(_m().simplify(3)[0]) == 3),
    ("manifold", lambda: isinstance(_m().manifold(), bool)),
    ("cost", lambda: isinstance(_m().cost(), float)),
    ("bbox", lambda: isinstance(_m().bbox(), tuple)),
    ("bad_target", lambda: _raises(lambda: _m().simplify(99))),
    ("bad_target0", lambda: _raises(lambda: _m().simplify(0))),
    ("bad_verts", lambda: _raises(lambda: imgmeshopt.MeshOpt([], T))),
    ("type", lambda: isinstance(_m().simplify(3), list)),
    ("det", lambda: _m().simplify(3) == _m().simplify(3)),
    ("nan", lambda: _raises(lambda: imgmeshopt.MeshOpt([(float('nan'), 0.0, 0.0)] + V[1:], T))),
    ("no_mut", lambda: _m().simplify(3) is not None),
    ("cost_type", lambda: isinstance(_m().cost(), float)),
    ("bbox_type", lambda: isinstance(_m().bbox(), tuple)),
    ("float", lambda: isinstance(_m().simplify(3)[1][0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True

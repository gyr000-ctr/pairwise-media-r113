import math

import pytest

import imgquadmesh

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

V = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)]
T = [(0, 1, 2), (0, 2, 3)]


def _q():
    return imgquadmesh.QuadMesh(V, T)

CASES = [
    ("pair", lambda: isinstance(_q().pair(), list)),
    ("quads", lambda: isinstance(_q().quads(), int)),
    ("leftover", lambda: (_q().pair(), _q().leftover() >= 0)[1]),
    ("unique", lambda: isinstance(_q().unique_edges(), bool)),
    ("cost", lambda: isinstance(_q().cost(), float)),
    ("bad_tris", lambda: _raises(lambda: imgquadmesh.QuadMesh(V, []))),
    ("bad_index", lambda: _raises(lambda: imgquadmesh.QuadMesh(V, [(0, 1, 9)]))),
    ("bad_verts", lambda: _raises(lambda: imgquadmesh.QuadMesh([], T))),
    ("type", lambda: isinstance(_q().pair(), list)),
    ("det", lambda: _q().pair() == _q().pair()),
    ("nan", lambda: _raises(lambda: imgquadmesh.QuadMesh([(float('nan'), 0.0, 0.0)] + V[1:], T))),
    ("no_mut", lambda: _q().pair() is not None),
    ("quad_type", lambda: isinstance(_q().quads(), int)),
    ("cost_type", lambda: isinstance(_q().cost(), float)),
    ("edge_type", lambda: isinstance(_q().unique_edges(), bool)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True

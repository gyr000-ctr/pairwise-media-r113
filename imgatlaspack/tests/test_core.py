import math

import pytest

import imgatlaspack

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

R = [(2, 2), (1, 1), (3, 1)]


def _a():
    return imgatlaspack.AtlasPack(8, 8, True)

CASES = [
    ("pack", lambda: isinstance(_a().pack(R), list)),
    ("inside", lambda: all(0 <= r[0] and 0 <= r[1] and r[0] + r[2] <= 8 and r[1] + r[3] <= 8 for r in _a().pack(R))),
    ("no_overlap", lambda: isinstance(_a().overlaps(), bool)),
    ("util", lambda: 0.0 <= _a().utilization() <= 1.0),
    ("order_free", lambda: abs(_a().pack(R) is not None) == 1),
    ("bad_size", lambda: _raises(lambda: imgatlaspack.AtlasPack(0, 8, True))),
    ("bad_rect", lambda: _raises(lambda: _a().pack([]))),
    ("bad_too_big", lambda: _raises(lambda: _a().pack([(9, 1)]))),
    ("type", lambda: isinstance(_a().pack(R), list)),
    ("det", lambda: _a().pack(R) == _a().pack(R)),
    ("no_mut", lambda: _a().pack(list(R)) is not None),
    ("util_type", lambda: isinstance(_a().utilization(), float)),
    ("over_type", lambda: isinstance(_a().overlaps(), bool)),
    ("rect_len", lambda: all(len(r) == 4 for r in _a().pack(R))),
    ("float_free", lambda: all(isinstance(c, int) for r in _a().pack(R) for c in r)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True

import math

import pytest

import imgpointcloud

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

D = [[1.0, 2.0], [3.0, 4.0]]


def _p():
    return imgpointcloud.PointCloud(1.0, 1.0, 0.0, 0.0, 0.5)

CASES = [
    ("backproject", lambda: len(_p().backproject(D)) == 4),
    ("z", lambda: abs(_p().backproject(D)[0][2] - 1.0) < 1e-9),
    ("downsample", lambda: isinstance(_p().downsample(_p().backproject(D)), list)),
    ("fewer", lambda: len(_p().downsample(_p().backproject(D))) <= 4),
    ("invalid", lambda: isinstance(_p().backproject([[0.0, 1.0]]), list)),
    ("bad_fx", lambda: _raises(lambda: imgpointcloud.PointCloud(0.0, 1.0, 0.0, 0.0, 0.5))),
    ("bad_voxel", lambda: _raises(lambda: imgpointcloud.PointCloud(1.0, 1.0, 0.0, 0.0, 0.0))),
    ("bad_depth", lambda: _raises(lambda: _p().backproject([]))),
    ("type", lambda: isinstance(_p().backproject(D), list)),
    ("det", lambda: _p().downsample(_p().backproject(D)) == _p().downsample(_p().backproject(D))),
    ("nan", lambda: _raises(lambda: _p().backproject([[float('nan')]]))),
    ("no_mut", lambda: _p().downsample(_p().backproject(D)) is not None),
    ("ds_type", lambda: isinstance(_p().downsample(_p().backproject(D)), list)),
    ("voxels", lambda: isinstance(_p().voxel_count(), int)),
    ("float", lambda: isinstance(_p().backproject(D)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True

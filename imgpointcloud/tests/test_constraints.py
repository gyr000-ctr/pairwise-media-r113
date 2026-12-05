"""imgpointcloud 规格约束回归测试（仅标准库 + pytest）。

覆盖题面中的硬性数值与行为约束：
- 针孔反投影解析精度 <= 1e-9；
- 体素哈希聚合：质心/点数与解析式一致（<= 1e-12），次序按 (体素键, 原序)；
- 邻域协方差法线单位化（<= 1e-9），平面点云朝向一致；
- 无效深度剔除、NaN/空图报错；
- 非法焦距与非法体素尺寸为可区分的异常类型；
- 10 万像素端到端流水线 < 800 ms。
"""

import math
import random
import time

import pytest

import imgpointcloud
from imgpointcloud import PointCloud

D = [[1.0, 2.0], [3.0, 4.0]]


def _pc(**kw):
    kw.setdefault("fx", 1.0)
    kw.setdefault("fy", 1.0)
    kw.setdefault("cx", 0.0)
    kw.setdefault("cy", 0.0)
    kw.setdefault("voxel", 0.5)
    return PointCloud(**kw)


# ---------------------------------------------------------------------------
# 反投影
# ---------------------------------------------------------------------------

def test_backproject_basic_contract():
    pc = _pc()
    pts = pc.backproject(D)
    assert isinstance(pts, list) and len(pts) == 4
    assert all(isinstance(c, float) for p in pts for c in p)
    assert abs(pts[0][2] - 1.0) < 1e-9
    # 与独立解析式逐点比对（多组随机内参）。
    rng = random.Random(1)
    for _ in range(50):
        w, h = rng.randint(1, 10), rng.randint(1, 10)
        fx, fy = rng.uniform(0.5, 2000), rng.uniform(0.5, 2000)
        cx, cy = rng.uniform(-20, w + 20), rng.uniform(-20, h + 20)
        depth = [[rng.uniform(0.1, 50.0) for _ in range(w)] for _ in range(h)]
        got = PointCloud(fx, fy, cx, cy, 0.5).backproject(depth)
        expect = [
            ((u - cx) * d / fx, (v - cy) * d / fy, d)
            for v, row in enumerate(depth) for u, d in enumerate(row)
        ]
        assert len(got) == len(expect)
        for g, e in zip(got, expect):
            assert max(abs(g[i] - e[i]) for i in range(3)) <= 1e-9


def test_backproject_hand_computed_pinhole():
    pc = PointCloud(500.0, 500.0, 320.0, 240.0, 0.05)
    p = pc.backproject([[2.0]])[0]
    assert p == pytest.approx([-1.28, -0.96, 2.0], abs=1e-12)


def test_invalid_depths_removed():
    pc = _pc()
    pts = pc.backproject([[0.0, 1.0], [-2.0, 2.0], [1e9, 3.0], [float("inf"), 4.0]])
    assert [p[2] for p in pts] == [1.0, 2.0, 3.0, 4.0]
    assert len(pc.backproject([[0.0, 1.0]])) == 1
    # 显式超远阈值。
    pc5 = PointCloud(1, 1, 0, 0, 0.5, max_depth=5.0)
    assert [p[2] for p in pc5.backproject([[1.0, 6.0, 5.0]])] == [1.0, 5.0]
    assert [p[2] for p in pc.backproject([[1.0, 6.0]], max_depth=5.0)] == [1.0]


def test_nan_and_empty_depth_raise_valueerror():
    pc = _pc()
    with pytest.raises(ValueError):
        pc.backproject([[float("nan")]])
    with pytest.raises(ValueError):
        pc.backproject([[1.0, float("nan")]])
    with pytest.raises(ValueError):
        pc.backproject([])
    with pytest.raises(ValueError):
        pc.backproject([[1.0], "bad-row"])


# ---------------------------------------------------------------------------
# 错误可区分
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("args", [
    (0.0, 1.0, 0.0, 0.0, 0.5),
    (-1.0, 1.0, 0.0, 0.0, 0.5),
    (float("nan"), 1.0, 0.0, 0.0, 0.5),
    (1.0, 0.0, 0.0, 0.0, 0.5),
])
def test_invalid_focal_distinct_error(args):
    with pytest.raises(imgpointcloud.InvalidFocalLengthError):
        PointCloud(*args)


@pytest.mark.parametrize("v", [0.0, -0.1, float("nan"), float("inf")])
def test_invalid_voxel_distinct_error(v):
    with pytest.raises(imgpointcloud.InvalidVoxelSizeError):
        PointCloud(1.0, 1.0, 0.0, 0.0, v)


def test_error_types_are_distinguishable_and_valueerror_subclasses():
    fx_exc = vx_exc = None
    try:
        PointCloud(0.0, 1.0, 0.0, 0.0, 0.5)
    except ValueError as e_fx:
        fx_exc = e_fx
    try:
        PointCloud(1.0, 1.0, 0.0, 0.0, 0.0)
    except ValueError as e_vx:
        vx_exc = e_vx
    assert fx_exc is not None and vx_exc is not None
    fx_msg, vx_msg = str(fx_exc), str(vx_exc)
    assert type(fx_exc) is not type(vx_exc)
    assert isinstance(fx_exc, ValueError) and isinstance(vx_exc, ValueError)
    assert "focal" in fx_msg.lower() or "焦距" in fx_msg
    assert "voxel" in vx_msg.lower() or "体素" in vx_msg
    # 别名可用且指向同一类型。
    assert imgpointcloud.InvalidFocalError is imgpointcloud.InvalidFocalLengthError
    assert imgpointcloud.InvalidVoxelError is imgpointcloud.InvalidVoxelSizeError


# ---------------------------------------------------------------------------
# 体素哈希下采样
# ---------------------------------------------------------------------------

def _analytic_groups(points, v):
    groups = {}
    for i, p in enumerate(points):
        key = (math.floor(p[0] / v), math.floor(p[1] / v), math.floor(p[2] / v))
        groups.setdefault(key, []).append((i, p))
    return groups


@pytest.mark.parametrize("seed", range(60))
def test_voxel_centroids_counts_order(seed):
    rng = random.Random(seed)
    n = rng.randint(0, 300)
    v = rng.choice([0.1, 0.25, 0.5, 1.0, 0.07])
    pts = [(rng.uniform(-3, 3), rng.uniform(-3, 3), rng.uniform(-3, 3)) for _ in range(n)]
    pc = PointCloud(1, 1, 0, 0, v)
    ds = pc.downsample(pts)

    groups = _analytic_groups(pts, v)
    expected_keys = sorted(
        groups, key=lambda k: (k, min(i for i, _ in groups[k]))
    )
    assert pc.voxel_count() == len(ds) == len(groups)
    assert pc.voxel_keys() == expected_keys  # (体素键, 原序) 次序
    recs = pc.voxel_records()
    assert [r["count"] for r in sorted(recs, key=lambda r: (r["key"], r["first_index"]))] == [
        len(groups[k]) for k in expected_keys
    ]
    worst = 0.0
    for out, key in zip(ds, expected_keys):
        members = [p for _, p in groups[key]]
        expect = tuple(sum(c[j] for c in members) / len(members) for j in range(3))
        worst = max(worst, max(abs(a - b) for a, b in zip(out, expect)))
    assert worst <= 1e-12
    # 确定性（跨实例）。
    assert PointCloud(1, 1, 0, 0, v).downsample([p for p in pts]) == ds


def test_voxel_hand_case_and_negative_keys():
    pts = [(0.0, 0.0, 0.0), (0.1, 0.0, 0.0), (0.2, 0.1, 0.0)]
    pc = PointCloud(1, 1, 0, 0, 0.5)
    ds = pc.downsample(pts)
    assert len(ds) == 1 and pc.voxel_count() == 1
    assert ds[0] == pytest.approx((0.1, 1 / 30.0, 0.0), abs=1e-15)
    assert pc.voxel_records()[0]["count"] == 3
    # 负坐标按 floor 分区：(-0.1) -> key -1；(-0.6) -> key -2。
    pc2 = PointCloud(1, 1, 0, 0, 0.5)
    pc2.downsample([(-0.1, 0, 0), (-0.6, 0, 0)])
    assert pc2.voxel_keys() == [(-2, 0, 0), (-1, 0, 0)]
    assert PointCloud(1, 1, 0, 0, 0.5).downsample([]) == []


def test_downsample_does_not_mutate_input():
    src = [(0.0, 0.0, 1.0), (0.1, 0.0, 1.0)]
    snapshot = [tuple(p) for p in src]
    _pc().downsample(src)
    assert src == snapshot


# ---------------------------------------------------------------------------
# 法线
# ---------------------------------------------------------------------------

def _plane_grid(normal, distance, step=0.15, half=10):
    n = normal
    ref = (0.0, 0.0, 1.0) if abs(n[2]) < 0.9 else (1.0, 0.0, 0.0)
    u = (n[1] * ref[2] - n[2] * ref[1],
         n[2] * ref[0] - n[0] * ref[2],
         n[0] * ref[1] - n[1] * ref[0])
    lu = math.sqrt(sum(c * c for c in u))
    u = tuple(c / lu for c in u)
    w = (n[1] * u[2] - n[2] * u[1],
         n[2] * u[0] - n[0] * u[2],
         n[0] * u[1] - n[1] * u[0])
    base = [distance * n[i] for i in range(3)]
    return [
        tuple(base[i] + step * a * u[i] + step * b * w[i] for i in range(3))
        for a in range(-half, half + 1) for b in range(-half, half + 1)
    ]


@pytest.mark.parametrize("seed", range(24))
def test_planar_normals_unit_and_consistent(seed):
    rng = random.Random(seed)
    n = [rng.uniform(-1, 1) for _ in range(3)]
    ln = math.sqrt(sum(c * c for c in n))
    n = tuple(c / ln for c in n)
    pts = _plane_grid(n, rng.uniform(-2, 2))
    pc = PointCloud(1, 1, 0, 0, 0.1)
    nm = pc.estimate_normals(pts, k=16)
    assert len(nm) == len(pts)
    for v in nm:
        norm = math.sqrt(sum(c * c for c in v))
        assert abs(norm - 1.0) <= 1e-9
        assert abs(sum(v[i] * n[i] for i in range(3))) >= 1.0 - 1e-9
    base = nm[0]
    assert all(sum(v[i] * base[i] for i in range(3)) > 0.999 for v in nm)
    assert pc.consistency(nm) > 0.9999


def test_normals_on_downsampled_camera_plane_are_oriented():
    w, h = 64, 48
    fx = fy = 500.0
    cx, cy = w / 2, h / 2
    a, b, c = 0.002, -0.001, 2.0  # 相机系平面 Z = aX + bY + c
    depth = [
        [c / (1.0 - a * (u - cx) / fx - b * (v - cy) / fy) for u in range(w)]
        for v in range(h)
    ]
    pc = PointCloud(fx, fy, cx, cy, 0.05)
    pts = pc.backproject(depth)
    ds = pc.downsample(pts)
    nm = pc.estimate_normals(ds, k=8)
    assert len(nm) == len(ds)
    true_camera_facing = (a, b, -1.0)
    ln = math.sqrt(sum(x * x for x in true_camera_facing))
    true_camera_facing = tuple(x / ln for x in true_camera_facing)
    for v in nm:
        assert abs(math.sqrt(sum(x * x for x in v)) - 1.0) <= 1e-9
        assert sum(v[i] * true_camera_facing[i] for i in range(3)) > 0.999
    base = nm[0]
    assert all(sum(v[i] * base[i] for i in range(3)) > 0.999 for v in nm)


def test_normals_edge_cases_and_radius_mode():
    assert PointCloud(1, 1, 0, 0, 0.1).estimate_normals([]) == []
    tiny = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
    nm = PointCloud(1, 1, 0, 0, 0.1).estimate_normals(tiny)
    assert len(nm) == 4
    assert all(abs(math.sqrt(sum(c * c for c in v)) - 1.0) <= 1e-9 for v in nm)
    pts = _plane_grid((0.0, 0.0, 1.0), 1.0)
    nm_r = PointCloud(1, 1, 0, 0, 0.1).estimate_normals(pts, radius=0.5)
    assert all(abs(math.sqrt(sum(c * c for c in v)) - 1.0) <= 1e-9 for v in nm_r)
    assert all(abs(v[2]) > 1 - 1e-9 for v in nm_r)


# ---------------------------------------------------------------------------
# 流水线 / 模块 API / 性能
# ---------------------------------------------------------------------------

def test_process_result_and_functional_api():
    pc = _pc()
    res = pc.process(D)
    assert isinstance(res, imgpointcloud.PointCloudResult) and isinstance(res, tuple)
    assert len(res.points) == 4
    assert res.voxel_count == len(res.downsampled) == len(res.normals)
    p0, d0, n0 = res
    assert p0 is res.points and d0 is res.downsampled and n0 is res.normals
    assert len(imgpointcloud.backproject(D, 1.0, 1.0)) == 4
    assert len(imgpointcloud.downsample([(0, 0, 0), (0.1, 0, 0)], 0.5)) == 1
    grid = _plane_grid((0.0, 0.0, 1.0), 0.0, step=0.2, half=6)
    assert len(imgpointcloud.estimate_normals(grid)) == len(grid)
    r = imgpointcloud.depth_to_pointcloud(D, 1.0, 1.0, 0.0, 0.0, 0.5)
    assert r.voxel_count == len(r.normals)


def test_determinism_and_no_shared_state():
    pc1 = _pc()
    pc2 = _pc()
    assert pc1.downsample(pc1.backproject(D)) == pc2.downsample(pc2.backproject(D))
    a = pc1.estimate_normals(_plane_grid((0.0, 0.0, 1.0), 0.0))
    b = pc2.estimate_normals(_plane_grid((0.0, 0.0, 1.0), 0.0))
    assert a == b


def test_perf_100k_pixels_under_800ms():
    w, h = 317, 316  # 100172 像素
    fx = fy = 500.0
    a, b, c = 0.002, -0.001, 2.0
    depth = [
        [c / (1.0 - a * (u - w / 2) / fx - b * (v - h / 2) / fy) for u in range(w)]
        for v in range(h)
    ]
    assert w * h >= 100_000
    pc = PointCloud(fx, fy, w / 2, h / 2, 0.05)
    # 预热（含自适应间距估计等一次性开销）。
    pc.process(depth)
    t0 = time.perf_counter()
    res = pc.process(depth)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.8, f"pipeline took {elapsed * 1000:.1f} ms"
    assert len(res.normals) == res.voxel_count
    assert imgpointcloud.normal_consistency(res.normals) > 0.999

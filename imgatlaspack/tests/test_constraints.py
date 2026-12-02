"""imgatlaspack 深层约束回归（题面数值/性能/异常区分）。

与 ``test_core.py`` 的浅层烟测互补：这里逐条校验题面约束。
仅使用 Python 标准库与 pytest。
"""

import math
import random
import time

import pytest

import imgatlaspack
from imgatlaspack import AtlasPack, AtlasSizeError, RectError, RectTooLargeError

EPS = 1e-12


def _geometry_ok(W, H, out, rects, rotate):
    """放置结果全部在图集内、尺寸方向合法、两两不重叠（eps 容差）。"""
    for x, y, w, h in out:
        assert x >= -EPS and y >= -EPS
        assert x + w <= W + EPS and y + h <= H + EPS
        assert all(type(c) is int for c in (x, y, w, h))
        assert w > 0 and h > 0
    for (rw, rh), (x, y, w, h) in zip(rects, out):
        assert (w, h) == (rw, rh) or (rotate and (w, h) == (rh, rw))
    for i in range(len(out)):
        ax, ay, aw, ah = out[i]
        for j in range(i + 1, len(out)):
            bx, by, bw, bh = out[j]
            ox = min(ax + aw, bx + bw) - max(ax, bx)
            oy = min(ay + ah, by + bh) - max(ay, by)
            assert max(0.0, ox) * max(0.0, oy) <= EPS


def _feasible_square(rects, fill=0.8, rotate=True):
    area = sum(w * h for w, h in rects)
    s = max(math.isqrt(int(area / fill)) + 1, max(max(r) for r in rects))
    while True:
        try:
            AtlasPack(s, s, rotate).pack(rects)
            return s
        except RectError:
            s += max(16, s // 10)


# ---------------------------------------------------------------------------
# 基础契约
# ---------------------------------------------------------------------------

R = [(2, 2), (1, 1), (3, 1)]


def test_contract_and_queries():
    p = AtlasPack(8, 8, True)
    out = p.pack(R)
    assert isinstance(out, list) and len(out) == 3
    assert all(len(r) == 4 for r in out)
    _geometry_ok(8, 8, out, R, True)
    assert p.overlaps() is False
    assert isinstance(p.utilization(), float)
    assert abs(p.utilization() - 8 / 64) < 1e-15
    assert AtlasPack(8, 8, True).utilization() == 0.0
    assert AtlasPack(8, 8, True).overlaps() is False


def test_determinism_and_state_isolation():
    assert AtlasPack(8, 8, True).pack(R) == AtlasPack(8, 8, True).pack(R)
    p = AtlasPack(8, 8, True)
    out = p.pack(R)
    out[0] = (99, 99, 99, 99)  # 修改返回副本不得污染内部状态
    assert p.overlaps() is False
    assert abs(p.utilization() - 8 / 64) < 1e-15
    p.pack([(2, 2), (3, 3)])
    assert p.pack([(1, 1)]) == [(0, 0, 1, 1)]
    assert abs(p.utilization() - 1 / 64) < 1e-15


# ---------------------------------------------------------------------------
# 旋转
# ---------------------------------------------------------------------------

def test_rotation_exact_and_required():
    assert AtlasPack(100, 20, True).pack([(20, 50)]) == [(0, 0, 50, 20)]
    assert AtlasPack(100, 20, True).pack([(100, 20)]) == [(0, 0, 100, 20)]
    assert AtlasPack(100, 20, True).pack([(20, 100)]) == [(0, 0, 100, 20)]
    with pytest.raises(RectError):
        AtlasPack(100, 20, False).pack([(20, 50)])
    assert AtlasPack(10, 10, 1).pack([(10, 10)]) == [(0, 0, 10, 10)]
    with pytest.raises(RectError):
        AtlasPack(10, 10, 0).pack([(20, 5)])


def test_rotation_actually_used_and_valid():
    tall = [(3, 40)] * 20 + [(2, 25)] * 20
    out = AtlasPack(200, 30, True).pack(tall)
    _geometry_ok(200, 30, out, tall, True)
    assert any((w, h) == (40, 3) for _x, _y, w, h in out)
    with pytest.raises(RectError):
        AtlasPack(200, 30, False).pack(tall)


def test_full_tiling_and_big_ints():
    p = AtlasPack(10, 10, True)
    p.pack([(2, 5)] * 10)
    assert abs(p.utilization() - 1.0) < 1e-15
    assert p.overlaps() is False
    big = [(10 ** 9 - 11, 10 ** 9), (7, 11)]
    out = AtlasPack(10 ** 9, 10 ** 9, True).pack(big)
    _geometry_ok(10 ** 9, 10 ** 9, out, big, True)
    out = AtlasPack(4, 4, True).pack([(1, 2), [3, 4]])
    _geometry_ok(4, 4, out, [(1, 2), (3, 4)], True)


# ---------------------------------------------------------------------------
# 异常可区分
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [(0, 8), (-1, 8), (8, 0), (8, -3),
                                 (1.5, 8), (8, 1.5), (True, 8),
                                 ("8", 8), (None, 8)])
def test_bad_atlas_size_distinct(bad):
    with pytest.raises(AtlasSizeError):
        AtlasPack(*bad, True)
    assert issubclass(AtlasSizeError, ValueError)


@pytest.mark.parametrize("bad", [[], [(0, 1)], [(1, -2)], [(0, 0)],
                                 [("1", 1)], [(1, 1.0)], [()], [(1,)],
                                 "x", [None], [[1, 2, 3]], [{"w": 1, "h": 2}]])
def test_bad_rect_distinct(bad):
    with pytest.raises(RectError):
        AtlasPack(8, 8, True).pack(bad)
    assert issubclass(RectError, ValueError)


def test_error_types_are_distinguishable_and_too_big():
    assert AtlasSizeError is not RectError
    assert not issubclass(AtlasSizeError, RectError)
    assert issubclass(RectTooLargeError, RectError)
    with pytest.raises(RectTooLargeError):
        AtlasPack(8, 8, True).pack([(9, 1)])
    with pytest.raises(RectError):
        AtlasPack(8, 8, False).pack([(9, 9)])
    with pytest.raises(RectError):
        AtlasPack(4, 4, True).pack([(3, 3), (3, 3)])
    # 烟测辅助函数风格：两者都能被 ValueError 捕获
    for fn in (lambda: AtlasPack(0, 8, True),
               lambda: AtlasPack(8, 8, True).pack([])):
        try:
            fn()
        except ValueError:
            pass
        else:
            raise AssertionError("expected ValueError")


# ---------------------------------------------------------------------------
# 顺序无关
# ---------------------------------------------------------------------------

def test_order_independent_utilization_and_layout_multiset():
    rng = random.Random(123)
    rects = [(rng.randint(1, 30), rng.randint(1, 30)) for _ in range(500)]
    W = H = _feasible_square(rects, 0.7)
    base = AtlasPack(W, H, True).pack(rects)
    base_u = sum(w * h for _x, _y, w, h in base) / (W * H)
    base_mset = sorted(base)
    for t in range(12):
        perm = rects[:]
        random.Random(5000 + t).shuffle(perm)
        p = AtlasPack(W, H, True)
        out = p.pack(perm)
        assert abs(p.utilization() - base_u) <= 1e-9
        assert sorted(out) == base_mset
        _geometry_ok(W, H, out, perm, True)


def test_many_shuffles_utilization_bit_stable():
    random.seed(0)
    rects = [(random.randint(1, 9), random.randint(1, 9)) for _ in range(200)]
    S = _feasible_square(rects, 0.85)

    def util_of(rs):
        p = AtlasPack(S, S, True)
        p.pack(rs)
        return p.utilization()

    u0 = util_of(rects)
    for _ in range(50):
        random.shuffle(rects)
        assert abs(util_of(rects) - u0) <= 1e-9


# ---------------------------------------------------------------------------
# 质量：最小可行方图集的浪费 <= 25%
# ---------------------------------------------------------------------------

def _minimal_waste(rects, rotate=True):
    area = sum(w * h for w, h in rects)
    s = max(math.isqrt(area), max(max(r) for r in rects))
    while True:
        try:
            AtlasPack(s, s, rotate).pack(rects)
            return (s * s - area) / (s * s)
        except RectError:
            s += 1


QUALITY_PATTERNS = [
    ("half-width", [(49, 12), (51, 30), (48, 5), (52, 22)] * 100),
    ("big+skinny", [(60, 60)] * 32 + [(3, 10), (3, 20), (3, 1)] * 266),
    ("two-size", [(34, 21)] * 100 + [(21, 13)] * 100),
    ("wide-strips", [(100, 3), (80, 5), (120, 2), (70, 6)] * 75),
    ("tall-strips", [(3, 100), (5, 80), (2, 120), (6, 70)] * 75),
    ("pow2", [(8, 8), (16, 16), (32, 32), (64, 64)] * 200),
]


@pytest.mark.parametrize("name,rects", QUALITY_PATTERNS,
                         ids=[q[0] for q in QUALITY_PATTERNS])
def test_quality_gap_within_25_percent(name, rects):
    waste = _minimal_waste(rects, True)
    assert waste <= 0.25 + 1e-12, (name, waste)


# ---------------------------------------------------------------------------
# 性能：1 万矩形 < 700 ms
# ---------------------------------------------------------------------------

def test_10k_rects_under_700ms():
    rng = random.Random(2024)
    rects = [(rng.randint(2, 24), rng.randint(2, 24)) for _ in range(10000)]
    W = H = 1600  # 面积占比约 0.66，必然可放下
    p = AtlasPack(W, H, True)
    t0 = time.perf_counter()
    out = p.pack(rects)
    dt = (time.perf_counter() - t0) * 1000.0
    assert dt < 700.0, f"pack 10k took {dt:.1f} ms"
    _geometry_ok(W, H, out, rects, True)
    assert p.overlaps() is False
    assert 0.0 < p.utilization() <= 1.0

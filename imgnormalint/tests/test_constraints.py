"""imgnormalint deep constraint regression (spec, stdlib + pytest only).

The shipped ``tests/test_core.py`` is a 15-case smoke suite.  This file
freezes every hard constraint from the task statement:

* multigrid Poisson reconstruction vs an independent dense direct solve,
  height difference <= 1e-6 (mean-aligned);
* recovered forward-difference gradients match the input normals pixel by
  pixel (<= 1e-6) for height-derived normal maps;
* the arbitrary additive height constant does not change the recovery and
  the output is zero-mean;
* the multigrid residual curve is finite, non-increasing and materially
  shrinks on a genuinely non-integrable field;
* 100k pixels integrate in under 900 ms (cold and warm);
* zero vectors / non-finite normals raise ``InvalidNormalError`` while bad
  level counts raise ``InvalidLevelsError`` and malformed maps raise
  ``InvalidImageError`` -- distinct ``ValueError`` subtypes.

The dense oracle below is deliberately independent of the package internals
(its own edge matrix + Gaussian elimination).
"""

import math
import random
import time

import pytest

import imgnormalint
from imgnormalint import NormalInt


# ---------------------------------------------------------------------------
# Independent reference machinery
# ---------------------------------------------------------------------------

def normals_from_height(z):
    """Unit normals of a height field under n = normalize(-gx, -gy, 1).

    Boundary pixels use the one-sided neighbour convention (the last column
    / row folds back to the previous edge), matching a forward-difference
    normal-map generator.
    """
    h = len(z)
    w = len(z[0])
    out = [[None] * w for _ in range(h)]
    for i in range(h):
        i2 = i + 1 if i + 1 < h else i - 1
        for j in range(w):
            j2 = j + 1 if j + 1 < w else j - 1
            gx = (z[i][j2] - z[i][j]) / (j2 - j)
            gy = (z[i2][j] - z[i][j]) / (i2 - i)
            ln = math.sqrt(gx * gx + gy * gy + 1.0)
            out[i][j] = (-gx / ln, -gy / ln, 1.0 / ln)
    return out


def normal_from_gradient(gx, gy):
    ln = math.sqrt(gx * gx + gy * gy + 1.0)
    return (-gx / ln, -gy / ln, 1.0 / ln)


def smooth_height(h, w, seed=0):
    return [[0.9 * math.sin(i * 0.21 + 0.3)
             + 0.7 * math.cos(j * 0.17)
             + 0.1 * math.sin((i + j) * 0.05 + seed)
             for j in range(w)] for i in range(h)]


def dense_reference(normals):
    """Dense least-squares Poisson solve via Gaussian elimination.

    Builds ``A = Dx^T Dx + Dy^T Dy`` (Neumann free boundaries) and
    ``b = Dx^T p + Dy^T q`` with ``p = -nx/nz``, ``q = -ny/nz``; the last
    matrix row is replaced by the zero-mean gauge ``sum h = 0``.
    """
    h = len(normals)
    w = len(normals[0])
    n = h * w
    p = [[-normals[i][j][0] / normals[i][j][2] for j in range(w)]
         for i in range(h)]
    q = [[-normals[i][j][1] / normals[i][j][2] for j in range(w)]
         for i in range(h)]
    a = [[0.0] * n for _ in range(n)]
    b = [0.0] * n
    for i in range(h):
        for j in range(w):
            k = i * w + j
            if j + 1 < w:
                l = k + 1
                a[k][k] += 1.0
                a[l][l] += 1.0
                a[k][l] -= 1.0
                a[l][k] -= 1.0
                b[k] -= p[i][j]
                b[l] += p[i][j]
            if i + 1 < h:
                l = k + w
                a[k][k] += 1.0
                a[l][l] += 1.0
                a[k][l] -= 1.0
                a[l][k] -= 1.0
                b[k] -= q[i][j]
                b[l] += q[i][j]
    gauge = n - 1
    for j in range(n):
        a[gauge][j] = 1.0
    b[gauge] = 0.0

    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[piv][col]) < 1e-14:
            raise RuntimeError("dense reference singular")
        if piv != col:
            a[col], a[piv] = a[piv], a[col]
            b[col], b[piv] = b[piv], b[col]
        pv = a[col][col]
        for r in range(col + 1, n):
            f = a[r][col] / pv
            if f == 0.0:
                continue
            ar = a[r]
            ac = a[col]
            for c in range(col, n):
                ar[c] -= f * ac[c]
            b[r] -= f * b[col]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        s = b[r]
        ar = a[r]
        for c in range(r + 1, n):
            s -= ar[c] * x[c]
        x[r] = s / ar[r]
    return [[x[i * w + j] for j in range(w)] for i in range(h)]


def forward_gradient_error(z, normals):
    """Max mismatch on existing forward edges (the spec's pixel criterion)."""
    h = len(z)
    w = len(z[0])
    worst = 0.0
    for i in range(h):
        for j in range(w):
            nx, ny, nz = normals[i][j]
            p = -nx / nz
            q = -ny / nz
            if j + 1 < w:
                worst = max(worst, abs((z[i][j + 1] - z[i][j]) - p))
            if i + 1 < h:
                worst = max(worst, abs((z[i + 1][j] - z[i][j]) - q))
    return worst


def max_height_diff_mean_aligned(got, ref):
    g = [v for row in got for v in row]
    r = [v for row in ref for v in row]
    mg = sum(g) / len(g)
    mr = sum(r) / len(r)
    return max(abs(a - mg - (b - mr)) for a, b in zip(g, r))


# ---------------------------------------------------------------------------
# 1. Agreement with the dense direct solve (<= 1e-6)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("shape", [
    (2, 2), (2, 3), (3, 2), (4, 5), (5, 4), (7, 9), (8, 8),
    (10, 13), (16, 16), (17, 12), (21, 21), (24,  24), (32, 32), (33, 30),
])
def test_matches_dense_direct_solve(shape):
    h, w = shape
    nrm = normals_from_height(smooth_height(h, w))
    got = NormalInt(8).integrate(nrm)
    ref = dense_reference(nrm)
    assert max_height_diff_mean_aligned(got, ref) <= 1e-6


def test_matches_dense_on_nonintegrable_gradient_field():
    rng = random.Random(5)
    h, w = 19, 23
    nrm = [[None] * w for _ in range(h)]
    for i in range(h):
        for j in range(w):
            gx = 0.6 * math.cos(i * 0.5 + j * 0.2) + rng.uniform(-0.05, 0.05)
            gy = 0.6 * math.sin(i * 0.3 - j * 0.4) + rng.uniform(-0.05, 0.05)
            nrm[i][j] = normal_from_gradient(gx, gy)
    got = NormalInt(6).integrate(nrm)
    ref = dense_reference(nrm)
    assert max_height_diff_mean_aligned(got, ref) <= 1e-6


@pytest.mark.parametrize("seed", range(6))
def test_matches_dense_many_random_smooth_seeds(seed):
    h, w = 10, 12
    nrm = normals_from_height(smooth_height(h, w, seed=seed))
    got = NormalInt(7).integrate(nrm)
    ref = dense_reference(nrm)
    assert max_height_diff_mean_aligned(got, ref) <= 1e-6
    assert forward_gradient_error(got, nrm) <= 1e-6


# ---------------------------------------------------------------------------
# 2. Gradient matches the input normals pixel by pixel (<= 1e-6)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("shape", [
    (2, 2), (3, 5), (6, 6), (9, 7), (16, 16), (33, 21), (40, 40), (64, 64),
])
def test_gradient_matches_input_normals(shape):
    h, w = shape
    nrm = normals_from_height(smooth_height(h, w))
    got = NormalInt(8).integrate(nrm)
    assert forward_gradient_error(got, nrm) <= 1e-6


def test_gradient_error_method_is_consistent_with_result():
    h, w = 20, 17
    nrm = normals_from_height(smooth_height(h, w))
    ni = NormalInt(6)
    ge = ni.gradient_error(nrm)
    assert isinstance(ge, float) and ge <= 1e-6
    got = ni.integrate(nrm)
    assert abs(ge - forward_gradient_error(got, nrm)) <= 1e-9


def test_gradient_error_standalone_without_prior_integrate():
    nrm = normals_from_height(smooth_height(9, 11))
    assert NormalInt(4).gradient_error(nrm) <= 1e-6


# ---------------------------------------------------------------------------
# 3. Constant offset / gauge invariance
# ---------------------------------------------------------------------------

def test_constant_height_offset_does_not_change_recovery():
    z = smooth_height(12, 14)
    r1 = NormalInt(5).integrate(normals_from_height(z))
    z2 = [[v + 137.5 for v in row] for row in z]
    r2 = NormalInt(5).integrate(normals_from_height(z2))
    assert max(abs(a - b) for ra, rb in zip(r1, r2)
               for a, b in zip(ra, rb)) <= 1e-9


def test_zero_mean_gauge():
    r = NormalInt(6).integrate(
        normals_from_height(smooth_height(10, 13)))
    mean = sum(v for row in r for v in row) / (len(r) * len(r[0]))
    assert abs(mean) <= 1e-9


def test_flat_normals_give_zero_height():
    n = [[(0.0, 0.0, 1.0)] * 5 for _ in range(4)]
    r = NormalInt(4).integrate(n)
    assert max(abs(v) for row in r for v in row) <= 1e-9


# ---------------------------------------------------------------------------
# 4. Multigrid convergence: monotone measurable residual curve
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("shape", [(8, 8), (16, 16), (17, 13), (32, 40)])
def test_residual_history_is_monotone(shape):
    h, w = shape
    nrm = normals_from_height(smooth_height(h, w, seed=1))
    ni = NormalInt(8)
    ni.integrate(nrm)
    hist = ni.residual_history()
    assert len(hist) >= 2
    assert all(isinstance(v, float) and math.isfinite(v) and v >= 0.0
               for v in hist)
    for a, b in zip(hist, hist[1:]):
        assert b <= a * (1.0 + 1e-9) + 1e-30
    assert hist[-1] <= hist[0]
    assert ni.residual() == hist[-1]
    assert isinstance(ni.residual(), float)


def test_residual_history_shrinks_materially_on_hard_field():
    # Non-integrable random slopes leave a large initial mismatch for the
    # path guess; the V-cycles must drive the residual down by orders.
    rng = random.Random(11)
    h, w = 24, 24
    nrm = []
    for i in range(h):
        row = []
        for j in range(w):
            gx = 0.6 * math.cos(i * 0.5 + j * 0.2) + rng.uniform(-0.05, 0.05)
            gy = 0.6 * math.sin(i * 0.3 - j * 0.4) + rng.uniform(-0.05, 0.05)
            row.append(normal_from_gradient(gx, gy))
        nrm.append(row)
    ni = NormalInt(8)
    ni.integrate(nrm)
    hist = ni.residual_history()
    assert ni.cycles() >= 5
    assert hist[-1] < 1e-3 * max(hist[0], 1e-300)
    for a, b in zip(hist, hist[1:]):
        assert b <= a * (1.0 + 1e-9) + 1e-30


def test_history_aliases_share_values():
    nrm = normals_from_height(smooth_height(8, 8))
    ni = NormalInt(6)
    ni.integrate(nrm)
    assert ni.residuals() == ni.residual_history()
    assert ni.history() == ni.residual_history()
    assert ni.convergence_history() == ni.residual_history()


def test_levels_used_is_positive_int_and_honors_cap():
    nrm = normals_from_height(smooth_height(16, 16))
    for lv in (1, 3, 8):
        ni = NormalInt(lv)
        ni.integrate(nrm)
        used = ni.levels_used()
        assert isinstance(used, int) and not isinstance(used, bool)
        assert 1 <= used <= lv


def test_single_level_still_correct():
    nrm = normals_from_height(smooth_height(6, 7))
    ni = NormalInt(1)
    got = ni.integrate(nrm)
    ref = dense_reference(nrm)
    assert max_height_diff_mean_aligned(got, ref) <= 1e-6
    assert forward_gradient_error(got, nrm) <= 1e-6
    assert ni.levels_used() == 1
    assert ni.cycles() >= 1


def test_residual_defaults_to_zero_float():
    r = NormalInt(3).residual()
    assert isinstance(r, float) and r == 0.0


# ---------------------------------------------------------------------------
# 5. Distinguishable errors
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [0, -1, -5, 1.5, 2.0, "3", None, True])
def test_invalid_levels_distinct_error(bad):
    with pytest.raises(imgnormalint.InvalidLevelsError):
        NormalInt(bad)


@pytest.mark.parametrize("n", [
    [(0.0, 0.0, 0.0)],
    [(0.0, 0.0, 0.0), (0.0, 0.0, 1.0)],
])
def test_zero_vector_normal_error(n):
    with pytest.raises(imgnormalint.InvalidNormalError):
        NormalInt(2).integrate([n])


@pytest.mark.parametrize("val", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_normal_error(val):
    with pytest.raises(imgnormalint.InvalidNormalError):
        NormalInt(2).integrate([[(val, 0.0, 1.0)]])


@pytest.mark.parametrize("img", [
    [],
    [[]],
    [[(0.0, 0.0, 1.0)], [(0.0, 0.0, 1.0), (0.0, 0.0, 1.0)]],
    [[(0.0, 0.0)]],
    [[(0.0, 0.0, 1.0, 2.0)]],
    [[1.0]],
])
def test_invalid_image_error(img):
    with pytest.raises(imgnormalint.InvalidImageError):
        NormalInt(2).integrate(img)


def test_error_types_are_distinguishable_and_value_errors():
    lv = nrm = img = None
    try:
        NormalInt(0)
    except ValueError as e:
        lv = e
    try:
        NormalInt(2).integrate([[(0.0, 0.0, 0.0)]])
    except ValueError as e:
        nrm = e
    try:
        NormalInt(2).integrate([])
    except ValueError as e:
        img = e
    assert lv is not None and nrm is not None and img is not None
    assert type(lv) is not type(nrm)
    assert type(nrm) is not type(img)
    assert type(lv) is not type(img)
    assert issubclass(imgnormalint.InvalidLevelsError, ValueError)
    assert issubclass(imgnormalint.InvalidNormalError, ValueError)
    assert issubclass(imgnormalint.InvalidImageError, ValueError)
    # Aliases point at the same exception type.
    assert imgnormalint.LevelsError is imgnormalint.InvalidLevelsError
    assert imgnormalint.NormalError is imgnormalint.InvalidNormalError
    assert imgnormalint.ImageError is imgnormalint.InvalidImageError


# ---------------------------------------------------------------------------
# 6. Behavioural contract
# ---------------------------------------------------------------------------

def test_returns_float_nested_list_matching_shape():
    nrm = normals_from_height(smooth_height(5, 7))
    out = NormalInt(4).integrate(nrm)
    assert isinstance(out, list) and len(out) == 5
    assert all(isinstance(row, list) and len(row) == 7 for row in out)
    assert all(isinstance(v, float) for row in out for v in row)


def test_deterministic_and_input_not_mutated():
    nrm = normals_from_height(smooth_height(8, 9))
    snapshot = [[tuple(v) for v in row] for row in nrm]
    a = NormalInt(5).integrate(nrm)
    b = NormalInt(5).integrate([row[:] for row in nrm])
    assert a == b
    assert nrm == snapshot


def test_instance_reuse_is_deterministic():
    nrm = normals_from_height(smooth_height(6, 6))
    ni = NormalInt(5)
    a = ni.integrate(nrm)
    b = ni.integrate(nrm)
    assert a == b
    assert ni.levels_used() == 5 or ni.levels_used() >= 1


def test_single_pixel_image():
    out = NormalInt(3).integrate([[(0.0, 0.0, 1.0)]])
    assert out == [[0.0]]


def test_single_row_and_single_column():
    row_img = [[(0.0, 0.1, 1.0), (0.1, 0.0, 1.0), (0.0, 0.0, 1.0)]]
    col_img = [[(0.0, 0.0, 1.0)], [(0.1, 0.0, 1.0)], [(0.0, 0.0, 1.0)]]
    for img in (row_img, col_img):
        out = NormalInt(3).integrate(img)
        assert len(out) == len(img)
        assert len(out[0]) == len(img[0])
        assert forward_gradient_error(out, img) <= 1e-6


def test_functional_api_matches_class():
    nrm = normals_from_height(smooth_height(7, 5))
    a = imgnormalint.integrate_normals(nrm, levels=4)
    b = NormalInt(4).integrate(nrm)
    assert a == b
    assert isinstance(imgnormalint.gradient_error(nrm, levels=4), float)


# ---------------------------------------------------------------------------
# 7. Performance: 100k pixels <= 900 ms (the task's exact budget)
# ---------------------------------------------------------------------------

def _hundred_k_normals():
    w, h = 317, 316  # 100172 pixels
    return normals_from_height(smooth_height(h, w, seed=3))


def test_perf_100k_pixels_under_900ms():
    nrm = _hundred_k_normals()
    assert len(nrm) * len(nrm[0]) >= 100_000
    ni = NormalInt(8)
    ni.integrate(nrm)  # warmup: one-time hierarchy / path costs
    t0 = time.perf_counter()
    out = ni.integrate(nrm)
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.9, "warm integration took {:.1f} ms".format(elapsed * 1000)
    assert len(out) == 316 and len(out[0]) == 317
    assert forward_gradient_error(out, nrm) <= 1e-6


def test_perf_100k_cold_under_900ms():
    nrm = _hundred_k_normals()
    t0 = time.perf_counter()
    out = NormalInt(8).integrate(nrm)  # fresh instance, cold hierarchy build
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.9, "cold integration took {:.1f} ms".format(elapsed * 1000)
    assert forward_gradient_error(out, nrm) <= 1e-6

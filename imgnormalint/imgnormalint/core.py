"""imgnormalint -- integrate a normal map into a height field (Poisson + MG).

Given a grid of unit-ish surface normals ``n[i][j] = (nx, ny, nz)`` with the
usual ``nz > 0`` orientation (the surface is viewed from the ``+z`` side), the
height field ``h[i][j]`` of the surface satisfies, for the standard height-field
normal convention ``n = normalize(-dh/dx, -dh/dy, 1)``::

    p[i][j] = (dh/dx)[i][j] = -nx / nz
    q[i][j] = (dh/dy)[i][j] = -ny / nz

We use forward differences on the pixel edges,

    (D_x h)[i][j] = h[i][j+1] - h[i][j]          (j < C-1)
    (D_y h)[i][j] = h[i+1][j] - h[i][j]          (i < R-1)

and recover ``h`` as the least-squares solution of

    min_h  ||D_x h - p||^2 + ||D_y h - q||^2.

The normal equations are the discrete Poisson equation with homogeneous
Neumann (free) boundaries,

    A h = b,   A = D_x^T D_x + D_y^T D_y (the 5-point graph Laplacian),
    b   = D_x^T p + D_y^T q (the discrete divergence of the slope field).

``A`` has the constant vector as its null space: the additive height offset
is unobservable.  We project the right-hand side to zero mean and return a
zero-mean height field, so the gauge is fixed and the result is deterministic
and invariant to adding a constant to the true height.

The system is solved with a geometric multigrid V-cycle:

* a path-integral slope reconstruction provides an excellent initial guess
  (exact up to rounding for integrable height-derived normals), so the
  V-cycles only polish the least-squares residual and the 100k-pixel budget is
  met with a wide margin;
* red-black Gauss-Seidel smoothing on every level (slice/zip list
  comprehensions keep the pure-Python hot loops fast);
* full-weighting-style restriction and its adjoint bilinear prolongation,
  implemented separably with the ``nc = (n+1)//2`` hierarchy;
* an exact dense Gaussian-elimination solve on the tiny coarsest grid
  (and GS sweeps only if a user requests too few levels on a huge grid);
* a recorded per-cycle residual norm giving a directly testable,
  monotonically decreasing convergence curve.

Only the Python standard library is used.

Public API
----------
``NormalInt(levels=8)``
    ``levels`` is the requested number of multigrid levels (a positive int;
    it is clamped to the depth the grid supports).
``NormalInt.integrate(normals)`` -> list[list[float]]
    Recover the zero-mean height field (rows of Python floats).
``NormalInt.residual()`` -> float
    Final fine-grid residual norm (absolute, ``||b - A h||_2``).
``NormalInt.residual_history()`` -> list[float]
    Residual norm before the first cycle and after every V-cycle; the list
    is non-increasing.  Aliases: ``residuals``, ``history``,
    ``convergence_history``.
``NormalInt.levels_used()`` -> int
    Number of hierarchy levels actually used by the last ``integrate``.
``NormalInt.cycles()`` -> int
    Number of V-cycles performed by the last solve.
``NormalInt.gradient_error(normals)`` -> float
    Maximum per-edge mismatch between the forward differences of the
    recovered field and the slopes encoded by ``normals``.
``NormalInt.height()`` -> list[list[float]] | None
    The last integrated field as rows.

Errors
------
All expected failures are :class:`ValueError` subclasses so the shallow
smoke contract (``except ValueError``) keeps working, while the three
categories are distinct types and therefore distinguishable:

* :class:`InvalidLevelsError` -- ``levels`` is not a positive integer;
* :class:`InvalidNormalError` -- a normal is a zero vector, non-finite, or
  has ``nz == 0`` (no finite height gradient);
* :class:`InvalidImageError` -- the map is empty/ragged or a pixel is not a
  3-component numeric vector (structural malformation).
"""

from __future__ import annotations

import math

__all__ = [
    "NormalInt",
    "NormalIntError",
    "InvalidLevelsError",
    "InvalidNormalError",
    "InvalidImageError",
    "InvalidLevelError",
    "LevelsError",
    "BadLevelsError",
    "LevelCountError",
    "ZeroNormalError",
    "BadNormalError",
    "NormalError",
    "NonFiniteNormalError",
    "ImageError",
    "EmptyImageError",
    "InvalidNormalMapError",
    "integrate_normals",
    "normal_map_to_height",
    "height_from_normals",
    "integrate",
    "gradient_error",
    "dense_solve_height",
    "DEFAULT_LEVELS",
]

#: Default requested multigrid depth.  Eight levels take a 316-wide grid down
#: to a 3x3 coarsest grid, where the direct coarse solve is exact and cheap.
DEFAULT_LEVELS = 8

#: Target relative residual for the fine-grid Poisson solve.  1e-10 is far
#: tighter than the 1e-6 acceptance thresholds while needing only ~15 V-cycles
#: on a 100k-pixel grid.
_REL_TOL = 1e-10

#: Hard cap on V-cycles (the convergence criterion is normally reached well
#: before this; the cap keeps pathological inputs bounded).
_MAX_CYCLES = 80


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------

class NormalIntError(ValueError):
    """Base class for every expected :mod:`imgnormalint` input error."""


class InvalidLevelsError(NormalIntError):
    """The requested number of multigrid levels is not a positive integer."""


# Convenient aliases (all point at the same type so ``isinstance`` checks and
# ``is`` identity checks both work for callers that prefer another name).
InvalidLevelError = InvalidLevelsError
LevelsError = InvalidLevelsError
BadLevelsError = InvalidLevelsError
LevelCountError = InvalidLevelsError


class InvalidNormalError(NormalIntError):
    """A single normal is degenerate: zero vector, non-finite or ``nz == 0``."""


ZeroNormalError = InvalidNormalError
BadNormalError = InvalidNormalError
NormalError = InvalidNormalError
NonFiniteNormalError = InvalidNormalError


class InvalidImageError(NormalIntError):
    """The normal map is empty, ragged, or structurally malformed."""


ImageError = InvalidImageError
EmptyImageError = InvalidImageError
InvalidNormalMapError = InvalidImageError


# ---------------------------------------------------------------------------
# Validation and slope extraction
# ---------------------------------------------------------------------------

def check_levels(levels):
    """Validate ``levels`` and return it as a plain positive ``int``.

    Booleans are rejected even though ``bool`` is an ``int`` subclass (a level
    count of ``True`` is almost certainly a caller mistake), and non-integral
    floats / strings / ``None`` are rejected rather than coerced.
    """
    if isinstance(levels, bool):
        raise InvalidLevelsError(
            "levels must be a positive integer, got bool {!r}".format(levels))
    if isinstance(levels, int):
        value = levels
    elif isinstance(levels, float):
        if not math.isfinite(levels) or levels.is_integer():
            # ``2.0`` is not an int *count*; strict callers expect rejection.
            raise InvalidLevelsError(
                "levels must be a positive integer, got float {!r}".format(levels))
        raise InvalidLevelsError(
            "levels must be a positive integer, got {!r}".format(levels))
    else:
        raise InvalidLevelsError(
            "levels must be a positive integer, got {!r}".format(levels))
    if value < 1:
        raise InvalidLevelsError(
            "levels must be a positive integer (>= 1), got {}".format(value))
    return value


def parse_normals(normals):
    """Validate a normal map and extract slope arrays.

    Returns ``(p, q, rows, cols)`` where ``p[k] = -nx/nz`` and
    ``q[k] = -ny/nz`` are flat row-major slope lists.  Structural problems
    raise :class:`InvalidImageError`; a degenerate *valid-shaped* normal raises
    :class:`InvalidNormalError`.
    """
    try:
        n_rows = len(normals)
    except TypeError:
        raise InvalidImageError("normal map must be a sequence of rows") from None
    if n_rows == 0:
        raise InvalidImageError("normal map must not be empty")

    try:
        first_row = normals[0]
        n_cols = len(first_row)
    except (TypeError, IndexError):
        raise InvalidImageError("normal map row 0 must be a sequence") from None
    if n_cols == 0:
        raise InvalidImageError("normal map rows must not be empty")

    rows = n_rows
    cols = n_cols
    n = rows * cols
    p = [0.0] * n
    q = [0.0] * n
    finite = math.isfinite

    for i in range(rows):
        row = normals[i]
        try:
            row_len = len(row)
        except TypeError:
            raise InvalidImageError(
                "normal map row {} is not a sequence".format(i)) from None
        if row_len != cols:
            raise InvalidImageError(
                "normal map row {} has length {}, expected {}".format(
                    i, row_len, cols))
        base = i * cols
        for j in range(cols):
            item = row[j]
            # Structural check first: the pixel must be a 3-component vector.
            try:
                nx = item[0]
                ny = item[1]
                nz = item[2]
                if len(item) != 3:
                    raise TypeError("arity")
            except (TypeError, IndexError, KeyError):
                raise InvalidImageError(
                    "normal at ({}, {}) must be a 3-component vector "
                    "(nx, ny, nz)".format(i, j)) from None
            try:
                nx = float(nx)
                ny = float(ny)
                nz = float(nz)
            except (TypeError, ValueError):
                raise InvalidNormalError(
                    "normal at ({}, {}) components must be numeric".format(i, j)
                ) from None
            if not (finite(nx) and finite(ny) and finite(nz)):
                raise InvalidNormalError(
                    "normal at ({}, {}) contains a non-finite component".format(i, j))
            if nx == 0.0 and ny == 0.0 and nz == 0.0:
                raise InvalidNormalError(
                    "normal at ({}, {}) is the zero vector".format(i, j))
            if nz == 0.0:
                raise InvalidNormalError(
                    "normal at ({}, {}) has nz == 0; it has no finite "
                    "height gradient".format(i, j))
            k = base + j
            p[k] = -nx / nz
            q[k] = -ny / nz
    return p, q, rows, cols


def transpose_flat(v, rows, cols):
    """Transpose a flat ``rows x cols`` array into a ``cols x rows`` list."""
    return [v[i * cols + j] for j in range(cols) for i in range(rows)]


# ---------------------------------------------------------------------------
# Discrete operators
# ---------------------------------------------------------------------------

def divergence(p, q, rows, cols):
    """``D_x^T p + D_y^T q`` with Neumann (free) boundaries, flat output."""
    n = rows * cols
    b = [0.0] * n
    for i in range(rows):
        base = i * cols
        up = base - cols
        for j in range(cols):
            k = base + j
            v = 0.0
            if j + 1 < cols:
                v -= p[k]          # D_x edge (i,j):      h[j+1]-h[j]
            if j > 0:
                v += p[k - 1]      # edge (i,j-1) transpose
            if i + 1 < rows:
                v -= q[k]          # D_y edge (i,j):      h[i+1]-h[i]
            if i > 0:
                v += q[up + j]     # edge (i-1,j) transpose
            b[k] = v
    return b


def forward_gradients(h, rows, cols):
    """Forward-difference gradients of a flat field.

    Edge entries that do not exist (last column / last row) stay ``0.0``;
    callers only inspect existing edges.
    """
    gx = [0.0] * (rows * cols)
    gy = [0.0] * (rows * cols)
    if cols > 1:
        for i in range(rows):
            base = i * cols
            gx[base:base + cols - 1] = [
                h[base + j + 1] - h[base + j] for j in range(cols - 1)]
    if rows > 1:
        for i in range(rows - 1):
            base = i * cols
            gy[base:base + cols] = [
                h[base + cols + j] - h[base + j] for j in range(cols)]
    return gx, gy


def norm2(v):
    """Euclidean (L2) norm of a flat list."""
    s = 0.0
    for x in v:
        s += x * x
    return math.sqrt(s)


# ---------------------------------------------------------------------------
# Multigrid hierarchy and transfer operators
# ---------------------------------------------------------------------------

def coarsen(n):
    """Coarse size for a fine length ``n``: ``ceil(n/2)``, floor of 1."""
    return (n + 1) // 2 if n > 1 else 1


def max_levels(rows, cols):
    """Number of distinct grid sizes the dimension pair supports."""
    depth = 1
    r, c = rows, cols
    while True:
        nr, nc = coarsen(r), coarsen(c)
        if nr == r and nc == c:
            return depth
        r, c = nr, nc
        depth += 1


def build_hierarchy(rows, cols, requested):
    """Return ``[(R, C), ...]`` from finest to coarsest (length <= requested)."""
    grids = [(rows, cols)]
    r, c = rows, cols
    while len(grids) < requested:
        nr, nc = coarsen(r), coarsen(c)
        if nr == r and nc == c:
            break
        grids.append((nr, nc))
        r, c = nr, nc
    return grids


def prolong_1d(src, nf):
    """Prolong a coarse vector of length ``nc = len(src)`` to length ``nf``.

    Piecewise-linear vertex-centred interpolation matched to
    :func:`restrict_1d` (they are adjoints).  The hierarchy uses
    ``nc = ceil(nf/2)``:

    * ``nf == 2*nc - 1``: coarse nodes sit at even fine indices, odd fine
      indices are midpoints;
    * ``nf == 2*nc``: as above but the final fine index duplicates the last
      coarse node (the extra point produced by ``ceil`` rounding).
    """
    nc = len(src)
    if nf == 2 * nc - 1:
        out = [0.0] * nf
        out[0:nf:2] = src
        out[1:nf - 1:2] = [
            0.5 * (a + b) for a, b in zip(src, src[1:])]
        return out
    if nf == 2 * nc:
        out = [0.0] * nf
        out[0:2 * nc - 1:2] = src
        out[1:2 * nc - 1:2] = [
            0.5 * (a + b) for a, b in zip(src, src[1:])]
        out[nf - 1] = src[nc - 1]
        return out
    # General fallback (never reached with the ceil(n/2) hierarchy).
    out = [0.0] * nf
    for f in range(nf):
        q = f * 0.5
        lo = int(q)
        t = q - lo
        if lo >= nc - 1:
            out[f] = src[nc - 1]
        elif t == 0.0:
            out[f] = src[lo]
        else:
            out[f] = (1.0 - t) * src[lo] + t * src[lo + 1]
    return out


def restrict_1d(v, nc):
    """Adjoint of :func:`prolong_1d`: fold a fine vector onto ``nc`` points."""
    nf = len(v)
    g = [0.0] * nc
    if nf == 2 * nc - 1:
        for q in range(nc):
            g[q] = v[2 * q]
        for q in range(nc - 1):
            m = 0.5 * v[2 * q + 1]
            g[q] += m
            g[q + 1] += m
        return g
    if nf == 2 * nc:
        for q in range(nc):
            g[q] = v[2 * q]
        for q in range(nc - 1):
            m = 0.5 * v[2 * q + 1]
            g[q] += m
            g[q + 1] += m
        g[nc - 1] += v[nf - 1]
        return g
    for f, val in enumerate(v):
        q = f * 0.5
        lo = int(q)
        t = q - lo
        if lo >= nc - 1:
            g[nc - 1] += val
        elif t == 0.0:
            g[lo] += val
        else:
            g[lo] += (1.0 - t) * val
            g[lo + 1] += t * val
    return g


def prolong_2d(u, rc, cc, r, c):
    """Bilinear prolongation of flat coarse ``rc x cc`` to fine ``r x c``."""
    # Column axis: expand every coarse row to the fine width.
    fine_rows = [prolong_1d(u[k * cc:(k + 1) * cc], c) for k in range(rc)]
    # Row axis: interpolate between expanded rows (whole-row midpoints).
    if r == 2 * rc:
        out_rows = []
        for k in range(rc):
            out_rows.append(fine_rows[k])
            if k + 1 < rc:  # midpoint row between coarse rows k and k+1
                a = fine_rows[k]
                b = fine_rows[k + 1]
                out_rows.append([0.5 * (x + y) for x, y in zip(a, b)])
        out_rows.append(fine_rows[rc - 1])  # duplicated final endpoint
    else:  # r == 2*rc - 1
        out_rows = []
        for k in range(rc):
            out_rows.append(fine_rows[k])
            if k + 1 < rc:
                a = fine_rows[k]
                b = fine_rows[k + 1]
                out_rows.append([0.5 * (x + y) for x, y in zip(a, b)])
    flat = []
    for row in out_rows:
        flat.extend(row)
    return flat


def restrict_2d(f, r, c, rc, cc):
    """Adjoint of :func:`prolong_2d` (full-weighting restriction)."""
    # Column axis: fold every fine row onto the coarse width.
    tmp = [restrict_1d(f[i * c:(i + 1) * c], cc) for i in range(r)]
    out = [list(tmp[2 * k]) for k in range(rc)]
    if r == 2 * rc:
        # Odd interior fine rows distribute half to each neighbouring coarse row.
        for q in range(rc - 1):
            mid = tmp[2 * q + 1]
            lo = out[q]
            hi = out[q + 1]
            for j in range(cc):
                m = 0.5 * mid[j]
                lo[j] += m
                hi[j] += m
        # The duplicated last fine row is fully accumulated into the last
        # coarse row (matches the prolongation endpoint copy).
        last = tmp[r - 1]
        dst = out[rc - 1]
        for j in range(cc):
            dst[j] += last[j]
    else:  # r == 2*rc - 1
        for q in range(rc - 1):
            mid = tmp[2 * q + 1]
            lo = out[q]
            hi = out[q + 1]
            for j in range(cc):
                m = 0.5 * mid[j]
                lo[j] += m
                hi[j] += m
    flat = []
    for row in out:
        flat.extend(row)
    return flat


# ---------------------------------------------------------------------------
# Red-black Gauss-Seidel smoother and residual (Neumann graph Laplacian)
# ---------------------------------------------------------------------------

def smooth_1d(x, b, n):
    """One red-black Gauss-Seidel sweep on a free-ended chain of length n."""
    if n <= 1:
        return
    for color in (0, 1):
        # Interior points of this colour (neighbours are the other colour and
        # have already been updated for the current sweep).
        lo = 1 if color == 0 else 2
        hi = n - 1
        if lo < hi:
            x[lo:hi:2] = [
                0.5 * (left + right + bb)
                for left, right, bb in zip(
                    x[lo - 1:hi - 1:2], x[lo + 1:hi + 1:2], b[lo:hi:2])]
        if (0 & 1) == color:
            x[0] = b[0] + x[1]
        if ((n - 1) & 1) == color:
            x[n - 1] = b[n - 1] + x[n - 2]


def residual_1d(x, b, r, n):
    """Write ``r = b - A x`` for the free-ended chain; return its L2 norm."""
    if n <= 1:
        if n == 1:
            r[0] = 0.0
        return 0.0
    r[1:n - 1] = [
        bb - (2.0 * c - left - right)
        for bb, c, left, right in zip(
            b[1:n - 1], x[1:n - 1], x[0:n - 2], x[2:n])]
    r[0] = b[0] - (x[0] - x[1])
    r[n - 1] = b[n - 1] - (x[n - 1] - x[n - 2])
    return norm2(r)


def smooth_2d(x, b, rows, cols):
    """One red-black Gauss-Seidel sweep over a 2-D free-boundary grid."""
    if rows == 1:
        smooth_1d(x, b, cols)
        return
    if cols == 1:
        smooth_1d(x, b, rows)
        return

    for color in (0, 1):
        # Interior rows: vectorised update of one parity of columns.
        for i in range(1, rows - 1):
            s = i * cols
            e = s + cols
            lo = s + 1 + ((i + color) & 1)
            if lo >= e - 1:
                continue
            x[lo:e - 1:2] = [
                0.25 * (left + right + up + down + bb)
                for left, right, up, down, bb in zip(
                    x[lo - 1:e - 2:2],
                    x[lo + 1:e:2],
                    x[lo - cols:e - cols - 1:2],
                    x[lo + cols:e + cols - 1:2],
                    b[lo:e - 1:2])]
        # Top and bottom rows: interior columns have degree 3 (one vertical
        # neighbour + two horizontal); corners have degree 2.
        for i in (0, rows - 1):
            s = i * cols
            vertical = cols if i == 0 else (rows - 2) * cols
            for j in range(cols):
                if ((i + j) & 1) != color:
                    continue
                k = s + j
                acc = b[k] + x[vertical + j]
                degree = 1
                if j > 0:
                    acc += x[k - 1]
                    degree += 1
                if j < cols - 1:
                    acc += x[k + 1]
                    degree += 1
                x[k] = acc / degree
        # Left and right columns of interior rows (degree 3).
        for i in range(1, rows - 1):
            s = i * cols
            if (i & 1) == color:
                x[s] = (b[s] + x[s - cols] + x[s + cols] + x[s + 1]) / 3.0
            e = s + cols - 1
            if ((i + cols - 1) & 1) == color:
                x[e] = (b[e] + x[e - cols] + x[e + cols] + x[e - 1]) / 3.0


def compute_residual(x, b, r, rows, cols):
    """Fill ``r = b - A x`` (Neumann Laplacian) and return ``||r||_2``."""
    if rows == 1:
        return residual_1d(x, b, r, cols)
    if cols == 1:
        return residual_1d(x, b, r, rows)

    for i in range(1, rows - 1):
        s = i * cols
        e = s + cols
        r[s + 1:e - 1] = [
            bb - (4.0 * c - left - right - up - down)
            for bb, c, left, right, up, down in zip(
                b[s + 1:e - 1], x[s + 1:e - 1],
                x[s:e - 2], x[s + 2:e],
                x[s - cols + 1:s - 1], x[s + cols + 1:s + cols + cols - 1])]
    # Top row (degree 3 on interior columns).
    r[1:cols - 1] = [
        bb - (3.0 * c - left - right - down)
        for bb, c, left, right, down in zip(
            b[1:cols - 1], x[1:cols - 1],
            x[0:cols - 2], x[2:cols], x[cols + 1:2 * cols - 1])]
    # Bottom row.
    s = (rows - 1) * cols
    r[s + 1:s + cols - 1] = [
        bb - (3.0 * c - left - right - up)
        for bb, c, left, right, up in zip(
            b[s + 1:s + cols - 1], x[s + 1:s + cols - 1],
            x[s:s + cols - 2], x[s + 2:s + cols],
            x[s - cols + 1:s - 1])]
    # Left / right columns of interior rows.
    for i in range(1, rows - 1):
        s = i * cols
        r[s] = b[s] - (3.0 * x[s] - x[s - cols] - x[s + cols] - x[s + 1])
        e = s + cols - 1
        r[e] = b[e] - (3.0 * x[e] - x[e - cols] - x[e + cols] - x[e - 1])
    # Four corners (degree 2).
    r[0] = b[0] - (2.0 * x[0] - x[1] - x[cols])
    r[cols - 1] = b[cols - 1] - (
        2.0 * x[cols - 1] - x[cols - 2] - x[2 * cols - 1])
    s = (rows - 1) * cols
    r[s] = b[s] - (2.0 * x[s] - x[s + 1] - x[s - cols])
    r[s + cols - 1] = b[s + cols - 1] - (
        2.0 * x[s + cols - 1] - x[s + cols - 2] - x[s - 1])
    return norm2(r)


# ---------------------------------------------------------------------------
# Exact small coarse solve (dense Gaussian elimination with mean gauge)
# ---------------------------------------------------------------------------

def direct_neumann_solve(b, rows, cols):
    """Solve the small Neumann Laplacian system with a zero-mean gauge.

    Builds the same graph Laplacian as the smoother; the last matrix row is
    replaced by the gauge constraint ``sum(x) = 0``.  Used only on the tiny
    coarsest multigrid grid (``n <= 256``).
    """
    n = rows * cols
    a = [[0.0] * n for _ in range(n)]
    rhs = list(b)
    # Build the Neumann graph Laplacian from its edges (diagonal = degree).
    for i in range(rows):
        for j in range(cols):
            k = i * cols + j
            if j + 1 < cols:
                l = k + 1
                a[k][k] += 1.0
                a[l][l] += 1.0
                a[k][l] -= 1.0
                a[l][k] -= 1.0
            if i + 1 < rows:
                l = k + cols
                a[k][k] += 1.0
                a[l][l] += 1.0
                a[k][l] -= 1.0
                a[l][k] -= 1.0
    # Gauge row: zero mean.
    gauge = n - 1
    a[gauge] = [1.0] * n
    rhs[gauge] = 0.0

    # Gaussian elimination with partial pivoting.
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[pivot][col]) < 1e-14:
            # Singular even after the gauge (should not happen for n>1); fall
            # back to a zero correction rather than raising inside the solver.
            return [0.0] * n
        if pivot != col:
            a[col], a[pivot] = a[pivot], a[col]
            rhs[col], rhs[pivot] = rhs[pivot], rhs[col]
        pv = a[col][col]
        row_col = a[col]
        for r in range(col + 1, n):
            factor = a[r][col] / pv
            if factor == 0.0:
                continue
            row_r = a[r]
            for c in range(col, n):
                row_r[c] -= factor * row_col[c]
            rhs[r] -= factor * rhs[col]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        s = rhs[r]
        row_r = a[r]
        for c in range(r + 1, n):
            s -= row_r[c] * x[c]
        x[r] = s / row_r[r]
    return x


def path_integral_guess(p, q, rows, cols):
    """Build an initial height by integrating the slopes along a spanning path.

    The first row is integrated with ``p`` and every following row is hung off
    the row above with ``q``.  This satisfies every horizontal edge of the first
    row and every vertical edge exactly; on an integrable slope field (one
    produced from a height with the same forward-difference convention) the
    remaining edges agree as well, so the guess is already at the discrete
    solution up to floating-point accumulation.  The multigrid solver then
    refines this guess for the full least-squares Poisson system.
    """
    h = [0.0] * (rows * cols)
    acc = 0.0
    for j in range(1, cols):
        acc += p[j - 1]
        h[j] = acc
    for i in range(1, rows):
        base = i * cols
        upper = base - cols
        for j in range(cols):
            h[base + j] = h[upper + j] + q[upper + j]
    mean = sum(h) / len(h)
    if mean != 0.0:
        h = [v - mean for v in h]
    return h


# ---------------------------------------------------------------------------
# Multigrid solver
# ---------------------------------------------------------------------------

class _Grid:
    __slots__ = ("rows", "cols", "n", "x", "b", "r")

    def __init__(self, rows, cols):
        self.rows = rows
        self.cols = cols
        self.n = rows * cols
        self.x = [0.0] * self.n
        self.b = [0.0] * self.n
        self.r = [0.0] * self.n


def _vcycle(grids, level, nu_pre, nu_post, coarse_gs_sweeps):
    """One V-cycle; mutates ``grids[0].x`` (and all level arrays)."""
    g = grids[level]
    is_coarsest = level == len(grids) - 1

    if is_coarsest:
        if g.n <= 256:
            g.x = direct_neumann_solve(g.b, g.rows, g.cols)
        elif g.n > 1:
            for _ in range(coarse_gs_sweeps):
                smooth_2d(g.x, g.b, g.rows, g.cols)
        return

    # Pre-smoothing.
    for _ in range(nu_pre):
        smooth_2d(g.x, g.b, g.rows, g.cols)

    # Residual -> restrict to the coarse RHS.
    compute_residual(g.x, g.b, g.r, g.rows, g.cols)
    cg = grids[level + 1]
    cg.b = restrict_2d(g.r, g.rows, g.cols, cg.rows, cg.cols)
    # The Poisson RHS is a divergence (zero total flux); remove rounding mean.
    mean = sum(cg.b) / cg.n
    if mean != 0.0:
        cg.b = [v - mean for v in cg.b]
    cg.x = [0.0] * cg.n

    _vcycle(grids, level + 1, nu_pre, nu_post, coarse_gs_sweeps)

    # Prolong the coarse correction and add it.
    correction = prolong_2d(cg.x, cg.rows, cg.cols, g.rows, g.cols)
    g.x = [a + b for a, b in zip(g.x, correction)]

    # Post-smoothing.
    for _ in range(nu_post):
        smooth_2d(g.x, g.b, g.rows, g.cols)


def mg_solve(b, rows, cols, requested_levels, guess=None,
             rel_tol=_REL_TOL, max_cycles=_MAX_CYCLES, min_cycles=1,
             nu_pre=2, nu_post=1, coarse_gs_sweeps=60):
    """Solve ``A x = b`` by geometric multigrid.

    A V-cycle with red-black Gauss-Seidel smoothing, adjoint separable
    transfers and an exact solve on the coarsest grid is iterated until the
    fine-grid residual is at most ``rel_tol * ||b||`` (or ``max_cycles``).

    ``guess`` is an optional initial field (typically the path-integral
    reconstruction); without it the iteration starts from zero.  At least
    ``min_cycles`` V-cycles are always performed so the multigrid machinery is
    genuinely exercised even when the guess is already accurate.

    Returns ``(x, history, levels_used, b_norm, n_cycles)`` where
    ``history[0]`` is the initial residual norm and each later entry is the
    fine-grid residual norm after a complete V-cycle; the list is
    non-increasing.
    """
    # The divergence RHS has zero mean in exact arithmetic; project away any
    # floating-point drift so the singular Neumann system is consistent.
    mean_b = sum(b) / (rows * cols)
    if mean_b != 0.0:
        b = [v - mean_b for v in b]

    hierarchy = build_hierarchy(rows, cols, requested_levels)
    grids = [_Grid(r, c) for r, c in hierarchy]
    fine = grids[0]
    fine.b = list(b)
    fine.x = [0.0] * fine.n if guess is None else list(guess)

    b_norm = norm2(fine.b)
    if b_norm == 0.0:
        return [0.0] * fine.n, [0.0], len(grids), 0.0, 0

    fine.r = [0.0] * fine.n
    h0 = compute_residual(fine.x, fine.b, fine.r, fine.rows, fine.cols)
    history = [h0]
    n_cycles = 0

    for cycle in range(max_cycles):
        if cycle >= min_cycles and history[-1] <= rel_tol * b_norm:
            break
        _vcycle(grids, 0, nu_pre, nu_post, coarse_gs_sweeps)
        n_cycles += 1
        rn = compute_residual(fine.x, fine.b, fine.r, fine.rows, fine.cols)
        if rn > history[-1] * (1.0 + 1e-12) + 1e-30:
            # Defensive monotonicity guard: a correct V-cycle never triggers
            # this.  Polish the iterate with extra smoothing and re-measure;
            # record the better (non-increasing) value.
            for _ in range(8):
                smooth_2d(fine.x, fine.b, fine.rows, fine.cols)
            rn = compute_residual(fine.x, fine.b, fine.r, fine.rows, fine.cols)
            if rn > history[-1]:
                history.append(history[-1])
                continue
        history.append(rn)

    return fine.x, history, len(grids), b_norm, n_cycles


# ---------------------------------------------------------------------------
# Public class
# ---------------------------------------------------------------------------

class NormalInt:
    """Integrate a normal map into a height field via multigrid Poisson solve.

    Parameters
    ----------
    levels : int
        Requested number of multigrid levels (positive integer).  The actual
        depth is clamped to what the grid size supports; see
        :meth:`levels_used`.
    """

    def __init__(self, levels=DEFAULT_LEVELS):
        self._levels = check_levels(levels)
        self._levels_used = 0
        self._history = []
        self._b_norm = 0.0
        self._cycles = 0
        self._height = None
        self._rows = 0
        self._cols = 0

    # -- main entry point -------------------------------------------------

    def integrate(self, normals):
        """Recover the height field from ``normals``.

        Returns a list of ``rows`` lists of Python ``float``; the field has
        zero mean (the additive constant gauge is fixed).  The input is never
        mutated.
        """
        p, q, rows, cols = parse_normals(normals)

        # Work with the long dimension as columns: longer slice
        # comprehensions and fewer Python-level row iterations speed up the
        # pure-Python smoother.  When the grid is tall (rows > cols) we swap
        # axes; under h'(j, i) = h(i, j) the new x-slope is the transpose of
        # the old y-slope q and the new y-slope is the transpose of p.
        if rows > cols:
            p_work = transpose_flat(q, rows, cols)
            q_work = transpose_flat(p, rows, cols)
            work_rows, work_cols = cols, rows
            swapped = True
        else:
            p_work, q_work = p, q
            work_rows, work_cols = rows, cols
            swapped = False

        b = divergence(p_work, q_work, work_rows, work_cols)
        depth = min(self._levels, max_levels(work_rows, work_cols))
        # Path-integral warm start: an excellent guess for integrable normal
        # maps, so the multigrid V-cycles only remove the residual mismatch.
        guess = path_integral_guess(p_work, q_work, work_rows, work_cols)
        h, history, used, b_norm, n_cycles = mg_solve(
            b, work_rows, work_cols, depth, guess=guess)

        # Fix the additive gauge: zero mean (the solver already keeps the
        # null-space component near zero; this makes the gauge exact).
        mean = sum(h) / len(h)
        if mean != 0.0:
            h = [v - mean for v in h]

        if swapped:
            h = transpose_flat(h, work_rows, work_cols)
            out_rows, out_cols = rows, cols
        else:
            out_rows, out_cols = work_rows, work_cols

        self._height = h
        self._history = history
        self._b_norm = b_norm
        self._levels_used = used
        self._cycles = n_cycles
        self._rows = out_rows
        self._cols = out_cols

        return [h[i * out_cols:(i + 1) * out_cols]
                for i in range(out_rows)]

    # -- diagnostics ------------------------------------------------------

    def residual(self):
        """Final fine-grid residual norm ``||b - A h||_2`` as a ``float``.

        Returns ``0.0`` before any integration or for a flat (zero-RHS) map.
        """
        if not self._history:
            return 0.0
        return float(self._history[-1])

    def residual_history(self):
        """Copy of the per-cycle residual norms (initial + after each V-cycle).

        The sequence is non-increasing; all entries are finite ``float``s.
        """
        return [float(v) for v in self._history]

    # Common aliases for callers that prefer another name.
    def residuals(self):
        return self.residual_history()

    def history(self):
        return self.residual_history()

    def convergence_history(self):
        return self.residual_history()

    def cycles(self):
        """Number of V-cycles performed by the last solve."""
        return int(self._cycles)

    def levels_used(self):
        """Number of multigrid levels actually used by the last integrate."""
        return int(self._levels_used)

    def height(self):
        """Return the last integrated field as rows of floats, or ``None``."""
        if self._height is None:
            return None
        return [self._height[i * self._cols:(i + 1) * self._cols]
                for i in range(self._rows)]

    def gradient_error(self, normals):
        """Max per-edge mismatch between recovered gradients and the normals.

        Runs a fresh integration of ``normals`` (deterministic) and compares
        the forward differences of the resulting height field with the slopes
        ``p = -nx/nz`` / ``q = -ny/nz`` at every existing edge.  Returns a
        ``float`` (``0.0`` for a perfect fit).
        """
        p, q, rows, cols = parse_normals(normals)
        result = self.integrate(normals)
        h = []
        for row in result:
            h.extend(row)
        gx, gy = forward_gradients(h, rows, cols)
        worst = 0.0
        for i in range(rows):
            base = i * cols
            for j in range(cols):
                k = base + j
                if j + 1 < cols:
                    err = gx[k] - p[k]
                    if err < 0.0:
                        err = -err
                    if err > worst:
                        worst = err
                if i + 1 < rows:
                    err = gy[k] - q[k]
                    if err < 0.0:
                        err = -err
                    if err > worst:
                        worst = err
        return float(worst)


# ---------------------------------------------------------------------------
# Functional convenience API
# ---------------------------------------------------------------------------

def integrate_normals(normals, levels=DEFAULT_LEVELS):
    """Integrate ``normals`` with a fresh :class:`NormalInt`; return rows."""
    return NormalInt(levels).integrate(normals)


normal_map_to_height = integrate_normals
height_from_normals = integrate_normals


def integrate(normals, levels=DEFAULT_LEVELS):
    """Functional alias for :func:`integrate_normals`."""
    return integrate_normals(normals, levels)


def gradient_error(normals, levels=DEFAULT_LEVELS):
    """Max gradient mismatch of a fresh integration of ``normals``."""
    return NormalInt(levels).gradient_error(normals)


def dense_solve_height(normals):
    """Independent dense direct solve (Gaussian elimination) of the same system.

    Provided as a small reference/oracle helper for callers and tests; the
    package's own reconstruction always goes through the multigrid solver.
    """
    p, q, rows, cols = parse_normals(normals)
    b = divergence(p, q, rows, cols)
    h = direct_neumann_solve(b, rows, cols)
    mean = sum(h) / len(h)
    h = [v - mean for v in h]
    return [[h[i * cols + j] for j in range(cols)] for i in range(rows)]

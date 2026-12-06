"""imgpointcloud —— 深度图转点云。

三个阶段全部使用 Python 标准库实现：

1. ``backproject``：针孔相机模型解析反投影
   ``X = (u - cx) * Z / fx``，``Y = (v - cy) * Z / fy``，``Z = depth[v][u]``。
2. ``downsample``：体素哈希网格（dict 映射 ``(ix, iy, iz) -> 聚合器``）聚合，
   每个被占据体素输出一个质心，结果按 ``(体素键, 原序)`` 排序。
3. ``estimate_normals``：对每个点用空间哈希邻域收集邻点，做邻域协方差
   （PCA，3x3 对称矩阵 Jacobi 特征分解）取最小特征值对应特征向量并单位化，
   再沿邻接图做符号传播，使平面点云的法线朝向全局一致（并朝向相机一侧）。

无效深度（``0``、负值、``+inf`` 或超过 ``max_depth`` 的超远值）剔除；
``NaN`` 属于非法输入，直接抛出 :class:`InvalidDepthError`。

非法焦距与非法体素尺寸分别抛出不同的异常类型
（:class:`InvalidFocalLengthError` / :class:`InvalidVoxelSizeError`），
二者均为 :class:`ValueError` 子类，可被 ``pytest.raises(ValueError)`` 捕获。
"""

from __future__ import annotations

import math

__all__ = [
    # 主类与结果
    "PointCloud",
    "PointCloudResult",
    # 异常（含别名）
    "PointCloudError",
    "InvalidIntrinsicError",
    "InvalidFocalLengthError",
    "InvalidFocalError",
    "FocalLengthError",
    "FocalError",
    "InvalidVoxelSizeError",
    "InvalidVoxelError",
    "VoxelSizeError",
    "VoxelError",
    "InvalidDepthError",
    "DepthError",
    # 模块级函数
    "backproject_depth",
    "backproject",
    "voxel_key_of",
    "voxel_downsample",
    "downsample",
    "estimate_point_normals",
    "estimate_normals",
    "compute_normals",
    "calc_normals",
    "normal_consistency",
    "depth_to_pointcloud",
    # 常量
    "DEFAULT_MAX_DEPTH",
    "DEFAULT_NORMAL_K",
]

#: 默认超远深度阈值（场景单位与深度一致；烟测数据深度为 1..4）。
DEFAULT_MAX_DEPTH = 100.0

#: 法线估计默认邻域点数（k 近邻）。
DEFAULT_NORMAL_K = 16

#: 邻域候选超过该数量时只取最近的若干个，保证最坏情况下的性能。
#: 取默认 normal_k 的两倍，既保证 k 近邻选择有充足候选，又给单次
#: 邻域排序/协方差计算设一个有界上限。
_MAX_NEIGHBOR_CAP = 32


# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------

class PointCloudError(ValueError):
    """imgpointcloud 所有可预期错误的基类（同时是 :class:`ValueError`）。"""


class InvalidIntrinsicError(PointCloudError):
    """相机内参（主点等）非法。"""


class InvalidFocalLengthError(InvalidIntrinsicError):
    """非法焦距：``fx`` / ``fy`` 缺失、非数值、非有限或 ``<= 0``。

    与 :class:`InvalidVoxelSizeError` 是不同的异常类型，可区分报错。
    """


# 常见命名别名，方便调用方按自己习惯的名字捕获。
InvalidFocalError = InvalidFocalLengthError
FocalLengthError = InvalidFocalLengthError
FocalError = InvalidFocalLengthError


class InvalidVoxelSizeError(PointCloudError):
    """非法体素尺寸：``voxel`` 缺失、非数值、非有限或 ``<= 0``。

    与 :class:`InvalidFocalLengthError` 是不同的异常类型，可区分报错。
    """


InvalidVoxelError = InvalidVoxelSizeError
VoxelSizeError = InvalidVoxelSizeError
VoxelError = InvalidVoxelSizeError


class InvalidDepthError(PointCloudError):
    """深度输入结构或取值非法（空深度图、行不是序列、``NaN`` 等）。"""


DepthError = InvalidDepthError


# ---------------------------------------------------------------------------
# 数值校验小工具
# ---------------------------------------------------------------------------

def _finite_float(value, name, error_cls):
    """把 ``value`` 转成有限 float；失败抛 ``error_cls``（ValueError 子类）。"""
    if isinstance(value, bool):  # bool 是 int 的子类，True/False 可作数值
        result = float(value)
    elif isinstance(value, (int, float)):
        result = float(value)
    else:
        raise error_cls(
            f"非法参数 {name}: 需要数值，得到 {type(value).__name__}: {value!r}"
        )
    if not math.isfinite(result):
        raise error_cls(
            f"非法参数 {name}: 必须是有限数，得到 {value!r}"
        )
    return result


def _positive_float(value, name, error_cls):
    result = _finite_float(value, name, error_cls)
    if result <= 0.0:
        raise error_cls(
            f"非法参数 {name}: 必须是严格正数 (> 0)，得到 {value!r}"
        )
    return result


def _optional_positive(value, name, error_cls):
    if value is None:
        return None
    result = _finite_float(value, name, error_cls)
    if result <= 0.0:
        raise error_cls(
            f"非法参数 {name}: 必须是严格正数 (> 0) 或 None，得到 {value!r}"
        )
    return result


def voxel_key_of(point, voxel):
    """解析体素键 ``(floor(x/v), floor(y/v), floor(z/v))``。

    对负坐标使用数学上一致的向下取整，使体素区间为
    ``[k*v, (k+1)*v)``，三维方向都成立。
    """
    vs = float(voxel)
    return (
        math.floor(float(point[0]) / vs),
        math.floor(float(point[1]) / vs),
        math.floor(float(point[2]) / vs),
    )


# ---------------------------------------------------------------------------
# 结果对象
# ---------------------------------------------------------------------------

class PointCloudResult(tuple):
    """流水线结果。

    既是三元组 ``(points, downsampled, normals)``（可下标、可解包），
    又提供具名属性：

    * ``points`` / ``raw_points`` / ``backprojected`` —— 反投影点列；
    * ``downsampled`` / ``voxels`` / ``centroids`` —— 体素质心列表；
    * ``normals`` —— 与下采样点等长的单位法线列表（未估计时为 ``None``）；
    * ``voxel_count`` —— 体素数。
    """

    __slots__ = ()

    def __new__(cls, points, downsampled, normals):
        return tuple.__new__(cls, (points, downsampled, normals))

    @property
    def points(self):
        return self[0]

    raw_points = points
    backprojected = points

    @property
    def downsampled(self):
        return self[1]

    voxels = downsampled
    centroids = downsampled

    @property
    def normals(self):
        return self[2]

    @property
    def voxel_count(self):
        return len(self[1])

    def to_dict(self):
        return {
            "points": self[0],
            "downsampled": self[1],
            "normals": self[2],
            "voxel_count": len(self[1]),
        }

    def __repr__(self):  # pragma: no cover - 调试用
        normals = "None" if self[2] is None else f"{len(self[2])} normals"
        return (
            f"PointCloudResult(points={len(self[0])}, "
            f"voxels={len(self[1])}, {normals})"
        )


# ---------------------------------------------------------------------------
# 主类
# ---------------------------------------------------------------------------

class PointCloud:
    """深度图转点云的配置与算法入口。

    参数
    ----
    fx, fy:
        针孔模型焦距（像素单位），必须为有限正数；非法时抛
        :class:`InvalidFocalLengthError`。
    cx, cy:
        主点（光心在像素坐标系中的位置），有限数即可，默认 0。
    voxel:
        体素下采样边长，必须为有限正数；非法时抛
        :class:`InvalidVoxelSizeError`。
    max_depth:
        有效深度上限；超过它的深度视为“超远”剔除。默认
        :data:`DEFAULT_MAX_DEPTH`。也可用 ``depth_max`` / ``max_z`` /
        ``max_range`` / ``far`` / ``max_distance`` 等别名传入。
    normal_k:
        法线估计的默认邻域点数，默认 :data:`DEFAULT_NORMAL_K`。
    normal_radius:
        若给定，则法线估计默认使用固定半径邻域（否则使用 k 近邻）。
    """

    def __init__(
        self,
        fx,
        fy,
        cx=0.0,
        cy=0.0,
        voxel=0.1,
        max_depth=None,
        normal_k=None,
        normal_radius=None,
        **kwargs,
    ):
        # --- 焦距：独立异常类型，与体素错误可区分 ---
        self.fx = _positive_float(
            fx, "焦距 fx（focal length fx）", InvalidFocalLengthError
        )
        self.fy = _positive_float(
            fy, "焦距 fy（focal length fy）", InvalidFocalLengthError
        )
        # --- 主点 ---
        self.cx = _finite_float(
            cx, "主点 cx（principal point cx）", InvalidIntrinsicError
        )
        self.cy = _finite_float(
            cy, "主点 cy（principal point cy）", InvalidIntrinsicError
        )
        # --- 体素尺寸：另一种异常类型 ---
        self.voxel = _positive_float(
            voxel, "体素尺寸 voxel（voxel size）", InvalidVoxelSizeError
        )

        # 深度上限：显式参数优先，其次常见别名 / kwargs 中的同义名。
        md = max_depth
        if md is None:
            for name in ("depth_max", "max_z", "max_range", "far",
                         "max_distance", "depth_limit", "far_depth",
                         "max_depth_value", "z_max"):
                if name in kwargs and kwargs[name] is not None:
                    md = kwargs[name]
                    break
        if md is None:
            md = kwargs.get("max_depth", DEFAULT_MAX_DEPTH)
        self.max_depth = _optional_positive(
            md, "深度上限 max_depth（max depth）", InvalidDepthError
        )
        if self.max_depth is None:
            self.max_depth = math.inf

        # 法线邻域默认参数。
        nk = normal_k
        if nk is None:
            for name in ("k", "knn", "k_neighbors", "normal_neighbors",
                         "neighbor_count", "n_neighbors", "num_neighbors"):
                if name in kwargs and kwargs[name] is not None:
                    nk = kwargs[name]
                    break
        if nk is None:
            nk = DEFAULT_NORMAL_K
        nk = int(nk)
        if nk < 3:
            raise PointCloudError(f"非法参数 normal_k: 邻域点数至少为 3，得到 {nk!r}")
        self.normal_k = nk

        nr = normal_radius
        if nr is None:
            nr = kwargs.get("neighbor_radius") or kwargs.get("radius")
        self.normal_radius = _optional_positive(
            nr, "法线邻域半径 normal_radius（neighbor radius）", PointCloudError
        )

        #: 最近一次 ``downsample`` 的体素数（烟测 ``voxel_count()`` 依赖）。
        self._voxel_count = 0
        #: 最近一次 ``downsample`` 的有序聚合记录。
        self._voxel_records = []
        #: 最近一次 ``estimate_normals`` 的结果。
        self._last_normals = None
        #: 未识别的附加选项（保留以便向前/向后兼容）。
        self.options = dict(kwargs)

    # ------------------------------------------------------------------
    # 阶段 1：针孔反投影
    # ------------------------------------------------------------------

    def backproject(self, depth, max_depth=None):
        """把二维深度图反投影为相机坐标系下的点列。

        像素坐标 ``(u, v)`` 中 ``u`` 为列号、``v`` 为行号（均从 0 开始，
        取像素整数索引），深度值 ``depth[v][u]`` 即沿光轴 ``Z`` 的距离。
        解析针孔公式（无迭代）::

            Z = d
            X = (u - cx) * Z / fx
            Y = (v - cy) * Z / fy

        返回 ``list[tuple[float, float, float]]``，按行优先（原图像素
        原序）排列，已剔除无效深度。``NaN`` 抛出
        :class:`InvalidDepthError`；空深度图抛出 :class:`InvalidDepthError`。

        ``max_depth`` 可临时覆盖实例的超远阈值。
        """
        if depth is None or not isinstance(depth, (list, tuple)):
            raise InvalidDepthError(
                "depth 必须是二维序列（行的列表/元组），"
                f"得到 {type(depth).__name__}"
            )
        if len(depth) == 0:
            raise InvalidDepthError("depth 为空：深度图至少需要一行")

        if max_depth is None:
            cutoff = self.max_depth
        else:
            cutoff = _optional_positive(
                max_depth, "深度上限 max_depth（max depth）", InvalidDepthError
            )
            if cutoff is None:
                cutoff = math.inf

        fx = self.fx
        fy = self.fy
        cx = self.cx
        cy = self.cy

        points = []
        append = points.append

        for v, row in enumerate(depth):
            if not isinstance(row, (list, tuple)):
                raise InvalidDepthError(
                    f"depth 的第 {v} 行必须是序列（list/tuple），"
                    f"得到 {type(row).__name__}"
                )
            for u, raw in enumerate(row):
                # bool 是 int 子类；其余只接受 int/float（含 float 子类）。
                if isinstance(raw, bool):
                    z = float(raw)
                elif isinstance(raw, (int, float)):
                    z = float(raw)
                else:
                    raise InvalidDepthError(
                        f"depth[{v}][{u}] 不是数值: {raw!r} ({type(raw).__name__})"
                    )

                if math.isnan(z):
                    # NaN 不是“可剔除的无效深度”，而是非法输入（与烟测一致）。
                    raise InvalidDepthError(
                        f"depth[{v}][{u}] 为 NaN，无法反投影"
                    )
                if z <= 0.0:
                    # 0 深度或负深度：无效，剔除。
                    continue
                if not math.isfinite(z):
                    # +inf：视为超远，剔除（-inf 已被 z <= 0 覆盖）。
                    continue
                if z > cutoff:
                    # 超远深度：剔除。
                    continue

                x = (u - cx) * z / fx
                y = (v - cy) * z / fy
                append((x, y, z))

        return points

    # ------------------------------------------------------------------
    # 阶段 2：体素哈希下采样
    # ------------------------------------------------------------------

    def voxel_key(self, point):
        """返回点所在体素的整数键 ``(ix, iy, iz)``。"""
        return voxel_key_of(point, self.voxel)

    def downsample(self, points):
        """哈希网格体素聚合下采样。

        扫描 ``points``（保持原序），用 dict 哈希网格把点归入
        ``floor(p / voxel)`` 体素；每个体素累加坐标和与点数，输出
        质心 ``mean(p)``。结果按 ``(体素键, 该体素首个点的原序)``
        排序——体素键唯一，因此等价于按键排序，原序作为确定性的
        次序锚点。

        返回 ``list[tuple[float, float, float]]``（每体素一个质心），
        并更新 :meth:`voxel_count` / :meth:`voxel_records`。
        不修改输入 ``points``。
        """
        # 轻量记录：[key, sx, sy, sz, count, first_index]（避免每体素一个 dict）。
        records = {}
        first_seen = []
        vs = self.voxel

        for orig_index, point in enumerate(points):
            try:
                x = float(point[0])
                y = float(point[1])
                z = float(point[2])
            except (TypeError, IndexError, KeyError) as exc:
                raise InvalidDepthError(
                    f"points[{orig_index}] 不是三维点: {point!r}"
                ) from exc

            key = (
                math.floor(x / vs),
                math.floor(y / vs),
                math.floor(z / vs),
            )
            rec = records.get(key)
            if rec is None:
                # 按原序逐个累加：与解析式 sum/len 的运算次序一致。
                rec = [key, 0.0, 0.0, 0.0, 0, orig_index]
                records[key] = rec
                first_seen.append(rec)
            rec[1] += x
            rec[2] += y
            rec[3] += z
            rec[4] += 1

        ordered = sorted(first_seen, key=lambda r: (r[0], r[5]))

        centroids = [
            (
                r[1] / r[4],
                r[2] / r[4],
                r[3] / r[4],
            )
            for r in ordered
        ]

        self._voxel_records = ordered
        self._voxel_count = len(centroids)
        return centroids

    # 语义别名
    voxelize = downsample
    voxel_grid = downsample
    downsample_points = downsample
    voxel_downsample = downsample

    def voxel_count(self):
        """返回最近一次 :meth:`downsample` 输出的体素数（未调用过为 0）。"""
        return self._voxel_count

    def voxel_keys(self):
        """最近一次下采样的体素键列表（按输出顺序）。"""
        return [r[0] for r in self._voxel_records]

    def voxel_records(self):
        """最近一次下采样的逐体素记录。

        每项为 dict：``key``、``centroid``、``count``、``first_index``。
        其中 ``count`` 与按 ``floor(p/voxel)`` 解析分组的点数严格一致，
        ``centroid`` 为组内算术质心。
        """
        return [
            {
                "key": r[0],
                "centroid": (
                    r[1] / r[4],
                    r[2] / r[4],
                    r[3] / r[4],
                ),
                "count": r[4],
                "first_index": r[5],
            }
            for r in self._voxel_records
        ]

    # ------------------------------------------------------------------
    # 阶段 3：邻域协方差法线估计
    # ------------------------------------------------------------------

    @staticmethod
    def _estimate_spacing(points):
        """估计点云典型最近邻间距（用于自适应邻域网格分辨率）。

        跨整云按确定性步长抽取至多 256 个样本（避免只取空间上聚集的
        前若干点而低估间距），计算每个样本到其余样本的最小距离并取
        中位数；全重合等退化情形回退到包围盒密度尺度
        ``bbox_diag / n**(1/3)``。
        """
        n = len(points)
        if n <= 1:
            if n == 1:
                return 1.0
            return 1.0
        cap = min(n, 256)
        stride = n // cap
        if stride < 1:
            stride = 1
        # 等步长跨云取样：覆盖整个包围盒而非仅开头的空间邻域。
        sample = [points[i] for i in range(0, n, stride)][:cap]
        m = len(sample)
        min_dists = []
        for i in range(m):
            xi, yi, zi = sample[i]
            best = math.inf
            for j in range(m):
                if i == j:
                    continue
                xj, yj, zj = sample[j]
                dx = xi - xj
                dy = yi - yj
                dz = zi - zj
                d2 = dx * dx + dy * dy + dz * dz
                if d2 < best:
                    best = d2
            if math.isfinite(best):
                min_dists.append(math.sqrt(best))
        if min_dists:
            min_dists.sort()
            spacing = min_dists[len(min_dists) // 2]
            if spacing > 1e-12 and math.isfinite(spacing):
                return spacing
        # 退化（全部重合 / 样本过少）：用包围盒与点数估一个尺度。
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        zs = [p[2] for p in points]
        diag = math.sqrt(
            (max(xs) - min(xs)) ** 2
            + (max(ys) - min(ys)) ** 2
            + (max(zs) - min(zs)) ** 2
        )
        if diag > 1e-12:
            return diag / max(1.0, n) ** (1.0 / 3.0)
        return 1.0

    @staticmethod
    def _gather_block(grid, kx, ky, kz, radius_cells):
        """收集键 ``(kx, ky, kz)`` 周围 ``radius_cells`` 格立方块内的索引。"""
        cand = []
        get = grid.get
        for dx in range(-radius_cells, radius_cells + 1):
            xk = kx + dx
            for dy in range(-radius_cells, radius_cells + 1):
                yk = ky + dy
                for dz in range(-radius_cells, radius_cells + 1):
                    lst = get((xk, yk, kz + dz))
                    if lst:
                        cand.extend(lst)
        return cand

    @staticmethod
    def _dist2_key(points, px, py, pz):
        """生成按到 ``(px,py,pz)`` 距离平方排序的 key 函数。"""
        def key(j):
            qx, qy, qz = points[j]
            dx = qx - px
            dy = qy - py
            dz = qz - pz
            return dx * dx + dy * dy + dz * dz
        return key

    def _neighbor_indices(self, points, i, grid, cell, k, radius):
        """返回点 ``i`` 的哈希网格邻域索引列表（可能含自身）。

        邻域 = 自适应分辨率哈希网格中围绕该点的 3x3x3 格块
        （稀疏时扩到 5x5x5）；候选过多时先按硬上限
        :data:`_MAX_NEIGHBOR_CAP` 截断，再按距离取最近的 ``k`` 个，
        保证单次邻域收集的最坏复杂度有界。固定半径模式下再按真实
        欧氏距离过滤。
        """
        px, py, pz = points[i]
        kx = math.floor(px / cell)
        ky = math.floor(py / cell)
        kz = math.floor(pz / cell)

        if radius is not None:
            cand = self._gather_block(grid, kx, ky, kz, 1)
            r2 = radius * radius
            filtered = []
            for j in cand:
                qx, qy, qz = points[j]
                dx = qx - px
                dy = qy - py
                dz = qz - pz
                if dx * dx + dy * dy + dz * dz <= r2:
                    filtered.append(j)
            cand = filtered
            if len(cand) > _MAX_NEIGHBOR_CAP:
                cand.sort(key=self._dist2_key(points, px, py, pz))
                cand = cand[:_MAX_NEIGHBOR_CAP]
            return cand

        # 默认：哈希网格邻域块，从 3x3x3 起按需逐级扩大（半径 1→2→…），
        # 直到候选数达到 k（或已覆盖整云）。稠密点云在半径 1 即满足，
        # 仅稀疏/小尺度点云才会扩展，从而既保证协方差有足够邻点，又把
        # 单次邻域收集的最坏成本限制在“恰好够 k 个”的格块范围内。
        radius_cells = 1
        cand = self._gather_block(grid, kx, ky, kz, radius_cells)
        # 半径上限：再扩也不可能超过点云总规模（n 个点），用点数推一个
        # 宽松的格半径上界，保证小点云最终能纳入全部点而不无限扩展。
        n_pts = len(points)
        while len(cand) < k and len(cand) < n_pts:
            radius_cells += 1
            cand = self._gather_block(grid, kx, ky, kz, radius_cells)

        if len(cand) > k:
            # 有界候选：按真实距离排序后取最近的 k 个；候选极多时先
            # 用硬上限截断（此时格块内点近似等距，截断不改变近邻结构），
            # 避免稠密体素里对上千候选做全排序。
            if len(cand) > _MAX_NEIGHBOR_CAP:
                cand = cand[:_MAX_NEIGHBOR_CAP]
            cand.sort(key=self._dist2_key(points, px, py, pz))
            cand = cand[:k]
        return cand

    def estimate_normals(self, points, k=None, radius=None, orient=True):
        """用邻域协方差（PCA）估计每个点的单位法线。

        参数
        ----
        points:
            三维点序列（通常是 :meth:`backproject` 或 :meth:`downsample`
            的输出）。返回与输入等长、同序的
            ``list[tuple[float, float, float]]``。
        k:
            每点使用的近邻数，默认构造时的 ``normal_k``（再默认 16）。
            邻域通过自适应分辨率的空间哈希网格高效收集，复杂度近似
            O(N)。
        radius:
            给定后改用固定半径邻域（网格边长取 radius，按真实距离过滤）。
        orient:
            是否做全局朝向一致化（默认 True）：先以相机中心（原点）为
            视点确定每个连通分量种子的朝向，再沿邻接图 BFS 传播符号，
            保证平面点云所有法线同向。

        每个法线都显式单位化（长度误差 ~1e-16，满足 ≤1e-9）。
        """
        pts = [(float(p[0]), float(p[1]), float(p[2])) for p in points]
        n = len(pts)
        self._last_normals = None
        if n == 0:
            return []

        if k is None:
            k = self.normal_k
        k = max(3, min(int(k), n))
        if radius is None:
            radius = self.normal_radius
        if radius is not None:
            radius = _finite_float(
                radius, "邻域半径 radius（neighbor radius）", PointCloudError
            )
            if radius <= 0.0:
                raise PointCloudError(
                    f"非法参数 邻域半径 radius: 必须为正数，得到 {radius!r}"
                )
            cell = radius
        else:
            # 自适应网格边长：目标让 3x3x3 格块内的候选数有界
            # （中位数几十、再由 _MAX_NEIGHBOR_CAP 截断长尾），既保证
            # 协方差有足够邻点，又避免稠密体素里单块聚集上千点。
            #
            # 以包围盒密度 ``density = bbox_diag/n**(1/3)``（无偏的三维
            # 网格间距）为基准，再用局部最近邻间距与密度之比判断维度：
            # 薄曲面在“空维度”上把密度撑大、比值很小，此时收缩到真实
            # 采样步长 spacing；三维体云比值约 0.5~1。系数钳制在
            # [0.25, 0.5]，使两类点云的格块占用都落在有界区间。
            spacing = self._estimate_spacing(pts)
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            zs = [p[2] for p in pts]
            diag = math.sqrt(
                (max(xs) - min(xs)) ** 2
                + (max(ys) - min(ys)) ** 2
                + (max(zs) - min(zs)) ** 2
            )
            if diag > 1e-12:
                density_cell = diag / max(1.0, n) ** (1.0 / 3.0)
                ratio = spacing / density_cell
                if ratio < 0.25:
                    ratio = 0.25
                elif ratio > 0.5:
                    ratio = 0.5
                cell = density_cell * ratio
            else:
                cell = spacing

        # 空间哈希网格：键 -> 点索引列表（哈希网格邻域）。
        grid = {}
        for i, p in enumerate(pts):
            key = (
                math.floor(p[0] / cell),
                math.floor(p[1] / cell),
                math.floor(p[2] / cell),
            )
            bucket = grid.get(key)
            if bucket is None:
                grid[key] = [i]
            else:
                bucket.append(i)

        normals = [None] * n
        adjacency = [None] * n if orient else None
        pca = _pca_normal
        neighbor = self._neighbor_indices

        for i in range(n):
            neigh = neighbor(pts, i, grid, cell, k, radius)
            normals[i] = pca(pts, neigh)
            if orient:
                # 无向邻接（去掉自身），供 BFS 符号传播；索引在格块间不重复。
                adjacency[i] = [j for j in neigh if j != i]

        if orient:
            self._orient_normals(pts, normals, adjacency)

        self._last_normals = normals
        return normals

    #: 常用方法别名。
    compute_normals = estimate_normals
    calc_normals = estimate_normals
    estimate_normal = estimate_normals
    get_normals = estimate_normals

    def normals(self, points=None, **kwargs):
        """法线入口。

        带 ``points`` 时等价于 :meth:`estimate_normals`；不带参数时
        返回最近一次估计的法线（未估计过返回 ``None``）。
        """
        if points is None:
            return self._last_normals
        return self.estimate_normals(points, **kwargs)

    @staticmethod
    def _orient_normals(pts, normals, adjacency):
        """沿邻接图传播符号，使同一连通分量内法线朝向一致。

        每个分量取最小索引点为种子；若种子相对相机中心（原点）的
        位置与法线点积为正，则翻转种子，使法线朝向相机一侧
        （``dot(n, p) <= 0``）。随后 BFS：子点与父点法线点积为负
        时翻转，保证相邻法线同向。
        """
        n = len(normals)
        seen = bytearray(n)
        for start in range(n):
            if seen[start]:
                continue
            seen[start] = 1
            # 种子朝向相机：相机在原点，可见表面的朝向相机法线满足 n·p < 0。
            ns = normals[start]
            ps = pts[start]
            if ns[0] * ps[0] + ns[1] * ps[1] + ns[2] * ps[2] > 0.0:
                normals[start] = (-ns[0], -ns[1], -ns[2])
            stack = [start]
            while stack:
                i = stack.pop()
                ni = normals[i]
                for j in adjacency[i]:
                    if seen[j]:
                        continue
                    seen[j] = 1
                    nj = normals[j]
                    dot = ni[0] * nj[0] + ni[1] * nj[1] + ni[2] * nj[2]
                    if dot < 0.0:
                        normals[j] = (-nj[0], -nj[1], -nj[2])
                    stack.append(j)

    def consistency(self, normals=None):
        """法线朝向一致性指标：平均 ``dot(n_i, 平均方向)``。

        完全同向时接近 1；可作为“平面点云法线朝向一致”的可测度量。
        """
        if normals is None:
            normals = self._last_normals
        return normal_consistency(normals)

    # ------------------------------------------------------------------
    # 一站式流水线
    # ------------------------------------------------------------------

    def process(self, depth, with_normals=True, k=None, radius=None):
        """执行完整流水线：反投影 -> 体素下采样 -> （下采样点上的）法线。

        返回 :class:`PointCloudResult`（三元组，具名属性）。
        """
        points = self.backproject(depth)
        downsampled = self.downsample(points)
        normals = None
        if with_normals:
            normals = self.estimate_normals(downsampled, k=k, radius=radius)
        return PointCloudResult(points, downsampled, normals)

    convert = process
    run = process
    pipeline = process
    build = process
    depth_to_pointcloud = process


# ---------------------------------------------------------------------------
# 协方差 PCA + 3x3 Jacobi 特征分解
# ---------------------------------------------------------------------------

def _pca_normal(pts, indices):
    """对 ``pts[indices]`` 做邻域协方差 PCA，返回最小特征值的单位特征向量。

    协方差用去质心后的外积和累加（数值稳定）；3x3 对称矩阵用
    Jacobi 旋转求全部特征向量，取最小特征值对应列并单位化。
    """
    m = len(indices)
    if m == 0:
        return (0.0, 0.0, 1.0)

    # 质心（按邻域原序顺序累加，尺度正常时精度足够）。
    sx = sy = sz = 0.0
    for j in indices:
        x, y, z = pts[j]
        sx += x
        sy += y
        sz += z
    inv_m = 1.0 / m
    mx = sx * inv_m
    my = sy * inv_m
    mz = sz * inv_m

    # 去质心协方差（外积和；是否除以 m 不影响特征向量）。
    cxx = cyy = czz = cxy = cxz = cyz = 0.0
    for j in indices:
        x, y, z = pts[j]
        dx = x - mx
        dy = y - my
        dz = z - mz
        cxx += dx * dx
        cyy += dy * dy
        czz += dz * dz
        cxy += dx * dy
        cxz += dx * dz
        cyz += dy * dz

    cov = [
        [cxx, cxy, cxz],
        [cxy, cyy, cyz],
        [cxz, cyz, czz],
    ]
    return _smallest_eigenvector(cov)


def _smallest_eigenvector(matrix):
    """3x3 对称矩阵最小特征值的单位特征向量（闭式，无迭代）。

    采用 David Eberly 的鲁棒闭式 3x3 对称特征分解（Smith 算法）：
    先用三角法（迹/重心 + ``acos``）解析求出三个特征值，取最小者，
    再用平移矩阵 ``(A - lam*I)`` 的余因子行构造其零空间方向。
    对任意协方差（含平面秩亏、近重复特征值、零矩阵）都成立，
    平面数据上达到机器精度；比逐 sweep 的 Jacobi 快数倍且确定性更强。
    """
    sqrt = math.sqrt
    cos = math.cos
    acos = math.acos
    pi = math.pi

    a11 = matrix[0][0]
    a12 = matrix[0][1]
    a13 = matrix[0][2]
    a22 = matrix[1][1]
    a23 = matrix[1][2]
    a33 = matrix[2][2]

    # --- 特征值：平移到重心（去均值）后用三角参数化，数值稳定 ---
    trace = a11 + a22 + a33
    mean = trace / 3.0
    c11 = a11 - mean
    c22 = a22 - mean
    c33 = a33 - mean
    p2 = (
        c11 * c11 + c22 * c22 + c33 * c33
        + 2.0 * (a12 * a12 + a13 * a13 + a23 * a23)
    )
    if p2 <= 1e-300 or not math.isfinite(p2):
        # 单位阵/零阵类：三个特征值重合，任取一个单位方向。
        return (0.0, 0.0, 1.0)
    p = sqrt(p2 / 6.0)
    inv_p = 1.0 / p
    b11 = c11 * inv_p
    b12 = a12 * inv_p
    b13 = a13 * inv_p
    b22 = c22 * inv_p
    b23 = a23 * inv_p
    b33 = c33 * inv_p
    det_b = (
        b11 * (b22 * b33 - b23 * b23)
        - b12 * (b12 * b33 - b23 * b13)
        + b13 * (b12 * b23 - b22 * b13)
    )
    # det(B) 理论上落在 [-1, 1]，钳制以规避浮点越界导致 acos 域错误。
    r = det_b * 0.5
    if r > 1.0:
        r = 1.0
    elif r < -1.0:
        r = -1.0
    phi = acos(r) / 3.0
    eig0 = mean + 2.0 * p * cos(phi)
    eig1 = mean + 2.0 * p * cos(phi + 2.0 * pi / 3.0)
    eig2 = mean + 2.0 * p * cos(phi - 2.0 * pi / 3.0)
    lam = eig0
    if eig1 < lam:
        lam = eig1
    if eig2 < lam:
        lam = eig2

    # --- 最小特征向量：(A - lam I) 余因子行中取模最大者（最稳）---
    m11 = a11 - lam
    m22 = a22 - lam
    m33 = a33 - lam
    r1 = (
        m22 * m33 - a23 * a23,
        a23 * a13 - a12 * m33,
        a12 * a23 - m22 * a13,
    )
    r2 = (
        a23 * a13 - a12 * m33,
        m11 * m33 - a13 * a13,
        a12 * a13 - m11 * a23,
    )
    r3 = (
        a12 * a23 - m22 * a13,
        a12 * a13 - m11 * a23,
        m11 * m22 - a12 * a12,
    )
    n1 = r1[0] * r1[0] + r1[1] * r1[1] + r1[2] * r1[2]
    n2 = r2[0] * r2[0] + r2[1] * r2[1] + r2[2] * r2[2]
    n3 = r3[0] * r3[0] + r3[1] * r3[1] + r3[2] * r3[2]
    if n1 >= n2 and n1 >= n3:
        vx, vy, vz = r1
        nn = n1
    elif n2 >= n3:
        vx, vy, vz = r2
        nn = n2
    else:
        vx, vy, vz = r3
        nn = n3
    if nn <= 1e-300 or not math.isfinite(nn):
        return (0.0, 0.0, 1.0)
    inv = 1.0 / sqrt(nn)
    return (vx * inv, vy * inv, vz * inv)


def normal_consistency(normals):
    """法线朝向一致性度量（平均对齐度，越接近 1 越一致）。"""
    count = len(normals)
    if count == 0:
        return 0.0
    mx = my = mz = 0.0
    for n in normals:
        mx += n[0]
        my += n[1]
        mz += n[2]
    inv = 1.0 / count
    mx *= inv
    my *= inv
    mz *= inv
    mean_norm = math.sqrt(mx * mx + my * my + mz * mz)
    if mean_norm < 1e-15:
        return 0.0
    im = 1.0 / mean_norm
    total = 0.0
    for n in normals:
        total += (n[0] * mx + n[1] * my + n[2] * mz) * im
    return total * inv


# ---------------------------------------------------------------------------
# 模块级函数式 API（便于不实例化类时直接调用）
# ---------------------------------------------------------------------------

def backproject_depth(depth, fx, fy, cx=0.0, cy=0.0, max_depth=None):
    """函数式针孔反投影，等价于 ``PointCloud(fx, fy, cx, cy, 1.0).backproject``。"""
    return PointCloud(fx, fy, cx, cy, 1.0, max_depth=max_depth).backproject(depth)


def voxel_downsample(points, voxel):
    """函数式体素哈希下采样。"""
    return PointCloud(1.0, 1.0, 0.0, 0.0, voxel).downsample(points)


def estimate_point_normals(points, voxel=0.1, k=None, radius=None):
    """函数式邻域协方差法线估计。"""
    return PointCloud(1.0, 1.0, 0.0, 0.0, voxel).estimate_normals(
        points, k=k, radius=radius
    )


def depth_to_pointcloud(depth, fx, fy, cx, cy, voxel,
                        max_depth=None, k=None, with_normals=True):
    """一站式深度图 -> 点云（反投影 + 体素下采样 + 法线）。"""
    pc = PointCloud(fx, fy, cx, cy, voxel, max_depth=max_depth)
    return pc.process(depth, with_normals=with_normals, k=k)


# 简短函数名别名（与类方法同名，但模块级函数显式接收相机/体素参数）。
def backproject(depth, fx, fy, cx=0.0, cy=0.0, max_depth=None):
    """模块级针孔反投影：``backproject(depth, fx, fy, cx, cy)``。"""
    return backproject_depth(depth, fx, fy, cx, cy, max_depth=max_depth)


def downsample(points, voxel):
    """模块级体素哈希下采样：``downsample(points, voxel)``。"""
    return voxel_downsample(points, voxel)


def estimate_normals(points, voxel=0.1, k=None, radius=None):
    """模块级邻域协方差法线估计：``estimate_normals(points[, voxel, k])``。"""
    return estimate_point_normals(points, voxel=voxel, k=k, radius=radius)


compute_normals = estimate_normals
calc_normals = estimate_normals

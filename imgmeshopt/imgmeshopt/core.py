"""imgmeshopt 核心 API（仅标准库）。

边折叠网格简化：
- 二次误差度量（QEM）：每个三角形给出平面二次型，累加到顶点 Q；
  边 (u,v) 的代价为合并二次型 Qu+Qv 在最优收缩点处的取值。
- 优先队列（heapq）惰性更新：折叠后仅为代价变化的边推送新条目，
  陈旧条目在弹出时依据边版本号 / 存活端点跳过，不做立即删除。
- 非流形防护：折叠前检查链接条件（公共邻域顶点数），保证简化结果
  不产生非流形边。
- 包围盒保持：逐轴极值标记随折叠继承，收缩点在对应轴强制取原包围盒
  极值；并守卫唯一极值承载者不被消除。
"""

import heapq
import math

__all__ = ["MeshOpt"]


def _det3(a00, a01, a02, a10, a11, a12, a20, a21, a22):
    return (
        a00 * (a11 * a22 - a12 * a21)
        - a01 * (a10 * a22 - a12 * a20)
        + a02 * (a10 * a21 - a11 * a20)
    )


def _quadric_value(a, b, c, d, e, f, g, h, i, j, x, y, z):
    """对称 4x4 齐次二次型在点 (x,y,z) 处的值。"""
    return (
        a * x * x + 2.0 * b * x * y + 2.0 * c * x * z + 2.0 * d * x
        + e * y * y + 2.0 * f * y * z + 2.0 * g * y
        + h * z * z + 2.0 * i * z + j
    )


class MeshOpt:
    def __init__(self, verts, tris):
        if not hasattr(verts, "__len__") or len(verts) == 0:
            raise ValueError("verts must be a non-empty sequence")
        n = len(verts)

        pos = [None] * n
        for i, p in enumerate(verts):
            if len(p) < 3:
                raise ValueError("each vertex must have 3 coordinates")
            x, y, z = float(p[0]), float(p[1]), float(p[2])
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                raise ValueError("vertex coordinates must be finite")
            pos[i] = (x, y, z)

        tri_list = []
        for t in tris:
            if len(t) < 3:
                raise ValueError("each triangle must have 3 indices")
            a, b, c = int(t[0]), int(t[1]), int(t[2])
            if not (0 <= a < n and 0 <= b < n and 0 <= c < n):
                raise ValueError("triangle index out of range")
            if a != b and b != c and a != c:
                tri_list.append([a, b, c])

        self._n = n
        self._pos = pos
        self._tris = tri_list

        # 原网格轴对齐包围盒；所有收缩点裁剪到该盒内，严格保持包围盒
        self._bbox_min = [
            min(pos[k][d] for k in range(n)) for d in range(3)
        ]
        self._bbox_max = [
            max(pos[k][d] for k in range(n)) for d in range(3)
        ]

        # 每个顶点的二次型（10 个独立分量，对称 4x4 齐次矩阵）
        self._q = [[0.0] * 10 for _ in range(n)]
        # 顶点关联的三角形集合
        self._vtris = [set() for _ in range(n)]
        # 顶点邻域
        self._nbr = [set() for _ in range(n)]
        # 边 -> [三角形索引集合, 版本号]，键为打包整数 u*n+v（u<v）
        self._edges = {}
        # 边界顶点集合：关联至少一条边界边（仅 1 个三角形）的顶点
        self._bndv = set()
        # 每个顶点当前关联的边界边数量（增量维护）
        self._bcount = [0] * n
        # 逐轴极值标记：_lo[k][d]/_hi[k][d] 为 True 表示顶点 k 承载原始
        # 包围盒第 d 轴的最小/最大极值。折叠时按位或继承，收缩点在对应轴
        # 上被强制取极值坐标，从而严格保持包围盒。
        self._lo = [[False, False, False] for _ in range(n)]
        self._hi = [[False, False, False] for _ in range(n)]
        # 每个非退化极值在存活顶点中的承载者数量（增量维护），用于精确
        # 判断某次折叠是否会让某极值彻底丢失。
        self._lo_cnt = [0, 0, 0]
        self._hi_cnt = [0, 0, 0]
        self._ver = 0

        self._init_quadrics_and_edges()
        self._rebuild_boundary_vertices()
        self._init_extrema_markers()
        self._alive = set(range(n))
        self._build_heap()

    def _rebuild_boundary_vertices(self):
        """初始化时一次性建立边界边计数与边界顶点集合。"""
        bndv = self._bndv
        bcount = self._bcount
        bndv.clear()
        for i in range(len(bcount)):
            bcount[i] = 0
        for key, ent in self._edges.items():
            if len(ent[0]) == 1:
                u, v = divmod(key, self._n)
                bcount[u] += 1
                bcount[v] += 1
                bndv.add(u)
                bndv.add(v)

    def _init_extrema_markers(self):
        """为每个顶点标记其承载的原始包围盒逐轴极值，并初始化承载者计数。"""
        pos = self._pos
        n = self._n
        lo, hi = self._bbox_min, self._bbox_max
        lo_marks, hi_marks = self._lo, self._hi
        lo_cnt, hi_cnt = self._lo_cnt, self._hi_cnt
        for k in range(n):
            p = pos[k]
            for d in range(3):
                # 退化轴（lo==hi）不参与冲突守卫，无需标记计数
                if lo[d] == hi[d]:
                    continue
                if p[d] == lo[d]:
                    lo_marks[k][d] = True
                    lo_cnt[d] += 1
                if p[d] == hi[d]:
                    hi_marks[k][d] = True
                    hi_cnt[d] += 1

    # ------------------------------------------------------------------ #
    # 初始化
    # ------------------------------------------------------------------ #
    def _init_quadrics_and_edges(self):
        n = self._n
        pos = self._pos
        q = self._q
        vtris = self._vtris
        nbr = self._nbr
        edges = self._edges

        for ti, tri in enumerate(self._tris):
            a, b, c = tri
            pa, pb, pc = pos[a], pos[b], pos[c]
            ux, uy, uz = pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]
            vx, vy, vz = pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]
            nx = uy * vz - uz * vy
            ny = uz * vx - ux * vz
            nz = ux * vy - uy * vx
            ln = math.sqrt(nx * nx + ny * ny + nz * nz)
            if ln == 0.0:
                continue  # 退化三角形，不贡献二次型
            nx, ny, nz = nx / ln, ny / ln, nz / ln
            o = -(nx * pa[0] + ny * pa[1] + nz * pa[2])
            pq = (
                nx * nx, nx * ny, nx * nz, nx * o,
                ny * ny, ny * nz, ny * o,
                nz * nz, nz * o, o * o,
            )
            for k in (a, b, c):
                qk = q[k]
                for j in range(10):
                    qk[j] += pq[j]
                vtris[k].add(ti)

            for u, w in ((a, b), (b, c), (c, a)):
                if u > w:
                    u, w = w, u
                key = u * n + w
                ent = edges.get(key)
                if ent is None:
                    edges[key] = [{ti}, 0]
                else:
                    ent[0].add(ti)
                nbr[u].add(w)
                nbr[w].add(u)

    def _build_heap(self):
        heap = []
        seq = 0
        bndv = self._bndv
        for key in self._edges:
            u, v = divmod(key, self._n)
            is_boundary = u in bndv or v in bndv
            cost, p = self._edge_cost(u, v, is_boundary)
            self._ver += 1
            self._edges[key][1] = self._ver
            heap.append((cost, seq, u, v, self._ver, p, is_boundary))
            seq += 1
        heapq.heapify(heap)
        self._heap = heap
        self._seq = seq

    # ------------------------------------------------------------------ #
    # QEM 计算
    # ------------------------------------------------------------------ #
    def _edge_cost(self, u, v, boundary=False):
        """返回 (折叠代价, 收缩点坐标)。

        内部边：在全空间最小化合并二次型（3x3 求逆，奇异时取中点）。
        边界边：收缩点只取 u 或 v 两个现有端点之一（按合并 QEM 取代价小者），
        使边界顶点只能跳到相邻顶点位置，配合极值标记保持边界形状。
        最后依据两端点继承的逐轴极值标记，把对应轴坐标强制为原包围盒极值。
        """
        qu = self._q[u]
        qv = self._q[v]
        a = qu[0] + qv[0]
        b = qu[1] + qv[1]
        c = qu[2] + qv[2]
        d = qu[3] + qv[3]
        e = qu[4] + qv[4]
        f = qu[5] + qv[5]
        g = qu[6] + qv[6]
        h = qu[7] + qv[7]
        ii = qu[8] + qv[8]
        j = qu[9] + qv[9]
        qval = _quadric_value

        pu, pv = self._pos[u], self._pos[v]
        if boundary:
            # 两个端点中取合并 QEM 代价较小者
            cu = qval(a, b, c, d, e, f, g, h, ii, j, pu[0], pu[1], pu[2])
            cv = qval(a, b, c, d, e, f, g, h, ii, j, pv[0], pv[1], pv[2])
            x, y, z = pu if cu <= cv else pv
        else:
            det = (
                a * (e * h - f * f) - b * (b * h - f * c) + c * (b * f - e * c)
            )
            if abs(det) > 1e-12:
                # 求解 A x = -d，A 为左上 3x3，线性项向量为 (d,g,ii)
                dx, dy, dz = -d, -g, -ii
                detx = (
                    dx * (e * h - f * f) - b * (dy * h - f * dz)
                    + c * (dy * f - e * dz)
                )
                dety = (
                    a * (dy * h - f * dz) - dx * (b * h - c * f)
                    + c * (b * dz - dy * c)
                )
                detz = (
                    a * (e * dz - dy * f) - b * (b * dz - dy * c)
                    + dx * (b * f - e * c)
                )
                x = detx / det
                y = dety / det
                z = detz / det
            else:
                x = (pu[0] + pv[0]) * 0.5
                y = (pu[1] + pv[1]) * 0.5
                z = (pu[2] + pv[2]) * 0.5

        # 逐轴极值保持：合并后的顶点继承 u、v 的极值标记，对应轴强制取
        # 原包围盒极值坐标；其余轴裁剪到盒内。极值因此随折叠代代传递。
        lo, hi = self._bbox_min, self._bbox_max
        lo_u, lo_v = self._lo[u], self._lo[v]
        hi_u, hi_v = self._hi[u], self._hi[v]

        if lo_u[0] or lo_v[0]:
            x = lo[0]
        elif hi_u[0] or hi_v[0]:
            x = hi[0]
        elif x < lo[0]:
            x = lo[0]
        elif x > hi[0]:
            x = hi[0]
        if lo_u[1] or lo_v[1]:
            y = lo[1]
        elif hi_u[1] or hi_v[1]:
            y = hi[1]
        elif y < lo[1]:
            y = lo[1]
        elif y > hi[1]:
            y = hi[1]
        if lo_u[2] or lo_v[2]:
            z = lo[2]
        elif hi_u[2] or hi_v[2]:
            z = hi[2]
        elif z < lo[2]:
            z = lo[2]
        elif z > hi[2]:
            z = hi[2]

        return qval(a, b, c, d, e, f, g, h, ii, j, x, y, z), (x, y, z)

    # ------------------------------------------------------------------ #
    # 拓扑检查
    # ------------------------------------------------------------------ #
    def _edge_key(self, u, v):
        if u > v:
            u, v = v, u
        return u * self._n + v

    def _can_collapse(self, u, v):
        """链接条件 + 极值保持守卫，保证不产生非流形边且包围盒可保持。

        - 链接条件：流形网格中边界边两端点恰有 1 个公共邻域顶点，内部边
          恰有 2 个；公共邻域更多意味着折叠后某边被 3+ 三角形共享。
        - 极值守卫：折叠把 u 并入 v。对每个非退化轴，若 u 承载某极值而 v
          不承载、且该极值在存活顶点中只剩 u 这一个承载者，则合并后该极值
          无人承载，包围盒无法保持，禁止此折叠。
        """
        lo_u, hi_u = self._lo[u], self._hi[u]
        lo_v, hi_v = self._lo[v], self._hi[v]
        lo_cnt, hi_cnt = self._lo_cnt, self._hi_cnt
        for axis in range(3):
            if lo_u[axis] and not lo_v[axis] and lo_cnt[axis] <= 1:
                return False
            if hi_u[axis] and not hi_v[axis] and hi_cnt[axis] <= 1:
                return False
        edges = self._edges
        if len(edges[self._edge_key(u, v)][0]) == 1:
            return len(self._nbr[u] & self._nbr[v]) == 1
        return len(self._nbr[u] & self._nbr[v]) == 2

    # ------------------------------------------------------------------ #
    # 折叠
    # ------------------------------------------------------------------ #
    def _collapse(self, u, v, new_pos):
        """把 u 折叠到 v。"""
        n = self._n
        edges = self._edges
        nbr = self._nbr
        vtris = self._vtris
        tris = self._tris

        # 1. 收集受影响三角形与待删边
        tu, tv = vtris[u], vtris[v]
        both = tu & tv
        only_u = tu - both
        # 仍然存活且与 u 或 v 关联的三角形
        affected = set(only_u) | (tv - both)

        for w in nbr[u]:
            key = u * n + w if u < w else w * n + u
            edges.pop(key, None)
        for w in nbr[v]:
            key = v * n + w if v < w else w * n + v
            edges.pop(key, None)

        # 2. 合并二次型、顶点位置，删除含 u,v 双方的三角形
        qu, qv = self._q[u], self._q[v]
        qv[0] += qu[0]; qv[1] += qu[1]; qv[2] += qu[2]; qv[3] += qu[3]
        qv[4] += qu[4]; qv[5] += qu[5]; qv[6] += qu[6]; qv[7] += qu[7]
        qv[8] += qu[8]; qv[9] += qu[9]
        self._pos[v] = new_pos
        # 极值标记按位或继承到幸存顶点 v，并清空被消除顶点 u；
        # 同步更新承载者计数：u 消失减 1，若 v 原本不承载而经继承获得则加回 1。
        lo_marks, hi_marks = self._lo, self._hi
        lo_vm, hi_vm = lo_marks[v], hi_marks[v]
        lo_um, hi_um = lo_marks[u], hi_marks[u]
        lo_cnt, hi_cnt = self._lo_cnt, self._hi_cnt
        for d in range(3):
            if lo_um[d]:
                lo_cnt[d] -= 1
                if not lo_vm[d]:
                    lo_vm[d] = True
                    lo_cnt[d] += 1
                lo_um[d] = False
            if hi_um[d]:
                hi_cnt[d] -= 1
                if not hi_vm[d]:
                    hi_vm[d] = True
                    hi_cnt[d] += 1
                hi_um[d] = False

        touched = {v}
        for ti in only_u:
            tri = tris[ti]
            for k in range(3):
                if tri[k] == u:
                    tri[k] = v
            vtris[v].add(ti)
            touched.update(tri)
        for ti in both:
            tri = tris[ti]
            tris[ti] = None
            touched.update(tri)
            # 死三角形必须从其全部三个顶点的关联集合中移除
            for k in tri:
                vtris[k].discard(ti)
        vtris[u].clear()

        # 3. 重建受影响边
        rebuilt = set()
        for ti in affected:
            tri = tris[ti]
            a, b, c = tri
            for x, y in ((a, b), (b, c), (c, a)):
                if x == y:
                    continue
                key = x * n + y if x < y else y * n + x
                ent = edges.get(key)
                if ent is None:
                    edges[key] = [{ti}, -1]
                else:
                    ent[0].add(ti)
                rebuilt.add(key)

        # 对所有受影响顶点按存活三角形精确重建邻域，清除陈旧邻居；
        # 同时就地重算各顶点的边界边计数与边界顶点集合。
        bcount = self._bcount
        bndv = self._bndv
        for w in touched:
            if w == u:
                nbr[w].clear()
                bcount[w] = 0
                bndv.discard(w)
                continue
            s = set()
            for ti in vtris[w]:
                tri = tris[ti]
                for k in tri:
                    if k != w:
                        s.add(k)
            bcnt = 0
            for k in s:
                ek = w * n + k if w < k else k * n + w
                if len(edges[ek][0]) == 1:
                    bcnt += 1
            nbr[w] = s
            bcount[w] = bcnt
            if bcnt > 0:
                bndv.add(w)
            else:
                bndv.discard(w)

        # 4. 代价入队（优先队列惰性更新）。
        # 只有与幸存点 v 相邻的边，其端点 Q/位置/极值标记或三角形归属才会
        # 在本次折叠中变化，必须重算并重推。两个第三方顶点之间的边两端均
        # 未变化（共享三角形集合、边界标志、Q 全部不变），其既有堆条目与
        # 版本号仍然有效，无需重推，弹出时照常通过版本校验。
        edge_cost_fn = self._edge_cost
        heappush = heapq.heappush
        heap = self._heap
        for key in rebuilt:
            x, y = divmod(key, n)
            if x != v and y != v:
                continue
            is_boundary = x in bndv or y in bndv
            cost, p = edge_cost_fn(x, y, is_boundary)
            self._ver += 1
            edges[key][1] = self._ver
            self._seq += 1
            heappush(
                heap, (cost, self._seq, x, y, self._ver, p, is_boundary)
            )

        self._alive.discard(u)

    # ------------------------------------------------------------------ #
    # 公开 API
    # ------------------------------------------------------------------ #
    def simplify(self, target):
        if isinstance(target, bool) or not isinstance(target, int):
            raise ValueError("target vertex count must be an integer")
        n0 = len(self._alive)
        if target <= 0 or target > n0:
            raise ValueError(
                "target vertex count must be in [1, %d], got %r" % (n0, target)
            )

        heap = self._heap
        edges = self._edges
        n = self._n
        alive = self._alive
        can_collapse = self._can_collapse
        heappop = heapq.heappop
        collapse = self._collapse
        stale_pops = 0

        while len(alive) > target:
            entry = None
            while heap:
                cand = heappop(heap)
                stale_pops += 1
                cost, _seq, u, v, ver, p, is_boundary = cand
                if u not in alive or v not in alive:
                    continue
                key = u * n + v if u < v else v * n + u
                ent = edges.get(key)
                # 版本匹配即代表该边自入队后未发生折叠，代价必然未变，
                # 无需重算；版本不符或边已删除即为陈旧条目，直接跳过。
                if ent is None or ent[1] != ver:
                    continue
                if not can_collapse(u, v):
                    # 拓扑当前不允许：提升版本使其惰性失效，稍后随邻域变化重入队
                    self._ver += 1
                    ent[1] = self._ver
                    continue
                entry = cand
                break
            if entry is None:
                raise RuntimeError(
                    "no legal collapse available; cannot reach target vertex count"
                )

            _cost, _seq, u, v, _ver, p, _b = entry
            collapse(u, v, p)

        # 整理输出：紧凑重编号
        alive = sorted(self._alive)
        remap = {old: new for new, old in enumerate(alive)}
        out_verts = [self._pos[i] for i in alive]
        out_tris = []
        for tri in self._tris:
            if tri is not None:
                out_tris.append(
                    (
                        float(remap[tri[0]]),
                        float(remap[tri[1]]),
                        float(remap[tri[2]]),
                    )
                )
        return [out_verts, out_tris, stale_pops]

    def manifold(self):
        """当前网格是否为流形：每条边恰好被 1（边界）或 2 个三角形共享。"""
        for ent in self._edges.values():
            t = len(ent[0])
            if t != 1 and t != 2:
                return False
        return True

    def cost(self):
        """当前网格的总二次误差：sum_v v^T Q_v v。

        每个 Q 理论上半正定，累加值非负；浮点误差可能产生微小负值，钳制为 0。
        """
        total = 0.0
        for k in self._alive:
            q = self._q[k]
            x, y, z = self._pos[k]
            total += (
                q[0] * x * x + 2.0 * q[1] * x * y + 2.0 * q[2] * x * z
                + 2.0 * q[3] * x + q[4] * y * y + 2.0 * q[5] * y * z
                + 2.0 * q[6] * y + q[7] * z * z + 2.0 * q[8] * z + q[9]
            )
        return float(total) if total > 0.0 else 0.0

    def bbox(self):
        """当前网格轴对齐包围盒：(min_xyz, max_xyz)，均为 float 三元组。"""
        it = iter(self._alive)
        try:
            first = self._pos[next(it)]
        except StopIteration:
            raise RuntimeError("mesh has no vertices")
        mn = [first[0], first[1], first[2]]
        mx = [first[0], first[1], first[2]]
        for k in it:
            p = self._pos[k]
            for d in range(3):
                if p[d] < mn[d]:
                    mn[d] = p[d]
                if p[d] > mx[d]:
                    mx[d] = p[d]
        return (tuple(mn), tuple(mx))

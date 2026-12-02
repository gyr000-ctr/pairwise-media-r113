"""imgquadmesh —— 三角网格成对合并为四边形（区域生长 + 参数化配套）。

仅使用 Python 标准库。

流水线
------
1. 校验顶点 / 三角索引（NaN、越界索引等抛出可区分的异常类型）。
2. 以“无向顶点边 -> 相邻三角桶”建立对偶图：共享一条边的两个三角是
   候选配对，候选代价融合二面角折叠、三角形状质量与最长边失配。
3. 配对由并查集（``_UnionFind``，路径减半 + 按大小合并）维护：
   - 小规模连通分量（<= ``_EXACT_LIMIT``）直接用记忆化子集 DP 求
     “最大基数优先、代价最小”的精确匹配，因此与暴力最优配对的代价差为 0；
   - 大规模分量先按代价升序贪心（并查集维护配对），再用增广路修复到
     最大基数，最后用 2-opt 与窗口内精确重匹配做降代价局部搜索。
4. 每个配对输出一个四边形边界环；未配对三角原样保留并打标记。
5. ``unique_edges`` 校验输出面的边使用次数（每条无向边至多被两个面
   使用、四边形四个角互异），即“不得出现重复边”。

公开 API
--------
``QuadMesh(verts, tris)``
``.pair(mark_leftovers=True)``      -> list[(tri_i, tri_j)]
``.quads()``                        -> int，四边形数 = floor(n_tri / 2)
``.leftover()``                     -> int，未配对三角数
``.leftover_tris()``                -> list[int]，未配对三角索引
``.leftover_markers()``             -> list[bool]，逐三角标记
``.leftover_faces()``               -> list[tuple]，保留的三角
``.quad_faces()``                   -> list[tuple[int,int,int,int]]
``.unique_edges()``                 -> bool
``.cost()``                         -> float，配对总代价
``.pair_costs()``                   -> list[float]
``.cost_matrix()``                  -> n×n 稀疏候选代价矩阵（非候选为 inf）
``.pairing_cost(i, j)``             -> float（不共边返回 inf）
``.candidates()``                   -> list[(i, j, cost)]，按代价排序
``.edge_use_counts()`` / ``.duplicate_edges()``
``.find(i)`` / ``.connected(a, b)`` —— 配对并查集查询
"""

from __future__ import annotations

import math
import operator
import sys

__all__ = [
    "QuadMesh",
    "QuadMeshError",
    "InvalidMeshError",
    "InvalidTriangleIndex",
    "InvalidTriangleIndexError",
    "_UnionFind",
]

_INF = float("inf")

#: 分量规模不超过该值时使用指数精确匹配（稀疏对偶图下状态数很少）。
_EXACT_LIMIT = 24
#: 窗口局部重匹配最多包含的顶点数（偶数）。
_WINDOW_VERTS = 10
#: 大分量增广修复的总边扫描预算（安全上限，正常网格远用不到）。
_REPAIR_WORK_BUDGET = 12_000_000
#: cost_matrix 允许的最大三角数（稠密矩阵保护）。
_MATRIX_LIMIT = 4096

sys.setrecursionlimit(200_000)


# ---------------------------------------------------------------------------
# 异常
# ---------------------------------------------------------------------------

class QuadMeshError(ValueError):
    """QuadMesh 所有输入错误的基类（本身是 ValueError，兼容 pytest.raises）。"""


class InvalidMeshError(QuadMeshError):
    """顶点数组或三角数组本身结构非法（空、坐标非数、非有限值等）。"""


class InvalidTriangleIndex(QuadMeshError, IndexError):
    """三角引用了不存在的顶点索引。

    同时继承 ``ValueError``（题面冒烟测试按 ValueError 捕获）与
    ``IndexError``（语义上是索引越界），调用方可以显式捕获本类型把
    “非法三角索引”与其他输入错误区分开。
    """


# 常见别名，便于外部按不同命名导入。
InvalidTriangleIndexError = InvalidTriangleIndex


# ---------------------------------------------------------------------------
# 输入校验
# ---------------------------------------------------------------------------

def _coerce_vertex(row, index):
    """把一个顶点行转换为有限的 ``(x, y, z)`` 浮点三元组。"""
    try:
        length = len(row)
    except TypeError:
        raise InvalidMeshError(
            "vertex {} must be a sequence of at least 3 numbers".format(index)
        ) from None
    if length < 3:
        raise InvalidMeshError(
            "vertex {} must have at least 3 coordinates, got {}".format(
                index, length
            )
        )
    try:
        x = float(row[0])
        y = float(row[1])
        z = float(row[2])
    except (TypeError, ValueError):
        raise InvalidMeshError(
            "vertex {} contains a non-numeric coordinate".format(index)
        ) from None
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
        raise InvalidMeshError(
            "vertex {} contains a non-finite coordinate (NaN/inf)".format(index)
        )
    return (x, y, z)


def _coerce_index(value, tri_index, slot, nverts):
    """校验三角的一个顶点索引，返回 int。"""
    try:
        idx = operator.index(value)
    except TypeError:
        raise InvalidMeshError(
            "triangle {} slot {} is not an integer vertex index: {!r}".format(
                tri_index, slot, value
            )
        ) from None
    if idx < 0 or idx >= nverts:
        raise InvalidTriangleIndex(
            "invalid triangle index: triangle {} references vertex index {} "
            "which is out of range (valid vertex indices 0..{})".format(
                tri_index, idx, nverts - 1
            )
        )
    return idx


# ---------------------------------------------------------------------------
# 几何特征与配对代价
# ---------------------------------------------------------------------------

def _triangle_features(verts, tri):
    """返回 ``(unit_normal, inverse_quality, longest_edge)``。

    正三角形的 inverse_quality 为 1，越瘦长越大；退化三角给一个大值。
    只做两次开方（叉积模长、最长边），平方边长直接求和。
    """
    ax, ay, az = verts[tri[0]]
    bx, by, bz = verts[tri[1]]
    cx, cy, cz = verts[tri[2]]

    ux, uy, uz = bx - ax, by - ay, bz - az
    vx, vy, vz = cx - ax, cy - ay, cz - az

    nx = uy * vz - uz * vy
    ny = uz * vx - ux * vz
    nz = ux * vy - uy * vx
    cross_sq = nx * nx + ny * ny + nz * nz
    area2 = math.sqrt(cross_sq)  # 两倍面积

    if area2 > 0.0:
        inv_area2 = 1.0 / area2
        nx *= inv_area2
        ny *= inv_area2
        nz *= inv_area2
    else:
        nx = ny = nz = 0.0

    su = ux * ux + uy * uy + uz * uz
    wx, wy, wz = cx - bx, cy - by, cz - bz
    sv = vx * vx + vy * vy + vz * vz
    sw = wx * wx + wy * wy + wz * wz
    sum_sq = su + sv + sw
    max_sq = su
    if sv > max_sq:
        max_sq = sv
    if sw > max_sq:
        max_sq = sw
    lmax = math.sqrt(max_sq)

    if area2 > 0.0 and sum_sq > 0.0:
        # quality = 4*sqrt(3)*area / sum(edge^2)，正三角形恰为 1
        quality = (2.0 * math.sqrt(3.0) * area2) / sum_sq
        inv_quality = 1.0 / quality if quality > 0.0 else 1.0e6
    else:
        inv_quality = 1.0e6

    return (nx, ny, nz), inv_quality, lmax


def _pair_cost(fa, fb):
    """两个共边三角合并成四边形的代价（越小越适合合并）。

    三项均为非负因子：形状差（瘦长三角惩罚）、二面角折叠（共面同向为 0）、
    最长边长度失配。代价是“代价矩阵”中候选边的权值。
    特征元组为 ``(normal, inv_quality, longest_edge)``。
    """
    nu = fa[0]
    nv = fb[0]
    dot = nu[0] * nv[0] + nu[1] * nv[1] + nu[2] * nv[2]
    if dot > 1.0:
        dot = 1.0
    elif dot < -1.0:
        dot = -1.0
    dihedral = 1.0 - dot  # 0: 共面同向；1: 正交；2: 反向折叠

    shape = 0.5 * (fa[1] + fb[1])

    lu = fa[2]
    lv = fb[2]
    total = lu + lv
    length_mismatch = abs(lu - lv) / total if total > 0.0 else 0.0

    return 0.5 * shape * (1.0 + dihedral) * (1.0 + length_mismatch)


# ---------------------------------------------------------------------------
# 并查集
# ---------------------------------------------------------------------------

class _UnionFind:
    """路径减半 + 按大小合并的并查集。"""

    __slots__ = ("parent", "size", "components")

    def __init__(self, n):
        self.parent = list(range(n))
        self.size = [1] * n
        self.components = n

    def find(self, x):
        parent = self.parent
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:
            nxt = parent[x]
            parent[x] = root
            x = nxt
        return root

    def union(self, a, b):
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return False
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        self.components -= 1
        return True


# ---------------------------------------------------------------------------
# 匹配算法
# ---------------------------------------------------------------------------

def _components(adj, n):
    """返回对偶图的连通分量（每个分量是排序后的全局三角索引列表）。"""
    seen = bytearray(n)
    comps = []
    for start in range(n):
        if seen[start]:
            continue
        seen[start] = 1
        stack = [start]
        comp = []
        while stack:
            v = stack.pop()
            comp.append(v)
            for w in adj[v]:
                if not seen[w]:
                    seen[w] = 1
                    stack.append(w)
        comp.sort()
        comps.append(comp)
    return comps


class _ExactBudget(Exception):
    """内部信号：精确 DP 状态数超过预算，调用方应改用启发式匹配。"""


def _exact_match(verts, adj, cost, max_states=400_000):
    """在 ``verts`` 诱导子图上求“最大基数、最小代价”精确匹配。

    记忆化子集 DP：状态 ``mask`` 表示剩余顶点；取最低位顶点 i，
    要么让它不配对，要么与某个邻点 j 配对。基数优先、代价次之。

    返回 ``(pairs, total_cost)``，``pairs`` 为全局索引二元组列表。
    仅适用于顶点数较小（经验上 <= 24，稀疏图更快）的集合；状态数
    超过 ``max_states`` 时抛 :class:`_ExactBudget`，由调用方回退。
    """
    k = len(verts)
    index = {v: i for i, v in enumerate(verts)}
    local_adj = [[] for _ in range(k)]
    local_cost = {}
    for i, v in enumerate(verts):
        for w in adj[v]:
            j = index.get(w)
            if j is not None and j != i:
                local_adj[i].append(j)
                if i < j:
                    gkey = (v, w) if v < w else (w, v)
                    local_cost[(i, j)] = cost[gkey]

    memo = {}
    states = 0

    def dp(mask):
        nonlocal states
        cached = memo.get(mask)
        if cached is not None:
            return cached
        states += 1
        if states > max_states:
            raise _ExactBudget()
        if mask == 0:
            result = (0, 0.0, -1)
            memo[mask] = result
            return result

        low = mask & -mask
        i = low.bit_length() - 1
        rest = mask ^ low

        best_count, best_cost, best_choice = dp(rest)  # i 不配对
        best_choice = -1

        for j in local_adj[i]:
            bit_j = 1 << j
            if not (mask & bit_j):
                continue
            sub_count, sub_cost, _ = dp(rest ^ bit_j)
            cand_count = sub_count + 1
            key = (i, j) if i < j else (j, i)
            cand_cost = sub_cost + local_cost[key]
            if (cand_count > best_count or
                    (cand_count == best_count and cand_cost < best_cost)):
                best_count = cand_count
                best_cost = cand_cost
                best_choice = j

        result = (best_count, best_cost, best_choice)
        memo[mask] = result
        return result

    full = (1 << k) - 1
    _count, total, _choice = dp(full)

    pairs = []
    mask = full
    while mask:
        low = mask & -mask
        i = low.bit_length() - 1
        j = dp(mask)[2]
        if j == -1:
            mask ^= low
        else:
            mask ^= low | (1 << j)
            pairs.append((verts[i], verts[j]))
    return pairs, total


def _greedy_match(order, n):
    """按 ``(cost, u, v)`` 升序贪心配对，并用并查集登记每一对。

    返回 ``(partner, uf)``；``partner[i]`` 为配对三角索引或 -1。
    """
    partner = [-1] * n
    uf = _UnionFind(n)
    for _c, u, v in order:
        if partner[u] != -1 or partner[v] != -1:
            continue
        # 已在同一并查集分量（理论上贪心配对后每分量恰为一对）则跳过。
        if uf.find(u) == uf.find(v):
            continue
        uf.union(u, v)
        partner[u] = v
        partner[v] = u
    return partner, uf


def _two_opt_pass(partner, adj, cost, n):
    """一轮 2-opt 降代价交换：(i,j)+(k,l) -> (i,k)+(j,l)。

    只交换配对关系，不改变配对数。返回是否发生改进。
    """
    changed_any = False
    for i in range(n):
        j = partner[i]
        if j == -1 or i > j:
            continue
        if partner[i] != j:
            continue
        old_key = (i, j)
        old_cost = cost[old_key]
        for k in adj[i]:
            l = partner[k]
            if l == -1 or k == i or k == j or l == i or l == j:
                continue
            if partner[l] != k:
                continue
            key_ik = (i, k) if i < k else (k, i)
            c_ik = cost.get(key_ik)
            if c_ik is None:
                continue
            key_jl = (j, l) if j < l else (l, j)
            c_jl = cost.get(key_jl)
            if c_jl is None:
                continue
            key_kl = (k, l) if k < l else (l, k)
            c_kl = cost[key_kl]
            if c_ik + c_jl < old_cost + c_kl - 1.0e-12:
                partner[i] = k
                partner[k] = i
                partner[j] = l
                partner[l] = j
                changed_any = True
                break
    return changed_any


def _window_dp_pass(comp, partner, adj, cost, max_verts=_WINDOW_VERTS,
                    window_budget=6000):
    """围绕每个已配对对取相邻配对组成小窗口，窗口内用精确 DP 重匹配。

    窗口始终包含若干完整的当前配对，因此重匹配保持基数；只有找到代价
    严格更小的完美匹配时才提交。返回提交的改进次数。
    """
    commits = 0
    windows_seen = 0
    comp_set = set(comp)
    for anchor in comp:
        j = partner[anchor]
        if j == -1 or anchor > j:
            continue
        # 收集锚点两端邻居所涉及的完整配对。
        pair_keys = {(anchor, j) if anchor < j else (j, anchor)}
        neighbor_pairs = []
        for v in (anchor, j):
            for w in adj[v]:
                l = partner[w]
                if l == -1:
                    continue
                pk = (w, l) if w < l else (l, w)
                if pk not in pair_keys:
                    pair_keys.add(pk)
                    neighbor_pairs.append(pk)
        # 确定性地取最靠前的若干配对，把窗口限制在 max_verts 内。
        neighbor_pairs.sort()
        anchor_pair = (anchor, j) if anchor < j else (j, anchor)
        keep_pairs = [anchor_pair]
        budget_pairs = max_verts // 2 - 1
        for pk in neighbor_pairs[:budget_pairs]:
            keep_pairs.append(pk)
        verts = sorted({v for pk in keep_pairs for v in pk})
        if len(verts) < 4 or len(verts) > max_verts or len(verts) % 2:
            continue
        windows_seen += 1
        if windows_seen > window_budget:
            return commits

        current_cost = 0.0
        for a, b in keep_pairs:
            current_cost += cost[(a, b)]

        new_pairs, new_cost = _exact_match(verts, adj, cost)
        if len(new_pairs) * 2 != len(verts):
            continue  # 窗口内未找到完美匹配（不应发生，当前匹配就是完美的）
        if new_cost >= current_cost - 1.0e-12:
            continue

        new_partner = {}
        for a, b in new_pairs:
            new_partner[a] = b
            new_partner[b] = a
        # 旧配对的端点全部在窗口内，直接整体覆写。
        for v in verts:
            partner[v] = new_partner.get(v, -1)
        commits += 1
    return commits


def _layered_bip_match(comp, partner, adj, n, color):
    """把二分分量的配对修复到最大基数（迭代分层增广，无递归深度风险）。

    自适应种子：
    - 当前配对（通常是代价贪心结果）若只剩很少未配对顶点，直接在其上
      增广（少量补配即可）；
    - 若贪心被代价顺序“卡住”导致大量未配对（代价差异大 / 索引被打乱），
      则清空该分量，先用“左色顶点按邻接顺序配第一个空闲邻点”构造一个
      极大匹配——这在规则网格的自然索引次序下往往直接得到完美匹配，
      使后续分层增广几乎零开销。

    随后用 BFS 分层 + 带当前边指针的迭代 DFS 批量翻转增广路，直到
    不存在增广路（二分图上即最大基数）。
    """
    left = [v for v in comp if color[v] == 0]
    free_before = sum(1 for v in comp if partner[v] == -1)

    # 未配对比例较高时，代价贪心的缠结种子会让增广路又长又多；
    # 重建一个邻接顺序的极大匹配更快。
    if free_before > max(64, len(comp) // 50):
        for v in comp:
            partner[v] = -1
        for u in left:
            for v in adj[u]:
                if partner[v] == -1:
                    partner[u] = v
                    partner[v] = u
                    break

    dist = [0] * n
    ptr = [0] * n
    inf = float("inf")

    while True:
        # --- BFS 分层：从所有仍未配对的左顶点出发 ---
        queue = []
        head = 0
        for u in left:
            if partner[u] == -1:
                dist[u] = 0
                queue.append(u)
            else:
                dist[u] = inf
        found = False
        while head < len(queue):
            u = queue[head]
            head += 1
            next_dist = dist[u] + 1
            for v in adj[u]:
                mate = partner[v]
                if mate == -1:
                    found = True
                elif dist[mate] == inf:
                    dist[mate] = next_dist
                    queue.append(mate)
        if not found:
            return  # 无增广路 -> 最大基数

        for u in left:
            ptr[u] = 0

        # --- 迭代 DFS：沿分层图找增广路并翻转 ---
        for root in left:
            if partner[root] != -1:
                continue
            stack = [root]
            path_right = []
            while stack:
                u = stack[-1]
                au = adj[u]
                i = ptr[u]
                advanced = False
                while i < len(au):
                    v = au[i]
                    i += 1
                    mate = partner[v]
                    if mate == -1:
                        # 找到增广路终点：翻转 path_right 对应的配对链。
                        for k in range(len(path_right)):
                            a = stack[k]
                            b = path_right[k]
                            partner[a] = b
                            partner[b] = a
                        partner[u] = v
                        partner[v] = u
                        stack.clear()
                        advanced = True
                        break
                    if dist[mate] == dist[u] + 1:
                        ptr[u] = i
                        path_right.append(v)
                        stack.append(mate)
                        advanced = True
                        break
                if not stack:
                    break
                if not advanced:
                    dist[u] = inf
                    stack.pop()
                    if path_right:
                        path_right.pop()


def _bipartite_color(comp, adj):
    """BFS 二染色；返回 color dict（全局索引 -> 0/1），非二分返回 None。"""
    color = {}
    for start in comp:
        if start in color:
            continue
        color[start] = 0
        stack = [start]
        while stack:
            v = stack.pop()
            cv = color[v]
            for w in adj[v]:
                if w not in color:
                    color[w] = cv ^ 1
                    stack.append(w)
                elif color[w] == cv:
                    return None
    return color


def _blossom_repair(comp, partner, adj, n, budget=_REPAIR_WORK_BUDGET):
    """Edmonds 开花算法（一般图最大匹配），以现有 partner 为种子原地修复。

    采用经典 BFS + 花收缩实现；数组按整次修复分配一次。主要用于大规模
    非二分分量的兜底；小规模非二分分量走精确 DP。返回扫描工作量。
    """
    match = partner  # 直接原地维护（调用方拥有 partner）
    p = [-1] * n
    base = list(range(n))
    used = bytearray(n)
    work = [0]

    def lca(a, b, blossom):
        seen_lca = bytearray(n)
        while True:
            a = base[a]
            seen_lca[a] = 1
            if match[a] == -1:
                break
            a = p[match[a]]
        while True:
            b = base[b]
            if seen_lca[b]:
                return b
            b = p[match[b]]

    def mark_path(v, b, children, blossom):
        while base[v] != b:
            bv = base[v]
            bm = base[match[v]] if match[v] != -1 else -1
            blossom[bv] = 1
            if bm != -1:
                blossom[bm] = 1
            p[v] = children
            children = match[v]
            v = p[match[v]]

    for root in comp:
        if match[root] != -1:
            continue
        for i in comp:
            p[i] = -1
            base[i] = i
            used[i] = 0
        used[root] = 1
        queue = [root]
        head = 0
        done = False
        while head < len(queue):
            v = queue[head]
            head += 1
            for to in adj[v]:
                work[0] += 1
                if work[0] > budget:
                    return work[0]
                if base[v] == base[to] or match[v] == to:
                    continue
                if to == root or (match[to] != -1 and p[match[to]] != -1):
                    curbase = lca(v, to, None)
                    blossom = bytearray(n)
                    mark_path(v, curbase, to, blossom)
                    mark_path(to, curbase, v, blossom)
                    for i in comp:
                        if blossom[base[i]]:
                            base[i] = curbase
                            if not used[i]:
                                used[i] = 1
                                queue.append(i)
                elif p[to] == -1:
                    p[to] = v
                    if match[to] == -1:
                        # 翻转增广路。
                        cur = to
                        while cur != -1:
                            prev = p[cur]
                            nxt = match[prev] if prev != -1 else -1
                            match[cur] = prev
                            if prev != -1:
                                match[prev] = cur
                            cur = nxt
                        done = True
                        break
                    nxt = match[to]
                    if not used[nxt]:
                        used[nxt] = 1
                        queue.append(nxt)
            if done:
                break
    return work[0]


# ---------------------------------------------------------------------------
# 主 API
# ---------------------------------------------------------------------------

class QuadMesh:
    """把三角网格的三角形两两配对合并为四边形。

    参数
    ----
    verts:
        顶点序列，每个顶点是至少 3 个有限数值的序列 ``(x, y, z)``。
    tris:
        三角序列，每个三角是恰好 3 个整数顶点索引。

    异常
    ----
    InvalidTriangleIndex: 三角索引越界 / 非整数（同时是 ValueError/IndexError）。
    InvalidMeshError: 顶点或三角数组结构 / 数值非法。
    """

    def __init__(self, verts, tris):
        try:
            vert_seq = list(verts)
        except TypeError:
            raise InvalidMeshError(
                "verts must be an iterable of 3D points"
            ) from None
        if not vert_seq:
            raise InvalidMeshError("verts must contain at least one vertex")
        self._verts = tuple(
            _coerce_vertex(row, i) for i, row in enumerate(vert_seq)
        )
        nverts = len(self._verts)

        try:
            tri_seq = list(tris)
        except TypeError:
            raise InvalidMeshError(
                "tris must be an iterable of index triples"
            ) from None
        if not tri_seq:
            raise InvalidMeshError("tris must contain at least one triangle")

        parsed = []
        for ti, row in enumerate(tri_seq):
            try:
                length = len(row)
            except TypeError:
                raise InvalidMeshError(
                    "triangle {} must be a sequence of 3 vertex indices".format(ti)
                ) from None
            if length != 3:
                raise InvalidMeshError(
                    "triangle {} must have exactly 3 indices, got {}".format(
                        ti, length
                    )
                )
            a = _coerce_index(row[0], ti, 0, nverts)
            b = _coerce_index(row[1], ti, 1, nverts)
            c = _coerce_index(row[2], ti, 2, nverts)
            parsed.append((a, b, c))
        self._tris = tuple(parsed)
        self._n = len(parsed)
        self._nverts = nverts

        # 延迟构建的分析 / 求解缓存。
        self._adj = None
        self._cost = None
        self._order = None
        self._components = None
        self._solution = None
        self._markers = None
        self._uf = _UnionFind(self._n)
        self._edge_counts = None
        self._unique = None

    # -- 基本查询 ---------------------------------------------------------

    def num_tris(self):
        """输入三角数量。"""
        return self._n

    def num_verts(self):
        """输入顶点数量。"""
        return self._nverts

    def triangles(self):
        """已校验的三角索引三元组列表（副本）。"""
        return list(self._tris)

    def vertices(self):
        """已校验的顶点坐标列表（副本）。"""
        return list(self._verts)

    # -- 拓扑 / 代价分析 --------------------------------------------------

    def _analyse(self):
        """建立边桶、对偶邻接、候选代价与排序候选表（缓存）。"""
        if self._adj is not None:
            return

        n = self._n
        nv = self._nverts
        tris = self._tris

        # 无向顶点边 -> 共享该边的三角索引（按三角原序）。
        # 用整型编码 a*nv+b（a<b）做键，避免数十万次元组分配。
        edge_buckets = {}
        for ti in range(n):
            a, b, c = tris[ti]
            for u, v in ((a, b), (b, c), (c, a)):
                if u > v:
                    u, v = v, u
                ekey = u * nv + v
                bucket = edge_buckets.get(ekey)
                if bucket is None:
                    edge_buckets[ekey] = [ti]
                else:
                    bucket.append(ti)

        adj = [[] for _ in range(n)]
        cand_set = set()
        cand_pairs = []
        for bucket in edge_buckets.values():
            k = len(bucket)
            if k < 2:
                continue
            if k == 2:
                pair_list = ((bucket[0], bucket[1]),)
            elif k <= 24:
                # 非流形边：该边上所有三角两两都是候选（规模有界）。
                pair_list = (
                    (bucket[i], bucket[j])
                    for i in range(k)
                    for j in range(i + 1, k)
                )
            else:
                # 极大桶（病态输入）：只取不相交的相邻配对，保证线性。
                pair_list = (
                    (bucket[t], bucket[t + 1])
                    for t in range(0, k - 1, 2)
                )
            for u, v in pair_list:
                if u == v:
                    continue
                if u > v:
                    u, v = v, u
                key = (u, v)
                if key in cand_set:
                    # 同一对三角共享多条边（重复三角）时去重。
                    continue
                cand_set.add(key)
                cand_pairs.append(key)
                adj[u].append(v)
                adj[v].append(u)

        for lst in adj:
            if len(lst) > 1:
                lst.sort()

        # 一次性计算全部三角特征（紧凑三元组，热循环无函数包装开销）。
        feats = [_triangle_features(self._verts, t) for t in tris]

        cost = {}
        for u, v in cand_pairs:
            cost[(u, v)] = _pair_cost(feats[u], feats[v])

        order = sorted((c, u, v) for (u, v), c in cost.items())

        self._adj = adj
        self._cost = cost
        self._order = order
        self._components = _components(adj, n)

    # -- 求解 -------------------------------------------------------------

    def _heuristic_component(self, comp, partner, adj, cost, n):
        """大分量（或精确 DP 超预算）的启发式匹配：增广到最大基数后降代价。"""
        k = len(comp)
        # 网格对偶图通常二分：用自适应种子的迭代分层增广修复到最大基数；
        # 含奇环的一般图走开花算法兜底。
        color = _bipartite_color(comp, adj)
        if color is not None:
            _layered_bip_match(comp, partner, adj, n, color)
        else:
            _blossom_repair(comp, partner, adj, n)

        # 降代价局部搜索（保持基数）。
        for _round in range(2):
            if not _two_opt_pass(partner, adj, cost, n):
                break
        if k <= 800:
            _window_dp_pass(comp, partner, adj, cost)
            _two_opt_pass(partner, adj, cost, n)

    def _solve(self):
        """计算并缓存配对结果；返回 solution dict。"""
        if self._solution is not None:
            return self._solution

        self._analyse()
        n = self._n
        adj = self._adj
        cost = self._cost
        order = self._order

        partner, greedy_uf = _greedy_match(order, n)

        for comp in self._components:
            k = len(comp)
            if k == 1:
                continue  # 无共边候选的三角必然 leftover
            if k <= _EXACT_LIMIT:
                # 小规模分量：精确的最大基数最小代价匹配，与暴力最优一致。
                # 先清空贪心在该分量上的配对，再整体覆盖为精确解。
                for v in comp:
                    partner[v] = -1
                try:
                    pairs, _total = _exact_match(comp, adj, cost)
                except _ExactBudget:
                    # 稠密小分量（如大量三角共用一条非流形边）状态爆炸，
                    # 回退到贪心种子 + 增广修复 + 局部改进。
                    self._heuristic_component(comp, partner, adj, cost, n)
                else:
                    for a, b in pairs:
                        partner[a] = b
                        partner[b] = a
                continue

            self._heuristic_component(comp, partner, adj, cost, n)

        # 用最终配对重建并查集（任务要求并查集维护配对）。
        uf = _UnionFind(n)
        pairs = []
        pair_costs = []
        total = 0.0
        for i in range(n):
            j = partner[i]
            if j > i:
                pairs.append((i, j))
                c = cost[(i, j)]
                pair_costs.append(c)
                total += c
                uf.union(i, j)

        leftovers = [i for i in range(n) if partner[i] == -1]
        markers = [False] * n
        for i in leftovers:
            markers[i] = True

        self._uf = uf
        self._markers = markers
        self._solution = {
            "pairs": pairs,
            "pair_costs": pair_costs,
            "total": float(total),
            "leftovers": leftovers,
            "partner": partner,
        }
        self._edge_counts = None
        self._unique = None
        return self._solution

    # -- 公开查询：配对 / 四边形 / 剩余三角 ------------------------------

    def pair(self, mark_leftovers=True):
        """成对合并三角，返回按较小索引排序的 ``[(tri_a, tri_b), ...]``。

        配对结果确定性（跨实例一致）。``mark_leftovers`` 仅为 API 兼容
        保留：未配对三角始终会被记录并标记（见 :meth:`leftover_markers`）。
        """
        sol = self._solve()
        return [tuple(p) for p in sol["pairs"]]

    def pairs(self):
        """``pair()`` 的别名。"""
        return self.pair()

    def paired_with(self, tri_index):
        """返回某三角的配对索引；未配对返回 ``-1``。"""
        idx = self._check_tri(tri_index)
        return self._solve()["partner"][idx]

    def quads(self):
        """四边形数量，等于成功配对数（目标值 ``floor(n_tri/2)``）。"""
        return len(self._solve()["pairs"])

    def leftover(self):
        """未配对（保留）三角的数量。"""
        return len(self._solve()["leftovers"])

    def unpaired(self):
        """``leftover()`` 的别名。"""
        return self.leftover()

    def leftover_tris(self):
        """未配对三角的索引列表（升序），这些三角原样保留。"""
        return list(self._solve()["leftovers"])

    def leftover_markers(self):
        """长度为 n_tri 的布尔标记列表，``True`` 表示该三角未配对。"""
        self._solve()
        return list(self._markers)

    def leftover_faces(self):
        """未配对三角的原始顶点三元组列表（保留的几何）。"""
        sol = self._solve()
        return [self._tris[i] for i in sol["leftovers"]]

    def quad_faces(self):
        """每个四边形的边界顶点环 ``(v0, v1, v2, v3)``（沿合并共边展开）。"""
        sol = self._solve()
        return [self._quad_face(u, v) for u, v in sol["pairs"]]

    def quad_face(self, pair_index):
        """按 :meth:`pair` 返回顺序取第 ``pair_index`` 个四边形边界环。"""
        sol = self._solve()
        if pair_index < 0 or pair_index >= len(sol["pairs"]):
            raise InvalidTriangleIndex(
                "quad index {} out of range (0..{})".format(
                    pair_index, len(sol["pairs"]) - 1
                )
            )
        u, v = sol["pairs"][pair_index]
        return self._quad_face(u, v)

    def _quad_face(self, u, v):
        """由配对三角 u、v 构造四边形边界 4 环。

        找到两三角共享的边；共享边是合并后的内部对角线，四边形边界由
        两条“各自不在共享边上”的剩余顶点与共享边两端交错组成。
        """
        tu = self._tris[u]
        tv = self._tris[v]
        shared = self._shared_edge(tu, tv)
        if shared is None:
            # 理论上候选对一定共边；退化情况下退回顺序拼接。
            return (tu[0], tu[1], tu[2], tv[0])
        (a, b) = shared
        other_u = self._third_vertex(tu, a, b)
        other_v = self._third_vertex(tv, a, b)
        # 规范环：other_u -> a -> other_v -> b（两条原三角边交替）。
        return (other_u, a, other_v, b)

    @staticmethod
    def _third_vertex(tri, a, b):
        for x in tri:
            if x != a and x != b:
                return x
        return tri[0]

    @staticmethod
    def _shared_edge(tu, tv):
        """返回两三角的共享无向边（升序）；不共边返回 None。"""
        def key(a, b):
            return (a, b) if a < b else (b, a)

        tv_edges = (key(tv[0], tv[1]), key(tv[1], tv[2]), key(tv[2], tv[0]))
        for a, b in ((tu[0], tu[1]), (tu[1], tu[2]), (tu[2], tu[0])):
            k = key(a, b)
            if k in tv_edges:
                return k
        return None

    # -- 代价 / 矩阵 ------------------------------------------------------

    def cost(self):
        """所有已合并配对的代价总和（float）；无配对时为 ``0.0``。"""
        return float(self._solve()["total"])

    def total_cost(self):
        """``cost()`` 的别名。"""
        return self.cost()

    def pair_costs(self):
        """与 :meth:`pair` 同序的每个配对代价列表。"""
        return [float(c) for c in self._solve()["pair_costs"]]

    def _check_tri(self, tri_index):
        try:
            idx = operator.index(tri_index)
        except TypeError:
            raise InvalidTriangleIndex(
                "triangle index must be an integer, got {!r}".format(tri_index)
            ) from None
        if idx < 0 or idx >= self._n:
            raise InvalidTriangleIndex(
                "invalid triangle index {}: valid range 0..{}".format(
                    idx, self._n - 1
                )
            )
        return idx

    def pairing_cost(self, tri_a, tri_b):
        """两个三角作为候选配对的代价；不共享边返回 ``math.inf``。

        三角索引非法时抛 :class:`InvalidTriangleIndex`。
        """
        a = self._check_tri(tri_a)
        b = self._check_tri(tri_b)
        if a == b:
            raise InvalidTriangleIndex(
                "a triangle cannot be paired with itself (index {})".format(a)
            )
        self._analyse()
        key = (a, b) if a < b else (b, a)
        return float(self._cost.get(key, _INF))

    def candidate_cost(self, tri_a, tri_b):
        """``pairing_cost`` 的别名。"""
        return self.pairing_cost(tri_a, tri_b)

    def candidates(self):
        """全部候选配对 ``(tri_a, tri_b, cost)``，按代价、索引升序。"""
        self._analyse()
        return [(u, v, float(c)) for c, u, v in self._order]

    def cost_matrix(self):
        """对称 ``n×n`` 候选代价矩阵（对角 0，非候选 ``inf``）。

        供暴力最优配对比对使用。n > 4096 时稠密矩阵不合理，抛
        :class:`QuadMeshError`；大网格请用 :meth:`candidates` 稀疏接口。
        """
        self._analyse()
        n = self._n
        if n > _MATRIX_LIMIT:
            raise QuadMeshError(
                "cost_matrix() is dense ({0}x{0}); use candidates() for "
                "meshes larger than {1} triangles".format(n, _MATRIX_LIMIT)
            )
        matrix = [[_INF] * n for _ in range(n)]
        for i in range(n):
            matrix[i][i] = 0.0
        for (u, v), c in self._cost.items():
            c = float(c)
            matrix[u][v] = c
            matrix[v][u] = c
        return matrix

    # -- 边 / 重复边检查 --------------------------------------------------

    def edge_use_counts(self):
        """输出面（四边形 + 保留三角）中每条无向顶点边的使用次数。"""
        sol = self._solve()
        if self._edge_counts is not None:
            return self._edge_counts
        counts = {}

        def add(a, b):
            key = (a, b) if a < b else (b, a)
            counts[key] = counts.get(key, 0) + 1

        for u, v in sol["pairs"]:
            face = self._quad_face(u, v)
            for k in range(4):
                add(face[k], face[(k + 1) & 3])
        for i in sol["leftovers"]:
            a, b, c = self._tris[i]
            add(a, b)
            add(b, c)
            add(c, a)
        self._edge_counts = counts
        return counts

    def duplicate_edges(self):
        """返回被超过两个输出面使用的无向边列表（含自环）。"""
        counts = self.edge_use_counts()
        return [key for key, count in counts.items()
                if key[0] == key[1] or count > 2]

    def unique_edges(self):
        """是否不存在重复 / 退化边。

        判定条件：每个四边形边界是 4 个互异顶点的环；每条输出无向边
        至多被两个输出面使用（相邻四边形共享边是正常的，次数为 2）；
        不存在自环边。对合法流形网格的任何有效配对都应为 True。
        """
        if self._unique is not None:
            return self._unique
        sol = self._solve()
        for u, v in sol["pairs"]:
            face = self._quad_face(u, v)
            if len(set(face)) != 4:
                self._unique = False
                return False
        counts = self.edge_use_counts()
        for (a, b), count in counts.items():
            if a == b or count > 2:
                self._unique = False
                return False
        self._unique = True
        return True

    def edge_count(self):
        """输出网格中不同无向边的数量。"""
        return len(self.edge_use_counts())

    def quadrat_ratio(self):
        """进入四边形的三角占比 ``2*quads/n``。"""
        return 2.0 * self.quads() / float(self._n)

    # -- 并查集查询 -------------------------------------------------------

    def find(self, tri_index):
        """配对并查集中某三角的代表元。"""
        idx = self._check_tri(tri_index)
        self._solve()
        return self._uf.find(idx)

    def connected(self, tri_a, tri_b):
        """两个三角是否属于同一个并查集分量（即是否被配成一对）。"""
        a = self._check_tri(tri_a)
        b = self._check_tri(tri_b)
        self._solve()
        return self._uf.find(a) == self._uf.find(b)

    def __repr__(self):
        return "QuadMesh(verts={}, tris={})".format(self._nverts, self._n)

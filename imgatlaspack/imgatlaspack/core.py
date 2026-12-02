"""imgatlaspack —— 图集打包：天际线（Skyline）算法 + 90 度旋转（仅标准库）。

公开 API
--------
``AtlasPack(w, h, rotate)``
    构造一个 ``w`` × ``h`` 的固定尺寸图集；``rotate`` 为真时允许矩形旋转 90°。
``pack(rects)``
    把 ``(宽, 高)`` 矩形序列打包进图集，返回与输入等长、同序的
    ``(x, y, 宽, 高)`` 整数列表（旋转后的尺寸体现在宽/高中）。
``utilization()``
    最近一次打包的已放置矩形面积 / 图集面积；未打包时为 ``0.0``。
``overlaps()``
    最近一次打包结果中矩形两两是否重叠（扫线法自检）；未打包时为 ``False``。

异常
----
``AtlasSizeError``
    图集尺寸非法（宽/高不是正整数）——构造时抛出。
``RectError``
    矩形输入非法（空序列、结构错误、宽高非正整数等）——``pack`` 时抛出。
``RectTooLargeError(RectError)``
    矩形超出图集或整批矩形在当前天际线下无法放入。

两类错误是不同的 ``ValueError`` 子类，调用方可以按类型区分。

算法
----
天际线用三个并行列表描述连续分段 ``(x, y, width)``（分段从 x=0 连续覆盖到
x=W，同高相邻分段已合并）。每个矩形在所有分段起点中按经典 Bottom-Left 规则
选择 ``(跨度内最高天际线 y, 起点 x)`` 最小的位置；允许旋转时优先原方向，
原方向无可行位置再尝试 90° 旋转。放置后把覆盖区间抬升为新的天际线段并合并
同高相邻段。矩形先按仅依赖尺寸的确定性键排序，因此任何输入排列得到的打包
几何集合与利用率完全一致（顺序无关）。
"""

__all__ = [
    "AtlasPack",
    "AtlasPackError",
    "AtlasSizeError",
    "RectError",
    "RectTooLargeError",
    "InvalidAtlasSizeError",
    "InvalidRectError",
]


class AtlasPackError(ValueError):
    """imgatlaspack 所有可报告错误的基类（仍是 ValueError）。"""


class AtlasSizeError(AtlasPackError):
    """非法图集尺寸：宽、高必须是正整数。"""


class RectError(AtlasPackError):
    """非法矩形：空序列、元素结构错误或宽高不是正整数。"""


class RectTooLargeError(RectError):
    """矩形无法放入图集（尺寸超出或容量/碎片化导致无解）。"""


# 便于按其他常见命名导入的别名（与规范类是同一个类，type() 比较也一致）。
InvalidAtlasSizeError = AtlasSizeError
InvalidRectError = RectError


def _positive_int(value):
    """严格正整数校验。

    ``bool`` 虽是 ``int`` 子类，但 ``True/False`` 不应作为尺寸，故显式拒绝；
    浮点、字符串、None 等同样拒绝（本任务的几何契约是整数像素矩形）。
    合法时返回规整后的 ``int``，非法时返回 ``None``。
    """
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return value


class _Skyline:
    """分段天际线：``xs[k]`` 为段起点，``ys[k]`` 为段顶高度，``ws[k]`` 为段宽。

    不变量：分段按 x 升序、首尾相接覆盖 ``[0, W)``；每段宽度为正；
    相邻且等高的分段已合并。
    """

    __slots__ = ("W", "H", "xs", "ys", "ws")

    def __init__(self, w, h):
        self.W = w
        self.H = h
        self.xs = [0]
        self.ys = [0]
        self.ws = [w]

    def best(self, rw, rh):
        """为尺寸 ``rw × rh`` 的矩形求 Bottom-Left 最佳候选。

        对每个可行的分段起点 ``i``，矩形跨度 ``[xs[i], xs[i]+rw)`` 内相交
        分段的最高段顶记为 ``span_y``（即矩形底部），选择字典序最小的
        ``(span_y, xs[i])``（最低、最左）。

        剪枝：跨度最大值不小于首段自身高度 ``ys[i]``；扫描按 x 递增、
        同高度时早者胜，故当 ``ys[i] >= 当前最优 y`` 时可跳过跨度遍历。

        成功返回 ``(x, y, index)``；没有任何可行位置返回 ``None``。
        """
        xs = self.xs
        ys = self.ys
        ws = self.ws
        W = self.W
        H = self.H
        limit_x = W - rw
        n = len(xs)

        best_y = H + 1
        best_x = 0
        best_i = -1

        for i in range(n):
            x = xs[i]
            if x > limit_x:
                # 后续段起点更靠右，宽度都放不下。
                break

            first_y = ys[i]
            if first_y >= best_y:
                # span_y >= first_y >= best_y；同 y 时当前候选 x 更右，
                # 不可能取代已有最优。
                continue

            span_y = first_y
            need = rw
            j = i
            while need > 0:
                yj = ys[j]
                if yj > span_y:
                    span_y = yj
                need -= ws[j]
                if need > 0:
                    j += 1
                    if j >= n:
                        # 防御性：候选满足 x <= W-rw 时总宽度必然足够。
                        span_y = H + 2
                        break

            if span_y > H or span_y + rh > H or span_y >= best_y:
                continue

            best_y = span_y
            best_x = x
            best_i = i

        if best_i < 0:
            return None
        return best_x, best_y, best_i

    def insert(self, i, rw, rh, y):
        """在第 ``i`` 段起点放置 ``rw × rh``、底部 ``y`` 的矩形并抬升天际线。

        覆盖 ``[xs[i], xs[i] + rw)`` 的分段被新的等高段
        ``(xs[i], y+rh, rw)`` 替换；若末段只被部分覆盖，保留其右侧残段；
        最后与左右同高相邻段合并。
        """
        xs = self.xs
        ys = self.ys
        ws = self.ws
        x = xs[i]
        top = y + rh

        need = rw
        j = i
        while need > 0:
            seg_w = ws[j]
            if seg_w > need:
                # 第 j 段仅前 need 宽度被覆盖：把它收窄为右侧残段，
                # 起点移动到覆盖右端 x + rw。
                ws[j] = seg_w - need
                xs[j] = x + rw
                break
            need -= seg_w
            j += 1

        # 删除被完全覆盖的分段 [i, j)（部分覆盖时 j 指向保留的残段）。
        del xs[i:j]
        del ys[i:j]
        del ws[i:j]

        xs.insert(i, x)
        ys.insert(i, top)
        ws.insert(i, rw)

        # 与左侧同高段合并。
        if i > 0 and ys[i - 1] == top:
            ws[i - 1] += ws[i]
            del xs[i]
            del ys[i]
            del ws[i]
            i -= 1

        # 与右侧同高段合并（可能是残段或原有相邻段）。
        if i + 1 < len(xs) and ys[i + 1] == top:
            ws[i] += ws[i + 1]
            del xs[i + 1]
            del ys[i + 1]
            del ws[i + 1]


class AtlasPack:
    """固定尺寸图集的天际线打包器。"""

    def __init__(self, w, h, rotate):
        """创建图集。

        参数
        ----
        w, h: int
            图集宽、高，必须为正整数，否则抛出 :class:`AtlasSizeError`。
        rotate: bool
            为真时允许每个矩形旋转 90°（宽高互换）。
        """
        iw = _positive_int(w)
        ih = _positive_int(h)
        if iw is None or ih is None:
            raise AtlasSizeError(
                "非法图集尺寸：宽和高都必须是正整数，收到 w=%r, h=%r" % (w, h)
            )
        self._w = iw
        self._h = ih
        self._rotate = bool(rotate)
        self._placements = None  # 最近一次 pack 的内部结果列表
        self._total_area = 0     # 最近一次打包的矩形面积之和

    # ------------------------------------------------------------------
    # 输入校验
    # ------------------------------------------------------------------
    def _validate(self, rects):
        """校验并规整矩形序列，返回 ``[(w, h), ...]``（保持输入顺序）。"""
        if isinstance(rects, (str, bytes, bytearray)):
            raise RectError("rects 必须是 (宽, 高) 矩形的序列，不能是字符串/字节")
        try:
            seq = list(rects)
        except TypeError:
            raise RectError("rects 必须是可迭代的 (宽, 高) 矩形序列")

        if len(seq) == 0:
            raise RectError("rects 不能为空：至少需要一个矩形")

        clean = []
        W = self._w
        H = self._h
        allow_rotate = self._rotate
        for idx, rect in enumerate(seq):
            if not isinstance(rect, (list, tuple)) or len(rect) != 2:
                raise RectError(
                    "第 %d 个矩形必须是长度为 2 的 (宽, 高) 序列，收到 %r"
                    % (idx, rect)
                )
            rw = _positive_int(rect[0])
            rh = _positive_int(rect[1])
            if rw is None or rh is None:
                raise RectError(
                    "第 %d 个矩形的宽、高必须是正整数，收到 %r" % (idx, rect)
                )
            fits_plain = rw <= W and rh <= H
            fits_rotated = allow_rotate and rh <= W and rw <= H
            if not (fits_plain or fits_rotated):
                raise RectTooLargeError(
                    "第 %d 个矩形 (w=%d, h=%d) 无法放入图集 %dx%d"
                    "（允许 90° 旋转=%s，两个方向均超出）"
                    % (idx, rw, rh, W, H, allow_rotate)
                )
            clean.append((rw, rh))
        return clean

    # ------------------------------------------------------------------
    # 打包
    # ------------------------------------------------------------------
    def pack(self, rects):
        """把 ``rects`` 打包进图集。

        返回与输入同序的 ``(x, y, w, h)`` 整数列表；``w, h`` 为实际放置
        尺寸（允许旋转时可能与输入互换）。任何矩形无法放置时抛出
        :class:`RectError`。
        """
        clean = self._validate(rects)
        n = len(clean)

        # 确定性排序：面积降序 → 长边降序 → 短边降序 → 原始宽/高降序。
        # 键完全来自矩形自身尺寸，不含输入位置，故输入排列变化不改变打包
        # 序列，利用率（面积守恒）与几何集合均顺序无关。
        order = sorted(
            range(n),
            key=lambda k: (
                -(clean[k][0] * clean[k][1]),
                -max(clean[k]),
                -min(clean[k]),
                -clean[k][0],
                -clean[k][1],
            ),
        )

        sky = _Skyline(self._w, self._h)
        result = [None] * n
        total_area = 0
        W = self._w
        H = self._h
        allow_rotate = self._rotate
        best_of = sky.best
        insert_into = sky.insert

        for k in order:
            orig_w, orig_h = clean[k]

            # 经典天际线 BL：优先原方向；原方向在当前天际线下没有可行位置
            # 时，再尝试 90° 旋转。这样常见情况下每个矩形只做一趟扫描，
            # 而旋转仍能挽救“只有转置后才放得下”的矩形（如窄高条带）。
            chosen = None  # (段索引, 底部 y, 起点 x, 放置宽, 放置高)
            plain = best_of(orig_w, orig_h)
            if plain is not None:
                px, py, pi = plain
                chosen = (pi, py, px, orig_w, orig_h)
            elif allow_rotate and orig_w != orig_h:
                rot = best_of(orig_h, orig_w)
                if rot is not None:
                    rx, ry, ri = rot
                    chosen = (ri, ry, rx, orig_h, orig_w)

            if chosen is None:
                raise RectTooLargeError(
                    "矩形 (w=%d, h=%d) 在当前天际线下无法放入 %dx%d 图集"
                    "（允许旋转=%s）：可能是总矩形面积超过图集容量或布局碎片化"
                    % (orig_w, orig_h, W, H, allow_rotate)
                )

            ci, py, px, pw, ph = chosen
            insert_into(ci, pw, ph, py)
            result[k] = (px, py, pw, ph)
            total_area += orig_w * orig_h

        self._placements = result
        self._total_area = total_area
        # 返回浅拷贝列表：调用方修改返回值不会污染实例内部状态。
        return list(result)

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------
    def utilization(self):
        """已放置矩形面积占图集面积的比例（``[0.0, 1.0]`` 的 float）。"""
        if self._placements is None:
            return 0.0
        return self._total_area / (self._w * self._h)

    def overlaps(self):
        """检查最近一次打包的矩形是否两两重叠（扫线 + 活跃集，O(n log n)）。

        边相切（边界接触）不算重叠。未执行过 ``pack`` 时返回 ``False``。
        """
        placements = self._placements
        if placements is None:
            return False

        events = []
        for idx, (x, y, w, h) in enumerate(placements):
            events.append((x, 1, idx))       # 左边界（开始）
            events.append((x + w, 0, idx))   # 右边界（结束）
        # 同一 x 处结束事件(kind=0)先于开始事件(kind=1)，使相切不判重叠。
        events.sort()

        active = {}
        for _x, kind, idx in events:
            if kind == 1:
                _x, y, w, h = placements[idx]
                top = y + h
                for other_y, other_h in active.values():
                    if y < other_y + other_h and other_y < top:
                        return True
                active[idx] = (y, h)
            else:
                active.pop(idx, None)
        return False

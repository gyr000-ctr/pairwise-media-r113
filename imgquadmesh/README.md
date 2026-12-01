# imgquadmesh

## 题面（可直接粘贴）

四边形化（区域生长 + 参数化）。约束：必须把三角网格成对合并为四边形并用并查集维护配对，四边形数等于三角数/2 的向下取整（≤1e-12）且不得出现重复边（可测）；配对的代价矩阵与暴力最优配对差 ≤10%；未配对的三角必须保留并标记（可测）；10 万三角不超过 900 ms；非法三角索引可区分报错。 工作目录为仓库内的 imgquadmesh/。 验收：cd imgquadmesh && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgquadmesh && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖

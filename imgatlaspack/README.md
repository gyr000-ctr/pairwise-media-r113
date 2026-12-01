# imgatlaspack

## 题面（可直接粘贴）

图集打包（天际线算法 + 旋转）。约束：必须用天际线算法放置矩形，放置后矩形两两不重叠（≤1e-12）且全部在图集内（≤1e-12）；允许 90 度旋转且旋转后仍不重叠；利用率与面积下界之差 ≤25%；放置顺序变化时利用率不变（顺序无关，≤1e-9）；1 万矩形不超过 700 ms；非法图集尺寸与非法矩形可区分报错。 工作目录为仓库内的 imgatlaspack/。 验收：cd imgatlaspack && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgatlaspack && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖

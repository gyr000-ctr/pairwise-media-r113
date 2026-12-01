# imgnormalint

## 题面（可直接粘贴）

法线图积分（Poisson 求解 + 多重网格）。约束：必须用多重网格求解 Poisson 方程恢复高度场，与稠密直接求解的高度差 ≤1e-6；恢复高度场的梯度与输入法线逐像素一致（≤1e-6）；常数偏移不影响恢复（可测）；多重网格必须收敛（残差单调下降，可测）；10 万像素不超过 900 ms；非法法线（零向量）与非法层数可区分报错。 工作目录为仓库内的 imgnormalint/。 验收：cd imgnormalint && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgnormalint && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖

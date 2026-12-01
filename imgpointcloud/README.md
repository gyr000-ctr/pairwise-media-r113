# imgpointcloud

## 题面（可直接粘贴）

深度图转点云（反投影 + 体素哈希 + 法线估计）。约束：反投影用针孔模型解析给出（≤1e-9）；体素下采样用哈希网格聚合，每体素输出质心且点数与解析式一致（≤1e-12），点序按（体素键, 原序）确定；必须用邻域协方差估计每点法线并单位化（≤1e-9），平面点云的法线朝向一致（可测）；无效深度（0 或超远）剔除；10 万像素不超过 800 ms；非法焦距与非法体素尺寸可区分报错。 工作目录为仓库内的 imgpointcloud/。 验收：cd imgpointcloud && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgpointcloud && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖

"""imgpointcloud 核心 API（初始未实现，仅标准库）。"""


class PointCloud:
    def __init__(self, fx, fy, cx, cy, voxel):
        """构造"""
        raise NotImplementedError

    def backproject(self, depth):
        """反投影"""
        raise NotImplementedError

    def downsample(self, points):
        """下采样"""
        raise NotImplementedError

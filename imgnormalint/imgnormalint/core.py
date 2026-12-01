"""imgnormalint 核心 API（初始未实现，仅标准库）。"""


class NormalInt:
    def __init__(self, levels):
        """构造"""
        raise NotImplementedError

    def integrate(self, normals):
        """积分"""
        raise NotImplementedError

    def residual(self):
        """残差"""
        raise NotImplementedError

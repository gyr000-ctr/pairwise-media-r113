"""imgatlaspack 核心 API（初始未实现，仅标准库）。"""


class AtlasPack:
    def __init__(self, w, h, rotate):
        """构造"""
        raise NotImplementedError

    def pack(self, rects):
        """打包"""
        raise NotImplementedError

    def utilization(self):
        """利用率"""
        raise NotImplementedError

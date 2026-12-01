"""imgmeshopt 核心 API（初始未实现，仅标准库）。"""


class MeshOpt:
    def __init__(self, verts, tris):
        """构造"""
        raise NotImplementedError

    def simplify(self, target):
        """简化"""
        raise NotImplementedError

    def cost(self):
        """总代价"""
        raise NotImplementedError

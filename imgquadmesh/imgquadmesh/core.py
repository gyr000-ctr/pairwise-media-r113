"""imgquadmesh 核心 API（初始未实现，仅标准库）。"""


class QuadMesh:
    def __init__(self, verts, tris):
        """构造"""
        raise NotImplementedError

    def pair(self):
        """配对"""
        raise NotImplementedError

    def quads(self):
        """四边形"""
        raise NotImplementedError

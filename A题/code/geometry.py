import numpy as np

class Point3D:
    """三维点类"""

    def __init__(self, x, y, z):
        self.x = x
        self.y = y
        self.z = z

    def __str__(self):
        return f"Point=({self.x}, {self.y}, {self.z})"

    def to_array(self):
        return np.array([self.x, self.y, self.z])

    def distance_to(self, other):
        return np.linalg.norm(self.to_array() - other.to_array())

    @staticmethod
    def from_array(arr):
        return Point3D(arr[0], arr[1], arr[2])


class Direction:
    """方向类"""

    def __init__(self, x, y, z):
        """通过三个分量构造方向向量"""
        norm = np.sqrt(x**2 + y**2 + z**2)
        if norm == 0:
            self.x = 0
            self.y = 0
            self.z = 0
        else:
            self.x = x / norm
            self.y = y / norm
            self.z = z / norm

    @classmethod
    def from_array(cls, vector):
        """通过向量构造方向向量"""
        norm = np.linalg.norm(vector)
        if norm == 0:
            return cls(0, 0, 0)
        return cls(vector[0] / norm, vector[1] / norm, vector[2] / norm)
    
    def to_array(self):
        return np.array([self.x, self.y, self.z])

    def __repr__(self):
        return f"Direction(x={self.x:.3f}, y={self.y:.3f}, z={self.z:.3f})"
    def to_angle(self):
        return np.arctan2(self.y, self.x)
import numpy as np
import trimesh
import pyvista as pv
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from typing import List
from missile import Point3D

TARGET_POS = np.array([0, 200, 0])  # 目标位置
TARGET_RADIUS = 7  # 目标半径
TARGET_HEIGHT = 10  # 目标高度
SAMPLE_POINTS = 200  #采样点数量

class Target:
    """目标类（用 trimesh 优化采样）"""

    def __init__(
        self,
        position: Point3D = Point3D(0, 200, 0),
        radius: float = 10,
        height: float = 7,
        num_points: int = 100
    ):
        self.position = position
        self.radius = radius
        self.height = height
        self.num_points = num_points
        self.sample_points = self.generate_sample_points()

    def generate_sample_points(self) -> List[Point3D]:
        """用 trimesh 生成表面采样点"""
        mesh = trimesh.creation.cylinder(
            radius=self.radius,
            height=self.height,
            sections=32
        )
        points, _ = mesh.sample(self.num_points, return_index=True)
        translated_points = points + self.position.to_array()
        point3d_list = [Point3D.from_array(p) for p in translated_points]
        return point3d_list

    def visualize(self):
        """用 pyvista 可视化采样点"""
        points_array = np.array([p.to_array() for p in self.sample_points])
        cloud = pv.PolyData(points_array)
        plotter = pv.Plotter(window_size=[800, 600])
        plotter.add_title(f"Cylinder Surface Sampling ({self.num_points} points)")
        plotter.add_mesh(
            cloud,
            color="red",
            point_size=20,
            render_points_as_spheres=True,
            style="points"
        )
        plotter.show_grid()
        plotter.show()

    def visualize_matplotlib(self):
        """用 matplotlib 可视化采样点和圆柱体"""
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')

        # 绘制圆柱体表面
        z = np.linspace(self.position.z, self.position.z + self.height, 100)
        theta = np.linspace(0, 2 * np.pi, 100)
        theta_grid, z_grid = np.meshgrid(theta, z)
        x_grid = self.position.x + self.radius * np.cos(theta_grid)
        y_grid = self.position.y + self.radius * np.sin(theta_grid)
        ax.plot_surface(x_grid, y_grid, z_grid, alpha=0.2, color='blue')

        # 绘制采样点
        points_array = np.array([p.to_array() for p in self.sample_points])
        ax.scatter(points_array[:, 0], points_array[:, 1], points_array[:, 2], color='red', s=30, label='Sample Points')

        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title(f'Cylinder Surface Sampling ({self.num_points} points)')
        ax.legend()
        plt.tight_layout()
        plt.show()

# 使用示例
if __name__ == "__main__":
    target = Target(
        position=Point3D.from_array(TARGET_POS),
        radius=TARGET_RADIUS,
        height=TARGET_HEIGHT,
        num_points=SAMPLE_POINTS
    )
    # print("前5个采样点:")
    # for i, point in enumerate(target.sample_points[:5]):
    #     print(f"{i+1}. {point}")
    target.visualize()  # 用 pyvista 可视化
    # target.visualize_matplotlib()  # 用 matplotlib 可视化
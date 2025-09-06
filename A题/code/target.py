import numpy as np
import trimesh
import pyvista as pv
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from typing import List

from geometry import Point3D, Direction

SMOKE_EFFECTIVE_RADIUS = 10  # 烟幕有效半径 m
SMOKE_EFFECTIVE_TIME = 20  # 烟幕有效时间 s
TARGET_POS = np.array([0, 200, 0])  # 目标位置
TARGET_RADIUS = 7  # 目标半径
TARGET_HEIGHT = 10  # 目标高度
SAMPLE_POINTS = 200  #采样点数量

class Target:
    """目标类（用 trimesh 优化采样）"""

    def __init__(
        self,
        position: Point3D = Point3D(0, 200, 0),
        radius: float = 7,
        height: float = 10,
        num_points: int = 100
    ):
        self.position = position
        self.radius = radius
        self.height = height
        self.num_points = num_points
        self.sample_points = self.generate_sample_points()

    def generate_sample_points(self, seed: int = 4) -> List[Point3D]:
        """用 trimesh 生成表面采样点"""
        np.random.seed(seed)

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

    def is_obscured(self, missile_pos: Point3D, smoke_grenades, time_points):
        """判断目标是否被烟幕遮蔽"""
        obscured_times = []

        for t_idx, t in enumerate(time_points):
            missile_pos_t = missile_pos[t_idx]
            all_points_obscured = True

            for point in self.sample_points:
                point_obscured = False
                # print(point)
                # 检查从导弹到目标点的连线是否经过任何烟幕
                for smoke in smoke_grenades:
                    # print(f"{t:.1f}",smoke.smoke_centers[t_idx],missile_pos_t)
                    if t - smoke.detonation_time <= SMOKE_EFFECTIVE_TIME and t - smoke.detonation_time >= 0 and smoke.smoke_centers[t_idx] is not None:
                        # 计算烟幕中心到连线的距离
                        smoke_center = smoke.smoke_centers[t_idx].to_array()
                        missile_pos_arr = missile_pos_t.to_array()
                        point_arr = point.to_array()

                        # 计算点到直线的距离
                        line_vec = point_arr - missile_pos_arr
                        line_len = np.linalg.norm(line_vec)
                        line_dir = line_vec / line_len

                        # 烟幕中心到直线的向量
                        smoke_to_line = smoke_center - missile_pos_arr

                        # 投影长度
                        projection = np.dot(smoke_to_line, line_dir)

                        # 最近点
                        if projection < 0:
                            closest_point = missile_pos_arr
                        elif projection > line_len:
                            closest_point = point_arr
                        else:
                            closest_point = missile_pos_arr + projection * line_dir

                        # 距离
                        distance = np.linalg.norm(smoke_center - closest_point)
                        # print(f"{t:.1f}", t_idx, smoke.id, distance)
                        if distance <= SMOKE_EFFECTIVE_RADIUS:
                            point_obscured = True
                            break
                        # print(f"{t:.1f}", point_obscured)

                if not point_obscured:
                    all_points_obscured = False
                    break
            # print(f"{t:.2f}", all_points_obscured)
            obscured_times.append(all_points_obscured)

        # print("gun",smoke_grenades[0].smoke_centers[int(91)],self.sample_points[1],missile_pos[int(91)])
        return obscured_times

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
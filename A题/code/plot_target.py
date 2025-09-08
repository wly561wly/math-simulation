import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from model import Target, Point3D

def generate_cylinder_circle_samples(center, radius, height, num_points):
    """
    在圆柱体上下圆面圆周上均匀采样点。

    Args:
        center (tuple): 圆柱底部中心坐标 (x, y, z)。
        radius (float): 圆柱半径。
        height (float): 圆柱高度。
        num_points (int): 每个圆面采样点数。

    Returns:
        samples (list): 采样点列表，每个元素为 (x, y, z)。
    """
    samples = []
    angles = np.linspace(0, 2 * np.pi, num_points, endpoint=False)
    # 底面
    for theta in angles:
        x = center[0] + radius * np.cos(theta)
        y = center[1] + radius * np.sin(theta)
        z = center[2]
        samples.append((x, y, z))
    # 顶面
    for theta in angles:
        x = center[0] + radius * np.cos(theta)
        y = center[1] + radius * np.sin(theta)
        z = center[2] + height
        samples.append((x, y, z))
    return samples

def plot_cylinder_with_samples(center, radius, height, sample_points, colors=None):
    """
    绘制圆柱体及采样点（圆周均匀分布）。

    Args:
        center (tuple): 圆柱底部中心坐标 (x, y, z)。
        radius (float): 圆柱半径。
        height (float): 圆柱高度。
        sample_points (list): 采样点列表，每个元素为 (x, y, z)。
        colors (list, optional): 每个采样点的颜色列表，默认为 None，全部使用红色。

    Returns:
        None
    """
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # 绘制圆柱体
    z = np.linspace(0, height, 100)
    theta = np.linspace(0, 2*np.pi, 100)
    theta_grid, z_grid = np.meshgrid(theta, z)
    x_grid = center[0] + radius * np.cos(theta_grid)
    y_grid = center[1] + radius * np.sin(theta_grid)
    ax.plot_surface(x_grid, y_grid, z_grid + center[2], alpha=0.3, color='blue')
    
    # 圆柱顶部和底部
    x_circle = center[0] + radius * np.cos(theta)
    y_circle = center[1] + radius * np.sin(theta)
    ax.plot(x_circle, y_circle, np.full_like(x_circle, center[2]), color='blue')
    ax.plot(x_circle, y_circle, np.full_like(x_circle, center[2] + height), color='blue')
    
    # 绘制采样点
    for i, (x, y, z) in enumerate(sample_points):
        ax.scatter(x, y, z, color='red', s=50, label='Sample Points' if i == 0 else "")
    
    # 设置图形属性
    ax.set_xlabel('X Axis')
    ax.set_ylabel('Y Axis')
    ax.set_zlabel('Z Axis')
    ax.set_title('3D Cylinder with Circle Samples')
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(handles, labels)
    plt.tight_layout()
    plt.show()

def main():
    # 创建目标圆柱体
    target = Target(position=Point3D(0, 200, 0), radius=7, height=10)
    # 均匀采样数量
    num_points = 32  # 可根据需要调整
    # 生成上下圆面圆周均匀采样点
    sample_points = generate_cylinder_circle_samples(
        center=(target.position.x, target.position.y, target.position.z),
        radius=target.radius,
        height=target.height,
        num_points=num_points
    )
    # 绘制
    plot_cylinder_with_samples(
        center=(target.position.x, target.position.y, target.position.z),
        radius=target.radius,
        height=target.height,
        sample_points=sample_points,
        colors=['red'] * len(sample_points)
    )

if __name__ == "__main__":
    main()
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from missile import Target, Point3D

def plot_cylinder_with_samples(center, radius, height, sample_points, colors=None):
    """
    绘制圆柱体及采样点
    
    参数:
        center: 圆柱底部中心坐标 (x,y,z)
        radius: 圆柱半径
        height: 圆柱高度
        sample_points: 采样点列表 [(x1,y1,z1), (x2,y2,z2), ...]
        colors: 可选，每个采样点的颜色列表
    """
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    # 绘制圆柱体
    z = np.linspace(0, height, 100)
    theta = np.linspace(0, 2*np.pi, 100)
    theta_grid, z_grid = np.meshgrid(theta, z)
    
    x_grid = center[0] + radius * np.cos(theta_grid)
    y_grid = center[1] + radius * np.sin(theta_grid)
    
    # 圆柱侧面
    ax.plot_surface(x_grid, y_grid, z_grid + center[2], alpha=0.3, color='blue')
    
    # 圆柱顶部和底部
    theta = np.linspace(0, 2*np.pi, 100)
    x_circle = center[0] + radius * np.cos(theta)
    y_circle = center[1] + radius * np.sin(theta)
    
    # 底部
    ax.plot(x_circle, y_circle, np.full_like(x_circle, center[2]), color='blue')
    # 顶部
    ax.plot(x_circle, y_circle, np.full_like(x_circle, center[2] + height), color='blue')
    
    # 绘制采样点（全部使用红色）
    for i, (x, y, z) in enumerate(sample_points):
        ax.scatter(x, y, z, color='red', s=50, label='Sample Points' if i == 0 else "")
    
    # 设置图形属性
    ax.set_xlabel('X Axis')
    ax.set_ylabel('Y Axis')
    ax.set_zlabel('Z Axis')
    ax.set_title('3D Cylinder with Sample Points')
    
    # 显示图例(只显示前5个采样点避免图例过多)
    handles, labels = ax.get_legend_handles_labels()
    if len(handles) > 5:
        handles = handles[:5]
        labels = labels[:5] + [f'... {len(sample_points)-5} more samples']
    ax.legend(handles, labels)
    
    plt.tight_layout()
    plt.show()

# # 示例使用
# if __name__ == "__main__":
#     # 圆柱参数
#     center = (0, 200, 0)  # 底部中心坐标
#     radius = 10          # 半径
#     height = 7          # 高度
    
#     # 生成随机采样点(实际使用时替换为您自己的采样点)
#     np.random.seed(42)
#     sample_points = []
#     for _ in range(20):
#         theta = np.random.uniform(0, 2*np.pi)
#         r = np.random.uniform(0, radius)
#         z = np.random.uniform(0, height)
#         x = center[0] + r * np.cos(theta)
#         y = center[1] + r * np.sin(theta)
#         sample_points.append((x, y, z + center[2]))
    
#     # 为采样点分配不同颜色
#     colors = plt.cm.rainbow(np.linspace(0, 1, len(sample_points)))
    
#     # 调用绘图函数
#     plot_cylinder_with_samples(center, radius, height, sample_points, colors)

def main():
    # 创建目标圆柱体
    target = Target(position=Point3D(0, 200, 0), radius=7, height=10)
    
    # 获取采样点
    sample_points = target.sample_points
    
    # 将Point3D对象转换为坐标数组
    points_array = [point.to_array() for point in sample_points]
    
    # 绘制圆柱体和采样点
    plot_cylinder_with_samples(
        center=(target.position.x, target.position.y, target.position.z),
        radius=target.radius,
        height=target.height,
        sample_points=points_array,
        colors=['red'] * len(points_array)
    )

if __name__ == "__main__":
    main()
import numpy as np
import pyvista as pv
from pyvista import examples

# 定义位置数据
TARGET_POS = np.array([0, 200, 0])  # 真目标位置
DECOY_POS = np.array([0, 0, 0])     # 假目标位置

# 导弹初始位置
MISSILE_POSITIONS = {
    "M1": np.array([20000, 0, 2000]),
    "M2": np.array([19000, 600, 2100]),
    "M3": np.array([18000, -600, 1900])
}

# 无人机初始位置
UAV_POSITIONS = {
    "FY1": np.array([17800, 0, 1800]),
    "FY2": np.array([12000, 1400, 1400]),
    "FY3": np.array([6000, -3000, 700]),
    "FY4": np.array([11000, 2000, 1800]),
    "FY5": np.array([13000, -2000, 1300])
}

# 创建绘图对象
plotter = pv.Plotter()

# 添加真目标（圆柱体）
target_radius = 7
target_height = 10
target_cylinder = pv.Cylinder(center=(TARGET_POS[0], TARGET_POS[1], TARGET_POS[2] + target_height/2), 
                              direction=(0, 0, 1), 
                              radius=target_radius, 
                              height=target_height)
plotter.add_mesh(target_cylinder, color="red", opacity=0.7, label="Real Target")

# 添加假目标（球体）
decoy_sphere = pv.Sphere(radius=5, center=DECOY_POS)
plotter.add_mesh(decoy_sphere, color="yellow", opacity=0.7, label="Decoy Target")

# 添加导弹位置
missile_colors = ["cyan", "magenta", "green"]
for i, (name, pos) in enumerate(MISSILE_POSITIONS.items()):
    missile_sphere = pv.Sphere(radius=100, center=pos)
    plotter.add_mesh(missile_sphere, color=missile_colors[i], opacity=0.8, label=f"Missile {name}")
    
    # 添加导弹到假目标的连线（表示导弹飞行方向）
    line = pv.Line(pos, DECOY_POS)
    plotter.add_mesh(line, color=missile_colors[i], line_width=2)

# 添加无人机位置
uav_colors = ["blue", "orange", "purple", "brown", "pink"]
for i, (name, pos) in enumerate(UAV_POSITIONS.items()):
    uav_sphere = pv.Sphere(radius=100, center=pos)
    plotter.add_mesh(uav_sphere, color=uav_colors[i], opacity=0.8, label=f"UAV {name}")

# 添加细线坐标轴
axis_length = 25000  # 坐标轴长度

# X轴 (红色)
x_axis = pv.Line((0, 0, 0), (axis_length, 0, 0))
plotter.add_mesh(x_axis, color="red", line_width=2, label="X-axis")

# Y轴 (绿色)
y_axis = pv.Line((0, 0, 0), (0, axis_length, 0))
plotter.add_mesh(y_axis, color="green", line_width=2, label="Y-axis")

# Z轴 (蓝色)
z_axis = pv.Line((0, 0, 0), (0, 0, axis_length))
plotter.add_mesh(z_axis, color="blue", line_width=2, label="Z-axis")

# 添加坐标轴标签
plotter.add_point_labels([(axis_length, 0, 0)], ["X"], font_size=20, text_color="red")
plotter.add_point_labels([(0, axis_length, 0)], ["Y"], font_size=20, text_color="green")
plotter.add_point_labels([(0, 0, axis_length)], ["Z"], font_size=20, text_color="blue")

# 设置相机位置以获得更好的视角
plotter.camera_position = [(40000, 40000, 40000), (0, 0, 0), (0, 0, 1)]

# 添加图例
plotter.add_legend()

# 添加标题
plotter.add_title("Missile, UAV and Target Positions", font_size=18)

# 显示图形
plotter.show()

# 创建一个更近距离的视图，专注于目标区域
plotter_close = pv.Plotter()

# 添加真目标和假目标
plotter_close.add_mesh(target_cylinder, color="red", opacity=0.7, label="Real Target")
plotter_close.add_mesh(decoy_sphere, color="yellow", opacity=0.7, label="Decoy Target")

# 添加细线坐标轴（近距离视图）
close_axis_length = 500  # 近距离视图的坐标轴长度

# X轴 (红色)
x_axis_close = pv.Line((0, 0, 0), (close_axis_length, 0, 0))
plotter_close.add_mesh(x_axis_close, color="red", line_width=2, label="X-axis")

# Y轴 (绿色)
y_axis_close = pv.Line((0, 0, 0), (0, close_axis_length, 0))
plotter_close.add_mesh(y_axis_close, color="green", line_width=2, label="Y-axis")

# Z轴 (蓝色)
z_axis_close = pv.Line((0, 0, 0), (0, 0, close_axis_length))
plotter_close.add_mesh(z_axis_close, color="blue", line_width=2, label="Z-axis")

# 添加坐标轴标签（近距离视图）
plotter_close.add_point_labels([(close_axis_length, 0, 0)], ["X"], font_size=20, text_color="red")
plotter_close.add_point_labels([(0, close_axis_length, 0)], ["Y"], font_size=20, text_color="green")
plotter_close.add_point_labels([(0, 0, close_axis_length)], ["Z"], font_size=20, text_color="blue")

# 设置近距离视图的相机位置
plotter_close.camera_position = [(500, 500, 500), (0, 100, 0), (0, 0, 1)]

# 添加图例
plotter_close.add_legend()
plotter_close.add_title("Close-up View of Target Area", font_size=18)

# 显示近距离视图
plotter_close.show()
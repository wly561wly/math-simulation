import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.optimize import minimize
import time
from typing import List
import copy

# 定义常量
GRAVITY = 9.8  # 重力加速度 m/s^2
SMOKE_SINK_SPEED = 3  # 烟幕下沉速度 m/s
SMOKE_EFFECTIVE_RADIUS = 10  # 烟幕有效半径 m
SMOKE_EFFECTIVE_TIME = 20  # 烟幕有效时间 s
MISSILE_SPEED = 300  # 导弹速度 m/s

MAX_UAV_SPEED = 140  # 无人机最大速度 m/s
MIN_UAV_SPEED = 70  # 无人机最小速度 m/s

TARGET_POS = np.array([0, 200, 0])  # 目标位置
TARGET_RADIUS = 7  # 目标半径
TARGET_HEIGHT = 10  # 目标高度

FY1_INIT_POS = np.array([17800, 0, 1800])
FY2_INIT_POS = np.array([12000, 1400, 1400])
FY3_INIT_POS = np.array([6000, -3000, 700])
FY4_INIT_POS = np.array([11000, 2000, 1800])
FY5_INIT_POS = np.array([13000, -2000, 1300])

M1_INIT_POS = np.array([20000, 0, 2000])
M2_INIT_POS = np.array([19000, 600, 2100])
M3_INIT_POS = np.array([18000, -600, 1900])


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


class Missile:
    """导弹类"""

    def __init__(self, name, position):
        self.name = name
        self.position = position
        self.speed = MISSILE_SPEED
        self.direction = Direction.from_array(np.array([0, 0, 0]) - position.to_array())  # 指向原点(假目标)
        self.trajectory = []  # 存储导弹轨迹

    def position_at_time(self, t, start_time=0):
        """计算导弹在时间t的位置"""
        # 匀速直线运动
        distance_traveled = self.speed * (t - start_time)
        new_pos = self.position.to_array() + self.direction.to_array() * distance_traveled
        return Point3D.from_array(new_pos)

    def simulate_trajectory(self, time_points, start_time=0):
        """模拟导弹轨迹"""
        self.trajectory = [self.position_at_time(t, start_time) for t in time_points]
        return self.trajectory

class SmokeGrenade:
    """烟幕弹类"""

    def __init__(self, id: int):
        self.id = id
        self.init_speed = float(0)
        self.init_direction = Direction(0, 0, 0)  # 投放时的方向，由无人机设置
        self.drop_time = float(-1)  # 投放时间，由无人机设置
        self.detonation_time = float(-1) # 起爆时间，由无人机设置
        self.drop_position = Point3D(1e6, 1e6, 1e6)
        self.detonation_position = Point3D(1e6, 1e6, 1e6)
        self.smoke_centers = []  # 存储烟幕中心随时间变化的位置，每个时间点对应一个烟幕弹位置

    # 更新起爆位置
    def update_detonation_position(self):
        detonation_x = self.drop_position.x + self.init_speed * self.init_direction.x * (self.detonation_time - self.drop_time)
        detonation_y = self.drop_position.y + self.init_speed * self.init_direction.y * (self.detonation_time - self.drop_time)
        detonation_z = self.drop_position.z - 0.5 * GRAVITY * (self.detonation_time - self.drop_time) ** 2
        if detonation_z < 0:
            detonation_z = 0
        self.detonation_position = Point3D(detonation_x, detonation_y, detonation_z)
        return self.detonation_position

    # 给定时间t，返回烟幕中心位置
    def get_smoke_center(self, t):
        # 烟幕弹尚未投放
        if t < self.drop_time:
            return None

        # 烟幕弹尚未引爆
        if t < self.detonation_time:
            fall_time = t - self.drop_time # 下落时间
            # 自由落体运动
            z = self.drop_position.z - 0.5 * GRAVITY * fall_time ** 2
            if z <= 0:
                z = 0
            # 平抛运动
            x = self.drop_position.x + self.init_speed * self.init_direction.x * fall_time 
            y = self.drop_position.y + self.init_speed * self.init_direction.y * fall_time
            return Point3D(x, y, z)

        # 烟幕已引爆并下沉
        else:
            smoke_duration = t - self.detonation_time # 烟幕存在时间
            # 烟幕有效期内
            if smoke_duration <= SMOKE_EFFECTIVE_TIME:
                fall_during_detonation = 0.5 * GRAVITY * (self.detonation_time - self.drop_time) ** 2
                if fall_during_detonation <= 0:
                    z = 0
                else:
                    z = self.drop_position.z - fall_during_detonation - SMOKE_SINK_SPEED * smoke_duration
                return Point3D(self.detonation_position.x, self.detonation_position.y, z)
            # 烟幕已失效
            else:
                return None

    def simulate_smoke(self, time_points):
        """返回烟幕中心的列表"""
        self.smoke_centers = []
        for t in time_points:
            self.smoke_centers.append(self.get_smoke_center(t))
        return self.smoke_centers

    def is_effective_at_time(self, t):
        """判断烟幕在时间t是否有效"""
        return t - self.detonation_time <= SMOKE_EFFECTIVE_TIME


class UAV:
    """无人机类"""

    def __init__(self, name: str, position: Point3D, speed: float, direction: Direction, smoke_grenades: List[SmokeGrenade]):
        self.name = name
        self.position = position
        assert MIN_UAV_SPEED <= speed <= MAX_UAV_SPEED, "invalid velocity"
        self.speed = speed
        self.direction = direction
        self.last_drop_time = -float('inf')  # 上次投弹时间
        self.smoke_grenades = smoke_grenades  # 挂载的烟幕弹

    def drop_smoke_grenade(self, drop_time: float, detonation_time: float):
        """投放烟幕弹"""
        if drop_time - self.last_drop_time < 1:
            raise ValueError("投弹间隔必须至少1秒")

        if not self.smoke_grenades:
            raise ValueError("没有可用的烟幕弹")
        
        if detonation_time < drop_time:
            raise ValueError("起爆时间必须大于投放时间")

        smoke = self.smoke_grenades.pop(0)
        smoke.init_speed = self.speed
        smoke.init_direction = copy.deepcopy(self.direction)
        smoke.drop_time = drop_time
        smoke.detonation_time = detonation_time
        smoke.drop_position = Point3D.from_array(self.position.to_array() + drop_time * self.speed * self.direction.to_array())

        self.last_drop_time = drop_time  # 更新上次投弹时间
        smoke.update_detonation_position()  # 计算起爆位置

        return smoke


class Target:
    """目标类"""

    def __init__(self, position: Point3D=Point3D(0,200,0), radius=10, height=7):
        self.position = position
        self.radius = radius
        self.height = height
        self.sample_points = self.generate_sample_points()

    def generate_sample_points(self, num_points=100):
        """棋盘式表面采样"""
        points = []
        
        # 计算棋盘格的行列数（取平方根近似）
        grid_size = int(np.sqrt(num_points))
        
        # 侧面采样 - 棋盘格分布
        for i in range(grid_size):
            z = self.position.z + self.height * i / (grid_size - 1)
            for j in range(grid_size):
                angle = 2 * np.pi * j / grid_size
                x = self.position.x + self.radius * np.cos(angle)
                y = self.position.y + self.radius * np.sin(angle)
                points.append(Point3D(x, y, z))
        
        # 顶部采样 - 棋盘格分布
        for i in range(grid_size):
            r = self.radius * i / (grid_size - 1)
            for j in range(grid_size):
                angle = 2 * np.pi * j / grid_size
                x = self.position.x + r * np.cos(angle)
                y = self.position.y + r * np.sin(angle)
                points.append(Point3D(x, y, self.position.z + self.height))
        
        # 底部采样 - 同顶部
        for i in range(grid_size):
            r = self.radius * i / (grid_size - 1)
            for j in range(grid_size):
                angle = 2 * np.pi * j / grid_size
                x = self.position.x + r * np.cos(angle)
                y = self.position.y + r * np.sin(angle)
                points.append(Point3D(x, y, self.position.z))
        
        return points[:num_points]  # 确保返回点数不超过num_points

    def is_obscured(self, missile_pos: Point3D, smoke_grenades, time_points):
        """判断目标是否被烟幕遮蔽"""
        obscured_times = []

        for t_idx, t in enumerate(time_points):
            missile_pos_t = missile_pos[t_idx]
            all_points_obscured = True

            for point in self.sample_points:
                point_obscured = False
                print(point)
                # 检查从导弹到目标点的连线是否经过任何烟幕
                for smoke in smoke_grenades:
                    print(f"{t:.1f}",smoke.smoke_centers[t_idx],missile_pos_t)
                    if smoke.is_effective_at_time(t) and smoke.smoke_centers[t_idx] is not None:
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
                        print(f"{t:.1f}", t_idx, smoke.id, distance)
                        if distance <= SMOKE_EFFECTIVE_RADIUS:
                            point_obscured = True
                            break
                        print(f"{t:.1f}", point_obscured)

                if not point_obscured:
                    all_points_obscured = False
                    break

            obscured_times.append(all_points_obscured)

        # print("gun",smoke_grenades[0].smoke_centers[int(91)],self.sample_points[1],missile_pos[int(91)])
        return obscured_times


class Simulation:
    """模拟类"""

    def __init__(self):
        self.missiles = []
        self.uavs = []
        self.smoke_grenades = []
        self.uav_directions = []
        self.target = Target()
        self.time_points = []
        self.num_smokes_per_uav = 1
        self.num_uavs = 1

    def initialize(self):
        """初始化模拟环境"""
        # 创建导弹
        self.missiles = [
            Missile("M1", Point3D(20000, 0, 2000))
            # Missile("M2", Point3D(19000, 600, 2100)),
            # Missile("M3", Point3D(18000, -600, 1900))
        ]

        # 预创建烟幕弹
        num_smokes = self.num_smokes_per_uav * self.num_uavs
        self.smoke_grenades = [SmokeGrenade(i) for i in range(num_smokes)]

        # 创建无人机
        self.uav_directions = [
            Direction.from_array(np.array([-FY1_INIT_POS[0], -FY1_INIT_POS[1], 0])),
        ]

        self.uavs = [
            UAV("FY1", Point3D.from_array(FY1_INIT_POS), 120, self.uav_directions[0], self.smoke_grenades[0:1]),
            # UAV("FY2", Point3D(12000, 1400, 1400)),
            # UAV("FY3", Point3D(6000, -3000, 700)),
            # UAV("FY4", Point3D(11000, 2000, 1800)),
            # UAV("FY5", Point3D(13000, -2000, 1300))
        ]

        # 创建真目标
        self.target = Target(Point3D.from_array(TARGET_POS), TARGET_RADIUS, TARGET_HEIGHT)

    def set_time_points(self, start_time, end_time, step=0.1):
        """设置时间点"""
        self.time_points = np.arange(start_time, end_time, step)

    def run_simulation(self, drop_times, detonation_times):
        """运行模拟"""
        if len(drop_times) != len(detonation_times) or len(drop_times) != len(self.uavs) * self.num_smokes_per_uav:
            raise ValueError("投弹时间和起爆时间数量不匹配")

        # 清空之前的烟幕弹
        # self.smoke_grenades = []

        # 投放烟幕弹
        smoke_idx = 0
        for uav in self.uavs:
            for i in range(self.num_smokes_per_uav):
                try:
                    smoke = uav.drop_smoke_grenade(drop_times[smoke_idx], detonation_times[smoke_idx])
                    smoke_idx += 1
                except ValueError as e:
                    print(f"投放烟幕弹失败: {e}")
                    return None

        # 模拟导弹轨迹
        missile_trajectories = []
        for missile in self.missiles:
            trajectory = missile.simulate_trajectory(self.time_points)
            missile_trajectories.append(trajectory)
        
        for missile in self.missiles:
            for pos in missile.trajectory:
                print(pos)

        # 模拟烟幕
        for smoke in self.smoke_grenades:
            smoke.simulate_smoke(self.time_points)

        for index, time_point in enumerate(self.time_points):
            print(time_point)
            print(smoke.smoke_centers[int(index)])

        # 评估遮蔽效果
        results = []
        for i, missile in enumerate(self.missiles):
            obscured = self.target.is_obscured(missile_trajectories[i], self.smoke_grenades, self.time_points)
            results.append(obscured)

        return results

    def evaluate_solution(self, solution):
        """评估一个解的效果"""
        # 解的前半部分是投弹时间，后半部分是起爆时间
        n = len(solution) // 2
        drop_times = solution[:n]
        detonation_times = solution[n:]

        results = self.run_simulation(drop_times, detonation_times)
        if results is None:
            return float('inf')

        # 计算总的有效遮蔽时间
        total_obscured_time = 0
        for obscured in results:
            # 计算每个导弹被遮蔽的时间比例
            obscured_count = sum(obscured)
            total_obscured_time += obscured_count * (self.time_points[1] - self.time_points[0])

        # 我们希望最大化遮蔽时间，所以返回负值用于最小化
        return -total_obscured_time

    # def find_optimal_strategy(self, initial_guess, bounds):
    #     """寻找最优策略"""
    #     result = minimize(self.evaluate_solution, initial_guess, bounds=bounds, method='L-BFGS-B')
    #     return result

    # def visualize(self, missile_idx=0):
    #     """可视化模拟结果"""
    #     fig = plt.figure(figsize=(12, 10))
    #     ax = fig.add_subplot(111, projection='3d')

    #     # 绘制导弹轨迹
    #     missile_trajectory = self.missiles[missile_idx].trajectory
    #     xs = [p.x for p in missile_trajectory]
    #     ys = [p.y for p in missile_trajectory]
    #     zs = [p.z for p in missile_trajectory]
    #     ax.plot(xs, ys, zs, 'r-', label='Missile Trajectory')

    #     # 绘制烟幕
    #     for smoke in self.smoke_grenades:
    #         xs = [p.x if p else np.nan for p in smoke.smoke_centers]
    #         ys = [p.y if p else np.nan for p in smoke.smoke_centers]
    #         zs = [p.z if p else np.nan for p in smoke.smoke_centers]
    #         ax.plot(xs, ys, zs, 'b--', alpha=0.5, label='Smoke Center' if smoke.id == 0 else "")

    #     # 绘制目标
    #     target_points = self.target.sample_points
    #     xs = [p.x for p in target_points]
    #     ys = [p.y for p in target_points]
    #     zs = [p.z for p in target_points]
    #     ax.scatter(xs, ys, zs, c='g', marker='o', label='Target Points')

    #     ax.set_xlabel('X')
    #     ax.set_ylabel('Y')
    #     ax.set_zlabel('Z')
    #     ax.legend()

    #     plt.title(f'Simulation for {self.missiles[missile_idx].name}')
    #     plt.show()


# 使用示例
if __name__ == "__main__":
    # 创建模拟
    sim = Simulation()
    sim.initialize()

    # 设置时间点（从0到100秒，步长0.1秒）
    sim.set_time_points(0, 26, 0.1)

    # 定义一个简单的策略（所有无人机在10秒和11秒投弹，立即起爆）
    drop_times = [
        1.5
    ]
    detonation_times = [
        5.1
    ]

    # 运行模拟
    results = sim.run_simulation(drop_times, detonation_times)

    if results:
        for i, missile in enumerate(sim.missiles):
            obscured_count = sum(results[i])
            total_time = len(results[i])
            print(f"{missile.name}: 遮蔽时间比例 {obscured_count / total_time:.2%}")

    # 可视化第一个导弹的模拟结果
    # sim.visualize(0)

    # 寻找最优策略（需要较长时间）
    # initial_guess = [10] * 20  # 10个投弹时间和10个起爆时间
    # bounds = [(0, 100)] * 20  # 所有时间在0到100秒之间
    # result = sim.find_optimal_strategy(initial_guess, bounds)
    # print("最优策略:", result.x)
    # print("最优值:", -result.fun)
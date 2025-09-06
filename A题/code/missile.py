import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from scipy.optimize import minimize
import time
from typing import List
import copy

from geometry import Point3D, Direction
from target import Target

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
            return None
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
                z = self.drop_position.z - fall_during_detonation - SMOKE_SINK_SPEED * smoke_duration
                if z < 0:
                    z = 0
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

    # def is_effective_at_time(self, t):
    #     """判断烟幕在时间t是否有效"""
    #     if t < self.detonation_time:
    #         return False
    #     print(f"{t:.2f} after drop")
    #     return t - self.detonation_time <= SMOKE_EFFECTIVE_TIME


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


# class Target:
#     """目标类"""

#     def __init__(self, position: Point3D=Point3D(0,200,0), radius=10, height=7):
#         self.position = position
#         self.radius = radius
#         self.height = height
#         self.sample_points = self.generate_sample_points()

#     def generate_sample_points(self, num_points=100):
#         """棋盘式表面采样"""
#         points = []
        
#         # 计算棋盘格的行列数（取平方根近似）
#         grid_size = int(np.sqrt(num_points))
        
#         # 侧面采样 - 棋盘格分布
#         for i in range(grid_size):
#             z = self.position.z + self.height * i / (grid_size - 1)
#             for j in range(grid_size):
#                 angle = 2 * np.pi * j / grid_size
#                 x = self.position.x + self.radius * np.cos(angle)
#                 y = self.position.y + self.radius * np.sin(angle)
#                 points.append(Point3D(x, y, z))
        
#         # 顶部采样 - 棋盘格分布
#         for i in range(grid_size):
#             r = self.radius * i / (grid_size - 1)
#             for j in range(grid_size):
#                 angle = 2 * np.pi * j / grid_size
#                 x = self.position.x + r * np.cos(angle)
#                 y = self.position.y + r * np.sin(angle)
#                 points.append(Point3D(x, y, self.position.z + self.height))
        
#         # 底部采样 - 同顶部
#         for i in range(grid_size):
#             r = self.radius * i / (grid_size - 1)
#             for j in range(grid_size):
#                 angle = 2 * np.pi * j / grid_size
#                 x = self.position.x + r * np.cos(angle)
#                 y = self.position.y + r * np.sin(angle)
#                 points.append(Point3D(x, y, self.position.z))
        
#         return points[:num_points]  # 确保返回点数不超过num_points

#     def is_obscured(self, missile_pos: Point3D, smoke_grenades, time_points):
#         """判断目标是否被烟幕遮蔽"""
#         obscured_times = []

#         for t_idx, t in enumerate(time_points):
#             missile_pos_t = missile_pos[t_idx]
#             all_points_obscured = True

#             for point in self.sample_points:
#                 point_obscured = False
#                 print(point)
#                 # 检查从导弹到目标点的连线是否经过任何烟幕
#                 for smoke in smoke_grenades:
#                     print(f"{t:.1f}",smoke.smoke_centers[t_idx],missile_pos_t)
#                     if smoke.is_effective_at_time(t) and smoke.smoke_centers[t_idx] is not None:
#                         # 计算烟幕中心到连线的距离
#                         smoke_center = smoke.smoke_centers[t_idx].to_array()
#                         missile_pos_arr = missile_pos_t.to_array()
#                         point_arr = point.to_array()

#                         # 计算点到直线的距离
#                         line_vec = point_arr - missile_pos_arr
#                         line_len = np.linalg.norm(line_vec)
#                         line_dir = line_vec / line_len

#                         # 烟幕中心到直线的向量
#                         smoke_to_line = smoke_center - missile_pos_arr

#                         # 投影长度
#                         projection = np.dot(smoke_to_line, line_dir)

#                         # 最近点
#                         if projection < 0:
#                             closest_point = missile_pos_arr
#                         elif projection > line_len:
#                             closest_point = point_arr
#                         else:
#                             closest_point = missile_pos_arr + projection * line_dir

#                         # 距离
#                         distance = np.linalg.norm(smoke_center - closest_point)
#                         print(f"{t:.1f}", t_idx, smoke.id, distance)
#                         if distance <= SMOKE_EFFECTIVE_RADIUS:
#                             point_obscured = True
#                             break
#                         print(f"{t:.1f}", point_obscured)

#                 if not point_obscured:
#                     all_points_obscured = False
#                     break

#             obscured_times.append(all_points_obscured)

#         # print("gun",smoke_grenades[0].smoke_centers[int(91)],self.sample_points[1],missile_pos[int(91)])
#         return obscured_times


class Simulation:
    """模拟类"""

    def __init__(self):
        self.missiles = []
        self.uavs = []
        self.target = Target()
        self.time_points = []
        self.num_smokes_per_uav_config = {} # 配置每个无人机投放的烟幕弹数量
        self.total_smoke_grenades_available = [] # 初始可用的所有烟幕弹实例

    def initialize(self, uav_configs: List[dict], missile_configs: List[dict], target_config: dict = None):
        """
        初始化模拟环境
        uav_configs: [{"name": "FY1", "initial_pos": FY1_INIT_POS, "speed": 100, "direction_angle_deg": 90, "num_smokes": 1}]
        missile_configs: [{"name": "M1", "initial_pos": M1_INIT_POS}]
        target_config: {"position": TARGET_POS, "radius": TARGET_RADIUS, "height": TARGET_HEIGHT}
        """
        # 创建目标
        if target_config:
            self.target = Target(
                Point3D.from_array(target_config["position"]),
                target_config["radius"],
                target_config["height"]
            )
        else:
            self.target = Target(Point3D.from_array(TARGET_POS), TARGET_RADIUS, TARGET_HEIGHT)


        # 创建导弹
        self.missiles = []
        for m_config in missile_configs:
            self.missiles.append(Missile(m_config["name"], Point3D.from_array(m_config["initial_pos"])))

        # 预创建所有烟幕弹实例，并分配给无人机
        self.total_smoke_grenades_available = []
        self.uavs = []
        smoke_id_counter = 0
        for uav_config in uav_configs:
            num_smokes = uav_config.get("num_smokes", 0)
            uav_smokes = [SmokeGrenade(smoke_id_counter + i) for i in range(num_smokes)]
            self.total_smoke_grenades_available.extend(uav_smokes)
            
            # UAV方向可以是一个角度（deg）或者一个Direction对象
            if "direction_angle_deg" in uav_config:
                angle_rad = np.deg2rad(uav_config["direction_angle_deg"])
                direction_vec = np.array([np.cos(angle_rad), np.sin(angle_rad), 0])
                uav_direction = Direction.from_array(direction_vec)
            elif "direction_vec" in uav_config:
                uav_direction = uav_config["direction_vec"]
            else:
                uav_direction = Direction(0,0,0) # 默认方向

            uav = UAV(
                uav_config["name"],
                Point3D.from_array(uav_config["initial_pos"]),
                uav_config["speed"],
                uav_direction,
                uav_smokes # 将预创建的烟幕弹分配给无人机
            )
            self.uavs.append(uav)
            self.num_smokes_per_uav_config[uav.name] = num_smokes


    def set_time_points(self, start_time, end_time, step=0.1):
        """设置时间点"""
        self.time_points = np.arange(start_time, end_time, step)

    def run_simulation(self, all_drop_times: List[float], all_detonation_times: List[float]):
        """
        运行模拟
        all_drop_times: 所有烟幕弹的投放时间列表
        all_detonation_times: 所有烟幕弹的起爆时间列表
        """
        total_expected_smokes = sum(self.num_smokes_per_uav_config.values())
        if len(all_drop_times) != total_expected_smokes or len(all_detonation_times) != total_expected_smokes:
            print(f"Error: Expected {total_expected_smokes} smoke grenade parameters, got {len(all_drop_times)} drop times and {len(all_detonation_times)} detonation times.")
            return None, None

        # 重置无人机和烟幕弹状态，以便重复运行模拟
        for uav in self.uavs:
            uav.last_drop_time = -float('inf')
            # 重新分配烟幕弹，确保每次模拟都是干净的状态
            uav.available_smoke_grenades = [s for s in self.total_smoke_grenades_available if s.id < sum(self.num_smokes_per_uav_config[u.name] for u in self.uavs if u.name <= uav.name) and s.id >= sum(self.num_smokes_per_uav_config[u.name] for u in self.uavs if u.name < uav.name)]
            uav.dropped_smoke_grenades = [] # 清空已投放的

        current_smoke_idx = 0
        dropped_smoke_grenades_in_sim = [] # 本次模拟中实际投放的烟幕弹

        for uav in self.uavs:
            num_smokes_for_this_uav = self.num_smokes_per_uav_config.get(uav.name, 0)
            for i in range(num_smokes_for_this_uav):
                drop_time = all_drop_times[current_smoke_idx]
                detonation_time = all_detonation_times[current_smoke_idx]
                try:
                    # 更新无人机的速度和方向（如果它们是优化参数的话，需要在调用前设置）
                    # For Q2, UAV speed and direction are part of the optimization solution
                    # For Q3, Q4, Q5, UAV speed and direction might be fixed or come from other parts of the solution
                    
                    smoke = uav.drop_smoke_grenade(drop_time, detonation_time)
                    dropped_smoke_grenades_in_sim.append(smoke)
                    current_smoke_idx += 1
                except ValueError as e:
                    print(f"投放烟幕弹失败 for {uav.name}: {e}. drop_time={drop_time}, detonation_time={detonation_time}")
                    return None, None
        
        # 模拟导弹轨迹
        missile_trajectories = []
        for missile in self.missiles:
            trajectory = missile.simulate_trajectory(self.time_points)
            missile_trajectories.append(trajectory)

        # 模拟烟幕
        for smoke in dropped_smoke_grenades_in_sim:
            if smoke.drop_time == -1: # 如果因为某些原因没有被投放
                smoke.smoke_centers = [None] * len(self.time_points)
            else:
                smoke.simulate_smoke(self.time_points)

        # 评估遮蔽效果
        all_missiles_obscured_results = []
        for i, missile in enumerate(self.missiles):
            obscured = self.target.is_obscured(missile_trajectories[i], dropped_smoke_grenades_in_sim, self.time_points)
            all_missiles_obscured_results.append(obscured)

        return all_missiles_obscured_results, dropped_smoke_grenades_in_sim

    def evaluate_solution_q2(self, solution):
        """
        评估一个解的效果，用于问题2：优化FY1的速度、方向、投弹时间和起爆时间。
        solution: [uav_speed, uav_direction_angle_deg, drop_time, detonation_time]
        """
        uav_speed = solution[0]
        uav_direction_angle_deg = solution[1]
        drop_time = solution[2]
        detonation_time = solution[3]

        # 设置无人机FY1的参数
        # 重新初始化模拟，这样每次评估都能使用更新的UAV参数
        # 确保每次迭代都重新创建UAV实例，更新其速度和方向
        uav_configs = [
            {"name": "FY1", "initial_pos": FY1_INIT_POS, "speed": uav_speed, "direction_angle_deg": uav_direction_angle_deg, "num_smokes": 1}
            #{"name": "FY2", "initial_pos": FY2_INIT_POS, "speed": uav_speed, "direction_angle_deg": uav_direction_angle_deg, "num_smokes": 1}
            #{"name": "FY3", "initial_pos": FY3_INIT_POS, "speed": uav_speed, "direction_angle_deg": uav_direction_angle_deg, "num_smokes": 1}
        ]
        missile_configs = [{"name": "M1", "initial_pos": M1_INIT_POS}]
        self.initialize(uav_configs, missile_configs)
        
        # 重新设置烟幕弹的可用列表，确保是新的实例，或者重置状态
        # 因为UAV在initialize里重新创建，其携带的smoke_grenades也是新的实例
        # 并且run_simulation会从uav.available_smoke_grenades中pop
        
        all_drop_times = [drop_time]
        all_detonation_times = [detonation_time]

        results, _ = self.run_simulation(all_drop_times, all_detonation_times)
        if results is None:
            return float('inf') # 返回一个大值表示无效解

        # 计算总的有效遮蔽时间
        total_obscured_time = 0
        for obscured in results: # 只有一个导弹 M1
            obscured_count = sum(obscured)
            total_obscured_time += obscured_count * (self.time_points[1] - self.time_points[0])

        # 我们希望最大化遮蔽时间，所以返回负值用于最小化
        return -total_obscured_time

    def evaluate_solution_q3(self, solution):
        """
        评估一个解的效果，用于问题3：FY1投放3枚烟幕弹，优化投弹时间和起爆时间。
        solution: [speed, direction, drop_time_1, drop_time_2, drop_time_3, detonation_time_1, detonation_time_2, detonation_time_3]
        FY1的速度和方向是固定的
        """
        num_smokes = 3
        uav_speed = solution[0]
        uav_direction_angle_deg = solution[1]
        drop_times = solution[2:num_smokes+2]
        detonation_times = solution[num_smokes+2:]


        uav_configs = [
            {"name": "FY1", "initial_pos": FY1_INIT_POS, "speed": uav_speed, "direction_angle_deg": uav_direction_angle_deg, "num_smokes": num_smokes}
        ]
        missile_configs = [{"name": "M1", "initial_pos": M1_INIT_POS}]
        self.initialize(uav_configs, missile_configs)

        results, _ = self.run_simulation(drop_times, detonation_times)
        if results is None:
            return float('inf')

        total_obscured_time = 0
        for obscured in results: # 只有一个导弹 M1
            obscured_count = sum(obscured)
            total_obscured_time += obscured_count * (self.time_points[1] - self.time_points[0])

        return -total_obscured_time

    def evaluate_solution_q4(self, solution):
        """
        评估一个解的效果，用于问题4：FY1、FY2、FY3各投放1枚烟幕弹，优化投弹时间和起爆时间。
        solution: [speed_fy1, speed_fy2, speed_fy3, 
                   direction_fy1, direction_fy2, direction_fy3,
            drop_time_fy1, drop_time_fy2, drop_time_fy3, det_time_fy1, det_time_fy2, det_time_fy3]
        """
        num_uavs = 3
        num_smokes_per_uav = 1
        all_drop_times = solution[6:num_uavs * num_smokes_per_uav+6]
        all_detonation_times = solution[num_uavs * num_smokes_per_uav+6:]


        uav_configs = [
            {"name": "FY1", "initial_pos": FY1_INIT_POS, "speed": solution[0], "direction_vec": rad2dir(angle2rad(solution[3])), "num_smokes": 1},
            {"name": "FY2", "initial_pos": FY2_INIT_POS, "speed": solution[1], "direction_vec": rad2dir(angle2rad(solution[4])), "num_smokes": 1},
            {"name": "FY3", "initial_pos": FY3_INIT_POS, "speed": solution[2], "direction_vec": rad2dir(angle2rad(solution[5])), "num_smokes": 1},
        ]
        missile_configs = [{"name": "M1", "initial_pos": M1_INIT_POS}]
        self.initialize(uav_configs, missile_configs)

        results, _ = self.run_simulation(all_drop_times, all_detonation_times)
        if results is None:
            return float('inf')

        total_obscured_time = 0
        for obscured in results: # 只有一个导弹 M1
            obscured_count = sum(obscured)
            total_obscured_time += obscured_count * (self.time_points[1] - self.time_points[0])

        return -total_obscured_time

    def evaluate_solution_q5(self, solution_params):
        """
        评估一个解的效果，用于问题5：5架无人机，每架至多投放3枚烟幕弹，干扰3枚导弹。
        solution_params: 包含所有无人机的速度、方向、以及所有烟幕弹的投放和起爆时间
        参数顺序：
        [uav1_speed, uav1_dir_angle, uav2_speed, uav2_dir_angle, ..., uav5_speed, uav5_dir_angle,
         drop_time_u1s1, drop_time_u1s2, drop_time_u1s3, drop_time_u2s1, ..., drop_time_u5s3,
         det_time_u1s1, det_time_u1s2, det_time_u1s3, det_time_u2s1, ..., det_time_u5s3]
        注意：这里假设每个无人机都带了3枚烟幕弹，如果实际投放少于3枚，需要调整逻辑。
        为了简化优化，我们先假设每个UAV都带了3枚烟幕弹，并且这些参数都是要优化的。
        如果某些烟幕弹不投放，可以将其投放时间设置为一个很晚的值（例如sim_end_time + 100）。
        """
        num_uavs = 5
        max_smokes_per_uav = 3
        total_smokes = num_uavs * max_smokes_per_uav

        # 解析无人机参数
        uav_speeds = solution_params[0:num_uavs]
        uav_dir_angles_deg = solution_params[num_uavs : num_uavs * 2]

        # 解析烟幕弹投放时间和起爆时间
        drop_times_start_idx = num_uavs * 2
        all_drop_times = solution_params[drop_times_start_idx : drop_times_start_idx + total_smokes]
        all_detonation_times = solution_params[drop_times_start_idx + total_smokes : drop_times_start_idx + total_smokes * 2]


        # 构建UAV配置列表
        initial_uav_positions = [FY1_INIT_POS, FY2_INIT_POS, FY3_INIT_POS, FY4_INIT_POS, FY5_INIT_POS]

def angle2rad(angle_deg):
    return np.deg2rad(angle_deg)

def rad2dir(r):
    return Direction.from_array(np.array([np.cos(r), np.sin(r), 0]))

def angle2dir(angle_deg):
    return rad2dir(angle2rad(angle_deg))

# 使用示例
if __name__ == "__main__":
    # 创建模拟
    uav_directions = [
        # Direction.from_array(np.array([-FY1_INIT_POS[0], -FY1_INIT_POS[1], 0])),
        rad2dir(0.154513)
    ]
    uav_speeds = [
        # 120,
        139.99
    ]
    sim = Simulsation()
    sim.initialize(
        uav_configs=[
            {
                "name": "FY1",
                "initial_pos": FY1_INIT_POS,
                "speed": 139.99,
                "direction_vec": rad2dir(0.154513).to_array(),
                "num_smokes": 1
            }
        ],
        missile_configs=[
            {"name": "M1", "initial_pos": M1_INIT_POS}
        ]
    )

    # 设置时间点（从0到100秒，步长0.1秒）
    start_time= 0
    end_time = 70
    step = 0.1
    sim.set_time_points(start_time, end_time, step)

    # 定义一个简单的策略（所有无人机在10秒和11秒投弹，立即起爆）
    drop_times = [
        #1.5
        0.0242
    ]
    detonation_times = [
        #5.1
        0.3694
    ]

    # 运行模拟
    results, _ = sim.run_simulation(drop_times, detonation_times)

    if results:
        for i, missile in enumerate(sim.missiles):
            # results[i] 是一个布尔列表，表示每个时刻是否被遮蔽
            obscured_count = sum(results[i])
            total_time = len(results[i])
            print(obscured_count, total_time)
            print(f"{missile.name}: 遮蔽时间比例 {obscured_count / total_time:.2%}")
            print(f"{missile.name}: 遮蔽总时间 {obscured_count * step:.2f} 秒")


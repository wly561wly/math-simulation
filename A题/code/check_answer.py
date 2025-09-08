import numpy as np
from model import Simulation, MIN_UAV_SPEED, MAX_UAV_SPEED, FY1_INIT_POS, FY2_INIT_POS, FY3_INIT_POS, FY4_INIT_POS, FY5_INIT_POS, M1_INIT_POS, M2_INIT_POS, M3_INIT_POS
from geometry import Point3D, Direction

def get_uav_init_pos(uav_id):
    return [FY1_INIT_POS, FY2_INIT_POS, FY3_INIT_POS, FY4_INIT_POS, FY5_INIT_POS][uav_id-1]

def get_missile_init_pos(missile_id):
    return [M1_INIT_POS, M2_INIT_POS, M3_INIT_POS][missile_id-1]

def main():
    print("==== 遮蔽时间计算工具 ====")
    missile_id = int(input("请输入导弹编号 (1-3): "))
    uav_id = int(input("请输入无人机编号 (1-5): "))
    print("请选择输入方式：")
    print("1. 速度、方向、投弹时间、爆炸时间")
    print("2. 速度、方向、投弹点坐标、爆炸点坐标")
    mode = int(input("输入 1 或 2: "))

    if mode == 1:
        speed = float(input("无人机速度 (m/s): "))
        direction_deg = float(input("无人机方向 (度): "))
        drop_time = float(input("投弹时间 (s): "))
        det_time = float(input("爆炸时间 (s): "))

        uav_pos = get_uav_init_pos(uav_id)
        missile_pos = get_missile_init_pos(missile_id)
        sim = Simulation()
        sim.set_time_points(0, 80, step=0.05)
        uav_configs = [{
            "name": f"FY{uav_id}",
            "initial_pos": uav_pos,
            "speed": speed,
            "direction_angle_deg": direction_deg,
            "num_smokes": 1
        }]
        missile_configs = [{
            "name": f"M{missile_id}",
            "initial_pos": missile_pos
        }]
        sim.initialize(uav_configs, missile_configs)
        results, _ = sim.run_simulation([drop_time], [det_time])
    elif mode == 2:
        speed = float(input("无人机速度 (m/s): "))
        direction_deg = float(input("无人机方向 (度): "))
        drop_xyz = list(map(float, input("投弹点坐标 (x\ty\tz，制表符或空格分隔): ").replace('\t', ' ').split()))
        det_xyz = list(map(float, input("爆炸点坐标 (x\ty\tz，制表符或空格分隔): ").replace('\t', ' ').split()))

        uav_pos = get_uav_init_pos(uav_id)
        missile_pos = get_missile_init_pos(missile_id)
        sim = Simulation()
        sim.set_time_points(0, 80, step=0.05)
        uav_configs = [{
            "name": f"FY{uav_id}",
            "initial_pos": uav_pos,
            "speed": speed,
            "direction_angle_deg": direction_deg,
            "num_smokes": 1
        }]
        missile_configs = [{
            "name": f"M{missile_id}",
            "initial_pos": missile_pos
        }]
        # 计算无人机方向单位向量
        theta = np.deg2rad(direction_deg)
        direction_vec = np.array([np.cos(theta), np.sin(theta), 0])
        uav_pos_arr = np.array(uav_pos)
        drop_xyz_arr = np.array(drop_xyz)
        # 投弹时间 = 投弹点与初始点的投影距离 / 速度
        drop_time = np.dot(drop_xyz_arr - uav_pos_arr, direction_vec) / speed

        # 平抛运动：爆炸时间 = 投弹时间 + 空中飞行时间
        g = 9.8
        dz = det_xyz[2] - drop_xyz[2]
        dx = det_xyz[0] - drop_xyz[0]
        dy = det_xyz[1] - drop_xyz[1]
        dxy = np.sqrt(dx**2 + dy**2)
        # 水平速度
        vxy = speed
        # 水平飞行时间
        if vxy == 0:
            t_fly = 0
        else:
            t_fly = dxy / vxy
        # 理论上应考虑z方向的自由落体，但如果z变化很小可忽略
        det_time = drop_time + t_fly

        sim.initialize(uav_configs, missile_configs)
        results, smokes = sim.run_simulation([drop_time], [det_time])
        if smokes:
            smokes[0].drop_position = Point3D(*drop_xyz)
            smokes[0].detonation_position = Point3D(*det_xyz)
            smokes[0].simulate_smoke(sim.time_points)
            missile_traj = sim.missiles[0].simulate_trajectory(sim.time_points)
            results = [sim.target.is_obscured(missile_traj, smokes, sim.time_points)]
    elif mode == 3:
        line = input("请按顺序输入：方向 速度 编号 投放x 投放y 投放z 起爆x 起爆y 起爆z（用Tab或空格分隔）\n")
        vals = list(map(float, line.replace('\t', ' ').split()))
        if len(vals) != 9:
            print("输入数据数量不对！")
            return
        direction_deg, speed, missile_id = vals[0], vals[1], int(vals[2])
        drop_xyz = vals[3:6]
        det_xyz = vals[6:9]
        # 你可以在这里指定无人机编号，或默认1
        uav_id = 1
        uav_pos = get_uav_init_pos(uav_id)
        missile_pos = get_missile_init_pos(missile_id)
        sim = Simulation()
        sim.set_time_points(0, 80, step=0.05)
        uav_configs = [{
            "name": f"FY{uav_id}",
            "initial_pos": uav_pos,
            "speed": speed,
            "direction_angle_deg": direction_deg,
            "num_smokes": 1
        }]
        missile_configs = [{
            "name": f"M{missile_id}",
            "initial_pos": missile_pos
        }]
        # 计算无人机方向单位向量
        theta = np.deg2rad(direction_deg)
        direction_vec = np.array([np.cos(theta), np.sin(theta), 0])
        uav_pos_arr = np.array(uav_pos)
        drop_xyz_arr = np.array(drop_xyz)
        drop_time = np.dot(drop_xyz_arr - uav_pos_arr, direction_vec) / speed
        # 平抛运动：爆炸时间 = 投弹时间 + 空中飞行时间
        dx = det_xyz[0] - drop_xyz[0]
        dy = det_xyz[1] - drop_xyz[1]
        dxy = np.sqrt(dx**2 + dy**2)
        vxy = speed
        t_fly = dxy / vxy if vxy != 0 else 0
        det_time = drop_time + t_fly
        sim.initialize(uav_configs, missile_configs)
        results, smokes = sim.run_simulation([drop_time], [det_time])
        if smokes:
            smokes[0].drop_position = Point3D(*drop_xyz)
            smokes[0].detonation_position = Point3D(*det_xyz)
            smokes[0].simulate_smoke(sim.time_points)
            missile_traj = sim.missiles[0].simulate_trajectory(sim.time_points)
            results = [sim.target.is_obscured(missile_traj, smokes, sim.time_points)]

    if results and results[0]:
        time_points = sim.time_points
        obscured = results[0]
        dt = time_points[1] - time_points[0]
        total_time = sum(obscured) * dt
        print(f"\n遮蔽总时间: {total_time:.2f} 秒")
        # 输出遮蔽时间段
        print("遮蔽时间段:")
        in_block = False
        start = None
        for i, flag in enumerate(obscured):
            if flag and not in_block:
                in_block = True
                start = time_points[i]
            if not flag and in_block:
                in_block = False
                end = time_points[i-1]
                print(f"{start:.2f} ~ {end:.2f} 秒")
        if in_block:
            print(f"{start:.2f} ~ {time_points[-1]:.2f} 秒")
    else:
        print("未能计算遮蔽时间，参数可能有误。")

if __name__ == "__main__":
    main()
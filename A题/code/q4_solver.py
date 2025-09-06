import numpy as np
from scipy.optimize import differential_evolution
from missile import Simulation, FY1_INIT_POS, FY2_INIT_POS, FY3_INIT_POS, M1_INIT_POS, MIN_UAV_SPEED, MAX_UAV_SPEED

def solve_q4():
    sim = Simulation()
    sim.set_time_points(0, 80, step=0.1)

    num_uavs = 3
    # 变量顺序：[speed_fy1, speed_fy2, speed_fy3, direction_fy1, direction_fy2, direction_fy3, drop_time_fy1, drop_time_fy2, drop_time_fy3, det_time_fy1, det_time_fy2, det_time_fy3]
    bounds_q4 = [
        (MIN_UAV_SPEED, MAX_UAV_SPEED),  # FY1速度
        (MIN_UAV_SPEED, MAX_UAV_SPEED),  # FY2速度
        (MIN_UAV_SPEED, MAX_UAV_SPEED),  # FY3速度
        (150, 210),  # FY1方向（角度）
        (180, 360),  # FY2方向（角度）
        (0, 180),  # FY3方向（角度）
        (0, 14),  # FY1投弹时间
        (0, 60),  # FY2投弹时间
        (0, 60),  # FY3投弹时间
        (0, 14),  # FY1起爆时间
        (0, 80),  # FY2起爆时间
        (0, 80),  # FY3起爆时间
    ]

    def obj_func_q4(x):
        # 解的解析
        speeds = x[:num_uavs]
        directions = x[num_uavs:num_uavs * 2]
        drop_times = x[num_uavs * 2:num_uavs * 3]
        det_times = x[num_uavs * 3:]

        # 投弹时间递增且间隔合理
        if not (drop_times[0] < drop_times[1] < drop_times[2]):
            return 1e6
        if drop_times[1] - drop_times[0] < 1 or drop_times[2] - drop_times[1] < 1:
            return 1e6
        if any([det_times[i] < drop_times[i] for i in range(num_uavs)]):
            return 1e6

        # 评估解
        solution = list(speeds) + list(directions) + list(drop_times) + list(det_times)
        result = sim.evaluate_solution_q4(solution)

        # 确保返回值是标量
        if not isinstance(result, (int, float)):
            raise ValueError("目标函数返回值必须是标量")
        return result

    result_q4 = differential_evolution(
        obj_func_q4, bounds_q4,
        strategy='best1bin',
        maxiter=100,
        popsize=30,
        disp=True,
        polish=True,
        seed=42,
        init='latinhypercube'
    )

    print("问题4最优解:", result_q4.x)
    print("问题4最优遮蔽时间(秒):", -result_q4.fun)

if __name__ == '__main__':
    solve_q4()


# differential_evolution step 100: f(x)= -7.0
# Polishing solution with 'L-BFGS-B'
# 问题4最优解: [9.09227651e+01 7.25178977e+01 9.65771216e+01 
# 1.78187876e+02 3.08726131e+02 8.65903387e+01
# 9.53280970e-02 2.00079021e+01 2.81203730e+01 2.95891830e+00 5.19127829e+01 3.16904169e+01]
# 问题4最优遮蔽时间(秒): 7.0

# FY 2
# 最优解: [139.42190727 309.43555027   8.70563559  12.71943348]
# 最优遮蔽时间(秒): 3.98

# 最优解: [135.28508844 301.61725262   7.14012639  11.84073993]
# 最优遮蔽时间(秒): 3.98

# 最优解: [124.69132828 303.99498834   8.67015512  13.23201924]
# 最优遮蔽时间(秒): 3.95

# 138.289547 306.538942   8.003788 12.310118           4.05
# 134.114075 304.759192   7.953418 12.404078           4.03
# 138.637503 307.132192   8.104528 12.372758           4.03
# 136.549767 305.747942   7.953418 12.341438           4.02
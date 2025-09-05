
import numpy as np
from scipy.optimize import differential_evolution
from missile import Simulation, MIN_UAV_SPEED, MAX_UAV_SPEED
import pandas as pd
import matplotlib.pyplot as plt
import os
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']

if __name__ == '__main__':
    # 创建仿真对象
    sim = Simulation()
    # 设置仿真时间区间
    sim.set_time_points(0, 80, step=0.015)

    # 定义优化变量边界：[uav_speed, uav_direction_angle_deg, drop_time, detonation_time]
    bounds = [
        (MIN_UAV_SPEED, MAX_UAV_SPEED),   # 无人机速度
        (0, 360),                         # 无人机方向角度
        (0, 60),                          # 投弹时间
        (0, 80),                          # 起爆时间
    ]

    # 约束：起爆时间 >= 投弹时间
    def constraint_fun(x):
        return x[3] - x[2]



    # 记录每一代的统计数据
    history = {
        'generation': [],
        'best_fitness': [],
        'mean_fitness': [],
        'best_params': [],
        'mean_params': [],
    }

    # 包装目标函数，便于收集每一代数据
    def make_callback(history):
        def callback(xk, convergence=None):
            # xk: 当前最优个体
            gen = len(history['generation'])
            # 由于scipy没有直接暴露种群，这里只能在主循环外部统计
            # 但我们可以在每次目标函数调用时收集
            # 这里只能记录最优个体
            history['generation'].append(gen)
            best_val = sim.evaluate_solution_q2(xk)
            history['best_fitness'].append(-best_val)
            history['best_params'].append(xk.copy())
        return callback

    # 用于收集每一代的平均fitness和参数
    # 由于scipy的differential_evolution没有直接暴露种群，只能通过monotonic callback和目标函数日志间接收集
    # 这里我们用一个全局变量暂存每一代的所有fitness
    current_gen_fitness = []
    current_gen_params = []
    last_gen = [0]

    def obj_func(x):
        if x[3] < x[2]:
            val = 1e6
        else:
            val = sim.evaluate_solution_q2(x)
        # 记录本次评估
        current_gen_fitness.append(-val)
        current_gen_params.append(x.copy())
        print(f"评估: speed={x[0]:.2f}, angle={x[1]:.2f}, drop={x[2]:.2f}, det={x[3]:.2f} -> {-val:.2f}")
        return val

    # 自定义回调函数，统计每一代的平均fitness和参数
    def my_callback(xk, convergence=None):
        gen = len(history['generation'])
        # 统计本代平均
        if current_gen_fitness:
            mean_fit = np.mean(current_gen_fitness)
            mean_param = np.mean(current_gen_params, axis=0)
        else:
            mean_fit = np.nan
            mean_param = [np.nan]*4
        history['generation'].append(gen)
        history['best_fitness'].append(-sim.evaluate_solution_q2(xk))
        history['mean_fitness'].append(mean_fit)
        history['best_params'].append(xk.copy())
        history['mean_params'].append(mean_param)
        # 清空本代数据
        current_gen_fitness.clear()
        current_gen_params.clear()

    # 使用差分进化进行全局优化，提升参数
    result = differential_evolution(
        obj_func, bounds,
        strategy='best1bin',
        maxiter=100,
        popsize=30,
        disp=True,
        polish=True,
        seed=85,
        init='latinhypercube',
        callback=my_callback
    )


    print("最优解:", result.x)
    print("最优遮蔽时间(秒):", -result.fun)

    # 保存优化过程数据到Excel
    save_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../data'))
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, 'q2_plot_data.xlsx')
    df = pd.DataFrame({
        'generation': history['generation'],
        'best_fitness': history['best_fitness'],
        'mean_fitness': history['mean_fitness'],
        'best_speed': [p[0] for p in history['best_params']],
        'best_angle': [p[1] for p in history['best_params']],
        'best_drop_time': [p[2] for p in history['best_params']],
        'best_det_time': [p[3] for p in history['best_params']],
        'mean_speed': [p[0] for p in history['mean_params']],
        'mean_angle': [p[1] for p in history['mean_params']],
        'mean_drop_time': [p[2] for p in history['mean_params']],
        'mean_det_time': [p[3] for p in history['mean_params']],
    })
    df.to_excel(save_path, index=False)
    print(f"过程数据已保存到: {save_path}")

    # 绘制收敛曲线
    plt.figure(figsize=(8,5))
    plt.plot(df['generation'], df['best_fitness'], label='Best遮蔽时间')
    plt.plot(df['generation'], df['mean_fitness'], label='Mean遮蔽时间', linestyle='--')
    plt.xlabel('迭代代数')
    plt.ylabel('遮蔽时间 (秒)')
    plt.title('遮蔽时间收敛曲线')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, 'q2_convergence.png'))
    print(f"收敛曲线已保存到: {os.path.join(save_dir, 'q2_convergence.png')}")

    # 其他参数-遮蔽时间关系图
    fig, axs = plt.subplots(2,2, figsize=(10,8))
    axs[0,0].plot(df['generation'], df['best_speed'], label='Best Speed')
    axs[0,0].set_ylabel('无人机速度')
    axs[0,1].plot(df['generation'], df['best_angle'], label='Best Angle')
    axs[0,1].set_ylabel('无人机角度')
    axs[1,0].plot(df['generation'], df['best_drop_time'], label='Best Drop Time')
    axs[1,0].set_ylabel('投弹时间')
    axs[1,1].plot(df['generation'], df['best_det_time'], label='Best Det Time')
    axs[1,1].set_ylabel('起爆时间')
    for ax in axs.flat:
        ax.set_xlabel('迭代代数')
        ax.grid(True)
    plt.suptitle('最优参数随迭代变化')
    plt.tight_layout(rect=[0,0,1,0.96])
    plt.savefig(os.path.join(save_dir, 'q2_params_vs_gen.png'))
    print(f"参数变化图已保存到: {os.path.join(save_dir, 'q2_params_vs_gen.png')}")


# 评估: speed=75.83, angle=177.42, drop=0.21, det=2.91 -> -4.50
# 评估: speed=75.83, angle=177.42, drop=0.21, det=2.91 -> -4.50
# 评估: speed=75.83, angle=177.42, drop=0.21, det=2.91 -> -4.50
# 评估: speed=75.83, angle=177.42, drop=0.21, det=2.91 -> -4.50
# 评估: speed=75.83, angle=177.42, drop=0.21, det=2.91 -> -4.50
# 最优解: [ 75.83378207 177.41898472   0.21312806   2.90523179]
# 最优遮蔽时间(秒): 4.5

# 评估: speed=75.91, angle=4.82, drop=1.10, det=1.34 -> -4.60
# 评估: speed=75.91, angle=4.82, drop=1.10, det=1.34 -> -4.60
# 评估: speed=75.91, angle=4.82, drop=1.10, det=1.34 -> -4.60
# 评估: speed=75.91, angle=4.82, drop=1.10, det=1.34 -> -4.50
# 评估: speed=75.91, angle=4.82, drop=1.10, det=1.34 -> -4.60
# 最优解: [75.91428314  4.81577402  1.09551996  1.34400487]
# 最优遮蔽时间(秒): 4.6000000000000005

# 评估: speed=85.83, angle=4.40, drop=1.49, det=1.51 -> -4.60
# 评估: speed=85.83, angle=4.40, drop=1.49, det=1.51 -> -4.60
# 评估: speed=85.83, angle=4.40, drop=1.49, det=1.51 -> -4.60
# 评估: speed=85.83, angle=4.40, drop=1.49, det=1.51 -> -4.60
# 评估: speed=85.83, angle=4.40, drop=1.49, det=1.51 -> -4.60
# 最优解: [85.83140036  4.40066896  1.48543349  1.50512012]
# 最优遮蔽时间(秒): 4.6000000000000005

# 评估: speed=72.80, angle=5.15, drop=0.69, det=1.36 -> -4.51
# 评估: speed=72.80, angle=5.15, drop=0.69, det=1.36 -> -4.54
# 评估: speed=72.80, angle=5.15, drop=0.69, det=1.36 -> -4.51
# 评估: speed=72.80, angle=5.15, drop=0.69, det=1.36 -> -4.53
# 最优解: [72.80339103  5.14652526  0.68819893  1.36354559]
# 最优遮蔽时间(秒): 4.56

# 评估: speed=70.71, angle=5.80, drop=0.72, det=1.47 -> 4.53
# 评估: speed=70.71, angle=5.80, drop=0.72, det=1.47 -> 4.54
# 评估: speed=70.71, angle=5.80, drop=0.72, det=1.47 -> 4.53
# 评估: speed=70.71, angle=5.80, drop=0.72, det=1.47 -> 4.53
# 评估: speed=70.71, angle=5.80, drop=0.72, det=1.47 -> 4.53
# 最优解: [70.70819194  5.80097799  0.71726947  1.4680685 ]
# 最优遮蔽时间(秒): 4.545
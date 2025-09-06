
import numpy as np
from scipy.optimize import differential_evolution
from missile import Simulation, MIN_UAV_SPEED, MAX_UAV_SPEED
import pandas as pd
import matplotlib.pyplot as plt
import os
import matplotlib
from joblib import Parallel, delayed
from tqdm import tqdm
import itertools
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']

def evolution():
    # 创建仿真对象
    sim = Simulation()
    # 设置仿真时间区间
    sim.set_time_points(0, 80, step=0.01)

    # 定义优化变量边界：[uav_speed, uav_direction_angle_deg, drop_time, detonation_time]
    bounds = [
        (MIN_UAV_SPEED, MAX_UAV_SPEED),  # 无人机速度
        (145, 0),  # 无人机方向角度
        (5, 30),  # 投弹时间
        (15, 35),  # 起爆时间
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
        if val < -4.45:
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
            mean_param = [np.nan] * 4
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
        mutation=0.8,  # 增大变异因子
        recombination=0.5,
        maxiter=100,
        popsize=30,
        disp=True,
        polish=True,
        seed=41,
        init='latinhypercube',
        callback=my_callback
    )

    print("最优解:", result.x)
    print("最优遮蔽时间(秒):", -result.fun)

def search_parallel(best_solution, sim, search_range=None, step_size=None):
    """
    在最优解附近进行并行的网格搜索，保存最优的10组解，并为下一次搜索提供智能建议。
    """
    if search_range is None:
        search_range = [
    (-2.297654, 2.489126),
    (-1.001380, 1.223909),
    (-0.112118, 0.137033),
    (-0.112494, 0.118803),
]
    if step_size is None:
        step_size = [0.347956, 0.19775, 0.025185, 0.03132]

    dim = len(best_solution)
    assert len(search_range) == dim and len(step_size) == dim, "维度不匹配"

    # --- 修改点 1: 生成所有待评估的网格点 ---
    # 生成每个维度的点
    grids = [
        np.arange(
            max(best_solution[i] + search_range[i][0], MIN_UAV_SPEED if i == 0 else -np.inf),
            min(best_solution[i] + search_range[i][1], MAX_UAV_SPEED if i == 0 else np.inf) + step_size[i],
            step_size[i]
        )
        for i in range(dim)
    ]
                       
    # 使用 itertools.product 高效生成所有组合
    all_solutions_to_check = list(itertools.product(*grids))
    
    # 过滤掉不满足约束的解
    valid_solutions = [sol for sol in all_solutions_to_check if sol[3] >= sol[2] and sol[2] >= 0 and sol[3] >= 0]
    
    total_iterations = len(valid_solutions)
    print(f"网格搜索总点数 (满足约束): {total_iterations}")

    # --- 修改点 2: 定义一个可以被并行调用的 "工作函数" ---
    def evaluate_point(solution):
        """评估单个点，返回 fitness 和 solution"""
        # 在子进程中重新初始化 Simulation 对象
        local_sim = Simulation()
        local_sim.set_time_points(0, 80, step=0.01)

        speed, angle, drop, det = solution
        if not (MIN_UAV_SPEED <= speed <= MAX_UAV_SPEED):
            return None  # 跳过非法解
        fitness = local_sim.evaluate_solution_q2(list(solution))
        return (fitness, list(solution))

    # --- 修改点 3: 使用 joblib.Parallel 并行执行所有评估 ---
    # n_jobs=-1 表示使用所有可用的 CPU 核心
    # backend="loky" 是 joblib 默认的健壮后端
    print(f"开始并行计算，使用 {os.cpu_count()} 个CPU核心...")
    
    # 使用 delayed 将函数和其参数包装起来，以便并行执行
    tasks = (delayed(evaluate_point)(sol) for sol in valid_solutions)
    
    # 使用 tqdm 包装 Parallel 调用以显示进度条
    results = Parallel(n_jobs=-1, backend="loky")(tqdm(tasks, total=total_iterations))
    
    # --- 后续处理与之前相同，但现在是基于并行计算的结果 ---
    
    print("\n" + "="*50)
    print("并行网格搜索完成！")

    if not results:
        print("警告: 未找到任何有效的解。")
        return
        
    # 从所有结果中找到 fitness 最小的10个
    results.sort(key=lambda x: x[0])
    top_solutions = results[:10]

    # 打印并保存 Top 10 结果
    print(f"\n最优的 {len(top_solutions)} 组解:")
    columns = ['speed', 'angle', 'drop_time', 'det_time']
    df_top = pd.DataFrame([s[1] for s in top_solutions], columns=columns)
    df_top['obscured_time'] = [-s[0] for s in top_solutions]
    print(df_top.to_string(index=False))

    save_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../data'))
    os.makedirs(save_dir, exist_ok=True)
    excel_path = os.path.join(save_dir, 'q4_FY2_parallel_search_top10_results.xlsx')
    df_top.to_excel(excel_path, index=False)
    print(f"\nTop {len(top_solutions)} 结果已保存到: {excel_path}")

    # 根据 Top 10 解，给出下一次搜索的建议
    if len(top_solutions) < 2:
        print("\n找到的解太少，无法生成下一次搜索建议。")
        return
        
    top_params_np = np.array([s[1] for s in top_solutions])
    new_center = np.mean(top_params_np, axis=0)
    q25 = np.percentile(top_params_np, 25, axis=0)
    q75 = np.percentile(top_params_np, 75, axis=0)
    iqr = q75 - q25
    new_range_min_abs = q25 - 0.5 * iqr
    new_range_max_abs = q75 + 0.5 * iqr
    new_relative_range = [(min_abs - center, max_abs - center) 
                          for min_abs, max_abs, center in zip(new_range_min_abs, new_range_max_abs, new_center)]
    std_dev = np.std(top_params_np, axis=0)
    new_step_size = std_dev / 5.0
    new_step_size[new_step_size < 1e-4] = 1e-4

    print("\n" + "="*50)
    print("下一次精细化搜索建议:")
    print("="*50)
    print(f"新的搜索中心 (best_solution):")
    print(f"[{', '.join([f'{x:.6f}' for x in new_center])}]")
    print("\n新的搜索范围 (search_range):")
    print("[")
    for r in new_relative_range:
        print(f"    ({r[0]:.6f}, {r[1]:.6f}),")
    print("]")
    print("\n新的步长 (step_size):")
    print(f"[{', '.join([f'{x:.6f}' for x in new_step_size])}]")
    print("="*50)

if __name__ == '__main__':

    evolution()

    # best_solution = [136.411729, 305.760572, 7.989981, 12.359972]
    # sim = Simulation()
    # sim.set_time_points(0, 67, step=0.01)
    #
    # # 网格搜索
    # search_parallel(best_solution, sim)

    # # 保存优化过程数据到Excel
    # save_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../data'))
    # os.makedirs(save_dir, exist_ok=True)
    # save_path = os.path.join(save_dir, 'q2_plot_data.xlsx')
    # df = pd.DataFrame({
    #     'generation': history['generation'],
    #     'best_fitness': history['best_fitness'],
    #     'mean_fitness': history['mean_fitness'],
    #     'best_speed': [p[0] for p in history['best_params']],
    #     'best_angle': [p[1] for p in history['best_params']],
    #     'best_drop_time': [p[2] for p in history['best_params']],
    #     'best_det_time': [p[3] for p in history['best_params']],
    #     'mean_speed': [p[0] for p in history['mean_params']],
    #     'mean_angle': [p[1] for p in history['mean_params']],
    #     'mean_drop_time': [p[2] for p in history['mean_params']],
    #     'mean_det_time': [p[3] for p in history['mean_params']],
    # })
    # df.to_excel(save_path, index=False)
    # print(f"过程数据已保存到: {save_path}")
    #
    # # 绘制收敛曲线
    # plt.figure(figsize=(8,5))
    # plt.plot(df['generation'], df['best_fitness'], label='Best遮蔽时间')
    # plt.plot(df['generation'], df['mean_fitness'], label='Mean遮蔽时间', linestyle='--')
    # plt.xlabel('迭代代数')
    # plt.ylabel('遮蔽时间 (秒)')
    # plt.title('遮蔽时间收敛曲线')
    # plt.legend()
    # plt.grid(True)
    # plt.tight_layout()
    # plt.savefig(os.path.join(save_dir, 'q2_convergence.png'))
    # print(f"收敛曲线已保存到: {os.path.join(save_dir, 'q2_convergence.png')}")
    #
    # # 其他参数-遮蔽时间关系图
    # fig, axs = plt.subplots(2,2, figsize=(10,8))
    # axs[0,0].plot(df['generation'], df['best_speed'], label='Best Speed')
    # axs[0,0].set_ylabel('无人机速度')
    # axs[0,1].plot(df['generation'], df['best_angle'], label='Best Angle')
    # axs[0,1].set_ylabel('无人机角度')
    # axs[1,0].plot(df['generation'], df['best_drop_time'], label='Best Drop Time')
    # axs[1,0].set_ylabel('投弹时间')
    # axs[1,1].plot(df['generation'], df['best_det_time'], label='Best Det Time')
    # axs[1,1].set_ylabel('起爆时间')
    # for ax in axs.flat:
    #     ax.set_xlabel('迭代代数')
    #     ax.grid(True)
    # plt.suptitle('最优参数随迭代变化')
    # plt.tight_layout(rect=[0,0,1,0.96])
    # plt.savefig(os.path.join(save_dir, 'q2_params_vs_gen.png'))
    # print(f"参数变化图已保存到: {os.path.join(save_dir, 'q2_params_vs_gen.png')}")

# FY 1
# 120.133844 5.899797   0.385646  0.906826           4.57
# 123.133844 5.999797   0.235646  0.906826           4.57
# 105.133844 6.899797   0.085646  0.906826           4.56

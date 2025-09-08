
import numpy as np
from scipy.optimize import differential_evolution
from model import Simulation, MIN_UAV_SPEED, MAX_UAV_SPEED
import pandas as pd
import matplotlib.pyplot as plt
import os
import matplotlib
from joblib import Parallel, delayed
from tqdm import tqdm
import itertools
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']

def evolution():
    """
    使用差分进化算法优化无人机投弹参数以最大化遮蔽时间。

    优化变量包括：
        - 无人机速度
        - 无人机方向角度
        - 投弹时间
        - 起爆时间

    步骤说明：
        1. 设置优化变量边界和约束（起爆时间 >= 投弹时间）。
        2. 定义目标函数（遮蔽时间的相反数，便于最小化）。
        3. 记录每一代的最优和平均适应度及参数。
        4. 调用 scipy.optimize.differential_evolution 进行全局优化。
        5. 输出最优解及其遮蔽时间。

    Returns:
        None
    """
    sim = Simulation()
    sim.set_time_points(0, 80, step=0.01)

    # 定义优化变量边界：[uav_speed, uav_direction_angle_deg, drop_time, detonation_time]
    bounds = [
        (MIN_UAV_SPEED, MAX_UAV_SPEED),  # 无人机速度
        (0, 360),  # 无人机方向角度
        (0, 10),  # 投弹时间
        (0, 14),  # 起爆时间
    ]

    def constraint_fun(x):
        return x[3] - x[2]

    # 记录每一代的统计数
    history = {
        'generation': [],
        'best_fitness': [],
        'mean_fitness': [],
        'best_params': [],
        'mean_params': [],
    }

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
    
    current_gen_fitness = []
    current_gen_params = []
    last_gen = [0]

    def obj_func(x):
        if x[3] < x[2]:
            val = 1e6
        else:
            val = sim.evaluate_solution_q2(x)
        current_gen_fitness.append(-val)
        current_gen_params.append(x.copy())
        return val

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

        current_gen_fitness.clear()
        current_gen_params.clear()

    result = differential_evolution(
        obj_func, bounds,
        strategy='best1bin',
        mutation=0.8,  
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
    在最优解附近进行并行网格搜索，寻找更优的无人机投弹参数组合。

    Args:
        best_solution (list[float]): 当前最优解参数 [速度, 角度, 投弹时间, 起爆时间]。
        sim (Simulation): 仿真对象，用于评估解的优劣。
        search_range (list[tuple], optional): 每个参数的相对搜索范围 (min_delta, max_delta)，默认为预设值。
        step_size (list[float], optional): 每个参数的搜索步长，默认为预设值。

    步骤说明：
        1. 以最优解为中心，生成参数网格。
        2. 并行评估所有满足约束的参数组合。
        3. 输出并保存遮蔽时间最优的前10组参数。
        4. 根据最优解分布，智能建议下一轮搜索的中心、范围和步长。

    Returns:
        None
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

    grids = [
        np.arange(
            max(best_solution[i] + search_range[i][0], MIN_UAV_SPEED if i == 0 else -np.inf),
            min(best_solution[i] + search_range[i][1], MAX_UAV_SPEED if i == 0 else np.inf) + step_size[i],
            step_size[i]
        )
        for i in range(dim)
    ]
                       
    all_solutions_to_check = list(itertools.product(*grids))
    
    valid_solutions = [sol for sol in all_solutions_to_check if sol[3] >= sol[2] and sol[2] >= 0 and sol[3] >= 0]
    
    total_iterations = len(valid_solutions)
    print(f"网格搜索总点数 (满足约束): {total_iterations}")

    def evaluate_point(solution):
        """评估单个点，返回 fitness 和 solution"""
        local_sim = Simulation()
        local_sim.set_time_points(0, 80, step=0.01)

        speed, angle, drop, det = solution
        if not (MIN_UAV_SPEED <= speed <= MAX_UAV_SPEED):
            return None  # 跳过非法解
        fitness = local_sim.evaluate_solution_q2(list(solution))
        return (fitness, list(solution))

    print(f"开始并行计算，使用 {os.cpu_count()} 个CPU核心...")
    
    tasks = (delayed(evaluate_point)(sol) for sol in valid_solutions)
    
    results = Parallel(n_jobs=-1, backend="loky")(tqdm(tasks, total=total_iterations))
    
    
    print("\n" + "="*50)
    print("并行网格搜索完成！")

    if not results:
        print("警告: 未找到任何有效的解。")
        return
        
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

    best_solution = [136.411729, 305.760572, 7.989981, 12.359972]
    sim = Simulation()
    sim.set_time_points(0, 67, step=0.01)
    
    # 网格搜索
    search_parallel(best_solution, sim)

# FY 1
# 120.133844 5.899797   0.385646  0.906826           4.57
# 123.133844 5.999797   0.235646  0.906826           4.57
# 105.133844 6.899797   0.085646  0.906826           4.56

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
import matplotlib
from model import Simulation


matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False

MIN_UAV_SPEED = 70
MAX_UAV_SPEED = 140


def run_sensitivity_analysis():
    """
    对给定的最优解进行灵敏度分析，并生成数据和图表。

    本方法针对无人机速度、角度、投弹时间、起爆时间四个参数，逐一在最优解附近取值，计算每个取值下的遮蔽时间，
    并将结果保存为Excel和图片文件，便于分析各参数对遮蔽效果的影响。

    步骤说明：
        1. 初始化模拟环境和最优解参数。
        2. 针对每个参数，遍历其变化区间，计算遮蔽时间。
        3. 保存每组参数的灵敏度数据和变化曲线图。

    文件保存说明：
        - 数据文件保存为 sensitivity_参数名.xlsx
        - 图片文件保存为 sensitivity_参数名.png
        - 均保存在 ../data 目录下

    Returns:
        None
    """
    
    sim = Simulation()
    sim.set_time_points(0, 80, step=0.01)
    optimal_solution = [115.1338445, 6.89979681, 0.02561, 0.8568]
    
    param_configs = [
        {'name': '无人机速度 (m/s)', 'optimal': optimal_solution[0], 'range': (-20, 20), 'step': 0.6},
        {'name': '无人机角度 (deg)', 'optimal': optimal_solution[1], 'range': (-10, 10), 'step': 0.2},
        {'name': '投弹时间 (s)', 'optimal': optimal_solution[2], 'range': (-0.025, 0.85), 'step': 0.01},
        {'name': '起爆时间 (s)', 'optimal': optimal_solution[3], 'range': (-0.85, 0.85), 'step': 0.01}
    ]

    save_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '../data'))
    os.makedirs(save_dir, exist_ok=True)
    print(f"数据和图片将保存在: {save_dir}")

    for i, config in enumerate(param_configs):
        param_name = config['name']
        optimal_val = config['optimal']


        safe_param_name = param_name.replace('/', '_').replace('(', '').replace(')', '').replace(' ', '')

        test_range = np.arange(optimal_val + config['range'][0],
                               optimal_val + config['range'][1] + config['step'],
                               config['step'])
        if optimal_val not in test_range:
            test_range = np.append(test_range, optimal_val)
            test_range = np.sort(test_range)

        print(f"\n{'='*20} 正在测试参数: {param_name} {'='*20}")
        
        results = []
        for val_to_test in test_range:
            test_solution = optimal_solution.copy()
            test_solution[i] = val_to_test
            obscured_time = -sim.evaluate_solution_q2(test_solution)
            print(f"  测试值: {val_to_test:<10.4f} -> 遮蔽时间: {obscured_time:.4f}s")
            results.append({'Value': val_to_test, 'ObscuredTime': obscured_time})

        df = pd.DataFrame(results)

        excel_path = os.path.join(save_dir, f'sensitivity_{safe_param_name}.xlsx')
        df.to_excel(excel_path, index=False)
        print(f"[SUCCESS] 数据已保存到: {excel_path}")

        plt.figure(figsize=(8, 6))
        plt.plot(df['Value'], df['ObscuredTime'], marker='o', linestyle='-', label='遮蔽时间变化')
        plt.axvline(x=optimal_val, color='r', linestyle='--', label=f'最优值: {optimal_val:.4f}')
        plt.title(f'{param_name} 的灵敏度分析', fontsize=14)
        plt.xlabel(param_name, fontsize=12)
        plt.ylabel('总遮蔽时间 (s)', fontsize=12)
        plt.grid(True, linestyle=':')
        plt.legend()
        plt.tight_layout()

        plt.yticks(np.arange(4.2, 4.6, 0.1))

        plot_path = os.path.join(save_dir, f'sensitivity_{safe_param_name}.png')
        plt.savefig(plot_path)
        print(f"[SUCCESS] 图像已保存到: {plot_path}")
        plt.close()

    print("\n[SUCCESS] 灵敏度分析完成！")


if __name__ == '__main__':
    run_sensitivity_analysis()
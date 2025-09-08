import matplotlib.pyplot as plt
import numpy as np
import re


def parse_log_line(line):
    """
    使用正则表达式从一行日志中解析出迭代步数和 f(x) 值。

    例如，从 "90 - 7.560" 提取出 (90, 7.560)。

    Args:
        line (str): 日志中的一行文本。

    Returns:
        tuple: (step, fx_value)，step 为迭代步数（int），fx_value 为目标函数值（float，取相反数用于最小化）。
               若格式不匹配，返回 (None, None)。
    """
    pattern = r"^\s*(\d+)\s*-\s*(-?\d+\.?\d*)\s*$"

    match = re.search(pattern, line)
    if match:
        step = int(match.group(1))
        fx_value = float(match.group(2))
        return step, -fx_value
    else:
        # 如果行格式不匹配，则返回 None
        return None, None


def main():
    print("--- 差分进化算法收敛曲线绘制工具 ---")

    # --- 步骤 1: 询问用户要输入多少行数据 ---
    while True:
        try:
            num_lines = int(input("请输入您要粘贴的数据总行数: "))
            if num_lines > 0:
                break
            else:
                print("错误：请输入一个大于0的整数。")
        except ValueError:
            print("错误：无效的输入，请输入一个数字。")

    # --- 步骤 2: 循环接收和解析每一行输入 ---
    steps = []
    fx_values = []
    print(f"\n请逐行粘贴您的 {num_lines} 行数据 (格式: '数字 - 数字'，例如 '90 - 7.560')。")

    for i in range(num_lines):
        while True:
            line = input(f"第 {i + 1}/{num_lines} 行: ")
            step, fx_value = parse_log_line(line)

            if step is not None:
                steps.append(step)
                fx_values.append(fx_value)
                break  # 解析成功
            else:
                print("  -> 格式无法识别，请重新粘贴此行。")
                print("  -> 期望格式: '数字 - 数字' (例如 '90 - 7.560')")

    if not steps:
        print("\n未能收集到任何有效数据，程序退出。")
        return

    print("\n数据收集完毕，正在生成图表...")

    # --- 步骤 3: 处理数据，计算收敛曲线 ---
    sorted_data = sorted(zip(steps, fx_values))
    sorted_steps, sorted_fx_values = zip(*sorted_data)

    # --- 步骤 4: 绘制图表 ---
    plt.figure(figsize=(12, 7))

    plt.plot(sorted_steps, sorted_fx_values, marker='x', linestyle='--', markersize=4, label='Original f(x)')

    plt.title('Differential Evolution Convergence Plot', fontsize=16)
    plt.xlabel('Iteration Step', fontsize=12)
    plt.ylabel('Objective Function Value (f(x))', fontsize=12)
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.legend()
    plt.tight_layout()

    # 支持中文字符和负号显示
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei']
    plt.rcParams['axes.unicode_minus'] = False

    plt.show()


# --- 运行主程序 ---
if __name__ == "__main__":
    main()
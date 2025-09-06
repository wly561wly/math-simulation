import math

# 定义物理常量
GRAVITY = 9.8  # 重力加速度, m/s^2


def calculate_trajectory_points(
        uav_initial_pos: tuple[float, float, float],
        uav_speed: float,
        uav_direction_deg: float,
        drop_time: float,
        detonation_time: float
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """
    计算烟幕弹的投放点和爆炸点坐标。

    Args:
        uav_initial_pos (tuple): 无人机在 t=0 时的初始位置 (x, y, z)，单位：米。
        uav_speed (float): 无人机的水平飞行速度，单位：米/秒。
        uav_direction_deg (float): 无人机的水平飞行方向，以度为单位
                                 (0度代表正x轴, 90度代表正y轴)。
        drop_time (float): 烟幕弹的投放时间，相对于 t=0，单位：秒。
        detonation_time (float): 烟幕弹的爆炸时间，相对于 t=0，单位：秒。

    Returns:
        tuple: 一个包含两个坐标元组的元组： (投放点坐标, 爆炸点坐标)。
               每个坐标元组格式为 (x, y, z)。

    Raises:
        ValueError: 如果爆炸时间早于投放时间。
    """
    # --- 1. 输入验证 ---
    if detonation_time < drop_time:
        raise ValueError("爆炸时间 (detonation_time) 不能早于投放时间 (drop_time)。")
    if drop_time < 0 or detonation_time < 0:
        raise ValueError("时间不能为负数。")

    # --- 2. 计算无人机的速度分量 ---
    # 将方向从度数转换为弧度，以便用于三角函数
    direction_rad = math.radians(uav_direction_deg)

    # 计算 x 和 y 方向的速度分量
    uav_vx = uav_speed * math.cos(direction_rad)
    uav_vy = uav_speed * math.sin(direction_rad)

    # --- 3. 计算投放点坐标 ---
    # 投放点即为无人机在 drop_time 时刻的位置
    # 水平方向： 初始位置 + 速度 * 时间
    # 垂直方向： 高度不变
    drop_x = uav_initial_pos[0] + uav_vx * drop_time
    drop_y = uav_initial_pos[1] + uav_vy * drop_time
    drop_z = uav_initial_pos[2]  # 无人机水平飞行，高度不变

    drop_point = (drop_x, drop_y, drop_z)

    # --- 4. 计算爆炸点坐标 ---
    # 爆炸点是在投放点基础上，经过一段时间的平抛运动到达的位置

    # 计算平抛运动的持续时间
    flight_time_after_drop = detonation_time - drop_time

    # 平抛运动的初始速度即为无人机的速度
    # 水平方向： 投放点位置 + 速度 * 平抛时间
    detonation_x = drop_x + uav_vx * flight_time_after_drop
    detonation_y = drop_y + uav_vy * flight_time_after_drop

    # 垂直方向： 投放点高度 - 0.5 * g * t^2 (自由落体)
    detonation_z = drop_z - 0.5 * GRAVITY * (flight_time_after_drop ** 2)

    # 确保爆炸点不会在地面以下
    if detonation_z < 0:
        detonation_z = 0

    detonation_point = (detonation_x, detonation_y, detonation_z)

    return drop_point, detonation_point


# --- 使用示例 ---
if __name__ == "__main__":
    # === 示例 1: 使用您提供的一组最优解数据 ===
    print("=" * 20 + " 示例 1 " + "=" * 20)
    # 输入参数
    uav_start_pos_1 = (12000,1400,1400)  # FY1 的初始位置
    uav_speed_1 = 138.289547
    uav_direction_1 = 306.538942
    t_drop_1 = 8.003788
    t_det_1 = 12.310118
    # 问题3最优解: 138.289547 306.538942   8.003788 12.310118
    # 调用函数进行计算
    try:
        drop_coords_1, det_coords_1 = calculate_trajectory_points(
            uav_initial_pos=uav_start_pos_1,
            uav_speed=uav_speed_1,
            uav_direction_deg=uav_direction_1,
            drop_time=t_drop_1,
            detonation_time=t_det_1
        )

        # 格式化输出结果
        print(f"输入参数:")
        print(f"  无人机初始位置: {uav_start_pos_1}")
        print(f"  无人机速度: {uav_speed_1:.2f} m/s")
        print(f"  无人机方向: {uav_direction_1:.2f} 度")
        print(f"  投放时间: {t_drop_1:.2f} s")
        print(f"  爆炸时间: {t_det_1:.2f} s")
        print("-" * 50)
        print(f"计算结果:")
        print(f"  投放点坐标 (X, Y, Z): ({drop_coords_1[0]:.2f}, {drop_coords_1[1]:.2f}, {drop_coords_1[2]:.2f})")
        print(f"  爆炸点坐标 (X, Y, Z): ({det_coords_1[0]:.2f}, {det_coords_1[1]:.2f}, {det_coords_1[2]:.2f})")

    except ValueError as e:
        print(f"计算出错: {e}")

    # === 示例 2: 一个更简单的例子用于验证 ===
    # print("\n" + "=" * 20 + " 示例 2 " + "=" * 20)
    # # 输入参数: 飞机从原点出发，沿X轴正方向飞行
    # uav_start_pos_2 = (0, 0, 1000)
    # uav_speed_2 = 100.0
    # uav_direction_2 = 0.0  # 沿 X 轴正方向
    # t_drop_2 = 5.0
    # t_det_2 = 10.0

    # try:
    #     drop_coords_2, det_coords_2 = calculate_trajectory_points(
    #         uav_initial_pos=uav_start_pos_2,
    #         uav_speed=uav_speed_2,
    #         uav_direction_deg=uav_direction_2,
    #         drop_time=t_drop_2,
    #         detonation_time=t_det_2
    #     )
    #
    #     print(f"输入参数:")
    #     print(f"  无人机初始位置: {uav_start_pos_2}")
    #     print(f"  无人机速度: {uav_speed_2:.2f} m/s")
    #     print(f"  无人机方向: {uav_direction_2:.2f} 度")
    #     print(f"  投放时间: {t_drop_2:.2f} s")
    #     print(f"  爆炸时间: {t_det_2:.2f} s")
    #     print("-" * 50)
    #     print(f"计算结果:")
    #     # 预期投放点: x=100*5=500, y=0, z=1000
    #     print(f"  投放点坐标 (X, Y, Z): ({drop_coords_2[0]:.2f}, {drop_coords_2[1]:.2f}, {drop_coords_2[2]:.2f})")
    #     # 预期爆炸点: x=500+100*5=1000, y=0, z=1000-0.5*9.8*5^2=877.5
    #     print(f"  爆炸点坐标 (X, Y, Z): ({det_coords_2[0]:.2f}, {det_coords_2[1]:.2f}, {det_coords_2[2]:.2f})")

    except ValueError as e:
        print(f"计算出错: {e}")
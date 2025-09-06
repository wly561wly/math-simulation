import numpy as np

# 定义点
A = np.array([0, 200, 7])
B = np.array([17283.54847072673, 0.0, 1728.354847072673])
C = np.array([17191.105354082054, 0.0, 1706.386112976664])

# 向量
AB = B - A
AC = C - A

# 投影参数
t = np.dot(AC, AB) / np.dot(AB, AB)

# 计算最近点
if t < 0:
    closest_point = A
elif t > 1:
    closest_point = B
else:
    closest_point = A + t * AB

# 最小距离
min_dist = np.linalg.norm(C - closest_point)

print(f"投影参数 t = {t}")
print(f"最近点坐标: {closest_point}")
print(f"最小距离: {min_dist:.6f}")
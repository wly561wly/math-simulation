# A题



目前存在问题：

1. 没有正确的平抛运动
2. 没有判断导弹有没有穿过烟幕弹
3. 坐标，边框等计算应该确定小数精度，而不是正数计算

绘图思路：

1. 可以绘制遗传算法迭代中 目标函数关于迭代次数的关系



#### 3D视图

![image-20250905180334060](C:\Users\Taxes\AppData\Roaming\Typora\typora-user-images\image-20250905180334060.png)

![image-20250905180344402](C:\Users\Taxes\AppData\Roaming\Typora\typora-user-images\image-20250905180344402.png)	

### 模型基本推论

## 问题一

构建对应的数学模型，进行模拟即可，确认结果为 1.39 左右

## 问题二

该问题为优化问题，目标函数为 关于遮蔽时间的函数尽可能大

#### 5.2.1 无人机 FY1 的方向

无人机飞行方向应该位于 原点、导弹M1初始点、真目标 三点构成的三角形中

因此无人机飞行方向在x轴正负方向上都有可能

#### 5.2.2

在问题1的建模中，我们选择依次确定无人机方向、速度、烟雾弹投放时间、烟雾弹引爆时间 来确定

这样的探索域基本包含了整个3维空间



## 问题三



| Q2   | 结果 |
| ---- | ---- |
| 1    | 4.83 |
| 2    | 4.75 |
| 5    | 4.63 |
| 10   | 4.6  |
| 20   | 4.56 |
| 50   | 4.56 |
| 100  | 4.53 |
| 400  | 4.53 |
| 2000 | 4.53 |
|      |      |

### 



### 模型的优点

1. 寻找解的速度快，使用 DEGA 算法，即使初始解一直为零的情况下，仍然能通过差分、变异找到存在解，进而快速找出局部（全局）最优解。
2. 



### 模型的局限性

1. 模型较为理想，没有考虑空气阻力，无人机姿态等信息，适用范围较小
2. 处理高维变量空间，需要
3. 



```
differential_evolution step 1: f(x)= -0.54
differential_evolution step 2: f(x)= -0.54
differential_evolution step 3: f(x)= -0.54
differential_evolution step 4: f(x)= -1.32
differential_evolution step 5: f(x)= -1.32
differential_evolution step 6: f(x)= -1.32
differential_evolution step 7: f(x)= -1.32
differential_evolution step 8: f(x)= -2.99
differential_evolution step 9: f(x)= -2.99
differential_evolution step 10: f(x)= -4.5
differential_evolution step 11: f(x)= -4.5
differential_evolution step 12: f(x)= -4.5
differential_evolution step 13: f(x)= -4.5
differential_evolution step 14: f(x)= -4.5
differential_evolution step 15: f(x)= -4.5
differential_evolution step 16: f(x)= -4.51
differential_evolution step 17: f(x)= -4.51
differential_evolution step 18: f(x)= -4.51
differential_evolution step 19: f(x)= -4.51
differential_evolution step 20: f(x)= -4.51
differential_evolution step 21: f(x)= -4.51
differential_evolution step 22: f(x)= -4.51
differential_evolution step 23: f(x)= -4.51
differential_evolution step 24: f(x)= -4.51
differential_evolution step 25: f(x)= -4.51
differential_evolution step 26: f(x)= -4.51
differential_evolution step 27: f(x)= -4.51
differential_evolution step 28: f(x)= -4.51
differential_evolution step 29: f(x)= -4.51
differential_evolution step 30: f(x)= -4.51
differential_evolution step 31: f(x)= -4.5200000000000005
differential_evolution step 32: f(x)= -4.5200000000000005
differential_evolution step 33: f(x)= -4.5200000000000005
differential_evolution step 34: f(x)= -4.5200000000000005
differential_evolution step 35: f(x)= -4.5200000000000005
differential_evolution step 36: f(x)= -4.5200000000000005
differential_evolution step 37: f(x)= -4.5200000000000005
differential_evolution step 38: f(x)= -4.5200000000000005
differential_evolution step 39: f(x)= -4.5200000000000005
differential_evolution step 40: f(x)= -4.5200000000000005
differential_evolution step 41: f(x)= -4.5200000000000005
differential_evolution step 42: f(x)= -4.53
differential_evolution step 43: f(x)= -4.53
differential_evolution step 44: f(x)= -4.53
differential_evolution step 45: f(x)= -4.53
differential_evolution step 46: f(x)= -4.53
differential_evolution step 47: f(x)= -4.53
differential_evolution step 48: f(x)= -4.53
differential_evolution step 49: f(x)= -4.53
differential_evolution step 50: f(x)= -4.53
differential_evolution step 51: f(x)= -4.53
differential_evolution step 52: f(x)= -4.53
differential_evolution step 53: f(x)= -4.54
differential_evolution step 54: f(x)= -4.54
differential_evolution step 55: f(x)= -4.54
differential_evolution step 56: f(x)= -4.54
differential_evolution step 57: f(x)= -4.54
differential_evolution step 58: f(x)= -4.54
differential_evolution step 59: f(x)= -4.54
differential_evolution step 60: f(x)= -4.54
differential_evolution step 61: f(x)= -4.54
differential_evolution step 62: f(x)= -4.54
differential_evolution step 63: f(x)= -4.54
differential_evolution step 64: f(x)= -4.54
differential_evolution step 65: f(x)= -4.54
differential_evolution step 66: f(x)= -4.54
differential_evolution step 67: f(x)= -4.54
differential_evolution step 68: f(x)= -4.54
differential_evolution step 69: f(x)= -4.54
differential_evolution step 70: f(x)= -4.54
differential_evolution step 45: f(x)= -4.53
differential_evolution step 46: f(x)= -4.53
differential_evolution step 47: f(x)= -4.53
differential_evolution step 48: f(x)= -4.53
differential_evolution step 49: f(x)= -4.53
differential_evolution step 50: f(x)= -4.53
differential_evolution step 51: f(x)= -4.53
differential_evolution step 52: f(x)= -4.53
differential_evolution step 53: f(x)= -4.54
differential_evolution step 54: f(x)= -4.54
differential_evolution step 55: f(x)= -4.54
differential_evolution step 56: f(x)= -4.54
differential_evolution step 57: f(x)= -4.54
differential_evolution step 58: f(x)= -4.54
differential_evolution step 59: f(x)= -4.54
differential_evolution step 60: f(x)= -4.54
differential_evolution step 61: f(x)= -4.54
differential_evolution step 62: f(x)= -4.54
differential_evolution step 63: f(x)= -4.54
differential_evolution step 64: f(x)= -4.54
differential_evolution step 65: f(x)= -4.54
differential_evolution step 66: f(x)= -4.54
differential_evolution step 67: f(x)= -4.54
differential_evolution step 68: f(x)= -4.54
differential_evolution step 69: f(x)= -4.54
differential_evolution step 70: f(x)= -4.54
differential_evolution step 51: f(x)= -4.53
differential_evolution step 52: f(x)= -4.53
differential_evolution step 53: f(x)= -4.54
differential_evolution step 54: f(x)= -4.54
differential_evolution step 55: f(x)= -4.54
differential_evolution step 56: f(x)= -4.54
differential_evolution step 57: f(x)= -4.54
differential_evolution step 58: f(x)= -4.54
differential_evolution step 59: f(x)= -4.54
differential_evolution step 60: f(x)= -4.54
differential_evolution step 61: f(x)= -4.54
differential_evolution step 62: f(x)= -4.54
differential_evolution step 63: f(x)= -4.54
differential_evolution step 64: f(x)= -4.54
differential_evolution step 65: f(x)= -4.54
differential_evolution step 66: f(x)= -4.54
differential_evolution step 67: f(x)= -4.54
differential_evolution step 68: f(x)= -4.54
differential_evolution step 69: f(x)= -4.54
differential_evolution step 70: f(x)= -4.54
differential_evolution step 55: f(x)= -4.54
differential_evolution step 56: f(x)= -4.54
differential_evolution step 57: f(x)= -4.54
differential_evolution step 58: f(x)= -4.54
differential_evolution step 59: f(x)= -4.54
differential_evolution step 60: f(x)= -4.54
differential_evolution step 61: f(x)= -4.54
differential_evolution step 62: f(x)= -4.54
differential_evolution step 63: f(x)= -4.54
differential_evolution step 64: f(x)= -4.54
differential_evolution step 65: f(x)= -4.54
differential_evolution step 66: f(x)= -4.54
differential_evolution step 67: f(x)= -4.54
differential_evolution step 68: f(x)= -4.54
differential_evolution step 69: f(x)= -4.54
differential_evolution step 70: f(x)= -4.54
differential_evolution step 62: f(x)= -4.54
differential_evolution step 63: f(x)= -4.54
differential_evolution step 64: f(x)= -4.54
differential_evolution step 65: f(x)= -4.54
differential_evolution step 66: f(x)= -4.54
differential_evolution step 67: f(x)= -4.54
differential_evolution step 68: f(x)= -4.54
differential_evolution step 69: f(x)= -4.54
differential_evolution step 70: f(x)= -4.54
differential_evolution step 71: f(x)= -4.54
differential_evolution step 72: f(x)= -4.54
differential_evolution step 67: f(x)= -4.54
differential_evolution step 68: f(x)= -4.54
differential_evolution step 69: f(x)= -4.54
differential_evolution step 70: f(x)= -4.54
differential_evolution step 71: f(x)= -4.54
differential_evolution step 72: f(x)= -4.54
differential_evolution step 71: f(x)= -4.54
differential_evolution step 72: f(x)= -4.54
differential_evolution step 72: f(x)= -4.54
differential_evolution step 73: f(x)= -4.54
differential_evolution step 74: f(x)= -4.54
```



### 

![image-20250907074313231](C:\Users\Taxes\AppData\Roaming\Typora\typora-user-images\image-20250907074313231.png)

|                     |                                                              |
| :-----------------: | :----------------------------------------------------------: |
|   cal_3Dpoint.py    |     通过无人机和烟幕弹引爆时间等计算烟幕弹投放点和爆炸点     |
|  cal_projection.py  |         计算两点连线到第三个点的最小距离和最近点坐标         |
|     geometry.py     |              几何类，包含了"三维点类"和"方向类"              |
|      model.py       | 主要模型框架，包含了"导弹类", "无人机类", "烟幕弹类", "模拟类"等 |
|      target.py      |             目标类，包含了真目标位置和采样点设置             |
|    q2_solver.py     |                        问题2的求解器                         |
|    q3_solver.py     |                        问题3的求解器                         |
|    q4_solver.py     |                        问题4的求解器                         |
|   plot_3Dmodel.py   |        包含目标、3枚导弹、5架无人机的3D可视化模型绘制        |
| plot_sensitivity.py |           对于问题二最优解的灵敏度测试和可视化绘图           |
|   plot_target.py    |                   真目标采样点的可视化模型                   |
|    plot_trend.py    |       绘制DEGA模型中最优解关于迭代次数变化的可视化图表       |
|                     |                                                              |
|                     |                                                              |
|                     |                                                              |
|                     |                              s                               |
|                     |                                                              |
|                     |                                                              |


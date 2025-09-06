

import numpy as np
from scipy.optimize import differential_evolution
from missile import Simulation, MIN_UAV_SPEED, MAX_UAV_SPEED

if __name__ == '__main__':

	sim = Simulation()
	sim.set_time_points(0, 80, step=0.015)

	num_smokes = 3
	# 变量顺序：solution: [speed, direction, drop_time_1, drop_time_2, drop_time_3, detonation_time_1, detonation_time_2, detonation_time_3]
	bounds_q3 = [
		(MIN_UAV_SPEED, MAX_UAV_SPEED),  # speed
		(180, 210),  # direction
		(0, 14), (0, 14), (0, 14),   # 投弹时间
		(0, 14), (0, 14), (0, 14),   # 起爆时间
	]

	def obj_func_q3(x):
		drop = x[2:2+num_smokes]
		det = x[2+num_smokes:]
		# 投弹时间递增且间隔>=1
		if not (drop[0] < drop[1] < drop[2]):
			return 1e6
		if not (drop[1] - drop[0] >= 1 and drop[2] - drop[1] >= 1):
			return 1e6
		if any([det[i] < drop[i] for i in range(num_smokes)]):
			return 1e6
		return sim.evaluate_solution_q3(x)

	result_q3 = differential_evolution(
		obj_func_q3, bounds_q3,
		strategy='best1bin',
		maxiter=200,
		popsize=100,
		disp=True,
		polish=True,
		seed=42,
		init='latinhypercube'
	)
	print("问题3最优解:", result_q3.x)
	print("问题3最优遮蔽时间(秒):", -result_q3.fun)

# differential_evolution step 76: f(x)= -4.26
# differential_evolution step 77: f(x)= -4.26
# differential_evolution step 78: f(x)= -4.26
# differential_evolution step 79: f(x)= -4.26
# differential_evolution step 80: f(x)= -4.26
# Polishing solution with 'L-BFGS-B'
# 问题3最优解: [ 1.57682598  4.70266725  7.2198101   5.35060618  9.61583511 24.25099817]
# 问题3最优遮蔽时间(秒): 4.26

# differential_evolution step 79: f(x)= -4.800000000000001
# differential_evolution step 80: f(x)= -4.800000000000001
# Polishing solution with 'L-BFGS-B'
# 问题3最优解: [ 0.38162028  3.89385787 43.82179398  3.53480766  8.59230837 58.76827722]
# 问题3最优遮蔽时间(秒): 4.800000000000001

# differential_evolution step 79: f(x)= -6.0
# differential_evolution step 80: f(x)= -6.0
# Polishing solution with 'L-BFGS-B'
# 问题3最优解: [ 0.02118241  3.21966265  5.20775098  0.0555527   7.48916582 10.20126821]
# 问题3最优遮蔽时间(秒): 6.0
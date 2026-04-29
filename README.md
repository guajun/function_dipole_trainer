# Function Dipole Trainer

当前主线训练器集中在这个目录里，不再依赖 SVG 作为输入目标。

相关理论背景与任务改写建议见 `TASK_ANALYSIS.md`。当前训练器的定位是“在单偶极子可达集附近，对解析函数参数化目标做拟合”，不是求解任意二维取向场的逆问题。

运行方式：

```bash
source .venv/Scripts/activate
cd function_dipole_trainer
python train_function_dipole_trajectory_torch.py
```

配置文件是 `function_dipole_trajectory_config.yaml`。

设备选择说明：

- `device_preference` 仍用于选择 `cuda` 或 `cpu`。
- `device_ids` 是 GPU 优先级数组；当前脚本会选择其中第一个可用 GPU，例如 `[1, 0]` 表示优先使用 1 号卡，若不可用再回退到 0 号卡。

当前轨迹不再从目标曲线抽样得到可学习位置，而是固定为三维网格顶点，可选两种模式：

- `model.trajectory_mode: uniform` 时，`model.trajectory_step_m` 控制 XYZ 三轴统一步长。
- `model.trajectory_mode: pyramid` 时，使用 `model.trajectory_pyramid_layers` 指定多层 `z_m + xy_step_m`，默认是高 z 粗步长、低 z 细步长的三层金字塔。
- XY 网格中心与美甲工作平面中心重合，工作平面定义为 `z = 0`。
- XY 覆盖范围固定为 `2 cm x 2 cm`，即当前 `1 cm x 1 cm` 工作平面的两倍边长。
- `model.trajectory_z_min_m` 与 `model.trajectory_z_max_m` 仍保留给 `uniform` 模式使用；默认范围是 `[10 mm, 20 mm]`。
- 轨迹展开顺序固定为 `x - y - z`，右手坐标系中 `z` 轴垂直于美甲平面。

当前颗粒转动模型改为显式物理参数：

- `model.particle_moment_magnitude` 是颗粒磁矩幅值。
- `model.rotational_drag_coefficient` 是过阻尼转动阻尼系数。
- `model.static_friction_torque` 是硬静摩擦转矩阈值；低于阈值时颗粒完全不转动。
- `model.min_dwell_time_s`、`model.max_dwell_time_s`、`model.init_dwell_time_s` 定义每个 waypoint 的驻留时间范围与初值。
- `model.optimize_dwell_time` 打开后，每个 waypoint 的驻留时间会和偶极矩一起被优化。
- 训练内核不再使用 soft gate，而是对单个 waypoint 的恒定磁场做硬阈值判定和精确时间积分。
- `loss_weights.total_dwell_time` 会惩罚总驻留时间，避免模型只靠拉长时间而不是增强磁场来完成偏转。
- 当前简化模型里真正可辨识的主量其实是 `particle_moment_magnitude / rotational_drag_coefficient`，也就是单位场强下的有效对齐速率；以及 `static_friction_torque / particle_moment_magnitude`，也就是等效起转场阈值。
- 默认值已调整到更接近实验时间尺度：`dwell_time` 在 `3 ms` 到 `50 ms` 内优化，默认初值 `8 ms`；有效对齐速率默认约 `100 1/(s·field_unit)`，等效起转场阈值默认约 `0.05 field_unit`。
- 邻近 waypoint 的偶极矩变化不再额外加 loss 约束，避免把物理上允许的瞬时磁矩切换人为抹平。

目标函数语法说明：

- `target.expression` 表示解析曲线 `y = f(x)`。
- `target.valid_expression` 用来切掉不可见分支或奇点附近区间。
- 允许的函数名：`sin` `cos` `tan` `asin` `acos` `atan` `sinh` `cosh` `tanh` `exp` `log` `sqrt` `abs`。
- 允许使用的变量：`x`、`pi`、`plane_half_size_m` 以及 `target.parameters` 里定义的参数。
- 掩码表达式请使用 `&` 和 `|`，不要用 `and` 和 `or`。

训练完成后会在 `optimized_function_dipole_torch` 中输出：

- `input_function_plot.svg`：输入解析函数的 plot
- `target_ridge.svg`：由解析函数距离场生成的高斯目标亮度面
- `fitted_ridge.svg`：优化得到的轨迹拟合图
- `residual_map.svg`：残差图
- `convergence.svg`：收敛曲线
- `function_definition.txt`：函数定义和参数记录
- `optimized_dipoles.txt`：优化后的偶极子参数
- `index.html`：结果总览
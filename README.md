# Function Dipole Trainer

当前主线训练器集中在这个目录里，不再依赖 SVG 作为输入目标。

运行方式：

```bash
source .venv/Scripts/activate
cd function_dipole_trainer
python train_function_dipole_trajectory_torch.py
```

配置文件是 `function_dipole_trajectory_config.yaml`。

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
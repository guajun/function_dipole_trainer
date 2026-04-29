import argparse
import ast
import math
from pathlib import Path

import torch
import yaml


EPS = 1.0e-8
PHYSICAL_EPS = 1.0e-30
ALLOWED_FUNCTIONS = {
    "sin": torch.sin,
    "cos": torch.cos,
    "tan": torch.tan,
    "asin": torch.asin,
    "acos": torch.acos,
    "atan": torch.atan,
    "sinh": torch.sinh,
    "cosh": torch.cosh,
    "tanh": torch.tanh,
    "exp": torch.exp,
    "log": torch.log,
    "sqrt": torch.sqrt,
    "abs": torch.abs,
}
ALLOWED_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.BitAnd, ast.BitOr)
ALLOWED_UNARYOPS = (ast.UAdd, ast.USub)
ALLOWED_CMPOPS = (ast.Gt, ast.GtE, ast.Lt, ast.LtE, ast.Eq, ast.NotEq)


def clamp(value, low, high):
    return max(low, min(high, value))


def inverse_sigmoid(value):
    value = clamp(value, 1.0e-6, 1.0 - 1.0e-6)
    return math.log(value / (1.0 - value))


def validate_expression(node, allowed_names):
    if isinstance(node, ast.Expression):
        validate_expression(node.body, allowed_names)
        return
    if isinstance(node, ast.BinOp):
        if not isinstance(node.op, ALLOWED_BINOPS):
            raise ValueError(f"Unsupported binary operator: {ast.dump(node.op)}")
        validate_expression(node.left, allowed_names)
        validate_expression(node.right, allowed_names)
        return
    if isinstance(node, ast.UnaryOp):
        if not isinstance(node.op, ALLOWED_UNARYOPS):
            raise ValueError(f"Unsupported unary operator: {ast.dump(node.op)}")
        validate_expression(node.operand, allowed_names)
        return
    if isinstance(node, ast.Compare):
        validate_expression(node.left, allowed_names)
        for operator in node.ops:
            if not isinstance(operator, ALLOWED_CMPOPS):
                raise ValueError(f"Unsupported comparison operator: {ast.dump(operator)}")
        for comparator in node.comparators:
            validate_expression(comparator, allowed_names)
        return
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in ALLOWED_FUNCTIONS:
            raise ValueError("Only direct calls to whitelisted math functions are allowed")
        if node.keywords:
            raise ValueError("Keyword arguments are not supported in target expressions")
        for argument in node.args:
            validate_expression(argument, allowed_names)
        return
    if isinstance(node, ast.Name):
        if node.id not in allowed_names:
            raise ValueError(f"Unknown symbol in expression: {node.id}")
        return
    if isinstance(node, ast.Constant):
        if not isinstance(node.value, (int, float, bool)):
            raise ValueError("Only numeric constants are allowed in target expressions")
        return
    raise ValueError(f"Unsupported syntax in target expression: {ast.dump(node)}")


def compile_expression(expression, allowed_names):
    parsed = ast.parse(expression, mode="eval")
    validate_expression(parsed, allowed_names)
    return compile(parsed, "<function-target>", "eval")


def resolve_device(preference, device_ids=None):
    if preference == "cuda" and torch.cuda.is_available():
        cuda_device_count = torch.cuda.device_count()
        requested_ids = [int(device_id) for device_id in (device_ids or [])]
        if requested_ids:
            for device_id in requested_ids:
                if 0 <= device_id < cuda_device_count:
                    return torch.device(f"cuda:{device_id}")
            raise ValueError(
                f"None of device_ids={requested_ids} are valid for {cuda_device_count} visible CUDA device(s)"
            )
        return torch.device("cuda:0")
    return torch.device("cpu")


def build_uniform_axis(start, end, step, device):
    if step <= 0.0:
        raise ValueError("trajectory_step_m must be positive")
    span = end - start
    if span < 0.0:
        raise ValueError("trajectory axis max must be greater than or equal to min")
    step_count = int(round(span / step))
    if not math.isclose(start + step_count * step, end, rel_tol=0.0, abs_tol=1.0e-12):
        raise ValueError("trajectory axis range must be evenly divisible by trajectory_step_m")
    return torch.linspace(start, end, step_count + 1, device=device)


def build_xy_plane_centers(xs, ys, z_value, device):
    x_coords = xs.repeat(ys.shape[0])
    y_coords = ys.repeat_interleave(xs.shape[0])
    z_coords = torch.full((x_coords.shape[0],), float(z_value), device=device, dtype=xs.dtype)
    return torch.stack((x_coords, y_coords, z_coords), dim=-1)


def build_fixed_trajectory_grid(model_cfg, plane_half_size_m, device):
    mode = str(model_cfg.get("trajectory_mode", "uniform")).strip().lower()
    if mode == "pyramid":
        return build_pyramid_trajectory_grid(model_cfg, plane_half_size_m, device)
    if mode != "uniform":
        raise ValueError(f"Unsupported trajectory_mode: {mode}")

    step_m = float(model_cfg["trajectory_step_m"])
    xy_half_extent_m = 2.0 * float(plane_half_size_m)
    z_min_m = float(model_cfg["trajectory_z_min_m"])
    z_max_m = float(model_cfg["trajectory_z_max_m"])

    xs = build_uniform_axis(-xy_half_extent_m, xy_half_extent_m, step_m, device)
    ys = build_uniform_axis(-xy_half_extent_m, xy_half_extent_m, step_m, device)
    zs = build_uniform_axis(z_min_m, z_max_m, step_m, device)

    layer_centers = [build_xy_plane_centers(xs, ys, z_value.item(), device) for z_value in zs]
    centers = torch.cat(layer_centers, dim=0)

    return {
        "centers": centers,
        "mode": mode,
        "shape": (int(xs.shape[0]), int(ys.shape[0]), int(zs.shape[0])),
        "step_m": step_m,
        "step_text": f"uniform xyz = {1000.0 * step_m:.3f} mm",
        "shape_text": f"{int(xs.shape[0])} x {int(ys.shape[0])} x {int(zs.shape[0])}",
        "xy_half_extent_m": xy_half_extent_m,
        "z_min_m": z_min_m,
        "z_max_m": z_max_m,
        "layer_specs": [
            {
                "z_m": float(z_value.item()),
                "xy_step_m": step_m,
                "x_count": int(xs.shape[0]),
                "y_count": int(ys.shape[0]),
            }
            for z_value in zs
        ],
    }


def build_pyramid_trajectory_grid(model_cfg, plane_half_size_m, device):
    xy_half_extent_m = 2.0 * float(plane_half_size_m)
    layer_cfgs = model_cfg.get("trajectory_pyramid_layers")
    if not layer_cfgs:
        raise ValueError("trajectory_pyramid_layers must be provided when trajectory_mode is 'pyramid'")

    centers_by_layer = []
    layer_specs = []
    z_values = []
    step_values = []

    sorted_layers = sorted(layer_cfgs, key=lambda item: float(item["z_m"]), reverse=True)
    for layer in sorted_layers:
        z_m = float(layer["z_m"])
        xy_step_m = float(layer["xy_step_m"])
        xs = build_uniform_axis(-xy_half_extent_m, xy_half_extent_m, xy_step_m, device)
        ys = build_uniform_axis(-xy_half_extent_m, xy_half_extent_m, xy_step_m, device)
        centers_by_layer.append(build_xy_plane_centers(xs, ys, z_m, device))
        layer_specs.append(
            {
                "z_m": z_m,
                "xy_step_m": xy_step_m,
                "x_count": int(xs.shape[0]),
                "y_count": int(ys.shape[0]),
            }
        )
        z_values.append(z_m)
        step_values.append(xy_step_m)

    return {
        "centers": torch.cat(centers_by_layer, dim=0),
        "mode": "pyramid",
        "shape": None,
        "step_m": None,
        "step_text": "pyramid xy = " + ", ".join(f"{1000.0 * value:.3f} mm" for value in step_values),
        "shape_text": " + ".join(
            f"{item['x_count']} x {item['y_count']} @ z={1000.0 * item['z_m']:.2f} mm" for item in layer_specs
        ),
        "xy_half_extent_m": xy_half_extent_m,
        "z_min_m": min(z_values),
        "z_max_m": max(z_values),
        "layer_specs": layer_specs,
    }


def build_grid(size, plane_half_size_m, device):
    axis = torch.linspace(-plane_half_size_m, plane_half_size_m, size, device=device)
    yy, xx = torch.meshgrid(axis.flip(0), axis, indexing="ij")
    zz = torch.zeros_like(xx)
    points = torch.stack((xx.reshape(-1), yy.reshape(-1), zz.reshape(-1)), dim=-1)
    pixel_x = torch.linspace(0.0, size - 1.0, size, device=device)
    pixel_y = torch.linspace(0.0, size - 1.0, size, device=device)
    py, px = torch.meshgrid(pixel_y, pixel_x, indexing="ij")
    pixels = torch.stack((px.reshape(-1), py.reshape(-1)), dim=-1)
    return {"size": size, "points": points, "pixels": pixels}


class AnalyticGraphTarget:
    def __init__(self, config):
        grid_cfg = config["grid"]
        target_cfg = config["target"]
        self.plane_half_size_m = grid_cfg["plane_half_size_m"]
        self.expression_text = target_cfg["expression"]
        self.valid_expression_text = target_cfg.get("valid_expression")
        self.parameters = {name: float(value) for name, value in target_cfg.get("parameters", {}).items()}
        self.x_min_m = float(target_cfg.get("x_min_m", -self.plane_half_size_m))
        self.x_max_m = float(target_cfg.get("x_max_m", self.plane_half_size_m))
        self.y_min_m = float(target_cfg.get("y_min_m", -self.plane_half_size_m))
        self.y_max_m = float(target_cfg.get("y_max_m", self.plane_half_size_m))
        self.init_sample_count = int(target_cfg.get("init_sample_count", 1400))
        self.plot_sample_count = int(target_cfg.get("plot_sample_count", 2200))
        projection_cfg = target_cfg["projection"]
        self.newton_steps = int(projection_cfg.get("newton_steps", 8))
        self.batch_size = int(projection_cfg.get("batch_size", 4096))
        self.global_seed_count = int(projection_cfg.get("global_seed_count", 9))
        self.local_initial_offsets_m = [float(value) for value in projection_cfg.get("local_initial_offsets_m", [0.0])]
        self.interval_scan_count = int(projection_cfg.get("interval_scan_count", 4097))

        allowed_names = set(ALLOWED_FUNCTIONS.keys()) | {"x", "pi", "plane_half_size_m"} | set(self.parameters.keys())
        self.expression_code = compile_expression(self.expression_text, allowed_names)
        self.valid_expression_code = (
            compile_expression(self.valid_expression_text, allowed_names) if self.valid_expression_text else None
        )
        self.branch_intervals = self._build_branch_intervals()

    def _build_branch_intervals(self):
        x = torch.linspace(self.x_min_m, self.x_max_m, self.interval_scan_count, dtype=torch.float64)
        _, valid = self.evaluate(x)
        valid_list = valid.detach().cpu().tolist()
        x_list = x.detach().cpu().tolist()

        intervals = []
        start = None
        for index, flag in enumerate(valid_list):
            if flag and start is None:
                start = index
            elif not flag and start is not None:
                if index - start >= 2:
                    intervals.append((x_list[start], x_list[index - 1]))
                start = None
        if start is not None and len(valid_list) - start >= 2:
            intervals.append((x_list[start], x_list[-1]))

        if not intervals:
            raise ValueError("No visible function branches remain after applying the validity mask")
        return intervals

    def scope(self, x):
        scope = dict(ALLOWED_FUNCTIONS)
        scope.update(self.parameters)
        scope["x"] = x
        scope["pi"] = math.pi
        scope["plane_half_size_m"] = self.plane_half_size_m
        return scope

    def _eval_code(self, code, x):
        value = eval(code, {"__builtins__": {}}, self.scope(x))
        if torch.is_tensor(value):
            return value
        return torch.full_like(x, float(value))

    def evaluate(self, x):
        y = self._eval_code(self.expression_code, x)
        valid = torch.isfinite(y)
        valid &= x >= self.x_min_m
        valid &= x <= self.x_max_m
        valid &= y >= self.y_min_m
        valid &= y <= self.y_max_m
        if self.valid_expression_code is not None:
            mask = eval(self.valid_expression_code, {"__builtins__": {}}, self.scope(x))
            if torch.is_tensor(mask):
                mask = mask.to(dtype=torch.bool)
            else:
                mask = torch.full(x.shape, bool(mask), device=x.device, dtype=torch.bool)
            valid &= mask
        return y, valid

    def evaluate_with_derivatives(self, x):
        x_work = x.clone().detach().requires_grad_(True)
        y = self._eval_code(self.expression_code, x_work)
        y_safe = torch.where(torch.isfinite(y), y, torch.zeros_like(y))
        dy = torch.autograd.grad(y_safe.sum(), x_work, create_graph=True)[0]
        dy_safe = torch.where(torch.isfinite(dy), dy, torch.zeros_like(dy))
        d2y = torch.autograd.grad(dy_safe.sum(), x_work, create_graph=False)[0]
        _, valid = self.evaluate(x_work.detach())
        valid &= torch.isfinite(dy.detach())
        valid &= torch.isfinite(d2y.detach())
        return x_work.detach(), y.detach(), dy.detach(), d2y.detach(), valid.detach()

    def interval_tensors(self, device, dtype):
        starts = torch.tensor([item[0] for item in self.branch_intervals], device=device, dtype=dtype)
        ends = torch.tensor([item[1] for item in self.branch_intervals], device=device, dtype=dtype)
        return starts, ends

    def seed_candidates(self, point_x):
        interval_starts, interval_ends = self.interval_tensors(point_x.device, point_x.dtype)
        interval_count = interval_starts.shape[0]

        candidate_parts = []
        lower_parts = []
        upper_parts = []

        def append_candidates(values, lowers, uppers):
            candidate_parts.append(values)
            lower_parts.append(lowers)
            upper_parts.append(uppers)

        if self.local_initial_offsets_m:
            for offset in self.local_initial_offsets_m:
                seed = point_x[:, None] + offset
                append_candidates(
                    torch.maximum(torch.minimum(seed, interval_ends[None, :]), interval_starts[None, :]),
                    interval_starts[None, :].expand(point_x.shape[0], interval_count),
                    interval_ends[None, :].expand(point_x.shape[0], interval_count),
                )

        branch_mid = 0.5 * (interval_starts + interval_ends)
        append_candidates(
            branch_mid[None, :].expand(point_x.shape[0], interval_count),
            interval_starts[None, :].expand(point_x.shape[0], interval_count),
            interval_ends[None, :].expand(point_x.shape[0], interval_count),
        )
        append_candidates(
            interval_starts[None, :].expand(point_x.shape[0], interval_count),
            interval_starts[None, :].expand(point_x.shape[0], interval_count),
            interval_ends[None, :].expand(point_x.shape[0], interval_count),
        )
        append_candidates(
            interval_ends[None, :].expand(point_x.shape[0], interval_count),
            interval_starts[None, :].expand(point_x.shape[0], interval_count),
            interval_ends[None, :].expand(point_x.shape[0], interval_count),
        )

        if self.global_seed_count > 0:
            global_seeds = torch.linspace(
                self.x_min_m,
                self.x_max_m,
                self.global_seed_count,
                dtype=point_x.dtype,
                device=point_x.device,
            )
            global_seeds = global_seeds[None, :, None].expand(point_x.shape[0], self.global_seed_count, interval_count)
            append_candidates(
                torch.maximum(torch.minimum(global_seeds, interval_ends[None, None, :]), interval_starts[None, None, :]).reshape(point_x.shape[0], -1),
                interval_starts[None, None, :].expand(point_x.shape[0], self.global_seed_count, interval_count).reshape(point_x.shape[0], -1),
                interval_ends[None, None, :].expand(point_x.shape[0], self.global_seed_count, interval_count).reshape(point_x.shape[0], -1),
            )

        if not candidate_parts:
            append_candidates(
                torch.maximum(torch.minimum(point_x[:, None], interval_ends[None, :]), interval_starts[None, :]),
                interval_starts[None, :].expand(point_x.shape[0], interval_count),
                interval_ends[None, :].expand(point_x.shape[0], interval_count),
            )

        return torch.cat(candidate_parts, dim=1), torch.cat(lower_parts, dim=1), torch.cat(upper_parts, dim=1)

    def min_distance2(self, point_xy):
        point_x = point_xy[:, 0]
        point_y = point_xy[:, 1]
        candidates, lower_bounds, upper_bounds = self.seed_candidates(point_x)

        for _ in range(self.newton_steps):
            flat_x = candidates.reshape(-1)
            x_eval, y_eval, dy_eval, d2y_eval, valid = self.evaluate_with_derivatives(flat_x)
            x_eval = x_eval.reshape_as(candidates)
            y_eval = y_eval.reshape_as(candidates)
            dy_eval = dy_eval.reshape_as(candidates)
            d2y_eval = d2y_eval.reshape_as(candidates)
            valid = valid.reshape_as(candidates)

            g = (x_eval - point_x[:, None]) + (y_eval - point_y[:, None]) * dy_eval
            gp = 1.0 + dy_eval * dy_eval + (y_eval - point_y[:, None]) * d2y_eval
            step_ok = valid & torch.isfinite(g) & torch.isfinite(gp) & (gp.abs() > 1.0e-6)
            step = torch.where(step_ok, g / gp, torch.zeros_like(g))
            next_x = (x_eval - step).detach()
            candidates = torch.maximum(torch.minimum(next_x, upper_bounds), lower_bounds)

        final_y, final_valid = self.evaluate(candidates.reshape(-1))
        final_y = final_y.reshape_as(candidates)
        final_valid = final_valid.reshape_as(candidates)
        dist2 = (candidates - point_x[:, None]).pow(2) + (final_y - point_y[:, None]).pow(2)
        dist2 = torch.where(final_valid, dist2, torch.full_like(dist2, float("inf")))
        return dist2.min(dim=1).values

    def build_visible_samples(self, sample_count, device):
        x = torch.linspace(self.x_min_m, self.x_max_m, sample_count, device=device)
        x_work = x.clone().detach().requires_grad_(True)
        y = self._eval_code(self.expression_code, x_work)
        y_safe = torch.where(torch.isfinite(y), y, torch.zeros_like(y))
        dy = torch.autograd.grad(y_safe.sum(), x_work, create_graph=False)[0]
        _, valid = self.evaluate(x_work.detach())
        valid &= torch.isfinite(dy.detach())

        x_cpu = x_work.detach().cpu()
        y_cpu = y.detach().cpu()
        dy_cpu = dy.detach().cpu()
        valid_cpu = valid.detach().cpu().tolist()

        polylines = []
        xy_chunks = []
        tangent_chunks = []
        start = None
        for index, flag in enumerate(valid_cpu):
            if flag and start is None:
                start = index
            elif not flag and start is not None:
                if index - start >= 2:
                    x_seg = x_cpu[start:index].to(device)
                    y_seg = y_cpu[start:index].to(device)
                    dy_seg = dy_cpu[start:index].to(device)
                    xy = torch.stack((x_seg, y_seg), dim=-1)
                    tangent = torch.stack((torch.ones_like(dy_seg), dy_seg), dim=-1)
                    tangent = tangent / torch.linalg.norm(tangent, dim=-1, keepdim=True).clamp_min(EPS)
                    polylines.append(xy)
                    xy_chunks.append(xy)
                    tangent_chunks.append(tangent)
                start = None
        if start is not None and len(valid_cpu) - start >= 2:
            x_seg = x_cpu[start:].to(device)
            y_seg = y_cpu[start:].to(device)
            dy_seg = dy_cpu[start:].to(device)
            xy = torch.stack((x_seg, y_seg), dim=-1)
            tangent = torch.stack((torch.ones_like(dy_seg), dy_seg), dim=-1)
            tangent = tangent / torch.linalg.norm(tangent, dim=-1, keepdim=True).clamp_min(EPS)
            polylines.append(xy)
            xy_chunks.append(xy)
            tangent_chunks.append(tangent)

        if not xy_chunks:
            raise ValueError("No visible function branches remain after applying the validity mask")

        return {
            "xy": torch.cat(xy_chunks, dim=0),
            "tangent_xy": torch.cat(tangent_chunks, dim=0),
            "polyline_xy": polylines,
        }


def target_ridge_map(points, target, sigma, intensity_gain):
    chunks = []
    for point_chunk in points.split(target.batch_size, dim=0):
        dist2 = target.min_distance2(point_chunk[:, :2])
        chunks.append(torch.clamp(intensity_gain * torch.exp(-0.5 * dist2 / (sigma * sigma + EPS)), 0.0, 1.0))
    return torch.cat(chunks, dim=0)


def dipole_field_tensor(points, centers, moments):
    relative = points[:, None, :] - centers[None, :, :]
    r2 = (relative * relative).sum(dim=-1).clamp_min(EPS)
    r = torch.sqrt(r2)
    inv_r3 = 1.0 / (r2 * r)
    inv_r5 = inv_r3 / r2
    mdotr = (relative * moments[None, :, :]).sum(dim=-1)
    return 3.0 * relative * mdotr[:, :, None] * inv_r5[:, :, None] - moments[None, :, :] * inv_r3[:, :, None]


def safe_normalize(vectors):
    return vectors / torch.linalg.norm(vectors, dim=-1, keepdim=True).clamp_min(EPS)


def rotate_vectors(vectors, axes, angles):
    axis_norm = torch.linalg.norm(axes, dim=-1, keepdim=True)
    axis_unit = axes / axis_norm.clamp_min(EPS)
    cos_angle = torch.cos(angles)[:, None]
    sin_angle = torch.sin(angles)[:, None]
    rotated = (
        vectors * cos_angle
        + torch.cross(axis_unit, vectors, dim=-1) * sin_angle
        + axis_unit * (axis_unit * vectors).sum(dim=-1, keepdim=True) * (1.0 - cos_angle)
    )
    return torch.where(axis_norm > 1.0e-6, rotated, vectors)


def exact_align_vectors(orientation, field_dir, field_mag, particle_moment, rotational_drag, dwell_time, static_friction_torque):
    cross_term = torch.cross(orientation, field_dir, dim=-1)
    sin_theta = torch.linalg.norm(cross_term, dim=-1).clamp(0.0, 1.0)
    cos_theta = (orientation * field_dir).sum(dim=-1).clamp(-1.0, 1.0)
    torque_magnitude = particle_moment * field_mag * sin_theta
    active_mask = torque_magnitude > static_friction_torque

    angular_rate = particle_moment * field_mag / max(rotational_drag, PHYSICAL_EPS)
    tan_half_theta = sin_theta / (1.0 + cos_theta).clamp_min(EPS)
    theta = torch.atan2(sin_theta, cos_theta)
    theta_new = 2.0 * torch.atan(tan_half_theta * torch.exp(-angular_rate * dwell_time))
    step_rotation = torch.where(active_mask, torch.clamp(theta - theta_new, 0.0, math.pi), torch.zeros_like(theta))
    updated_orientation = rotate_vectors(orientation, cross_term, step_rotation)
    return updated_orientation, step_rotation, active_mask, torque_magnitude


class SequentialOmniMagnetTrajectoryField(torch.nn.Module):
    def __init__(self, config, target_samples, device):
        super().__init__()
        model_cfg = config["model"]
        grid_cfg = config["grid"]
        trajectory_grid = build_fixed_trajectory_grid(model_cfg, grid_cfg["plane_half_size_m"], device)
        target_xy = target_samples["xy"]
        tangent_xy = target_samples["tangent_xy"]
        waypoint_count = trajectory_grid["centers"].shape[0]

        sample_indices = torch.linspace(0, target_xy.shape[0] - 1, waypoint_count, device=device).round().long()
        init_tangent_xy = tangent_xy[sample_indices]

        init_strength = model_cfg["init_moment_strength"]
        init_moment = torch.zeros((waypoint_count, 3), dtype=torch.float32, device=device)
        init_moment[:, :2] = init_strength * init_tangent_xy
        init_moment[:, 2] = -0.20 * init_strength
        self.max_moment_strength = model_cfg["max_moment_strength"]
        self.raw_moment = torch.nn.Parameter(torch.atanh(torch.clamp(init_moment / self.max_moment_strength, -0.999, 0.999)))

        self.optimize_dwell_time = bool(model_cfg.get("optimize_dwell_time", True))
        self.min_dwell_time_s = float(model_cfg.get("min_dwell_time_s", 0.02))
        self.max_dwell_time_s = float(model_cfg.get("max_dwell_time_s", 1.0))
        self.init_dwell_time_s = float(model_cfg.get("init_dwell_time_s", 0.12))
        if self.max_dwell_time_s < self.min_dwell_time_s:
            raise ValueError("max_dwell_time_s must be greater than or equal to min_dwell_time_s")
        dwell_span = max(self.max_dwell_time_s - self.min_dwell_time_s, 1.0e-9)
        init_dwell_ratio = (self.init_dwell_time_s - self.min_dwell_time_s) / dwell_span
        if self.optimize_dwell_time:
            self.raw_dwell_time = torch.nn.Parameter(
                torch.full((waypoint_count,), inverse_sigmoid(init_dwell_ratio), dtype=torch.float32, device=device)
            )
        else:
            self.register_buffer(
                "fixed_dwell_time_s",
                torch.full((waypoint_count,), self.init_dwell_time_s, dtype=torch.float32, device=device),
                persistent=False,
            )

        self.register_buffer("fixed_centers", trajectory_grid["centers"], persistent=False)
        self.register_buffer("waypoint_index", torch.arange(waypoint_count, dtype=torch.long, device=device), persistent=False)
        self.register_buffer("initial_orientation", torch.tensor((0.0, 0.0, 1.0), dtype=torch.float32, device=device), persistent=False)

        self.plane_half_size_m = grid_cfg["plane_half_size_m"]
        self.trajectory_mode = trajectory_grid["mode"]
        self.trajectory_step_m = trajectory_grid["step_m"]
        self.trajectory_step_text = trajectory_grid["step_text"]
        self.trajectory_grid_shape = trajectory_grid["shape"]
        self.trajectory_grid_shape_text = trajectory_grid["shape_text"]
        self.trajectory_xy_half_extent_m = trajectory_grid["xy_half_extent_m"]
        self.trajectory_z_min_m = trajectory_grid["z_min_m"]
        self.trajectory_z_max_m = trajectory_grid["z_max_m"]
        self.trajectory_layer_specs = trajectory_grid["layer_specs"]
        self.particle_moment_magnitude = float(model_cfg.get("particle_moment_magnitude", 1.0))
        self.rotational_drag_coefficient = float(model_cfg.get("rotational_drag_coefficient", 0.1))
        self.static_friction_torque = float(
            model_cfg.get("static_friction_torque", model_cfg.get("max_static_friction_torque", 0.08))
        )
        self.brightness_gamma = model_cfg["brightness_gamma"]
        self.recency_scale = float(model_cfg.get("recency_scale", 0.0))
        self.relaxation_keep = math.exp(-max(self.recency_scale, 0.0))
        self.point_chunk_size = int(model_cfg.get("point_chunk_size", 2048))

    def centers(self):
        return self.fixed_centers

    def moment_vec(self):
        return self.max_moment_strength * torch.tanh(self.raw_moment)

    def dwell_time_s(self):
        if self.optimize_dwell_time:
            return self.min_dwell_time_s + (self.max_dwell_time_s - self.min_dwell_time_s) * torch.sigmoid(self.raw_dwell_time)
        return self.fixed_dwell_time_s

    def total_dwell_time_s(self):
        return self.dwell_time_s().sum()

    def alignment_rate_per_field(self):
        return self.particle_moment_magnitude / max(self.rotational_drag_coefficient, PHYSICAL_EPS)

    def friction_field_threshold(self):
        return self.static_friction_torque / max(self.particle_moment_magnitude, PHYSICAL_EPS)

    def _simulate_chunk(self, points, centers, moments, collect_step_stats=False):
        point_count = points.shape[0]
        waypoint_count = centers.shape[0]
        dwell_times = self.dwell_time_s()
        orientation = self.initial_orientation[None, :].expand(point_count, -1).clone()
        active_dwell_time = points.new_zeros(point_count)
        peak_bxy = points.new_zeros(point_count)

        step_stats = None
        if collect_step_stats:
            stats_dtype = torch.float64
            step_stats = {
                "bxy_sum": torch.zeros(waypoint_count, dtype=stats_dtype, device=points.device),
                "max_bxy": torch.zeros(waypoint_count, dtype=stats_dtype, device=points.device),
                "active_time_sum": torch.zeros(waypoint_count, dtype=stats_dtype, device=points.device),
                "rotation_sum": torch.zeros(waypoint_count, dtype=stats_dtype, device=points.device),
                "brightness_gain_sum": torch.zeros(waypoint_count, dtype=stats_dtype, device=points.device),
            }

        for waypoint_id in range(waypoint_count):
            field_step = dipole_field_tensor(points, centers[waypoint_id : waypoint_id + 1], moments[waypoint_id : waypoint_id + 1])[
                :, 0, :
            ]
            bxy = torch.linalg.norm(field_step[:, :2], dim=-1).clamp_min(EPS)
            bmag = torch.linalg.norm(field_step, dim=-1).clamp_min(EPS)
            field_dir = field_step / bmag[:, None]
            dwell_time = dwell_times[waypoint_id]

            if collect_step_stats:
                prev_inplane = torch.linalg.norm(orientation[:, :2], dim=-1)

            orientation, step_rotation, active_mask, _ = exact_align_vectors(
                orientation,
                field_dir,
                bmag,
                self.particle_moment_magnitude,
                self.rotational_drag_coefficient,
                dwell_time,
                self.static_friction_torque,
            )
            if self.relaxation_keep < 1.0:
                orientation = safe_normalize(
                    self.relaxation_keep * orientation + (1.0 - self.relaxation_keep) * self.initial_orientation[None, :]
                )

            step_active_time = dwell_time * active_mask.to(dtype=points.dtype)
            active_dwell_time = active_dwell_time + step_active_time
            peak_bxy = torch.maximum(peak_bxy, bxy)

            if collect_step_stats:
                current_inplane = torch.linalg.norm(orientation[:, :2], dim=-1)
                step_stats["bxy_sum"][waypoint_id] = bxy.sum().to(torch.float64)
                step_stats["max_bxy"][waypoint_id] = bxy.max().to(torch.float64)
                step_stats["active_time_sum"][waypoint_id] = step_active_time.sum().to(torch.float64)
                step_stats["rotation_sum"][waypoint_id] = step_rotation.sum().to(torch.float64)
                step_stats["brightness_gain_sum"][waypoint_id] = torch.clamp(current_inplane - prev_inplane, min=0.0).sum().to(torch.float64)

        inplane_alignment = torch.linalg.norm(orientation[:, :2], dim=-1).clamp(0.0, 1.0)
        total_dwell_time = dwell_times.sum().clamp_min(EPS)
        activation = torch.clamp(active_dwell_time / total_dwell_time, 0.0, 1.0)
        brightness = inplane_alignment.clamp_min(EPS).pow(self.brightness_gamma)
        result = {
            "brightness": brightness,
            "theta": torch.atan2(orientation[:, 1], orientation[:, 0]),
            "activation": activation,
            "nz": inplane_alignment,
            "total_bxy": peak_bxy,
            "active_time": active_dwell_time,
            "dwell_time_s": dwell_times,
            "total_dwell_time_s": total_dwell_time,
        }
        if step_stats is not None:
            result["step_stats"] = step_stats
        return result

    def forward(self, points):
        centers = self.centers()
        moments = self.moment_vec()
        if points.shape[0] > self.point_chunk_size:
            b_list, t_list, a_list, n_list, p_list, active_list = [], [], [], [], [], []
            for chunk in points.split(self.point_chunk_size):
                r = self._simulate_chunk(chunk, centers, moments)
                b_list.append(r["brightness"])
                t_list.append(r["theta"])
                a_list.append(r["activation"])
                n_list.append(r["nz"])
                p_list.append(r["total_bxy"])
                active_list.append(r["active_time"])
            return {
                "brightness": torch.cat(b_list),
                "theta": torch.cat(t_list),
                "activation": torch.cat(a_list),
                "nz": torch.cat(n_list),
                "total_bxy": torch.cat(p_list),
                "active_time": torch.cat(active_list),
                "centers": centers,
                "moment_vec": moments,
                "dwell_time_s": self.dwell_time_s(),
                "total_dwell_time_s": self.total_dwell_time_s(),
                "waypoint_index": self.waypoint_index,
            }
        result = self._simulate_chunk(points, centers, moments)
        result["centers"] = centers
        result["moment_vec"] = moments
        result["waypoint_index"] = self.waypoint_index
        return result


def summarize_waypoint_contributions(model, points):
    centers = model.centers().detach()
    moments = model.moment_vec().detach()
    dwell_times = model.dwell_time_s().detach()
    waypoint_index = model.waypoint_index.detach().cpu().tolist()
    waypoint_count = centers.shape[0]

    mean_bxy_sum = torch.zeros(waypoint_count, dtype=torch.float64)
    max_bxy = torch.zeros(waypoint_count, dtype=torch.float64)
    mean_active_time_sum = torch.zeros(waypoint_count, dtype=torch.float64)
    mean_rotation_sum = torch.zeros(waypoint_count, dtype=torch.float64)
    mean_brightness_gain_sum = torch.zeros(waypoint_count, dtype=torch.float64)
    total_point_count = 0

    for chunk in points.split(model.point_chunk_size):
        step_stats = model._simulate_chunk(chunk, centers, moments, collect_step_stats=True)["step_stats"]
        mean_bxy_sum += step_stats["bxy_sum"].detach().cpu().to(torch.float64)
        max_bxy = torch.maximum(max_bxy, step_stats["max_bxy"].detach().cpu().to(torch.float64))
        mean_active_time_sum += step_stats["active_time_sum"].detach().cpu().to(torch.float64)
        mean_rotation_sum += step_stats["rotation_sum"].detach().cpu().to(torch.float64)
        mean_brightness_gain_sum += step_stats["brightness_gain_sum"].detach().cpu().to(torch.float64)
        total_point_count += chunk.shape[0]

    centers_cpu = centers.cpu()
    moments_cpu = moments.cpu()
    dwell_times_cpu = dwell_times.cpu()
    stats = []
    for index, waypoint_id in enumerate(waypoint_index):
        moment_norm = float(torch.linalg.norm(moments_cpu[index]).item())
        stats.append(
            {
                "index": waypoint_id,
                "center_mm": [1000.0 * value for value in centers_cpu[index].tolist()],
                "moment": moments_cpu[index].tolist(),
                "moment_norm": moment_norm,
                "dwell_time_s": float(dwell_times_cpu[index].item()),
                "mean_bxy": float(mean_bxy_sum[index].item() / total_point_count),
                "max_bxy": float(max_bxy[index].item()),
                "mean_active_time_s": float(mean_active_time_sum[index].item() / total_point_count),
                "mean_step_rotation": float(mean_rotation_sum[index].item() / total_point_count),
                "mean_brightness_gain": float(mean_brightness_gain_sum[index].item() / total_point_count),
            }
        )
    stats.sort(key=lambda item: item["mean_brightness_gain"], reverse=True)
    return stats


def write_waypoint_contribution_report(output_dir, stats):
    header = (
        "index,center_x_mm,center_y_mm,center_z_mm,moment_x,moment_y,moment_z,moment_norm,dwell_time_s,"
        "mean_bxy,max_bxy,mean_active_time_s,mean_step_rotation,mean_brightness_gain"
    )
    rows = [header]
    for item in stats:
        rows.append(
            ",".join(
                [
                    str(item["index"]),
                    f"{item['center_mm'][0]:.6f}",
                    f"{item['center_mm'][1]:.6f}",
                    f"{item['center_mm'][2]:.6f}",
                    f"{item['moment'][0]:.6e}",
                    f"{item['moment'][1]:.6e}",
                    f"{item['moment'][2]:.6e}",
                    f"{item['moment_norm']:.6e}",
                    f"{item['dwell_time_s']:.6e}",
                    f"{item['mean_bxy']:.6e}",
                    f"{item['max_bxy']:.6e}",
                    f"{item['mean_active_time_s']:.6e}",
                    f"{item['mean_step_rotation']:.6e}",
                    f"{item['mean_brightness_gain']:.6e}",
                ]
            )
        )
    (output_dir / "waypoint_contribution_stats.csv").write_text("\n".join(rows), encoding="utf-8")

    top_items = stats[:10]
    bottom_items = list(reversed(stats[-10:]))
    lines = [
        "top_10_by_mean_brightness_gain:",
    ]
    lines.extend(
        f"index={item['index']:03d}, dwell_time_s={item['dwell_time_s']:.6e}, mean_brightness_gain={item['mean_brightness_gain']:.6e}, mean_step_rotation={item['mean_step_rotation']:.6e}, mean_active_time_s={item['mean_active_time_s']:.6e}"
        for item in top_items
    )
    lines.append("")
    lines.append("bottom_10_by_mean_brightness_gain:")
    lines.extend(
        f"index={item['index']:03d}, dwell_time_s={item['dwell_time_s']:.6e}, mean_brightness_gain={item['mean_brightness_gain']:.6e}, mean_step_rotation={item['mean_step_rotation']:.6e}, mean_active_time_s={item['mean_active_time_s']:.6e}"
        for item in bottom_items
    )
    (output_dir / "waypoint_contribution_summary.txt").write_text("\n".join(lines), encoding="utf-8")


def full_image_mse(predicted, target):
    return torch.mean((predicted - target).pow(2))


def all_finite_tensors(module):
    return all(torch.isfinite(parameter).all() for parameter in module.parameters())


def model_regularization(model, loss_weights):
    centers = model.centers()
    moments = model.moment_vec()

    if centers.requires_grad:
        smoothness = (
            ((centers[1:] - centers[:-1]).pow(2).sum(dim=-1)).mean() if centers.shape[0] > 1 else centers.new_tensor(0.0)
        )
        curvature = (
            (centers[2:] - 2.0 * centers[1:-1] + centers[:-2]).pow(2).sum(dim=-1).mean()
            if centers.shape[0] > 2
            else centers.new_tensor(0.0)
        )
        z_l2 = centers[:, 2].pow(2).mean()
    else:
        smoothness = centers.new_tensor(0.0)
        curvature = centers.new_tensor(0.0)
        z_l2 = centers.new_tensor(0.0)
    moment_l2 = moments.pow(2).mean()
    total_dwell_time = model.total_dwell_time_s()

    return (
        loss_weights["smoothness"] * smoothness
        + loss_weights["curvature"] * curvature
        + loss_weights["moment_l2"] * moment_l2
        + loss_weights["z_l2"] * z_l2
        + loss_weights.get("total_dwell_time", 0.0) * total_dwell_time
    )


def polyline_pixels(sample_xy, plane_half_size_m, render_size):
    x = (sample_xy[:, 0] + plane_half_size_m) / (2.0 * plane_half_size_m) * (render_size - 1)
    y = (plane_half_size_m - sample_xy[:, 1]) / (2.0 * plane_half_size_m) * (render_size - 1)
    return list(zip(x.tolist(), y.tolist()))


def center_pixels(centers, plane_half_size_m, render_size):
    x = (centers[:, 0] + plane_half_size_m) / (2.0 * plane_half_size_m) * (render_size - 1)
    y = (plane_half_size_m - centers[:, 1]) / (2.0 * plane_half_size_m) * (render_size - 1)
    return list(zip(x.tolist(), y.tolist()))


def brightness_color(value):
    weight = clamp(value, 0.0, 1.0) ** 0.88
    dark = (5, 8, 12)
    bright = (245, 214, 118)
    channels = []
    for start, end in zip(dark, bright):
        channels.append(round(start + (end - start) * weight))
    return "#{:02x}{:02x}{:02x}".format(*channels)


def svg_raster(title, description, grid, brightness, polyline=None, markers=None):
    size = grid["size"]
    rects = []
    for (px, py), value in zip(grid["pixels"].tolist(), brightness.tolist()):
        rects.append(
            f'<rect x="{px:.3f}" y="{py:.3f}" width="1.1" height="1.1" fill="{brightness_color(value)}" />'
        )

    overlays = []
    if polyline:
        polyline_list = polyline if isinstance(polyline[0], list) else [polyline]
        for branch in polyline_list:
            path = " ".join(f"{x:.2f},{y:.2f}" for x, y in branch)
            overlays.append(
                f'<polyline points="{path}" fill="none" stroke="#c8d8ef" stroke-width="1.1" opacity="0.58" stroke-dasharray="3 3" />'
            )
    if markers:
        for x, y in markers:
            overlays.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2.1" fill="#ff9f43" opacity="0.85" />')

    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size + 30}" width="900" height="1050">
  <rect width="100%" height="100%" fill="#05080c" />
  <g>{''.join(rects)}</g>
  <g>{''.join(overlays)}</g>
  <rect x="0" y="0" width="{size}" height="{size}" fill="none" stroke="#f1d479" stroke-width="1" opacity="0.55" />
  <text x="8" y="{size + 12}" fill="#f3e5b6" font-family="Georgia, serif" font-size="10">{title}</text>
  <text x="8" y="{size + 22}" fill="#b3b8bc" font-family="Georgia, serif" font-size="6">{description}</text>
</svg>
'''


def function_plot_svg(title, description, size, polylines):
    overlays = []
    for branch in polylines:
        path = " ".join(f"{x:.2f},{y:.2f}" for x, y in branch)
        overlays.append(
            f'<polyline points="{path}" fill="none" stroke="#f1d479" stroke-width="2.1" opacity="0.92" />'
        )
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size + 30}" width="900" height="1050">
  <rect width="100%" height="100%" fill="#05080c" />
  <rect x="0" y="0" width="{size}" height="{size}" fill="none" stroke="#49606a" stroke-width="1" opacity="0.8" />
  <line x1="0" y1="{0.5 * (size - 1):.2f}" x2="{size}" y2="{0.5 * (size - 1):.2f}" stroke="#2a3a43" stroke-width="0.9" opacity="0.85" />
  <line x1="{0.5 * (size - 1):.2f}" y1="0" x2="{0.5 * (size - 1):.2f}" y2="{size}" stroke="#2a3a43" stroke-width="0.9" opacity="0.85" />
  <g>{''.join(overlays)}</g>
  <text x="8" y="{size + 12}" fill="#f3e5b6" font-family="Georgia, serif" font-size="10">{title}</text>
  <text x="8" y="{size + 22}" fill="#b3b8bc" font-family="Georgia, serif" font-size="6">{description}</text>
</svg>
'''


def convergence_svg(history):
    width = 540
    height = 280
    margin = 28
    loss_values = [item[1] for item in history]
    min_loss = min(loss_values)
    max_loss = max(loss_values)
    span = max(max_loss - min_loss, 1.0e-9)
    points = []
    for step, loss_value in history:
        x = margin + (width - 2 * margin) * step / max(history[-1][0], 1)
        y = height - margin - (height - 2 * margin) * (loss_value - min_loss) / span
        points.append((x, y, loss_value))
    polyline = " ".join(f"{x:.2f},{y:.2f}" for x, y, _ in points)
    markers = []
    for x, y, loss_value in points[:: max(1, len(points) // 12)]:
        markers.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3.2" fill="#ffcc67" />')
        markers.append(
            f'<text x="{x + 4:.2f}" y="{y - 6:.2f}" fill="#d0d7db" font-size="10" font-family="Consolas, monospace">{loss_value:.4f}</text>'
        )
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="1080" height="560">
  <rect width="100%" height="100%" fill="#081015" />
  <line x1="{margin}" y1="{height - margin}" x2="{width - margin}" y2="{height - margin}" stroke="#49606a" stroke-width="1" />
  <line x1="{margin}" y1="{margin}" x2="{margin}" y2="{height - margin}" stroke="#49606a" stroke-width="1" />
  <polyline points="{polyline}" fill="none" stroke="#f1d479" stroke-width="2.4" />
  {''.join(markers)}
  <text x="28" y="18" fill="#f3e5b6" font-size="14" font-family="Georgia, serif">Torch Dipole Trajectory Training Loss</text>
</svg>
'''


def write_index(output_dir, best_loss, history, centers, moments, dwell_times, waypoint_index, device_name, target):
    lines = []
    for index, path_id in enumerate(waypoint_index.tolist()):
        center = centers[index].tolist()
        moment = moments[index].tolist()
        dwell_time_s = float(dwell_times[index].item())
        lines.append(
            "<li>"
            f"waypoint={path_id:02d}, center=({1000.0 * center[0]:+.2f}, {1000.0 * center[1]:+.2f}, {1000.0 * center[2]:.2f}) mm, "
            f"moment=({moment[0]:+.3e}, {moment[1]:+.3e}, {moment[2]:+.3e}), dwell_time={dwell_time_s:.4f} s"
            "</li>"
        )

    parameter_lines = "".join(f"<li>{name} = {value:.8g}</li>" for name, value in sorted(target.parameters.items()))
    layer_text = "".join(
        f"<li>z = {1000.0 * item['z_m']:.2f} mm, xy_step = {1000.0 * item['xy_step_m']:.3f} mm, grid = {item['x_count']} x {item['y_count']}</li>"
        for item in target.trajectory_layer_specs
    )
    html = f'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <title>Function Dipole Trajectory Trainer</title>
  <style>
    :root {{
      color-scheme: dark;
      --bg: #060b0e;
      --panel: #0d161c;
      --ink: #f4e4b8;
      --muted: #aeb6b9;
      --line: #243a44;
    }}
    body {{
      margin: 0;
      padding: 28px;
      background: radial-gradient(circle at 10% 0%, #172830 0%, #071015 42%, #030507 100%);
      color: var(--ink);
      font-family: Georgia, "Noto Serif SC", serif;
    }}
    h1 {{ margin: 0 0 12px 0; }}
    p {{ color: var(--muted); line-height: 1.7; max-width: 980px; }}
        .meta {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin: 18px 0; }}
        .meta div {{ background: rgba(13, 22, 28, 0.82); border: 1px solid var(--line); border-radius: 14px; padding: 12px 14px; color: var(--muted); }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 18px; margin-top: 22px; }}
    .card {{ background: linear-gradient(180deg, rgba(15, 26, 32, 0.96), rgba(7, 11, 15, 0.96)); border: 1px solid var(--line); border-radius: 18px; padding: 14px; }}
    .card img {{ width: 100%; border-radius: 12px; border: 1px solid rgba(241, 212, 121, 0.2); background: #05080c; }}
    ol, ul {{ color: var(--muted); line-height: 1.6; }}
    code {{ color: #f1d479; font-family: Consolas, monospace; }}
  </style>
</head>
<body>
  <h1>Function Dipole Trajectory Trainer</h1>
                <p>目标由解析函数直接定义，不再读取 SVG 输入。高斯目标亮度面来自平面点到曲线 <code>y = f(x)</code> 的最近距离，再通过全图 MSE 优化一条单 OmniMagnet 的顺序写入路径。路径点位置固定为右手坐标系下的三维网格顶点，按 <code>x - y - z</code> 顺序遍历；其中美甲工作平面定义为 <code>z = 0</code>，<code>z</code> 轴垂直于美甲平面。轨迹既支持均匀网格，也支持高 z 粗步长、低 z 细步长的金字塔多尺度模式。当前优化变量包括每个固定驻留点的偶极矩 <code>(m_x, m_y, m_z)</code> 和驻留时间 <code>t</code>。转动模型采用硬静摩擦阈值触发和常场精确时间积分，训练时额外对总驻留时间加权惩罚。训练时优先请求 CUDA，但本次实际运行设备是 <code>{device_name}</code>。</p>
  <p>Function expression: <code>{target.expression_text}</code>. Best full-image MSE: {best_loss:.6f}. Logged points: {len(history)}.</p>
    <section class="meta">
                <div>Trajectory mode: {target.trajectory_mode}</div>
                <div>Grid shape: {target.trajectory_grid_shape_text}</div>
                <div>Grid step: {target.trajectory_step_text}</div>
        <div>XY span: {2000.0 * target.trajectory_xy_half_extent_m:.2f} mm x {2000.0 * target.trajectory_xy_half_extent_m:.2f} mm</div>
        <div>Z range: [{1000.0 * target.trajectory_z_min_m:.2f}, {1000.0 * target.trajectory_z_max_m:.2f}] mm</div>
            <div>Total dwell time: {target.total_dwell_time_s:.4f} s</div>
    </section>
        <h2>Trajectory Layers</h2>
        <ul>{layer_text}</ul>
  <div class="grid">
    <article class="card"><img src="input_function_plot.svg" alt="input function plot" /><p>解析输入函数在 1 cm x 1 cm 平面中的可见分支 plot。</p></article>
    <article class="card"><img src="target_ridge.svg" alt="target ridge" /><p>由解析函数距离场生成的高斯目标亮度面。</p></article>
        <article class="card"><img src="fitted_ridge.svg" alt="fitted ridge" /><p>单 OmniMagnet 顺序写入后的拟合结果。橙点是龙门路径驻留点位置。</p></article>
    <article class="card"><img src="residual_map.svg" alt="residual map" /><p>全图绝对残差图。这里每个像素都参与损失，而不是只看亮区域。</p></article>
        <article class="card"><img src="convergence.svg" alt="convergence" /><p>梯度下降收敛曲线。</p></article>
  </div>
        <p>每个路径点的写入统计已输出到 <code>waypoint_contribution_stats.csv</code> 和 <code>waypoint_contribution_summary.txt</code>，可直接检查哪些驻留点几乎没有带来有效旋转或亮度增益。</p>
  <h2>Function Parameters</h2>
  <ul>{parameter_lines}</ul>
    <h2>Optimized Write Waypoints</h2>
  <ol>{''.join(lines)}</ol>
</body>
</html>
'''
    (output_dir / "index.html").write_text(html, encoding="utf-8")


def write_function_description(output_dir, target):
    lines = [f"expression: {target.expression_text}"]
    if target.valid_expression_text:
        lines.append(f"valid_expression: {target.valid_expression_text}")
    lines.append(f"x_range_m: [{target.x_min_m}, {target.x_max_m}]")
    lines.append(f"y_range_m: [{target.y_min_m}, {target.y_max_m}]")
    lines.append(f"trajectory_mode: {target.trajectory_mode}")
    lines.append(f"trajectory_grid_shape: {target.trajectory_grid_shape_text}")
    lines.append(f"trajectory_step: {target.trajectory_step_text}")
    lines.append(f"trajectory_xy_half_extent_m: {target.trajectory_xy_half_extent_m}")
    lines.append(f"trajectory_z_range_m: [{target.trajectory_z_min_m}, {target.trajectory_z_max_m}]")
    lines.append(f"particle_moment_magnitude: {target.particle_moment_magnitude}")
    lines.append(f"rotational_drag_coefficient: {target.rotational_drag_coefficient}")
    lines.append(f"static_friction_torque: {target.static_friction_torque}")
    lines.append(f"alignment_rate_per_field: {target.alignment_rate_per_field}")
    lines.append(f"friction_field_threshold: {target.friction_field_threshold}")
    lines.append(f"dwell_time_range_s: [{target.min_dwell_time_s}, {target.max_dwell_time_s}]")
    lines.append(f"total_dwell_time_s: {target.total_dwell_time_s}")
    for index, item in enumerate(target.trajectory_layer_specs):
        lines.append(
            f"trajectory_layer_{index}: z_m={item['z_m']}, xy_step_m={item['xy_step_m']}, grid={item['x_count']}x{item['y_count']}"
        )
    for name, value in sorted(target.parameters.items()):
        lines.append(f"{name}: {value}")
    (output_dir / "function_definition.txt").write_text("\n".join(lines), encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser(description="Train a sequential OmniMagnet write trajectory from an analytic function target.")
    parser.add_argument("--config", default="function_dipole_trajectory_config.yaml", help="Path to YAML config file.")
    return parser.parse_args()


def main():
    args = parse_args()
    config_path = Path(args.config).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))

    torch.manual_seed(config["seed"])
    device = resolve_device(config["device_preference"], config.get("device_ids"))
    output_dir = config_path.parent / config["output_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)

    optimize_grid = build_grid(config["grid"]["optimize_size"], config["grid"]["plane_half_size_m"], device)
    render_grid = build_grid(config["grid"]["render_size"], config["grid"]["plane_half_size_m"], device)

    target = AnalyticGraphTarget(config)
    target_samples = target.build_visible_samples(target.init_sample_count, device)
    plot_samples = target.build_visible_samples(target.plot_sample_count, device)

    target_optimize = target_ridge_map(
        optimize_grid["points"],
        target,
        config["target"]["blur_sigma_m"],
        config["target"]["intensity_gain"],
    )
    target_render = target_ridge_map(
        render_grid["points"],
        target,
        config["target"]["blur_sigma_m"],
        config["target"]["intensity_gain"],
    )

    model = SequentialOmniMagnetTrajectoryField(config, target_samples, device)
    target.trajectory_mode = model.trajectory_mode
    target.trajectory_grid_shape = model.trajectory_grid_shape
    target.trajectory_grid_shape_text = model.trajectory_grid_shape_text
    target.trajectory_step_m = model.trajectory_step_m
    target.trajectory_step_text = model.trajectory_step_text
    target.trajectory_xy_half_extent_m = model.trajectory_xy_half_extent_m
    target.trajectory_z_min_m = model.trajectory_z_min_m
    target.trajectory_z_max_m = model.trajectory_z_max_m
    target.trajectory_layer_specs = model.trajectory_layer_specs
    target.particle_moment_magnitude = model.particle_moment_magnitude
    target.rotational_drag_coefficient = model.rotational_drag_coefficient
    target.static_friction_torque = model.static_friction_torque
    target.alignment_rate_per_field = model.alignment_rate_per_field()
    target.friction_field_threshold = model.friction_field_threshold()
    target.min_dwell_time_s = model.min_dwell_time_s
    target.max_dwell_time_s = model.max_dwell_time_s
    optimizer = torch.optim.Adam(model.parameters(), lr=config["optimizer"]["learning_rate"])
    # optimizer = torch.optim.SGD(model.parameters(), lr=config["optimizer"]["learning_rate"])

    history = []
    best_loss = float("inf")
    best_state = None
    patience = 0

    max_steps = config["optimizer"]["steps"]
    print_every = config["optimizer"]["print_every"]
    early_stop_patience = config["optimizer"]["early_stop_patience"]
    min_delta = config["optimizer"]["min_delta"]
    max_grad_norm = config["optimizer"]["max_grad_norm"]
    loss_weights = config["loss_weights"]

    for step in range(max_steps):
        optimizer.zero_grad(set_to_none=True)
        forward = model(optimize_grid["points"])
        data_loss = full_image_mse(forward["brightness"], target_optimize)
        reg_loss = model_regularization(model, loss_weights)
        loss = loss_weights["full_image_mse"] * data_loss + reg_loss
        if not torch.isfinite(loss):
            print(f"non_finite_loss at step={step:04d}")
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        optimizer.step()

        if not all_finite_tensors(model):
            print(f"non_finite_parameters at step={step:04d}")
            break

        loss_value = float(loss.detach().cpu().item())
        history.append((step, loss_value))

        if loss_value + min_delta < best_loss:
            best_loss = loss_value
            best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
            patience = 0
        else:
            patience += 1

        if step % print_every == 0 or step == max_steps - 1:
            print(
                f"step={step:04d} loss={loss_value:.6f} "
                f"data={float(data_loss.detach().cpu().item()):.6f} device={device.type}"
            )

        if patience >= early_stop_patience:
            print(f"early_stop at step={step:04d} best_loss={best_loss:.6f}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    with torch.no_grad():
        fitted = model(render_grid["points"])
        brightness = fitted["brightness"].detach().cpu()
        centers = fitted["centers"].detach().cpu()
        moments = fitted["moment_vec"].detach().cpu()
        dwell_times = fitted["dwell_time_s"].detach().cpu()
        waypoint_index = fitted["waypoint_index"].detach().cpu()
        target.total_dwell_time_s = float(fitted["total_dwell_time_s"].detach().cpu().item())
        residual = (target_render.detach().cpu() - brightness).abs()
        contribution_stats = summarize_waypoint_contributions(model, render_grid["points"])

    polyline = [
        polyline_pixels(poly.detach().cpu(), config["grid"]["plane_half_size_m"], config["grid"]["render_size"])
        for poly in plot_samples["polyline_xy"]
    ]
    markers = center_pixels(centers, config["grid"]["plane_half_size_m"], config["grid"]["render_size"])
    render_grid_cpu = {"size": render_grid["size"], "pixels": render_grid["pixels"].detach().cpu()}

    (output_dir / "input_function_plot.svg").write_text(
        function_plot_svg(
            title="Input analytic function",
            description="Visible branches of the configured analytic target y = f(x).",
            size=render_grid_cpu["size"],
            polylines=polyline,
        ),
        encoding="utf-8",
    )
    (output_dir / "target_ridge.svg").write_text(
        svg_raster(
            title="Analytic target ridge",
            description="Blurred brightness target generated from point-to-curve distance.",
            grid=render_grid_cpu,
            brightness=target_render.detach().cpu(),
            polyline=polyline,
        ),
        encoding="utf-8",
    )
    (output_dir / "fitted_ridge.svg").write_text(
        svg_raster(
            title="Sequential OmniMagnet fit",
            description="Training result with sequential write waypoints and full-image loss.",
            grid=render_grid_cpu,
            brightness=brightness,
            polyline=polyline,
            markers=markers,
        ),
        encoding="utf-8",
    )
    (output_dir / "residual_map.svg").write_text(
        svg_raster(
            title="Absolute residual map",
            description="Per-pixel residual over the full 1 cm x 1 cm plane.",
            grid=render_grid_cpu,
            brightness=residual,
            polyline=polyline,
        ),
        encoding="utf-8",
    )
    (output_dir / "convergence.svg").write_text(convergence_svg(history), encoding="utf-8")
    (output_dir / "optimized_waypoints.txt").write_text(
        "\n".join(
            f"waypoint={int(path_id):02d}, center=({1000.0 * center[0]:+.3f}, {1000.0 * center[1]:+.3f}, {1000.0 * center[2]:.3f}) mm, "
            f"moment=({moment[0]:+.4e}, {moment[1]:+.4e}, {moment[2]:+.4e}), dwell_time={dwell_time:.5f} s"
            for path_id, center, moment, dwell_time in zip(
                waypoint_index.tolist(), centers.tolist(), moments.tolist(), dwell_times.tolist()
            )
        ),
        encoding="utf-8",
    )
    write_index(output_dir, best_loss, history, centers, moments, dwell_times, waypoint_index, device.type, target)
    write_function_description(output_dir, target)
    write_waypoint_contribution_report(output_dir, contribution_stats)

    print(f"best_loss={best_loss:.6f}")
    print(f"device={device.type}")
    print(f"trajectory_mode={model.trajectory_mode}")
    print(f"trajectory_grid_shape={model.trajectory_grid_shape_text}")
    print(f"waypoints={model.centers().shape[0]}")
    print(f"alignment_rate_per_field={model.alignment_rate_per_field():.6e}")
    print(f"friction_field_threshold={model.friction_field_threshold():.6e}")
    print(f"total_dwell_time_s={float(model.total_dwell_time_s().detach().cpu().item()):.6f}")
    print(f"expression={target.expression_text}")
    print(f"output_dir={output_dir}")


if __name__ == "__main__":
    main()
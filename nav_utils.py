import torch
import torch.nn as nn
import wandb
from typing import Iterable, Union
from tensordict.tensordict import TensorDict
from omni_drones.utils.torchrl import RenderCallback
from torchrl.envs.utils import ExplorationType, set_exploration_type
import math


class ValueNorm(nn.Module):
    def __init__(
        self,
        input_shape: Union[int, Iterable],
        beta=0.995,
        epsilon=1e-5,
    ) -> None:
        super().__init__()

        self.input_shape = (
            torch.Size(input_shape)
            if isinstance(input_shape, Iterable)
            else torch.Size((input_shape,))
        )
        self.epsilon = epsilon
        self.beta = beta

        self.running_mean: torch.Tensor
        self.running_mean_sq: torch.Tensor
        self.debiasing_term: torch.Tensor
        self.register_buffer("running_mean", torch.zeros(input_shape))
        self.register_buffer("running_mean_sq", torch.zeros(input_shape))
        self.register_buffer("debiasing_term", torch.tensor(0.0))

        self.reset_parameters()

    def reset_parameters(self):
        self.running_mean.zero_()
        self.running_mean_sq.zero_()
        self.debiasing_term.zero_()

    def running_mean_var(self):
        debiased_mean = self.running_mean / self.debiasing_term.clamp(min=self.epsilon)
        debiased_mean_sq = self.running_mean_sq / self.debiasing_term.clamp(
            min=self.epsilon
        )
        debiased_var = (debiased_mean_sq - debiased_mean**2).clamp(min=1e-2)
        return debiased_mean, debiased_var

    def _check_input_shape(self, input_vector: torch.Tensor):
        actual_shape = input_vector.shape[-len(self.input_shape) :]
        if actual_shape != self.input_shape:
            raise ValueError(
                f"Expected trailing shape {self.input_shape}, got {actual_shape}"
            )

    @torch.no_grad()
    def update(self, input_vector: torch.Tensor):
        self._check_input_shape(input_vector)
        dim = tuple(range(input_vector.dim() - len(self.input_shape)))
        batch_mean = input_vector.mean(dim=dim)
        batch_sq_mean = (input_vector**2).mean(dim=dim)

        weight = self.beta

        self.running_mean.mul_(weight).add_(batch_mean * (1.0 - weight))
        self.running_mean_sq.mul_(weight).add_(batch_sq_mean * (1.0 - weight))
        self.debiasing_term.mul_(weight).add_(1.0 * (1.0 - weight))

    def normalize(self, input_vector: torch.Tensor):
        self._check_input_shape(input_vector)
        mean, var = self.running_mean_var()
        out = (input_vector - mean) / torch.sqrt(var)
        return out

    def denormalize(self, input_vector: torch.Tensor):
        self._check_input_shape(input_vector)
        mean, var = self.running_mean_var()
        out = input_vector * torch.sqrt(var) + mean
        return out


class IndependentBeta(torch.distributions.Independent):
    arg_constraints = {
        "alpha": torch.distributions.constraints.positive,
        "beta": torch.distributions.constraints.positive,
    }

    def __init__(self, alpha, beta, validate_args=None):
        beta_dist = torch.distributions.Beta(alpha, beta)
        super().__init__(beta_dist, 1, validate_args=validate_args)


class BetaActor(nn.Module):
    def __init__(self, action_dim: int) -> None:
        super().__init__()

        self.hidden_layer = nn.Sequential(
            nn.LazyLinear(72),
            nn.LayerNorm(72),
            nn.LeakyReLU(0.01),
            nn.Dropout(0.05),
            nn.Linear(72, 36),
            nn.LayerNorm(36),
            nn.LeakyReLU(0.01),
            nn.Dropout(0.05),
        )

        self.alpha_transition = nn.Sequential(nn.Linear(36, 18), nn.Tanh())
        self.beta_transition = nn.Sequential(nn.Linear(36, 18), nn.Tanh())
        self.alpha_layer = nn.Linear(18, action_dim)
        self.beta_layer = nn.Linear(18, action_dim)
        self.alpha_softplus = nn.Softplus()
        self.beta_softplus = nn.Softplus()

    def forward(self, features: torch.Tensor):
        x = self.hidden_layer(features)
        alpha_feat = self.alpha_transition(x)
        beta_feat = self.beta_transition(x)
        alpha = 2.0 + self.alpha_softplus(self.alpha_layer(alpha_feat)) + 1e-6
        beta = 2.0 + self.beta_softplus(self.beta_layer(beta_feat)) + 1e-6
        return alpha, beta


class GAE(nn.Module):
    def __init__(self, gamma, lmbda):
        super().__init__()
        self.register_buffer("gamma", torch.tensor(gamma))
        self.register_buffer("lmbda", torch.tensor(lmbda))
        self.gamma: torch.Tensor
        self.lmbda: torch.Tensor

    def forward(
        self,
        reward: torch.Tensor,
        terminated: torch.Tensor,
        value: torch.Tensor,
        next_value: torch.Tensor,
    ):
        num_steps = terminated.shape[1]
        advantages = torch.zeros_like(reward)
        not_done = 1 - terminated.float()
        gae = 0
        for step in reversed(range(num_steps)):
            delta = (
                reward[:, step]
                + self.gamma * next_value[:, step] * not_done[:, step]
                - value[:, step]
            )
            advantages[:, step] = gae = delta + (
                self.gamma * self.lmbda * not_done[:, step] * gae
            )
        returns = advantages + value
        return advantages, returns


def make_batch(tensordict: TensorDict, num_minibatches: int):
    tensordict = tensordict.reshape(-1)
    perm = torch.randperm(
        (tensordict.shape[0] // num_minibatches) * num_minibatches,
        device=tensordict.device,
    ).reshape(num_minibatches, -1)
    for indices in perm:
        yield tensordict[indices]


@torch.no_grad()
def evaluate(
    env,
    policy,
    cfg,
    seed: int = 0,
    exploration_type: ExplorationType = ExplorationType.MEAN,
):
    env.eval()
    env.set_seed(seed)

    should_record = bool(cfg.get("eval", {}).get("record", False))
    render_callback = RenderCallback(interval=2) if should_record else None
    if should_record:
        env.enable_render(True)

    max_steps = cfg.get("eval", {}).get("steps") or env.max_episode_length
    with set_exploration_type(exploration_type):
        rollout_kwargs = {
            "max_steps": max_steps,
            "policy": policy,
            "auto_reset": True,
            "break_when_any_done": False,
            "return_contiguous": False,
        }
        if render_callback is not None:
            rollout_kwargs["callback"] = render_callback
        trajs = env.rollout(**rollout_kwargs)

    if should_record:
        env.enable_render(not cfg.headless)
    env.reset()

    done = trajs.get(("next", "done"))
    done_any = done.long().any(dim=1)
    first_done = torch.argmax(done.long(), dim=1).cpu()
    fallback_index = torch.full_like(first_done, done.shape[1] - 1)
    first_done = torch.where(
        done_any.cpu().squeeze(-1), first_done.squeeze(-1), fallback_index.squeeze(-1)
    )

    def take_first_episode(tensor: torch.Tensor):
        indices = first_done.reshape(first_done.shape + (1,) * (tensor.ndim - 2))
        return torch.take_along_dim(tensor, indices, dim=1).reshape(-1)

    traj_stats = {
        k: take_first_episode(v) for k, v in trajs[("next", "stats")].cpu().items()
    }

    info = {"stats." + k: torch.mean(v.float()).item() for k, v in traj_stats.items()}

    if should_record and render_callback is not None:
        info["recording"] = wandb.Video(
            render_callback.get_video_array(axes="t c h w"),
            fps=0.5 / (cfg.sim.dt * cfg.sim.substeps),
            format="mp4",
        )
    env.train()
    return info


def project_to_goal_frame(vec, goal_direction):
    if len(vec.size()) == 1:
        vec = vec.unsqueeze(0)

    goal_direction_x = goal_direction / goal_direction.norm(dim=-1, keepdim=True)
    z_direction = torch.tensor([0, 0, 1.0], device=vec.device)

    goal_direction_y = torch.cross(
        z_direction.expand_as(goal_direction_x), goal_direction_x
    )
    goal_direction_y /= goal_direction_y.norm(dim=-1, keepdim=True)

    goal_direction_z = torch.cross(goal_direction_x, goal_direction_y)
    goal_direction_z /= goal_direction_z.norm(dim=-1, keepdim=True)

    n = vec.size(0)
    if len(vec.size()) == 3:
        vec_x_new = torch.bmm(
            vec.view(n, vec.shape[1], 3), goal_direction_x.view(n, 3, 1)
        )
        vec_y_new = torch.bmm(
            vec.view(n, vec.shape[1], 3), goal_direction_y.view(n, 3, 1)
        )
        vec_z_new = torch.bmm(
            vec.view(n, vec.shape[1], 3), goal_direction_z.view(n, 3, 1)
        )
    else:
        vec_x_new = torch.bmm(vec.view(n, 1, 3), goal_direction_x.view(n, 3, 1))
        vec_y_new = torch.bmm(vec.view(n, 1, 3), goal_direction_y.view(n, 3, 1))
        vec_z_new = torch.bmm(vec.view(n, 1, 3), goal_direction_z.view(n, 3, 1))

    vec_new = torch.cat((vec_x_new, vec_y_new, vec_z_new), dim=-1)

    return vec_new


def body_to_world_yaw_frame(vec: torch.Tensor, quat: torch.Tensor) -> torch.Tensor:
    """Rotate a body-frame vector into the world frame using yaw only."""

    if quat.ndim == vec.ndim + 1:
        quat = quat.squeeze(-2)

    euler_angles = quaternion_to_euler(quat)
    yaw = euler_angles[2]

    vx_body = vec[..., 0]
    vy_body = vec[..., 1]
    vz_body = vec[..., 2]

    cos_yaw = torch.cos(yaw)
    sin_yaw = torch.sin(yaw)

    vx_world = vx_body * cos_yaw - vy_body * sin_yaw
    vy_world = vx_body * sin_yaw + vy_body * cos_yaw

    vz_world = vz_body

    return torch.stack([vx_world, vy_world, vz_world], dim=-1)


def world_to_body_frame(vec: torch.Tensor, quat: torch.Tensor) -> torch.Tensor:
    """Rotate a world-frame vector into the body frame with a quaternion."""

    if quat.ndim == vec.ndim + 1:
        quat = quat.squeeze(-2)

    quat_normalized = quat / torch.norm(quat, dim=-1, keepdim=True).clamp(min=1e-9)

    q_w = quat_normalized[..., 0]

    q_vec = -quat_normalized[..., 1:]

    t = 2 * torch.cross(q_vec, vec, dim=-1)
    rotated_vec = vec + q_w.unsqueeze(-1) * t + torch.cross(q_vec, t, dim=-1)

    return rotated_vec


def construct_input(start, end):
    input = []
    for n in range(start, end):
        input.append(f"{n}")
    return "(" + "|".join(input) + ")"


def quaternion_to_euler(quat):
    """Convert a quaternion to roll, pitch, and yaw."""
    w, x, y, z = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]

    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = torch.atan2(sinr_cosp, cosr_cosp)

    sinp = 2 * (w * y - z * x)
    pitch = torch.where(
        torch.abs(sinp) >= 1, torch.sign(sinp) * (torch.pi / 2), torch.asin(sinp)
    )

    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = torch.atan2(siny_cosp, cosy_cosp)

    return roll, pitch, yaw


class PositionalEncoding(nn.Module):
    """Sinusoidal encoding for elapsed LiDAR timesteps."""

    def __init__(self, d_model: int, max_len: int = 20):
        super().__init__()
        self.d_model = d_model
        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)
        )

        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        return self.pe[x.long()].squeeze(1)

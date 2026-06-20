import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict.tensordict import TensorDict
from tensordict.nn import TensorDictModuleBase, TensorDictModule
from torchrl.modules import ProbabilisticActor
from nav_utils import (
    ValueNorm,
    GAE,
    make_batch,
    IndependentBeta,
    BetaActor,
    body_to_world_yaw_frame,
)

from models.policy import FullModel, TIME_STEPS, STATE_DIM
import torch.optim.lr_scheduler as lr_scheduler
import wandb


class PPO(TensorDictModuleBase):
    def __init__(self, cfg, observation_spec, action_spec, device):
        super().__init__()

        self.cfg = cfg
        self.device = device
        self.training = True
        self.action_dim = action_spec.shape[-1]

        self.gamma = getattr(cfg, "gamma", 0.995)
        self.gae_lambda = getattr(cfg, "gae_lambda", 0.95)
        self.gae = GAE(self.gamma, self.gae_lambda)
        self.value_norm = ValueNorm(1).to(self.device)

        self._build_networks(observation_spec)

        self.critic_loss_fn = nn.HuberLoss(delta=10)

        self.encoder_opt = torch.optim.AdamW(
            self.encoder.parameters(),
            lr=cfg.feature_extractor.learning_rate,
            weight_decay=2e-4,
        )
        self.actor_opt = torch.optim.AdamW(
            self.actor.parameters(), lr=cfg.actor.learning_rate, weight_decay=2e-4
        )
        self.critic_opt = torch.optim.AdamW(
            self.critic.parameters(), lr=cfg.critic.learning_rate, weight_decay=1e-4
        )

        encoder_scheduler_name = "CosineAnnealingLR"
        encoder_scheduler_params = {"T_max": 4000, "eta_min": 5e-6}

        actor_scheduler_name = "CosineAnnealingLR"
        actor_scheduler_params = {"T_max": 4000, "eta_min": 6e-6}

        critic_scheduler_name = "CosineAnnealingLR"
        critic_scheduler_params = {"T_max": 4000, "eta_min": 5e-5}

        warmup_steps = 180

        encoder_main_params = {**encoder_scheduler_params}
        encoder_main_scheduler = getattr(lr_scheduler, encoder_scheduler_name)(
            self.encoder_opt, **encoder_main_params
        )
        encoder_warmup_scheduler = lr_scheduler.LinearLR(
            self.encoder_opt,
            start_factor=0.01,
            end_factor=1.0,
            total_iters=warmup_steps,
        )
        self.encoder_scheduler = lr_scheduler.SequentialLR(
            self.encoder_opt,
            schedulers=[encoder_warmup_scheduler, encoder_main_scheduler],
            milestones=[warmup_steps],
        )

        actor_main_scheduler = getattr(lr_scheduler, actor_scheduler_name)(
            self.actor_opt, **actor_scheduler_params
        )
        actor_warmup_scheduler = lr_scheduler.LinearLR(
            self.actor_opt, start_factor=0.01, end_factor=1.0, total_iters=warmup_steps
        )
        self.actor_scheduler = lr_scheduler.SequentialLR(
            self.actor_opt,
            schedulers=[actor_warmup_scheduler, actor_main_scheduler],
            milestones=[warmup_steps],
        )

        critic_main_scheduler = getattr(lr_scheduler, critic_scheduler_name)(
            self.critic_opt, **critic_scheduler_params
        )
        critic_warmup_scheduler = lr_scheduler.LinearLR(
            self.critic_opt, start_factor=0.01, end_factor=1.0, total_iters=warmup_steps
        )
        self.critic_scheduler = lr_scheduler.SequentialLR(
            self.critic_opt,
            schedulers=[critic_warmup_scheduler, critic_main_scheduler],
            milestones=[warmup_steps],
        )

        self.clip_ratio = getattr(cfg.actor, "clip_ratio", 0.1)
        self.entropy_coef = getattr(cfg, "entropy_loss_coefficient", 0.01)

        action_limit = getattr(cfg.actor, "action_limit", [15.0, 2.0, 2.0, 1.0])
        if hasattr(action_limit, "__iter__"):
            self.action_limit = torch.tensor(list(action_limit), device=device)
        else:
            self.action_limit = float(action_limit)
        self.value_clip_ratio = getattr(cfg.critic, "clip_ratio", 0.1)

    def _build_networks(self, observation_spec):
        """Build policy, critic, and feature encoder modules."""

        fake_batch = observation_spec.zero((1,))
        fake_input = fake_batch["agents", "observation"]
        batch_shape = fake_input[("lidar_buffer",)].shape[:-3]

        fake_point_clouds = torch.zeros(
            *batch_shape, TIME_STEPS, 60, 6, device=self.device
        )
        fake_aux_data = torch.zeros(
            *batch_shape, TIME_STEPS, STATE_DIM, device=self.device
        )

        self.encoder = FullModel().to(self.device)
        with torch.no_grad():
            feature = self.encoder(fake_point_clouds, fake_aux_data)
            feature_input = TensorDict({}, batch_shape)
            feature_input.set("_feature", feature.detach())

        self.actor = ProbabilisticActor(
            TensorDictModule(
                BetaActor(self.action_dim), ["_feature"], ["alpha", "beta"]
            ),
            in_keys=["alpha", "beta"],
            out_keys=[("agents", "action_normalized")],
            distribution_class=IndependentBeta,
            return_log_prob=True,
        ).to(self.device)

        self.critic = TensorDictModule(
            nn.Sequential(
                nn.LazyLinear(128),
                nn.LayerNorm(128),
                nn.ReLU(),
                nn.Linear(128, 64),
                nn.LayerNorm(64),
                nn.ReLU(),
                nn.Linear(64, 1),
            ),
            ["_feature"],
            ["state_value"],
        ).to(self.device)

        self.actor(feature_input)
        self.critic(feature_input)

        def init_(module):
            if isinstance(module, nn.Linear):
                nn.init.orthogonal_(module.weight, 0.01)
                nn.init.constant_(module.bias, 0.0)

        self.actor.apply(init_)
        self.critic.apply(init_)

    def extract_features(self, tensordict):
        """Extract observation features."""
        point_clouds = tensordict[("agents", "observation", "lidar")]
        state_data = tensordict[("agents", "observation", "state")]
        feature = self.encoder(point_clouds, state_data)
        tensordict.set("_feature", feature)
        return tensordict

    def __call__(self, tensordict):
        """Run policy inference and write actions into the TensorDict."""

        tensordict = self.extract_features(tensordict)

        self.actor(tensordict)
        self.critic(tensordict)

        tensordict = self._process_actions(tensordict)
        return tensordict

    def _process_actions(self, tensordict):
        """Scale policy outputs into velocity-controller commands."""
        if ("agents", "action_normalized") not in tensordict.keys(include_nested=True):
            raise KeyError("action_normalized not found in tensordict")

        action_normalized = tensordict["agents", "action_normalized"]
        if action_normalized is None:
            raise ValueError("action_normalized is None")

        velocity_normalized = 2 * action_normalized[..., 0:3] - 1
        action_limit = self.action_limit.to(action_normalized.device)
        velocity_body = velocity_normalized * action_limit[0:3]

        state = tensordict[("agents", "observation", "state")]
        quat = state[..., 3:7]
        velocity_world = body_to_world_yaw_frame(velocity_body, quat)

        tensordict["agents", "action"] = velocity_world
        tensordict["agents", "actionforstate"] = velocity_body
        return tensordict

    def train(self, tensordict):
        if isinstance(tensordict, bool):
            mode = tensordict
            self.training = mode

            for module in self.children():
                module.train(mode)
            return self
        """Update the policy on one rollout batch."""

        tensordict = self._compute_returns(tensordict)

        infos = []
        for epoch in range(self.cfg.training_epoch_num):

            batch = make_batch(tensordict, self.cfg.num_minibatches)
            for minibatch in batch:
                infos.append(self._update(minibatch))

            self.encoder_scheduler.step()
            self.actor_scheduler.step()
            self.critic_scheduler.step()
            if wandb.run:
                wandb.log(
                    {
                        "Encoder LR": self.encoder_opt.param_groups[0]["lr"],
                        "Actor LR": self.actor_opt.param_groups[0]["lr"],
                        "Critic LR": self.critic_opt.param_groups[0]["lr"],
                    }
                )

        infos = torch.stack(infos).to_tensordict()
        infos = infos.apply(torch.mean, batch_size=[])
        return {k: v.item() for k, v in infos.items()}

    # GAE is computed on normalized value targets while NaNs are treated as hard failures.
    def _compute_returns(self, tensordict):
        """Compute returns and generalized advantage estimates."""

        next_tensordict = tensordict["next"]
        with torch.no_grad():

            next_tensordict = self.extract_features(next_tensordict)
            next_values = self.critic(next_tensordict)["state_value"]

        rewards = tensordict["next", "agents", "reward"]
        dones = tensordict["next", "terminated"]
        values = tensordict["state_value"]

        values = self.value_norm.denormalize(values)
        next_values = self.value_norm.denormalize(next_values)

        if torch.isnan(rewards).any():
            raise FloatingPointError("NaN detected in PPO rewards")

        values = values.clamp(-1e6, 1e6)
        next_values = next_values.clamp(-1e6, 1e6)

        adv, ret = self.gae(rewards, dones, values, next_values)

        if torch.isnan(adv).any() or torch.isnan(ret).any():
            raise FloatingPointError("NaN detected in PPO advantages or returns")

        adv_std = adv.std()
        if adv_std > 1e-6:
            adv = (adv - adv.mean()) / adv_std
        else:
            adv = adv - adv.mean()

        self.value_norm.update(ret)
        ret = self.value_norm.normalize(ret)

        tensordict.set("adv", adv)
        tensordict.set("ret", ret)
        return tensordict

    def _update(self, tensordict):
        """Apply one PPO optimization step."""
        tensordict = self.extract_features(tensordict)

        dist = self.actor.get_dist(tensordict)
        log_probs = dist.log_prob(tensordict[("agents", "action_normalized")])
        entropy = dist.entropy()

        previous_log_probs = tensordict["sample_log_prob"]
        ratio = torch.exp(log_probs - previous_log_probs).unsqueeze(-1)
        if torch.isnan(ratio).any():
            raise FloatingPointError("NaN detected in PPO probability ratio")

        ratio = ratio.clamp(0.0, 10.0)
        adv = tensordict["adv"].clamp(-10.0, 10.0)

        surr1 = adv * ratio
        surr2 = adv * ratio.clamp(1.0 - self.clip_ratio, 1.0 + self.clip_ratio)
        policy_loss = -torch.mean(torch.min(surr1, surr2)) * self.action_dim
        entropy_loss = -self.entropy_coef * torch.mean(entropy)

        previous_values = tensordict["state_value"]
        returns = tensordict["ret"]
        current_values = self.critic(tensordict)["state_value"]

        clipped_values = previous_values + (current_values - previous_values).clamp(
            -self.value_clip_ratio, self.value_clip_ratio
        )
        value_loss1 = self.critic_loss_fn(returns, current_values)
        value_loss2 = self.critic_loss_fn(returns, clipped_values)
        value_loss = torch.max(value_loss1, value_loss2)

        loss = policy_loss + entropy_loss + value_loss
        if torch.isnan(loss):
            raise FloatingPointError("NaN detected in PPO loss")

        for opt in [self.encoder_opt, self.actor_opt, self.critic_opt]:
            opt.zero_grad(set_to_none=True)

        loss.backward()

        max_grad_norm = 1.0
        actor_grad_norm = nn.utils.clip_grad_norm_(
            self.actor.parameters(), max_grad_norm
        )
        critic_grad_norm = nn.utils.clip_grad_norm_(
            self.critic.parameters(), max_grad_norm
        )
        encoder_grad_norm = nn.utils.clip_grad_norm_(
            self.encoder.parameters(), max_grad_norm
        )

        for opt in [self.encoder_opt, self.actor_opt, self.critic_opt]:
            opt.step()

        explained_var = 1 - F.mse_loss(current_values, returns) / returns.var().clamp(
            min=1e-7
        )

        return TensorDict(
            {
                "policy_loss": policy_loss,
                "value_loss": value_loss,
                "entropy": entropy_loss,
                "actor_grad_norm": actor_grad_norm,
                "critic_grad_norm": critic_grad_norm,
                "encoder_grad_norm": encoder_grad_norm,
                "explained_var": explained_var,
                "ratio_mean": ratio.mean(),
                "ratio_std": ratio.std(),
            },
            [],
        )

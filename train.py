import os
import logging
import hydra
import torch
import wandb

from tqdm import tqdm
from omegaconf import OmegaConf

from omni_drones import init_simulation_app
from torchrl.envs.utils import ExplorationType
from omni_drones.utils.torchrl import SyncDataCollector
from omni_drones.utils.torchrl.transforms import VelController
from omni_drones.utils.wandb import init_wandb
from omni_drones.utils.torchrl import EpisodeStats

from setproctitle import setproctitle
from torchrl.envs.transforms import TransformedEnv, Compose


from ppo import PPO
from omni_drones.controllers.lee_position_controller import LeePositionController


def checkpoint_state(policy, frames):
    return {
        "policy_state_dict": policy.state_dict(),
        "value_norm_state_dict": policy.value_norm.state_dict(),
        "encoder_opt_state_dict": policy.encoder_opt.state_dict(),
        "actor_opt_state_dict": policy.actor_opt.state_dict(),
        "critic_opt_state_dict": policy.critic_opt.state_dict(),
        "encoder_scheduler_state_dict": policy.encoder_scheduler.state_dict(),
        "actor_scheduler_state_dict": policy.actor_scheduler.state_dict(),
        "critic_scheduler_state_dict": policy.critic_scheduler.state_dict(),
        "frames": frames,
    }


@hydra.main(version_base=None, config_path=".", config_name="train")
def main(cfg):
    OmegaConf.register_new_resolver("eval", eval)
    OmegaConf.resolve(cfg)
    OmegaConf.set_struct(cfg, False)
    simulation_app = init_simulation_app(cfg)
    run = init_wandb(cfg)
    setproctitle(run.name)
    logging.info(OmegaConf.to_yaml(cfg))

    from navigation_env import NavigationEnv

    base_env = NavigationEnv(cfg)

    controller = LeePositionController(9.81, cfg.drone.uav_params).to(base_env.device)
    transformed_env = TransformedEnv(
        base_env, Compose(VelController(controller, yaw_control=False))
    ).train()

    policy = PPO(
        cfg.algo,
        transformed_env.observation_spec,
        transformed_env.action_spec,
        device=base_env.device,
    )

    frames_per_batch = transformed_env.num_envs * int(cfg.algo.train_every)
    total_frames = cfg.get("total_frames", -1) // frames_per_batch * frames_per_batch
    max_iters = cfg.get("max_iters", -1)
    save_interval = cfg.get("save_interval", -1)

    episode_stats_keys = [
        k
        for k in transformed_env.observation_spec.keys(True, True)
        if isinstance(k, tuple) and k[0] == "stats"
    ]
    episode_stats = EpisodeStats(episode_stats_keys)

    collector = SyncDataCollector(
        transformed_env,
        policy=policy,
        frames_per_batch=frames_per_batch,
        total_frames=total_frames,
        device=cfg.sim.device,
        return_same_td=True,
        exploration_type=ExplorationType.RANDOM,
    )

    pbar = tqdm(collector)

    for i, data in enumerate(pbar):
        info = {"env_frames": collector._frames, "rollout_fps": collector._fps}

        train_loss_stats = policy.train(data)
        info.update(train_loss_stats)

        episode_stats.add(data.to_tensordict())
        if len(episode_stats) >= transformed_env.num_envs:
            stats = {
                "train/"
                + (".".join(k) if isinstance(k, tuple) else k): torch.mean(
                    v.float()
                ).item()
                for k, v in episode_stats.pop().items(True, True)
            }
            info.update(stats)

        if save_interval > 0 and i % save_interval == 0:
            ckpt_path = os.path.join(run.dir, f"checkpoint_{collector._frames}.pt")
            torch.save(checkpoint_state(policy, collector._frames), ckpt_path)
            logging.info(f"Saved checkpoint to {str(ckpt_path)}")

        run.log(info)
        logging.info(
            OmegaConf.to_yaml({k: v for k, v in info.items() if isinstance(v, float)})
        )
        pbar.set_postfix({"rollout_fps": collector._fps, "frames": collector._frames})

        if max_iters > 0 and i >= max_iters - 1:
            break

    ckpt_path = os.path.join(run.dir, "checkpoint_final.pt")
    torch.save(checkpoint_state(policy, collector._frames), ckpt_path)

    model_artifact = wandb.Artifact(
        f"{cfg.task.name}-{cfg.algo.name.lower()}",
        type="model",
        description=f"{cfg.task.name}-{cfg.algo.name.lower()}",
        metadata=dict(cfg),
    )

    model_artifact.add_file(ckpt_path)
    wandb.save(ckpt_path)
    run.log_artifact(model_artifact)

    logging.info(f"Saved checkpoint to {str(ckpt_path)}")

    wandb.finish()

    simulation_app.close()


if __name__ == "__main__":
    main()

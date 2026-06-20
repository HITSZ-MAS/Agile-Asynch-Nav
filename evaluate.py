import logging
import os
import hydra
import torch
import wandb

from omegaconf import OmegaConf

from omni_drones import init_simulation_app
from torchrl.envs.utils import ExplorationType
from omni_drones.utils.torchrl.transforms import VelController
from omni_drones.utils.wandb import init_wandb

from setproctitle import setproctitle
from torchrl.envs.transforms import TransformedEnv, Compose


from ppo import PPO
from nav_utils import evaluate

import time
from omni_drones.controllers.lee_position_controller import LeePositionController


@hydra.main(version_base=None, config_path=".", config_name="eval")
def main(cfg):

    OmegaConf.register_new_resolver("eval", eval)
    OmegaConf.resolve(cfg)
    OmegaConf.set_struct(cfg, False)

    if not cfg.get("eval", {}).get("enabled", False):
        logging.info("[NavRL]: Evaluation mode not enabled in config. Exiting.")
        return

    checkpoint_path = cfg.eval.get("checkpoint_path")
    if checkpoint_path is None or not os.path.exists(checkpoint_path):
        raise FileNotFoundError(
            f"Checkpoint path not specified or not found for evaluation: {checkpoint_path}"
        )

    logging.info(OmegaConf.to_yaml(cfg))

    cfg.wandb.name = (
        f"eval-{os.path.basename(checkpoint_path).split('.')[0]}-{int(time.time())}"
    )
    cfg.wandb.group = cfg.get("wandb", {}).get("group", "evaluation")
    run = init_wandb(cfg)
    setproctitle(run.name)
    logging.info(f"[NavRL]: Starting evaluation for checkpoint: {checkpoint_path}")

    simulation_app = init_simulation_app(cfg)

    from navigation_env import NavigationEnv

    base_env = NavigationEnv(cfg)

    controller = LeePositionController(9.81, cfg.drone.uav_params).to(base_env.device)
    transformed_env = TransformedEnv(
        base_env, Compose(VelController(controller, yaw_control=False))
    )
    transformed_env.eval()
    base_env.eval()
    logging.info("[NavRL]: Environment set to evaluation mode.")

    policy = PPO(
        cfg.algo,
        transformed_env.observation_spec,
        transformed_env.action_spec,
        device=base_env.device,
    )
    logging.info("[NavRL]: Policy model created.")

    logging.info(f"[NavRL]: Loading policy weights from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=base_env.device)

    if isinstance(checkpoint, dict) and "policy_state_dict" in checkpoint:
        policy_state_dict = checkpoint["policy_state_dict"]
    else:
        policy_state_dict = checkpoint

    policy.load_state_dict(policy_state_dict, strict=True)

    if isinstance(checkpoint, dict) and "value_norm_state_dict" in checkpoint:
        policy.value_norm.load_state_dict(checkpoint["value_norm_state_dict"])

    logging.info("[NavRL]: Checkpoint loaded.")

    policy.eval()
    logging.info("[NavRL]: Policy set to evaluation mode.")

    logging.info("[NavRL]: Starting evaluation run...")

    with torch.no_grad():

        eval_info = evaluate(
            env=transformed_env,
            policy=policy,
            seed=cfg.seed,
            cfg=cfg,
            exploration_type=ExplorationType.MEAN,
        )

    logging.info("[NavRL]: Evaluation run finished.")

    eval_info_logged = {f"eval/{k}": v for k, v in eval_info.items()}
    run.log(eval_info_logged, step=0)

    logging.info("\nEvaluation Results:")
    if "eval/recording" in eval_info_logged:
        del eval_info_logged["eval/recording"]
    logging.info(OmegaConf.to_yaml(eval_info_logged))

    wandb.finish()
    simulation_app.close()


if __name__ == "__main__":
    main()

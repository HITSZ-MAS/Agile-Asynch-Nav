import torch
import torch.nn.functional as F
import einops
import numpy as np
from tensordict.tensordict import TensorDict, TensorDictBase
from torchrl.data import (
    UnboundedContinuousTensorSpec,
    CompositeSpec,
    DiscreteTensorSpec,
)
from omni_drones.envs.isaac_env import IsaacEnv
import omni.isaac.lab.sim as sim_utils
from omni_drones.robots.drone import MultirotorBase
from omni.isaac.lab.assets import AssetBaseCfg
from omni.isaac.lab.terrains import (
    TerrainImporterCfg,
    TerrainImporter,
    TerrainGeneratorCfg,
    HfDiscreteObstaclesTerrainCfg,
)
from omni_drones.utils.torch import euler_to_quaternion
from omni.isaac.lab.sensors import RayCaster, RayCasterCfg, patterns
from omni.isaac.core.utils.viewports import set_camera_view
from nav_utils import (
    project_to_goal_frame,
    construct_input,
    quaternion_to_euler,
    world_to_body_frame,
    PositionalEncoding,
)
import omni.isaac.core.utils.prims as prim_utils
import omni.isaac.lab.utils.math as math_utils
from omni.isaac.lab.assets import RigidObject, RigidObjectCfg
import time

from models.policy import ACTION_DIM, TIME_STEPS


LIDAR_FREQUENCY = 10
DOWNRATE = 4

BASE_STATE_DIM = 16
TIME_ENCODING_DIM = 4
STATE_DIM = BASE_STATE_DIM + TIME_ENCODING_DIM


def downsample_lidar_scan(
    lidar_scan, kernel_size=(DOWNRATE, DOWNRATE), stride=(DOWNRATE, DOWNRATE)
):
    downsampled_scan = F.max_pool2d(lidar_scan, kernel_size=kernel_size, stride=stride)

    return downsampled_scan


class NavigationEnv(IsaacEnv):

    def __init__(self, cfg):
        reward_cfg = cfg.get("reward", {})
        self.max_velocity_value = float(reward_cfg.get("max_velocity", 2.5))
        self.optimal_velocity_value = float(reward_cfg.get("optimal_velocity", 2.0))
        self.min_velocity_value = float(reward_cfg.get("min_velocity", 1.5))
        self.static_collision_distance = float(
            reward_cfg.get("static_collision_distance", 0.32)
        )
        self.velocity_gaussian_scale = float(
            reward_cfg.get("velocity_gaussian_scale", 0.6)
        )
        self.velocity_gaussian_sharpness = float(
            reward_cfg.get("velocity_gaussian_sharpness", 2.0)
        )
        self.distance_reward_epsilon = float(
            reward_cfg.get("distance_reward_epsilon", 1.0)
        )
        self.distance_reward_scale = float(
            reward_cfg.get("distance_reward_scale", 100.0)
        )
        self.distance_reward_offset = float(
            reward_cfg.get("distance_reward_offset", 15.0)
        )
        self.max_pitch_roll_rad = (
            float(reward_cfg.get("max_pitch_roll_deg", 30.0)) * torch.pi / 180.0
        )
        self.reward_vel_weight = float(reward_cfg.get("reward_vel_weight", 6.5))
        self.reward_safety_static_weight = float(
            reward_cfg.get("reward_safety_static_weight", 5.5)
        )
        self.penalty_height_weight = float(reward_cfg.get("penalty_height_weight", 8.0))
        self.penalty_velocity_weight = float(
            reward_cfg.get("penalty_velocity_weight", 0.2)
        )
        self.penalty_pitch_roll_weight = float(
            reward_cfg.get("penalty_pitch_roll_weight", 0.5)
        )
        self.goal_horizontal_threshold = float(
            reward_cfg.get("goal_horizontal_threshold", 1.0)
        )
        self.goal_vertical_threshold = float(
            reward_cfg.get("goal_vertical_threshold", 0.6)
        )
        self.min_altitude = float(reward_cfg.get("min_altitude", 0.4))
        self.max_altitude = float(reward_cfg.get("max_altitude", 3.8))
        self.collision_penalty = float(reward_cfg.get("collision_penalty", -10500.0))
        self.goal_bonus = float(reward_cfg.get("goal_bonus", 6000.0))
        self.altitude_violation_penalty = float(
            reward_cfg.get("altitude_violation_penalty", -3000.0)
        )

        self.lidar_range = cfg.sensor.lidar_range
        self.lidar_vfov = (
            max(-89.0, cfg.sensor.lidar_vfov[0]),
            min(89.0, cfg.sensor.lidar_vfov[1]),
        )
        self.lidar_vbeams = cfg.sensor.lidar_vbeams
        self.lidar_hres = cfg.sensor.lidar_hres
        self.lidar_hbeams = int(360 / self.lidar_hres)

        self.downrate = DOWNRATE

        self.lidar_hbeams_down = int(self.lidar_hbeams / self.downrate)
        self.lidar_vbeams_down = int(self.lidar_vbeams / self.downrate)

        super().__init__(cfg, cfg.headless)
        self.time_encoder = PositionalEncoding(
            d_model=TIME_ENCODING_DIM, max_len=LIDAR_FREQUENCY + 2
        ).to(self.device)

        self.drone.initialize()
        self.init_vels = torch.zeros_like(self.drone.get_velocities())

        self.steps_since_last_lidar = torch.zeros(self.num_envs, 1, device=self.device)
        self.lidar_update_counter = 0

        self.max_velocity = torch.full(
            (self.num_envs, 1), self.max_velocity_value, device=self.device
        )
        self.optimal_velocity = torch.full(
            (self.num_envs, 1), self.optimal_velocity_value, device=self.device
        )
        self.min_velocity = torch.full(
            (self.num_envs, 1), self.min_velocity_value, device=self.device
        )

        ray_caster_cfg = RayCasterCfg(
            prim_path="/World/envs/env_.*/Hummingbird_0/base_link",
            offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.0)),
            attach_yaw_only=False,
            pattern_cfg=patterns.BpearlPatternCfg(
                horizontal_res=self.lidar_hres,
                vertical_ray_angles=torch.linspace(*self.lidar_vfov, self.lidar_vbeams),
            ),
            debug_vis=False,
            mesh_prim_paths=["/World/ground"],
        )
        self.lidar = RayCaster(ray_caster_cfg)
        self.lidar._initialize_impl()
        self.lidar_resolution = (self.lidar_hbeams, self.lidar_vbeams)

        self.lidar_buffer = torch.zeros(
            self.num_envs,
            TIME_STEPS,
            self.lidar_hbeams_down,
            self.lidar_vbeams_down,
            device=self.device,
        )
        self.drone_state = torch.zeros(self.num_envs, 1, STATE_DIM, device=self.device)
        self.state_buffer = torch.zeros(
            self.num_envs, TIME_STEPS, STATE_DIM, device=self.device
        )
        self.prev_drone_angular_vel = torch.zeros(self.num_envs, 3, device=self.device)
        self.action = torch.zeros(self.num_envs, 1, ACTION_DIM, device=self.device)

        with torch.device(self.device):
            self.target_pos = torch.zeros(self.num_envs, 1, 3)

            self.target_dir = torch.zeros(self.num_envs, 1, 3)
            self.height_range = torch.zeros(self.num_envs, 1, 2)

    def _design_scene(self):

        drone_model = MultirotorBase.REGISTRY[self.cfg.drone.model_name]
        cfg = drone_model.cfg_cls()
        self.drone = drone_model(cfg=cfg)
        self.drone.spawn(translations=[(0.0, 0.0, 2.0)])

        light = AssetBaseCfg(
            prim_path="/World/light",
            spawn=sim_utils.DistantLightCfg(color=(0.75, 0.75, 0.75), intensity=3000.0),
        )
        sky_light = AssetBaseCfg(
            prim_path="/World/skyLight",
            spawn=sim_utils.DomeLightCfg(color=(0.2, 0.2, 0.3), intensity=2000.0),
        )
        light.spawn.func(light.prim_path, light.spawn, light.init_state.pos)
        sky_light.spawn.func(sky_light.prim_path, sky_light.spawn)

        cfg_ground = sim_utils.GroundPlaneCfg(
            color=(0.1, 0.1, 0.1), size=(300.0, 1200.0)
        )
        cfg_ground.func(
            "/World/defaultGroundPlane", cfg_ground, translation=(0, 0, 0.01)
        )

        self.map_range = [12.2, 1120, 4.5]

        terrain_cfg = TerrainImporterCfg(
            num_envs=self.num_envs,
            env_spacing=0.0,
            prim_path="/World/ground",
            terrain_type="generator",
            terrain_generator=TerrainGeneratorCfg(
                seed=40728,
                size=(self.map_range[0] * 2 - 0.1, self.map_range[1] * 2),
                border_width=5.0,
                num_rows=1,
                num_cols=1,
                horizontal_scale=0.1,
                vertical_scale=0.1,
                slope_threshold=0.75,
                use_cache=False,
                color_scheme="height",
                sub_terrains={
                    "obstacles": HfDiscreteObstaclesTerrainCfg(
                        horizontal_scale=0.1,
                        vertical_scale=0.1,
                        border_width=4.0,
                        num_obstacles=self.cfg.env.num_obstacles,
                        obstacle_height_mode="range",
                        obstacle_width_range=(0.4, 0.8),
                        obstacle_height_range=[1.0, 1.5, 2.0, 4.0, 6.0],
                        obstacle_height_probability=[0.1, 0.15, 0.20, 0.55],
                        platform_width=0.0,
                    ),
                },
            ),
            visual_material=None,
            max_init_terrain_level=None,
            collision_group=-1,
            debug_vis=False,
        )
        TerrainImporter(terrain_cfg)

        if self.cfg.env_dyn.num_obstacles == 0:
            return

        N_w = 4
        N_h = 2
        max_obs_width = 1.0
        self.max_obs_3d_height = 1.0
        self.max_obs_2d_height = 5.0
        self.dyn_obs_width_res = max_obs_width / float(N_w)
        dyn_obs_category_num = N_w * N_h
        self.dyn_obs_num_of_each_category = int(
            self.cfg.env_dyn.num_obstacles / dyn_obs_category_num
        )
        self.cfg.env_dyn.num_obstacles = (
            self.dyn_obs_num_of_each_category * dyn_obs_category_num
        )

        self.dyn_obs_list = []
        self.dyn_obs_state = torch.zeros(
            (self.cfg.env_dyn.num_obstacles, 13),
            dtype=torch.float,
            device=self.device,
        )
        self.dyn_obs_state[:, 3] = 1.0
        self.dyn_obs_goal = torch.zeros(
            (self.cfg.env_dyn.num_obstacles, 3),
            dtype=torch.float,
            device=self.device,
        )
        self.dyn_obs_origin = torch.zeros(
            (self.cfg.env_dyn.num_obstacles, 3),
            dtype=torch.float,
            device=self.device,
        )
        self.dyn_obs_vel = torch.zeros(
            (self.cfg.env_dyn.num_obstacles, 3),
            dtype=torch.float,
            device=self.device,
        )
        self.dyn_obs_step_count = 0
        self.dyn_obs_size = torch.zeros(
            (self.cfg.env_dyn.num_obstacles, 3), dtype=torch.float, device=self.device
        )

        def check_pos_validity(prev_pos_list, curr_pos, adjusted_obs_dist):
            for prev_pos in prev_pos_list:
                if np.linalg.norm(curr_pos - prev_pos) <= adjusted_obs_dist:
                    return False
            return True

        obs_dist = 2 * np.sqrt(
            self.map_range[0] * self.map_range[1] / self.cfg.env_dyn.num_obstacles
        )
        curr_obs_dist = obs_dist
        prev_pos_list = []
        cuboid_category_num = cylinder_category_num = int(dyn_obs_category_num / N_h)
        for category_idx in range(cuboid_category_num + cylinder_category_num):

            for origin_idx in range(self.dyn_obs_num_of_each_category):

                start_time = time.time()
                while True:
                    ox = np.random.uniform(
                        low=-self.map_range[0], high=self.map_range[0]
                    )
                    oy = np.random.uniform(
                        low=-self.map_range[1], high=self.map_range[1]
                    )
                    if category_idx < cuboid_category_num:
                        oz = np.random.uniform(low=0.0, high=self.map_range[2])
                    else:
                        oz = self.max_obs_2d_height / 2.0
                    curr_pos = np.array([ox, oy])
                    valid = check_pos_validity(prev_pos_list, curr_pos, curr_obs_dist)
                    curr_time = time.time()
                    if curr_time - start_time > 0.1:
                        curr_obs_dist *= 0.8
                        start_time = time.time()
                    if valid:
                        prev_pos_list.append(curr_pos)
                        break
                curr_obs_dist = obs_dist
                origin = [ox, oy, oz]
                self.dyn_obs_origin[
                    origin_idx + category_idx * self.dyn_obs_num_of_each_category
                ] = torch.tensor(origin, dtype=torch.float, device=self.device)
                self.dyn_obs_state[
                    origin_idx + category_idx * self.dyn_obs_num_of_each_category, :3
                ] = torch.tensor(origin, dtype=torch.float, device=self.device)
                prim_utils.create_prim(
                    f"/World/Origin{origin_idx+category_idx*self.dyn_obs_num_of_each_category}",
                    "Xform",
                    translation=origin,
                )

            origin_pattern = construct_input(
                category_idx * self.dyn_obs_num_of_each_category,
                (category_idx + 1) * self.dyn_obs_num_of_each_category,
            )

            if category_idx < cuboid_category_num:

                obs_width = width = float(category_idx + 1) * max_obs_width / float(N_w)
                obs_height = self.max_obs_3d_height
                cuboid_cfg = RigidObjectCfg(
                    prim_path=f"/World/Origin{origin_pattern}/Cuboid",
                    spawn=sim_utils.CuboidCfg(
                        size=[width, width, self.max_obs_3d_height],
                        rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                        mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
                        collision_props=sim_utils.CollisionPropertiesCfg(
                            collision_enabled=False
                        ),
                        visual_material=sim_utils.PreviewSurfaceCfg(
                            diffuse_color=(0.0, 1.0, 0.0), metallic=0.2
                        ),
                    ),
                    init_state=RigidObjectCfg.InitialStateCfg(),
                )
                dynamic_obstacle = RigidObject(cfg=cuboid_cfg)
            else:
                radius = (
                    float(category_idx - cuboid_category_num + 1)
                    * max_obs_width
                    / float(N_w)
                    / 2.0
                )
                obs_width = radius * 2
                obs_height = self.max_obs_2d_height

                cylinder_cfg = RigidObjectCfg(
                    prim_path=f"/World/Origin{origin_pattern}/Cylinder",
                    spawn=sim_utils.CylinderCfg(
                        radius=radius,
                        height=self.max_obs_2d_height,
                        rigid_props=sim_utils.RigidBodyPropertiesCfg(),
                        mass_props=sim_utils.MassPropertiesCfg(mass=1.0),
                        collision_props=sim_utils.CollisionPropertiesCfg(
                            collision_enabled=False
                        ),
                        visual_material=sim_utils.PreviewSurfaceCfg(
                            diffuse_color=(0.0, 1.0, 0.0), metallic=0.2
                        ),
                    ),
                    init_state=RigidObjectCfg.InitialStateCfg(),
                )
                dynamic_obstacle = RigidObject(cfg=cylinder_cfg)
            self.dyn_obs_list.append(dynamic_obstacle)
            self.dyn_obs_size[
                category_idx
                * self.dyn_obs_num_of_each_category : (category_idx + 1)
                * self.dyn_obs_num_of_each_category
            ] = torch.tensor(
                [obs_width, obs_width, obs_height],
                dtype=torch.float,
                device=self.device,
            )

    def move_dynamic_obstacle(self):

        dyn_obs_goal_dist = (
            torch.sqrt(
                torch.sum((self.dyn_obs_state[:, :3] - self.dyn_obs_goal) ** 2, dim=1)
            )
            if self.dyn_obs_step_count != 0
            else torch.zeros(self.dyn_obs_state.size(0), device=self.device)
        )
        dyn_obs_new_goal_mask = dyn_obs_goal_dist < 0.5

        num_new_goal = torch.sum(dyn_obs_new_goal_mask)
        sample_x_local = -self.cfg.env_dyn.local_range[
            0
        ] + 2.0 * self.cfg.env_dyn.local_range[0] * torch.rand(
            num_new_goal, 1, dtype=torch.float, device=self.device
        )
        sample_y_local = -self.cfg.env_dyn.local_range[
            1
        ] + 2.0 * self.cfg.env_dyn.local_range[1] * torch.rand(
            num_new_goal, 1, dtype=torch.float, device=self.device
        )
        sample_z_local = -self.cfg.env_dyn.local_range[
            1
        ] + 2.0 * self.cfg.env_dyn.local_range[2] * torch.rand(
            num_new_goal, 1, dtype=torch.float, device=self.device
        )
        sample_goal_local = torch.cat(
            [sample_x_local, sample_y_local, sample_z_local], dim=1
        )

        self.dyn_obs_goal[dyn_obs_new_goal_mask] = (
            self.dyn_obs_origin[dyn_obs_new_goal_mask] + sample_goal_local
        )

        self.dyn_obs_goal[:, 0] = torch.clamp(
            self.dyn_obs_goal[:, 0], min=-self.map_range[0], max=self.map_range[0]
        )
        self.dyn_obs_goal[:, 1] = torch.clamp(
            self.dyn_obs_goal[:, 1], min=-self.map_range[1], max=self.map_range[1]
        )
        self.dyn_obs_goal[:, 2] = torch.clamp(
            self.dyn_obs_goal[:, 2], min=0.0, max=self.map_range[2]
        )
        self.dyn_obs_goal[int(self.dyn_obs_goal.size(0) / 2) :, 2] = (
            self.max_obs_2d_height / 2.0
        )

        if self.dyn_obs_step_count % int(2.0 / self.cfg.sim.dt) == 0:
            self.dyn_obs_vel_norm = self.cfg.env_dyn.vel_range[0] + (
                self.cfg.env_dyn.vel_range[1] - self.cfg.env_dyn.vel_range[0]
            ) * torch.rand(
                self.dyn_obs_vel.size(0), 1, dtype=torch.float, device=self.device
            )
            self.dyn_obs_vel = (
                self.dyn_obs_vel_norm
                * (self.dyn_obs_goal - self.dyn_obs_state[:, :3])
                / torch.norm(
                    (self.dyn_obs_goal - self.dyn_obs_state[:, :3]), dim=1, keepdim=True
                )
            )

        self.dyn_obs_state[:, :3] += self.dyn_obs_vel * self.cfg.sim.dt

        for category_idx, dynamic_obstacle in enumerate(self.dyn_obs_list):
            dynamic_obstacle.write_root_state_to_sim(
                self.dyn_obs_state[
                    category_idx
                    * self.dyn_obs_num_of_each_category : (category_idx + 1)
                    * self.dyn_obs_num_of_each_category
                ]
            )
            dynamic_obstacle.write_data_to_sim()
            dynamic_obstacle.update(self.cfg.sim.dt)

        self.dyn_obs_step_count += 1

    # IsaacEnv calls this hook once after scene construction to register TorchRL specs.
    def _set_specs(self):
        observation_dim = STATE_DIM
        num_dim_each_dyn_obs_state = 10

        self.observation_spec = CompositeSpec(
            {
                "agents": CompositeSpec(
                    {
                        "observation": CompositeSpec(
                            {
                                "state": UnboundedContinuousTensorSpec(
                                    (observation_dim,), device=self.device
                                ),
                                "state_buffer": UnboundedContinuousTensorSpec(
                                    (TIME_STEPS, STATE_DIM), device=self.device
                                ),
                                "lidar": UnboundedContinuousTensorSpec(
                                    (1, self.lidar_hbeams_down, self.lidar_vbeams_down),
                                    device=self.device,
                                ),
                                "lidar_buffer": UnboundedContinuousTensorSpec(
                                    (
                                        TIME_STEPS,
                                        self.lidar_hbeams_down,
                                        self.lidar_vbeams_down,
                                    ),
                                    device=self.device,
                                ),
                                "direction": UnboundedContinuousTensorSpec(
                                    (1, 3), device=self.device
                                ),
                                "dynamic_obstacle": UnboundedContinuousTensorSpec(
                                    (
                                        1,
                                        self.cfg.feature_extractor.dyn_obs_num,
                                        num_dim_each_dyn_obs_state,
                                    ),
                                    device=self.device,
                                ),
                            }
                        ),
                    }
                ).expand(self.num_envs)
            },
            shape=[self.num_envs],
            device=self.device,
        )

        self.action_spec = (
            CompositeSpec(
                {
                    "agents": CompositeSpec(
                        {
                            "action": self.drone.action_spec,
                        }
                    )
                }
            )
            .expand(self.num_envs)
            .to(self.device)
        )

        self.reward_spec = (
            CompositeSpec(
                {
                    "agents": CompositeSpec(
                        {"reward": UnboundedContinuousTensorSpec((1,))}
                    )
                }
            )
            .expand(self.num_envs)
            .to(self.device)
        )

        self.done_spec = (
            CompositeSpec(
                {
                    "done": DiscreteTensorSpec(2, (1,), dtype=torch.bool),
                    "terminated": DiscreteTensorSpec(2, (1,), dtype=torch.bool),
                    "truncated": DiscreteTensorSpec(2, (1,), dtype=torch.bool),
                }
            )
            .expand(self.num_envs)
            .to(self.device)
        )

        stats_spec = (
            CompositeSpec(
                {
                    "return": UnboundedContinuousTensorSpec(1),
                    "episode_len": UnboundedContinuousTensorSpec(1),
                    "reach_goal": UnboundedContinuousTensorSpec(1),
                    "collision": UnboundedContinuousTensorSpec(1),
                    "below_bound": UnboundedContinuousTensorSpec(1),
                    "above_bound": UnboundedContinuousTensorSpec(1),
                    "truncated": UnboundedContinuousTensorSpec(1),
                    "reward_safety_static": UnboundedContinuousTensorSpec(1),
                    "reward_vel": UnboundedContinuousTensorSpec(1),
                    "penalty_height": UnboundedContinuousTensorSpec(1),
                    "penalty_attitude_rate": UnboundedContinuousTensorSpec(1),
                    "time_reward": UnboundedContinuousTensorSpec(1),
                    "penalty_velocity": UnboundedContinuousTensorSpec(1),
                    "reward_distance_to_goal": UnboundedContinuousTensorSpec(1),
                    "penalty_pitch_roll": UnboundedContinuousTensorSpec(1),
                    "progress_ratio": UnboundedContinuousTensorSpec(1),
                }
            )
            .expand(self.num_envs)
            .to(self.device)
        )

        info_spec = (
            CompositeSpec(
                {
                    "drone_state": UnboundedContinuousTensorSpec(
                        (self.drone.n, STATE_DIM - 1), device=self.device
                    ),
                }
            )
            .expand(self.num_envs)
            .to(self.device)
        )
        self.observation_spec["stats"] = stats_spec
        self.observation_spec["info"] = info_spec
        self.stats = stats_spec.zero()
        self.info = info_spec.zero()

    def reset_target(self, env_ids: torch.Tensor):
        heights = (
            1.7
            + torch.rand(env_ids.size(0), dtype=torch.float, device=self.device) * 0.5
        )
        self.target_pos[env_ids, 0, 2] = heights
        self.target_pos[env_ids, 0, 0] = 12
        self.target_pos[env_ids, 0, 1] = (
            -1010
            + torch.rand(env_ids.size(0), dtype=torch.float, device=self.device) * 2020
        )

    def _reset_idx(self, env_ids: torch.Tensor):
        self.drone._reset_idx(env_ids, self.training)
        self.reset_target(env_ids)
        pos = torch.zeros(len(env_ids), 1, 3, device=self.device)
        heights = (
            1.5
            + torch.rand(env_ids.size(0), dtype=torch.float, device=self.device) * 1.0
        )
        pos[:, 0, 2] = heights
        pos[:, 0, 0] = -10
        pos[:, 0, 1] = (
            self.target_pos[env_ids, 0, 1]
            + torch.rand(env_ids.size(0), dtype=torch.float, device=self.device) * 12
        )

        new_optimal_vel_for_reset_envs = (
            2.0 + torch.rand(len(env_ids), 1, device=self.device) * 0.00
        )
        self.optimal_velocity[env_ids] = new_optimal_vel_for_reset_envs
        self.max_velocity[env_ids] = new_optimal_vel_for_reset_envs * 1.4
        self.min_velocity[env_ids] = new_optimal_vel_for_reset_envs * 0.75

        self.target_dir[env_ids] = self.target_pos[env_ids] - pos

        rpy = torch.zeros(len(env_ids), 1, 3, device=self.device)
        diff = self.target_pos[env_ids] - pos
        facing_yaw = torch.atan2(diff[..., 1], diff[..., 0])
        rpy[..., 2] = facing_yaw

        rot = euler_to_quaternion(rpy)
        self.drone.set_world_poses(pos, rot, env_ids)
        self.drone.set_velocities(self.init_vels[env_ids], env_ids)
        self.height_range[env_ids, 0, 0] = torch.min(
            pos[:, 0, 2], self.target_pos[env_ids, 0, 2]
        )
        self.height_range[env_ids, 0, 1] = torch.max(
            pos[:, 0, 2], self.target_pos[env_ids, 0, 2]
        )

        self.stats[env_ids] = 0.0
        self.lidar_buffer[env_ids] = 0.0
        self.state_buffer[env_ids] = 0.0
        self.steps_since_last_lidar[env_ids] = 0.0

    # IsaacEnv calls this hook at every physics substep before advancing simulation.
    def _pre_sim_step(self, tensordict: TensorDictBase):
        actions = tensordict[("agents", "action")]
        self.action = actions

        self.drone.apply_action(actions)

    def _post_sim_step(self, tensordict: TensorDictBase):
        if self.cfg.env_dyn.num_obstacles != 0:
            self.move_dynamic_obstacle()
        self.lidar.update(self.dt)
        self.steps_since_last_lidar += 1
        self.root_state = self.drone.get_state(env_frame=False)

        rpos = self.target_pos - self.root_state[..., :3]

        vel_w = self.root_state[..., 7:10]
        quat = self.root_state[..., 3:7]
        vel_b = world_to_body_frame(vel_w, quat)

        quat_sq = quat.squeeze(1)
        rpos_w_sq = rpos.squeeze(1)

        rpos_b_sq = math_utils.quat_rotate_inverse(quat_sq, rpos_w_sq)

        rpos_b = rpos_b_sq.unsqueeze(1)

        drone_angular_vel = self.root_state[..., 10:13]
        state_action = tensordict["agents", "actionforstate"]
        time_encoding = self.time_encoder(self.steps_since_last_lidar)

        self.drone_state = torch.cat(
            [
                rpos_b,
                quat,
                vel_b,
                drone_angular_vel,
                state_action.unsqueeze(1),
                time_encoding.unsqueeze(1),
            ],
            dim=-1,
        ).squeeze(1)

        def ensure_shape(tensor, target_shape):
            if tensor.shape != target_shape:
                if len(tensor.shape) < len(target_shape):
                    tensor = tensor.unsqueeze(1)
                elif len(tensor.shape) > len(target_shape):
                    tensor = tensor.squeeze(1)
            return tensor

        self.drone_state = ensure_shape(self.drone_state, (self.num_envs, 1, STATE_DIM))
        self.state_buffer = ensure_shape(
            self.state_buffer, (self.num_envs, TIME_STEPS, STATE_DIM)
        )

    # Builds the policy observation from asynchronous LiDAR history and drone state.
    def _compute_state_and_obs(self):
        self.root_state = self.drone.get_state(env_frame=False)
        self.info["drone_state"][:] = self.root_state[..., : STATE_DIM - 1]

        self.lidar_scan = self.lidar_range - (
            (self.lidar.data.ray_hits_w - self.lidar.data.pos_w.unsqueeze(1))
            .norm(dim=-1)
            .clamp_max(self.lidar_range)
            .reshape(self.num_envs, 1, *self.lidar_resolution)
        )

        self.down_lidar_scan = downsample_lidar_scan(self.lidar_scan)

        self.lidar_update_counter += 1
        if self.lidar_update_counter == LIDAR_FREQUENCY:
            self.lidar_buffer = self.down_lidar_scan
            self.state_buffer = self.drone_state
            self.lidar_update_counter = 0

            self.steps_since_last_lidar[:] = 0

        if self._should_render(0):
            self.debug_draw.clear()
            x = self.lidar.data.pos_w[0]
            set_camera_view(
                eye=x.cpu() + torch.as_tensor(self.cfg.viewer.eye),
                target=x.cpu() + torch.as_tensor(self.cfg.viewer.lookat),
            )
            v = (self.lidar.data.ray_hits_w[0] - x).reshape(*self.lidar_resolution, 3)
            self.debug_draw.vector(x.expand_as(v[:, 0])[0], v[0, 0])

        abs_pos = self.root_state[..., :3]
        rpos = self.target_pos - abs_pos
        distance = rpos.norm(dim=-1, keepdim=True)

        target_dir_2d = self.target_dir.clone()
        target_dir_2d[..., 2] = 0

        current_quat = self.drone_state[..., 3:7].reshape(self.num_envs, 4)
        roll, pitch, yaw = quaternion_to_euler(current_quat)

        if self.cfg.env_dyn.num_obstacles != 0:

            dyn_obs_pos_expanded = (
                self.dyn_obs_state[..., :3].unsqueeze(0).repeat(self.num_envs, 1, 1)
            )
            dyn_obs_rpos_expanded = (
                dyn_obs_pos_expanded[..., :3] - self.root_state[..., :3]
            )
            dyn_obs_rpos_expanded[:, int(self.dyn_obs_state.size(0) / 2) :, 2] = 0.0
            dyn_obs_distance_2d = torch.norm(dyn_obs_rpos_expanded[..., :2], dim=2)
            _, closest_dyn_obs_idx = torch.topk(
                dyn_obs_distance_2d,
                self.cfg.feature_extractor.dyn_obs_num,
                dim=1,
                largest=False,
            )
            dyn_obs_range_mask = (
                dyn_obs_distance_2d.gather(1, closest_dyn_obs_idx) > self.lidar_range
            )

            closest_dyn_obs_rpos = torch.gather(
                dyn_obs_rpos_expanded,
                1,
                closest_dyn_obs_idx.unsqueeze(-1).expand(-1, -1, 3),
            )
            closest_dyn_obs_rpos_g = project_to_goal_frame(
                closest_dyn_obs_rpos, target_dir_2d
            )
            closest_dyn_obs_rpos_g[dyn_obs_range_mask] = 0.0
            closest_dyn_obs_distance = closest_dyn_obs_rpos.norm(dim=-1, keepdim=True)
            closest_dyn_obs_distance_2d = closest_dyn_obs_rpos_g[..., :2].norm(
                dim=-1, keepdim=True
            )
            closest_dyn_obs_distance_z = closest_dyn_obs_rpos_g[..., 2].unsqueeze(-1)
            closest_dyn_obs_rpos_gn = (
                closest_dyn_obs_rpos_g / closest_dyn_obs_distance.clamp(1e-6)
            )

            closest_dyn_obs_vel = self.dyn_obs_vel[closest_dyn_obs_idx]
            closest_dyn_obs_vel[dyn_obs_range_mask] = 0.0
            closest_dyn_obs_vel_g = project_to_goal_frame(
                closest_dyn_obs_vel, target_dir_2d
            )

            closest_dyn_obs_size = self.dyn_obs_size[closest_dyn_obs_idx]

            closest_dyn_obs_width = closest_dyn_obs_size[..., 0].unsqueeze(-1)
            closest_dyn_obs_width_category = (
                closest_dyn_obs_width / self.dyn_obs_width_res - 1.0
            )
            closest_dyn_obs_width_category[dyn_obs_range_mask] = 0.0

            closest_dyn_obs_height = closest_dyn_obs_size[..., 2].unsqueeze(-1)
            closest_dyn_obs_height_category = torch.where(
                closest_dyn_obs_height > self.max_obs_3d_height,
                torch.zeros_like(closest_dyn_obs_height),
                closest_dyn_obs_height,
            )
            closest_dyn_obs_height_category[dyn_obs_range_mask] = 0.0

            dyn_obs_states = torch.cat(
                [
                    closest_dyn_obs_rpos_gn,
                    closest_dyn_obs_distance_2d,
                    closest_dyn_obs_distance_z,
                    closest_dyn_obs_vel_g,
                    closest_dyn_obs_width_category,
                    closest_dyn_obs_height_category,
                ],
                dim=-1,
            ).unsqueeze(1)

            closest_dyn_obs_distance_2d_collsion = closest_dyn_obs_rpos[..., :2].norm(
                dim=-1, keepdim=True
            )
            closest_dyn_obs_distance_2d_collsion[dyn_obs_range_mask] = float("inf")
            closest_dyn_obs_distance_zn_collision = (
                closest_dyn_obs_rpos[..., 2].unsqueeze(-1).norm(dim=-1, keepdim=True)
            )
            closest_dyn_obs_distance_zn_collision[dyn_obs_range_mask] = float("inf")
            dynamic_collision_2d = closest_dyn_obs_distance_2d_collsion <= (
                closest_dyn_obs_width / 2.0 + 0.3
            )
            dynamic_collision_z = closest_dyn_obs_distance_zn_collision <= (
                closest_dyn_obs_height / 2.0 + 0.3
            )
            dynamic_collision_each = dynamic_collision_2d & dynamic_collision_z
            dynamic_collision = torch.any(dynamic_collision_each, dim=1)

        else:
            dyn_obs_states = torch.zeros(
                self.num_envs,
                1,
                self.cfg.algo.feature_extractor.dyn_obs_num,
                8,
                device=self.device,
            )
            dynamic_collision = torch.zeros(
                self.num_envs, 1, dtype=torch.bool, device=self.device
            )

        obs = {
            "state": self.drone_state,
            "state_buffer": self.state_buffer,
            "lidar": self.down_lidar_scan,
            "lidar_buffer": self.lidar_buffer,
            "direction": target_dir_2d,
            "dynamic_obstacle": dyn_obs_states,
        }

        sensitive_range = 1.3
        sensitive_range_tensor = torch.tensor(
            sensitive_range, dtype=torch.float32, device=self.device
        ).clamp(min=1e-9)

        actual_distances_unclamped = (
            self.lidar.data.ray_hits_w - self.lidar.data.pos_w.unsqueeze(1)
        ).norm(dim=-1)

        actual_distances_unclamped_reshaped = actual_distances_unclamped.reshape(
            self.num_envs, 1, *self.lidar_resolution
        )

        d_eff_for_scaling = actual_distances_unclamped_reshaped.clamp(
            max=sensitive_range
        )

        scaled_distance = d_eff_for_scaling / sensitive_range_tensor

        k = 5.0

        center_point = 0.7

        tanh_input = k * (scaled_distance - center_point)
        penalized_distance = (torch.tanh(tanh_input) + 1.0) / 2.0

        log_penalties_per_beam = torch.log(penalized_distance)
        flat_penalties = log_penalties_per_beam.flatten(start_dim=-2)
        if torch.isnan(flat_penalties).any():
            raise FloatingPointError("NaN detected in obstacle safety reward")
        flat_penalties_safe = torch.where(
            torch.isposinf(flat_penalties),
            torch.full_like(flat_penalties, 10.0),
            flat_penalties,
        )
        flat_penalties_safe = torch.where(
            torch.isneginf(flat_penalties_safe),
            torch.full_like(flat_penalties_safe, -100.0),
            flat_penalties_safe,
        )
        reward_safety_static = torch.quantile(
            flat_penalties_safe, 0.02, dim=-1, interpolation="linear"
        )
        reward_safety_static = reward_safety_static + 0.45

        vel_direction = rpos / distance.clamp_min(1e-6)
        speed = torch.norm(self.root_state[..., 7:10], dim=-1, keepdim=True)
        unit_vel = self.root_state[..., 7:10] / speed.clamp_min(1e-6)

        adjusted_vel = torch.where(speed > 1.0, unit_vel, self.root_state[..., 7:10])
        reward_vel = (adjusted_vel * vel_direction).sum(-1).clip(max=0.85)
        reward_vel = reward_vel - 0.65

        drone_angular_vel = self.drone_state[..., 10:13].reshape(self.num_envs, 3)

        penalty_height = torch.zeros(self.num_envs, 1, device=self.device)
        penalty_height[self.root_state[..., 2] > (self.height_range[..., 1] + 0.2)] = (
            (self.root_state[..., 2] - self.height_range[..., 1] - 0.2) ** 2
        )[self.root_state[..., 2] > (self.height_range[..., 1] + 0.2)]
        penalty_height[self.root_state[..., 2] < (self.height_range[..., 0] - 0.2)] = (
            (self.height_range[..., 0] - 0.2 - self.root_state[..., 2]) ** 2
        )[self.root_state[..., 2] < (self.height_range[..., 0] - 0.2)]

        current_quat = self.drone_state[..., 3:7].reshape(self.num_envs, 4)
        if hasattr(self, "prev_quat"):
            penalty_attitude_rate = (
                torch.norm(current_quat - self.prev_quat, dim=-1, keepdim=True)
                / self.dt
            )
        else:
            penalty_attitude_rate = torch.zeros_like(penalty_height)
        self.prev_quat = current_quat.clone()
        penalty_attitude_rate = penalty_attitude_rate.reshape(self.num_envs, 1)

        static_collision = einops.reduce(self.lidar_scan, "n 1 w h -> n 1", "max") > (
            self.lidar_range - self.static_collision_distance
        )
        collision = static_collision | dynamic_collision

        current_velocity = torch.norm(self.root_state[..., 7:10], dim=-1, keepdim=True)
        current_velocity = current_velocity.squeeze(-1)

        velocity_penalty = torch.zeros_like(current_velocity)

        too_fast_mask = current_velocity > self.max_velocity
        velocity_penalty[too_fast_mask] = (
            current_velocity[too_fast_mask] - self.max_velocity[too_fast_mask]
        ) ** 3

        too_slow_mask = current_velocity < self.min_velocity
        velocity_penalty[too_slow_mask] = (
            self.min_velocity[too_slow_mask] - current_velocity[too_slow_mask]
        ) ** 2

        in_range_mask = ~too_fast_mask & ~too_slow_mask

        gaussian_reward = self.velocity_gaussian_scale * torch.exp(
            -self.velocity_gaussian_sharpness
            * (current_velocity - self.optimal_velocity) ** 2
        )

        velocity_penalty = velocity_penalty - gaussian_reward * in_range_mask.float()

        penalty_velocity = velocity_penalty

        epsilon = self.distance_reward_epsilon
        reward_distance_to_goal = (
            self.distance_reward_scale
            / (distance.norm(dim=-1).clamp(min=epsilon) + epsilon)
            - self.distance_reward_offset
        )

        max_pitch_roll = torch.tensor(self.max_pitch_roll_rad, device=self.device)
        penalty_pitch_roll = torch.zeros_like(roll)
        exceed_mask = (torch.abs(pitch) > max_pitch_roll) | (
            torch.abs(roll) > max_pitch_roll
        )
        if exceed_mask.any():
            penalty_pitch_roll[exceed_mask] = (
                torch.abs(pitch[exceed_mask]) - max_pitch_roll
            ).clamp(min=0) ** 2 + (torch.abs(roll[exceed_mask]) - max_pitch_roll).clamp(
                min=0
            ) ** 2
        penalty_pitch_roll = penalty_pitch_roll.reshape(self.num_envs, 1)

        self.reward = (
            self.reward_vel_weight * reward_vel.reshape(self.num_envs, 1)
            + self.reward_safety_static_weight * reward_safety_static
            - self.penalty_height_weight * penalty_height
            - self.penalty_velocity_weight * penalty_velocity.reshape(self.num_envs, 1)
            - self.penalty_pitch_roll_weight * penalty_pitch_roll
        )

        self.reward = self.reward.reshape(self.num_envs, 1)

        distance_vec = self.target_pos - self.root_state[..., :3]
        horizontal_distance = torch.norm(distance_vec[..., :2], dim=-1)
        vertical_distance = torch.abs(distance_vec[..., 2])
        reach_goal = (horizontal_distance < self.goal_horizontal_threshold) & (
            vertical_distance < self.goal_vertical_threshold
        )
        below_bound = self.drone.pos[..., 2] < self.min_altitude
        above_bound = self.drone.pos[..., 2] > self.max_altitude
        self.terminated = below_bound | above_bound | collision | reach_goal
        self.truncated = (self.progress_buf >= self.max_episode_length).unsqueeze(-1)

        self.reward[collision] += self.collision_penalty
        self.reward[reach_goal] += self.goal_bonus
        self.reward[below_bound] += self.altitude_violation_penalty
        self.reward[above_bound] += self.altitude_violation_penalty

        self.prev_quat = current_quat.clone()
        self.prev_drone_angular_vel = drone_angular_vel.clone()

        self.stats["return"] += self.reward
        self.stats["episode_len"][:] = self.progress_buf.unsqueeze(1)
        self.stats["reach_goal"] = reach_goal.float()
        self.stats["collision"] = collision.float()
        self.stats["truncated"] = self.truncated.float()
        self.stats["reward_safety_static"] = reward_safety_static
        self.stats["reward_vel"] = reward_vel
        self.stats["penalty_height"] = penalty_height
        self.stats["penalty_attitude_rate"] = penalty_attitude_rate
        self.stats["penalty_velocity"] = penalty_velocity
        self.stats["reward_distance_to_goal"] = reward_distance_to_goal
        self.stats["penalty_pitch_roll"] = penalty_pitch_roll
        self.stats["below_bound"] = below_bound.float()
        self.stats["above_bound"] = above_bound.float()

        return TensorDict(
            {
                "agents": TensorDict(
                    {
                        "observation": obs,
                    },
                    [self.num_envs],
                ),
                "stats": self.stats.clone(),
                "info": self.info,
            },
            self.batch_size,
        )

    # Reward terms mirror the paper objective: progress, static safety, speed, attitude, and terminal events.
    def _compute_reward_and_done(self):
        reward = self.reward
        terminated = self.terminated
        truncated = self.truncated
        return TensorDict(
            {
                "agents": {"reward": reward},
                "done": terminated | truncated,
                "terminated": terminated,
                "truncated": truncated,
            },
            self.batch_size,
        )

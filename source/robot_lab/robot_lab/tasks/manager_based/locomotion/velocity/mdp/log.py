import torch
from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import RayCaster


def terrain_scan_get(env: ManagerBasedRLEnv,
                                     heigh_scan: SceneEntityCfg,
                                     ) -> torch.Tensor:


    sensor: RayCaster = env.scene[heigh_scan.name]
    terrain_height = sensor.data.ray_hits_w[..., 2]
    terrain_roughness = torch.std(terrain_height, dim=1)

    return terrain_roughness

def y_yaw_command_norm(env, command_name: str) -> torch.Tensor:
    command = env.command_manager.get_command(command_name)[:,[1,2]]
    return torch.linalg.norm(command, dim=1)
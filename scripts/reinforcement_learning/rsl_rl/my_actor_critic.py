# Copyright (c) 2021-2025, ETH Zurich and NVIDIA CORPORATION
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

from __future__ import annotations

import torch
from torchvision.models import resnet18, ResNet18_Weights, alexnet, AlexNet_Weights
from torchvision.models.resnet import BasicBlock
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict
from torch.distributions import Normal
from typing import Any, NoReturn

from rsl_rl.networks import MLP, EmpiricalNormalization
from cfg import HistoryCfg as hiscfg


class ResNet18Encoder32(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        m = resnet18(weights=weights)
        self.chunk = 128
        # 去掉最后的 fc，只保留到 avgpool 之前的所有层
        self.stem = nn.Sequential(*list(m.children())[:-1])  # 输出 (B,512,1,1)

        self.head = nn.Sequential(
            nn.Flatten(),  # (B,512)
            nn.Linear(512, 32),  # (B,32)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        outs = []
        print(x.shape)
        exit(0)
        device = next(self.parameters()).device
        for i in range(0, B, self.chunk):
            xi = x[i : i + self.chunk]
            print(xi.shape)
            xi = xi.to(device)
            fi = self.stem(xi)  # e.g. (b,512,1,1)
            zi = self.head(fi)  # e.g. (b,32)
            outs.append(zi)
        print("cat")
        return torch.cat(outs, dim=0)


class ResNet5(nn.Module):
    """
    5 conv total (只统计 BasicBlock 里的 2 conv/块):
      stem conv (1) + layer1 block(2) + layer2 block(2) = 5
    """

    def __init__(self, in_channels: int = 3, base_channels: int = 8, out_dim: int = 32):
        super().__init__()
        self.chunk = 4096

        # stem: 1 个 conv
        self.conv1 = nn.Conv2d(
            in_channels, base_channels, kernel_size=3, stride=2, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(base_channels)
        self.relu = nn.ReLU(inplace=True)

        # torchvision BasicBlock: expansion = 1
        # layer1: 1 个 block -> 2 个 conv
        self.layer1 = BasicBlock(
            inplanes=base_channels, planes=base_channels, stride=1, downsample=None
        )

        # layer2: 1 个 block -> 2 个 conv (stride=2 需要 downsample)
        downsample = nn.Sequential(
            nn.Conv2d(
                base_channels, base_channels * 2, kernel_size=1, stride=2, bias=False
            ),
            nn.BatchNorm2d(base_channels * 2),
        )
        self.layer2 = BasicBlock(
            inplanes=base_channels,
            planes=base_channels * 2,
            stride=2,
            downsample=downsample,
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(base_channels * 2, out_dim)

    def forward(self, x):

        B = x.shape[0]
        device = next(self.parameters()).device
        return torch.randn(x.shape[0], 32, device=device)
        # x = x.to(device)
        x = self.relu(self.bn1(self.conv1(x)))  # (N, base, H/2, W/2)
        x = self.layer1(x)  # (N, base, H/2, W/2)
        x = self.layer2(x)  # (N, 2*base, H/4, W/4)
        x = self.pool(x).flatten(1)  # (N, 2*base)
        x = self.fc(x)
        return x
        outs = []

        for i in range(0, B, self.chunk):
            xi = x[i : i + self.chunk]
            xi = xi.to(device)
            xi = self.relu(self.bn1(self.conv1(xi)))  # (N, base, H/2, W/2)
            xi = self.layer1(xi)  # (N, base, H/2, W/2)
            xi = self.layer2(xi)  # (N, 2*base, H/4, W/4)
            xi = self.pool(xi).flatten(1)  # (N, 2*base)
            xi = self.fc(xi)  # (N, out_dim)         # e.g. (b,32)
            outs.append(xi)
        return torch.cat(outs, dim=0)


class CNN(nn.Module):
    def __init__(self, out_dim: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1)  # H/2
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1)  # H/4
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1)  # H/8
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, out_dim)

    def forward(self, x):
        # x: (N,1,H,W)
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = self.pool(x).flatten(1)  # (N,64)
        x = self.fc(x)  # (N,out_dim)
        return x


class Estimator(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mlp = MLP(hiscfg.obs[1], 32, [64])
        self.cnn = CNN(32)
        encoder_layer = nn.TransformerEncoderLayer(d_model=32, nhead=2)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        self.gru = nn.GRU(input_size=32, hidden_size=16, num_layers=2, batch_first=True)
        self.mlp_decoder_o = MLP(51, 57, [16])
        self.mlp_decoder_m = MLP(16, 187, [16])
        self.mlp_vt = MLP(16, 3, [32])
        self.mlp_ht = MLP(16, 16, [32])
        self.mlp_zt = MLP(16, 16, [32])
        self.mlp_ztm = MLP(16, 16, [32])

    def forward(self, x):
        num_env = x.shape[0]
        depth_image_end = (
            (hiscfg.depth_image[0] - 1)
            * hiscfg.depth_image[1]
            * hiscfg.depth_image[2]
            * hiscfg.depth_image[3]
        )
        obs_start = (
            hiscfg.depth_image[0]
            * hiscfg.depth_image[1]
            * hiscfg.depth_image[2]
            * hiscfg.depth_image[3]
        )
        obs_end = obs_start + (hiscfg.obs[0] - 1) * hiscfg.obs[1]
        d_t = x[:, 0:depth_image_end].reshape(
            -1, hiscfg.depth_image[1], hiscfg.depth_image[2], hiscfg.depth_image[3]
        )
        # o_t = x[:, obs_start : obs_end].reshape(-1, hiscfg.obs[1])
        base_lin_vel = x[:, obs_start : obs_start + 3].reshape(-1, 3)
        base_ang_vel = x[:, obs_start + 3 : obs_start + 6].reshape(-1, 3)
        projected_gravity = x[:, obs_start + 6 : obs_start + 9].reshape(-1, 3)
        velocity_commands = x[:, obs_start + 9 : obs_start + 12].reshape(-1, 3)
        joint_pos = x[:, obs_start + 12 : obs_start + 28].reshape(-1, 16)
        joint_vel = x[:, obs_start + 28 : obs_start + 44].reshape(-1, 16)
        actions = x[:, obs_start + 44 : obs_start + 60].reshape(-1, 16)
        o_t = torch.cat(
            [
                base_lin_vel,
                base_ang_vel,
                projected_gravity,
                velocity_commands,
                joint_pos,
                joint_vel,
                actions,
            ],
            dim=-1,
        )
        # print(o_t.shape)
        # o_t = o_t.reshape(-1, hiscfg.obs[1])

        device = next(self.parameters()).device
        o_t = o_t.to(device)
        o_t_mlp = self.mlp(o_t).reshape(num_env, -1, 32)
        o_t_cnn = self.cnn(d_t).reshape(num_env, -1, 32)
        transformer_out = self.transformer(torch.cat([o_t_mlp, o_t_cnn], dim=1))
        gru_out, _ = self.gru(transformer_out)
        gru_out_last = gru_out[:, -1, :]
        vt = self.mlp_vt(gru_out_last)
        ht = self.mlp_ht(gru_out_last)
        zt = self.mlp_zt(gru_out_last)
        ztm = self.mlp_ztm(gru_out_last)
        ot = self.mlp_decoder_o(torch.cat([vt, ht, zt, ztm], dim=-1))
        mt = self.mlp_decoder_m(ztm)
        return vt, ht, zt, ztm, ot, mt


class ActorCriticPIE(nn.Module):
    is_recurrent: bool = False

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        num_actions: int,
        actor_obs_normalization: bool = False,
        critic_obs_normalization: bool = False,
        actor_hidden_dims: tuple[int] | list[int] = [256, 256, 256],
        critic_hidden_dims: tuple[int] | list[int] = [256, 256, 256],
        activation: str = "elu",
        init_noise_std: float = 1.0,
        noise_std_type: str = "scalar",
        state_dependent_std: bool = False,
        **kwargs: dict[str, Any],
    ) -> None:
        if kwargs:
            print(
                "ActorCritic.__init__ got unexpected arguments, which will be ignored: "
                + str([key for key in kwargs])
            )
        super().__init__()
        print(
            "Using My ActorCritic Network +++++++++++++++++++++++++++++++++++++++++++++++++++"
        )

        # Get the observation dimensions
        self.obs_groups = obs_groups
        num_actor_obs = 0
        for obs_group in obs_groups["policy"]:
            assert (
                len(obs[obs_group].shape) == 2
            ), "The ActorCritic module only supports 1D observations."
            num_actor_obs += obs[obs_group].shape[-1]
        num_critic_obs = 0
        for obs_group in obs_groups["critic"]:
            assert (
                len(obs[obs_group].shape) == 2
            ), "The ActorCritic module only supports 1D observations."
            num_critic_obs += obs[obs_group].shape[-1]

        # 增加estimator的估计维度
        num_actor_obs += 3 + 16 * 3
        self.state_dependent_std = state_dependent_std

        # Actor
        if self.state_dependent_std:
            self.actor = MLP(
                num_actor_obs, [2, num_actions], actor_hidden_dims, activation
            )
        else:
            self.actor = MLP(num_actor_obs, num_actions, actor_hidden_dims, activation)
        print(f"Actor MLP: {self.actor}")

        # Actor observation normalization
        self.actor_obs_normalization = actor_obs_normalization
        if actor_obs_normalization:
            self.actor_obs_normalizer = EmpiricalNormalization(num_actor_obs)
        else:
            self.actor_obs_normalizer = torch.nn.Identity()

        # Critic
        self.critic = MLP(num_critic_obs, 1, critic_hidden_dims, activation)
        print(f"Critic MLP: {self.critic}")
        # Estimator
        self.estimator = Estimator()
        print(f"Estimator: {self.estimator}")

        # Critic observation normalization
        self.critic_obs_normalization = critic_obs_normalization
        if critic_obs_normalization:
            self.critic_obs_normalizer = EmpiricalNormalization(num_critic_obs)
        else:
            self.critic_obs_normalizer = torch.nn.Identity()

        # Action noise
        self.noise_std_type = noise_std_type
        if self.state_dependent_std:
            torch.nn.init.zeros_(self.actor[-2].weight[num_actions:])
            if self.noise_std_type == "scalar":
                torch.nn.init.constant_(
                    self.actor[-2].bias[num_actions:], init_noise_std
                )
            elif self.noise_std_type == "log":
                torch.nn.init.constant_(
                    self.actor[-2].bias[num_actions:],
                    torch.log(torch.tensor(init_noise_std + 1e-7)),
                )
            else:
                raise ValueError(
                    f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'"
                )
        else:
            if self.noise_std_type == "scalar":
                self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
            elif self.noise_std_type == "log":
                self.log_std = nn.Parameter(
                    torch.log(init_noise_std * torch.ones(num_actions))
                )
            else:
                raise ValueError(
                    f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'"
                )

        # Action distribution
        # Note: Populated in update_distribution
        self.distribution = None

        # Disable args validation for speedup
        Normal.set_default_validate_args(False)

    def reset(self, dones: torch.Tensor | None = None) -> None:
        pass

    def forward(self) -> NoReturn:
        raise NotImplementedError

    @property
    def action_mean(self) -> torch.Tensor:
        return self.distribution.mean

    @property
    def action_std(self) -> torch.Tensor:
        return self.distribution.stddev

    @property
    def entropy(self) -> torch.Tensor:
        return self.distribution.entropy().sum(dim=-1)

    def _update_distribution(self, obs: TensorDict) -> None:
        if self.state_dependent_std:
            # Compute mean and standard deviation
            mean_and_std = self.actor(obs)
            if self.noise_std_type == "scalar":
                mean, std = torch.unbind(mean_and_std, dim=-2)
            elif self.noise_std_type == "log":
                mean, log_std = torch.unbind(mean_and_std, dim=-2)
                std = torch.exp(log_std)
            else:
                raise ValueError(
                    f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'"
                )
        else:
            # Compute mean
            mean = self.actor(obs)
            # Compute standard deviation
            if self.noise_std_type == "scalar":
                std = self.std.expand_as(mean)
            elif self.noise_std_type == "log":
                std = torch.exp(self.log_std).expand_as(mean)
            else:
                raise ValueError(
                    f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'"
                )
        # Create distribution
        self.distribution = Normal(mean, std)

    def act(
        self, obs: TensorDict, history: torch.Tensor = None, **kwargs: dict[str, Any]
    ) -> torch.Tensor:
        vt, ht, zt, ztm, ot, mt = self.estimator(history)
        obs = self.get_actor_obs(obs)
        obs = torch.cat([obs, vt, ht, zt, ztm], dim=-1)
        obs = self.actor_obs_normalizer(obs)
        self._update_distribution(obs)
        return self.distribution.sample()

    def act_inference(self, obs: TensorDict) -> torch.Tensor:
        vt, ht, zt, ztm, ot, mt = self.estimator(self.get_exteroception_obs(obs))
        obs = self.get_actor_obs(obs)
        obs = torch.cat([obs, vt, ht, zt, ztm], dim=-1)
        obs = self.actor_obs_normalizer(obs)
        if self.state_dependent_std:
            return self.actor(obs)[..., 0, :]
        else:
            return self.actor(obs)

    def evaluate(self, obs: TensorDict, **kwargs: dict[str, Any]) -> torch.Tensor:
        obs = self.get_critic_obs(obs)
        obs = self.critic_obs_normalizer(obs)
        return self.critic(obs)

    def get_actor_obs(self, obs: TensorDict) -> torch.Tensor:
        obs_list = [obs[obs_group] for obs_group in self.obs_groups["policy"]]
        return torch.cat(obs_list, dim=-1)

    def get_critic_obs(self, obs: TensorDict) -> torch.Tensor:
        obs_list = [obs[obs_group] for obs_group in self.obs_groups["critic"]]
        return torch.cat(obs_list, dim=-1)

    def get_exteroception_obs(
        self, obs: TensorDict, obs_depth_image: TensorDict
    ) -> torch.Tensor:
        return {"o_t": obs["temporal_obs"], "d_t": obs_depth_image["depth_image"]}

    def get_actions_log_prob(self, actions: torch.Tensor) -> torch.Tensor:
        return self.distribution.log_prob(actions).sum(dim=-1)

    def update_normalization(self, obs: TensorDict) -> None:
        if self.actor_obs_normalization:
            actor_obs = self.get_actor_obs(obs)
            self.actor_obs_normalizer.update(actor_obs)
        if self.critic_obs_normalization:
            critic_obs = self.get_critic_obs(obs)
            self.critic_obs_normalizer.update(critic_obs)

    def load_state_dict(self, state_dict: dict, strict: bool = True) -> bool:
        """Load the parameters of the actor-critic model.

        Args:
            state_dict: State dictionary of the model.
            strict: Whether to strictly enforce that the keys in `state_dict` match the keys returned by this module's
                :meth:`state_dict` function.

        Returns:
            Whether this training resumes a previous training. This flag is used by the :func:`load` function of
                :class:`OnPolicyRunner` to determine how to load further parameters (relevant for, e.g., distillation).
        """
        super().load_state_dict(state_dict, strict=strict)
        return True

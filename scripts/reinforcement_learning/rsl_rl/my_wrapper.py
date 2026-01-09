import torch
from tensordict import TensorDict
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper


class RslRlVecEnvWrapperWithExtraHistory(RslRlVecEnvWrapper):
    def __init__(self, env, history_key="history", extras_key="history", **kwargs):
        super().__init__(env, **kwargs)
        self._history_key = history_key
        self._extras_key = extras_key

    def reset(self):
        obs_dict, extras = self.env.reset()
        extras = dict(extras)  # 确保可写
        if self._history_key in obs_dict:
            extras[self._extras_key] = obs_dict.pop(self._history_key)
        return TensorDict(obs_dict, batch_size=[self.num_envs]), extras

    def step(self, actions: torch.Tensor):
        if self.clip_actions is not None:
            actions = torch.clamp(actions, -self.clip_actions, self.clip_actions)

        obs_dict, rew, dones, extras = self.env.step(actions)
        extras = dict(extras)

        # 关键：history 不进入 obs（避免 PPO/RolloutStorage 默认缓存）
        history = None
        if self._history_key in obs_dict:
            history = obs_dict.pop(self._history_key)

        return (
            TensorDict(obs_dict, batch_size=[self.num_envs]),
            rew,
            dones,
            extras,
            history,
        )

    def get_observations(self) -> TensorDict:
        """Returns the current observations of the environment."""
        if hasattr(self.unwrapped, "observation_manager"):
            obs_dict = self.unwrapped.observation_manager.compute()
        else:
            obs_dict = self.unwrapped._get_observations()

        history = None
        if self._history_key in obs_dict:
            history = obs_dict.pop(self._history_key)

        obs = TensorDict(obs_dict, batch_size=[self.num_envs])
        return obs, history
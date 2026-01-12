# source/robot_lab/robot_lab/tasks/manager_based/locomotion/velocity/config/wheeled/topsun/agents/rsl_rl_ppo_cfg.py

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg

@configclass
class TopsunRoughPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 20000
    save_interval = 1000
    # 修改实验名称，方便在 Tensorboard/Logs 里区分
    experiment_name = "topsun_rough" 
    
    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
        # 网络结构保持默认 [512, 256, 128] 通常足够
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )

@configclass
class TopsunFlatPPORunnerCfg(TopsunRoughPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()

        # 平地训练通常不需要那么多次迭代，5000次差不多就能看到很好的效果
        self.max_iterations = 5000
        self.experiment_name = "topsun_flat"
        
@configclass
class TopsunGPPORunnerCfg(TopsunRoughPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()

        self.experiment_name = "ghw"

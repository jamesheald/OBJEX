import torch
from mimic.rl.trainers.util import make_env, make_policy_kwargs, \
                                   InfoCallback, FallbackCheckpoint, \
                                   get_warm_start #, setEnv
from wandb.integration.sb3 import WandbCallback
from mimic.rl.trainers.eval import make_eval_env, EvalCallback
from stable_baselines3.common.callbacks import CheckpointCallback


def ppo_trainer(config, resume_model=None):
    total_timesteps = config.total_timesteps
    eval_freq = int(config.eval_freq // config.n_envs)
    save_freq = int(config.save_freq // config.n_envs)
    restore_freq = int(config.restore_checkpoint_freq // config.n_envs)
    n_steps = int(config.agent.params.n_steps // config.n_envs)
    env = make_env(multi_proc=True, **config.env)

    if config.agent.use_tanh_bijector:
        from mimic.rl.models.policies_tanh import ActorCriticPolicy
        from mimic.rl.models.PPO_entropy.ppo import PPO
    else:
        from mimic.rl.models.policies import ActorCriticPolicy
        from stable_baselines3 import PPO

    # breakpoint()
    # import mujoco
    # from mujoco import mjx
    # import jax
    # from jax import numpy as jp
    # model = env.unwrapped.get_attr("env")[0].unwrapped._base_env.physics.model
    # spec = mujoco.MjSpec.from_file(model_path.as_posix())
    # spec = self.preprocess_spec(spec)
    # self._mj_model = spec.compile()
    # mjx_model = mjx.put_model(model)
    # mjx_data =  mjx.make_data(mjx_model)
    # mujoco.mj_saveLastXML('temp_model.xml', model.ptr)
    # spec = mujoco.MjSpec.from_file('temp_model.xml')

    if resume_model:
        model = PPO.load(resume_model, env)
        model._last_obs = None
        reset_num_timesteps = False
        total_timesteps -= model.num_timesteps
        if total_timesteps <= 0:
            return model
    else:
        if config.agent.use_tanh_bijector:
            model = PPO(
                        ActorCriticPolicy,
                        env, verbose=1,
                        tensorboard_log=f"logs/",
                        n_steps=n_steps,
                        gamma=config.agent.params.gamma,
                        gae_lambda=config.agent.params.gae_lambda,
                        learning_rate=config.agent.params.learning_rate,
                        ent_coef=config.agent.params.ent_coef,
                        vf_coef=config.agent.params.vf_coef,
                        clip_range=config.agent.params.clip_range,
                        batch_size=config.agent.params.batch_size,
                        n_epochs=config.agent.params.n_epochs,
                        target_entropy=config.agent.target_entropy,
                        ent_coef_lr=config.agent.ent_coef_lr,
                        policy_kwargs=make_policy_kwargs(config.agent.policy_kwargs)
                    )
        else:
            model = PPO(
                            ActorCriticPolicy,
                            env, verbose=1,
                            tensorboard_log=f"logs/",
                            n_steps=n_steps,
                            gamma=config.agent.params.gamma,
                            gae_lambda=config.agent.params.gae_lambda,
                            learning_rate=config.agent.params.learning_rate,
                            ent_coef=config.agent.params.ent_coef,
                            vf_coef=config.agent.params.vf_coef,
                            clip_range=config.agent.params.clip_range,
                            batch_size=config.agent.params.batch_size,
                            n_epochs=config.agent.params.n_epochs,
                            policy_kwargs=make_policy_kwargs(config.agent.policy_kwargs)
                        )
        # initialize the agent to hover around initial state if needed
        if config.agent.params.warm_start_mean:
            if (type(config.env['name']) == str):
                warm_start = get_warm_start(config.env)
            else:
                config_env = config.env.copy()
                config_env['name'] = config.env.name[0]
                warm_start = get_warm_start(config_env)
            bias = torch.from_numpy(warm_start)
            model.policy.set_action_bias(bias)
        reset_num_timesteps = True


    # initialize callbacks and train
    # if config.env['name'] == 'set1':
    if not (type(config.env['name']) == str):
        setEnv = tuple(config.env['name'])
        eval_callback =[]
        config_env = config.env.copy()
        for s in setEnv:
            config_env['name'] = s
            eval_env = make_eval_env(True, config.n_eval_envs, **config_env)
            eval_callback.append(EvalCallback(eval_freq, eval_env))
    else:
        eval_env = make_eval_env(True, config.n_eval_envs, **config.env)
        eval_callback = [EvalCallback(eval_freq, eval_env)]

    restore_callback = FallbackCheckpoint(restore_freq)
    log_info = InfoCallback()
    checkpoint = CheckpointCallback(save_freq=save_freq, save_path=f'logs/',
                                    name_prefix='rl_models')
    wandb = WandbCallback(model_save_path="models/", verbose=2)
    return model.learn(
                        total_timesteps=total_timesteps,
                        callback=eval_callback+[log_info, checkpoint, restore_callback, wandb],
                        reset_num_timesteps=reset_num_timesteps
                      )

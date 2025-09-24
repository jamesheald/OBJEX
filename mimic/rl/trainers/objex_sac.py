import torch
from mimic.rl.models.OBJEX_SAC.sac import SAC as OBJEX_SAC
from mimic.rl.trainers.util import make_policy_kwargs, \
                                   InfoCallback, FallbackCheckpoint #, \
                                   #get_warm_start, setEnv
from mimic.rl.models.OBJEX.util import make_env, get_warm_start
from mimic.rl.models.OBJEX.eval import make_eval_env
from wandb.integration.sb3 import WandbCallback
from mimic.rl.trainers.eval import EvalCallback
from stable_baselines3.common.callbacks import CheckpointCallback
from mimic.rl.models.OBJEX_SAC.policies import SACPolicy
import numpy as np


def objex_sac_trainer(config, resume_model=None):
    total_timesteps = config.total_timesteps
    eval_freq = int(config.eval_freq // config.n_envs)
    save_freq = int(config.save_freq // config.n_envs)
    restore_freq = int(config.restore_checkpoint_freq // config.n_envs)
    multi_proc = bool(config.agent.multi_proc)
    env = make_env(multi_proc=True, controlled_variables=config.agent.controlled_variables, **config.env)

    if resume_model:
        model = OBJEX_SAC.load(resume_model, env)
        model._last_obs = None
        reset_num_timesteps = False
        total_timesteps -= model.num_timesteps
        if total_timesteps <= 0:
            return model
    else:    
        policy_kwargs = make_policy_kwargs(config.agent.policy_kwargs)
        # policy_kwargs['pi_and_Q_observations']=env.get_attr('pi_and_Q_observations')[0]
        policy_kwargs['use_gram_schmidt']=config.agent.params.use_gram_schmidt
        policy_kwargs['pi_and_Q_observations']=env.get_attr('pi_and_Q_observations')[0]
        policy_kwargs['num_controlled_variables']=env.get_attr('num_controlled_variables')[0]
        model = OBJEX_SAC(
                        SACPolicy, 
                        env, verbose=1, 
                        tensorboard_log=f"logs/", 
                        learning_rate=config.agent.params.learning_rate,
                        buffer_size=config.agent.params.buffer_size,
                        learning_starts=config.agent.params.learning_starts,
                        batch_size=config.agent.params.batch_size,
                        tau=config.agent.params.tau,
                        gamma=config.agent.params.gamma,
                        train_freq=config.agent.params.train_freq,
                        gradient_steps=config.agent.params.gradient_steps,
                        ent_coef=config.agent.params.ent_coef,
                        target_update_interval=config.agent.params.target_update_interval,
                        # target_entropy=config.agent.params.target_entropy,
                        target_entropy=-policy_kwargs['num_controlled_variables'],
                        dynamics_learning_rate=config.agent.params.dynamics_learning_rate,
                        dynamics_gradient_steps=config.agent.params.dynamics_gradient_steps,
                        net_arch_dyn=config.agent.params.net_arch_dyn,
                        dynamics_dropout=config.agent.params.dynamics_dropout,
                        pi_and_Q_observations=env.get_attr('pi_and_Q_observations')[0],
                        controlled_variables=env.get_attr('controlled_variables')[0],
                        policy_kwargs=policy_kwargs
                    )
        
        # add an ortho initialization into the actor
        actor = model.policy.actor
        for layer in actor.latent_pi:
            if isinstance(layer, torch.nn.Linear):
                torch.nn.init.orthogonal_(layer.weight, gain=np.sqrt(2))
                layer.bias.data.fill_(0.)

        # log_std_init = config.agent.policy_kwargs.get('log_std_init', 0)
        # for layer, gain, fill in zip((actor.mu, actor.log_std), (1e-2, 1e-3), (0, log_std_init)):
        #     torch.nn.init.orthogonal_(layer.weight, gain)
        #     layer.bias.data.fill_(fill)
        torch.nn.init.orthogonal_(actor.mu.weight, 1e-2)
        actor.mu.bias.data.fill_(0)

        actor.log_std.bias.data.fill_(config.agent.policy_kwargs.log_std_init)
        
        # # initialize the agent to hover around initial state if needed
        # if config.agent.params.warm_start_mean:
        #     # warm_start = get_warm_start(config.env)
        #     warm_start = np.ones(63) * 0.2
        #     ac_bias = torch.from_numpy(warm_start)
        #     ac_bias = ac_bias.type(actor.mu.bias.dtype).to(actor.mu.bias.device)
        #     actor.mu.bias.data.copy_(ac_bias)
        reset_num_timesteps = True
    
    if not (type(config.env['name']) == str):
        setEnv = tuple(config.env['name'])
        eval_callback =[]
        config_env = config.env.copy()
        for s in setEnv:
            config_env['name'] = s
            eval_env = make_eval_env(True, config.agent.controlled_variables, config.n_eval_envs, **config_env)
            eval_callback.append(EvalCallback(eval_freq, eval_env))
    else:
        eval_env = make_eval_env(True, config.agent.controlled_variables, config.n_eval_envs, **config.env)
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

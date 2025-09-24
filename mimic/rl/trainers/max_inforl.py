import jax
# jax.config.update("jax_debug_nans", True)
from typing import Callable
from ml_collections import config_dict
from etils import epath
from mujoco_playground import registry
import functools
from flax.training import orbax_utils
import orbax
import numpy as np
from mujoco_playground import wrapper
import os
import io
import imageio
import time
from flax import linen
import datetime
import wandb
from jax import numpy as jp

from mimic.envs.suite.dexman_myoarm import MjxMyoArmDMEnvV0
from mimic.rl.models.BRAX_MaxInfoPPO import ppo_networks as ppo_networks
from mimic.rl.models.BRAX_MaxInfoPPO import train as ppo

def objex_maxinfo_trainer(config, resume_model=None):

    ####### maxinforl #######

    env_config = config_dict.create(
        ctrl_dt=0.04,
        sim_dt=0.004,
        maxinforl_exploration=True,
        iterations=config.env.iterations,
        ls_iterations=config.env.ls_iterations,
        nconmax=config.env.nconmax,
        n_envs=config.n_envs,
        apply_qfrc=config.env.apply_qfrc,
        task_kwargs=config.env.task_kwargs,
        postprocessor='sigmoid' if 'sigmoid' in config.agent.params.distribution_type else 'identity',
        target_reach_range=config_dict.create(
                        THtip=jp.array(((-0.165-0.020, -0.537-0.040, 1.495-0.040), (-0.165+0.040, -0.537+0.020, 1.495+0.040))),
                        IFtip=jp.array(((-0.151-0.040, -0.547-0.020, 1.455-0.010), (-0.151+0.040, -0.547+0.020, 1.455+0.010))),
                        MFtip=jp.array(((-0.146-0.040, -0.547-0.020, 1.447-0.010), (-0.146+0.040, -0.547+0.020, 1.447+0.010))),
                        RFtip=jp.array(((-0.148-0.040, -0.543-0.020, 1.445-0.010), (-0.148+0.040, -0.543+0.020, 1.445+0.010))),
                        LFtip=jp.array(((-0.148-0.040, -0.528-0.020, 1.434-0.010), (-0.148+0.040, -0.528+0.020, 1.434+0.010))),
                    ),
        model_path=epath.Path('/tmp/dummy.xml'),
    )

    def config_callable(env_config) -> Callable[[], config_dict.ConfigDict]:
        fn = lambda : env_config
        return fn
    
    registry.manipulation.register_environment(config.env.name,
                                               MjxMyoArmDMEnvV0,
                                               config_callable(env_config))
    env = registry.load(config.env.name)

    eval_env = wrapper.wrap_for_brax_training(env, episode_length=env._max_steps, action_repeat=1)
    jit_env_reset = jax.jit(eval_env.reset)
    jit_env_step = jax.jit(eval_env.step)
    def make_jit_policy(make_policy, params, deterministic):
        return jax.jit(make_policy(params, deterministic))

    # The function that generates the video, now outside of the Brax loop
    def policy_params_fn(num_steps, make_policy, params, eval_it=0, eval_env=None):

        if eval_it % 25 == 0:
            
            policy = make_jit_policy(make_policy, params, deterministic=True)

            key = jax.random.PRNGKey(seed=num_steps)
            key, subkey = jax.random.split(key)
            state = jit_env_reset(rng=subkey[None,:])

            frames = []
            frame = eval_env.render(state, height=240, width=320, camera='skew_side')
            frames.append(frame)
            for _ in range(eval_env._max_steps):
                key, subkey = jax.random.split(key)
                # action, _ = policy(state.obs, subkey[None, :])
                action, _ = policy(state.obs, subkey)
                state = jit_env_step(state, action)
                frame = eval_env.render(state, height=240, width=320, camera='skew_side')
                frames.append(frame)

            video_bytes = io.BytesIO()
            imageio.mimwrite(video_bytes, np.stack(frames, axis=0), format='mp4')
            video_bytes.seek(0)

            wandb.log({"rollout_video": wandb.Video(video_bytes, format="mp4")}, step=num_steps)
        
    policy_params_fn = functools.partial(policy_params_fn, eval_env=eval_env)

    ppo_config = config_dict.create(
        num_timesteps=config.total_timesteps,
        num_envs=config.n_envs,
        batch_size=config.agent.params.batch_size,
        num_minibatches=config.agent.params.num_minibatches,
        unroll_length=config.agent.params.unroll_length,
        num_updates_per_batch=config.agent.params.num_updates_per_batch,
        num_resets_per_eval=1,
        num_evals=200,
        num_eval_envs=128,
        reward_scaling=config.env.reward_scaling,
        episode_length=env._max_steps,
        clipping_epsilon=config.agent.params.clip_range,
        normalize_observations=config.env.normalize_observations,
        action_repeat=1,
        discounting=config.agent.params.gamma,
        gae_lambda=config.agent.params.gae_lambda,
        normalize_advantage=True,
        learning_rate=config.agent.params.learning_rate,
        entropy_cost=config.agent.params.ent_coef,
        max_grad_norm=0.5,
        policy_params_fn=policy_params_fn,
        network_factory=config_dict.create(
            policy_hidden_layer_sizes=config.agent.policy_kwargs.net_arch.pi,
            value_hidden_layer_sizes=config.agent.policy_kwargs.net_arch.vf,
            activation=linen.swish if config.agent.params.activation == 'swish' else linen.tanh, # activation: networks.ActivationFn = linen.swish,
            policy_obs_key="state",
            value_obs_key="state",
            dynamics_obs_key="dynamics",
            distribution_type=config.agent.params.distribution_type, # Literal['normal', 'tanh_normal'] = 'tanh_normal',
            noise_std_type=config.agent.params.noise_std_type,
            init_noise_std=config.agent.params.init_noise_std,
            state_dependent_std=config.agent.params.state_dependent_std,
            learn_std=config.agent.params.model_learn_std,
            dynamics_hidden_layer_sizes=config.agent.policy_kwargs.net_arch.model,
            h_dims_conditioner=config.agent.params.h_dims_conditioner,
            num_bijector_params=config.agent.params.num_bijector_params,
            num_coupling_layers=config.agent.params.num_coupling_layers,
            state_dependent_precoder=config.agent.params.state_dependent_precoder,
            num_controlled_variables=env._num_controlled_variables,
            num_muscles=env._num_muscles,
            dropout_rate=config.agent.params.dropout_rate,
        )
    )

    wandb_run = wandb.init(
                            project='myodm_warp_maxinforl',
                            config={'ppo_config': dict(ppo_config),
                                    'config': config},
                            group='maxinfo',
                            save_code=True,
                        )
    
    times = [time.monotonic()]
    # Progress function for logging
    def progress(num_steps, metrics):
        times.append(time.monotonic())
        print(f"Step {num_steps:_} at {(times[-1] - times[0]) / 60:.2f} minutes")
        wandb.log(metrics, step=num_steps)

    timestamp = datetime.datetime.now().strftime("%Y-%m-%d")
    BASE_SAVE_PATH = '/nfs/nhome/live/jheald/myo_mimic/brax_outputs'
    save_path = os.path.join(BASE_SAVE_PATH, timestamp, wandb_run.id)

    ppo_params = dict(ppo_config)
    network_factory = functools.partial(
        ppo_networks.make_ppo_networks, **ppo_params.pop("network_factory")
    )
    # Train the model
    make_inference_fn, maxinforl_params, _ = ppo.train(
        environment=env,
        num_heads=config.agent.params.model_num_heads,
        N_MC=config.agent.params.N_MC,
        mc_for_info_gain=config.agent.params.mc_for_info_gain,
        mc_info_gain_samples=config.agent.params.mc_info_gain_samples,
        cv_idx=env._cvs_idx,
        state_dependent_precoder=config.agent.params.state_dependent_precoder,
        full_reset=True,
        dropout_rate=config.agent.params.dropout_rate,
        num_dropout_samples=config.agent.params.num_dropout_samples,
        progress_fn=progress,
        network_factory=network_factory,
        wrap_env_fn=wrapper.wrap_for_brax_training,
        num_eval_envs=ppo_params.pop("num_eval_envs"),
        **ppo_params,
    )

    wandb.finish() 

    ####### myodm #######

    wandb_run = wandb.init(
                            project='myodm_warp_maxinforl',
                            config={'ppo_config': dict(ppo_config),
                                    'config': config},
                            group='myodm',
                            save_code=True,
                        )

    env_config['maxinforl_exploration'] = False
    registry.manipulation.register_environment(config.env.name,
                                               MjxMyoArmDMEnvV0,
                                               config_callable(env_config))
    env = registry.load(config.env.name)
        
    policy_params_fn = functools.partial(policy_params_fn, eval_env=eval_env)

    ppo_config['episode_length'] = env._max_steps
    ppo_config['policy_params_fn'] = policy_params_fn
    ppo_config['network_factory']['distribution_type'] = "precoder_normal" if config.agent.params.dropout_rate is None else "jacobian_normal"
    ppo_config['network_factory']['linearization_point'] = config.agent.params.linearization_point

    ppo_params = dict(ppo_config)
    network_factory = functools.partial(
        ppo_networks.make_ppo_networks, **ppo_params.pop("network_factory")
    )

    # Train the model
    make_inference_fn, myodm_params, _ = ppo.train(
        environment=env,
        num_heads=config.agent.params.model_num_heads,
        N_MC=config.agent.params.N_MC,
        mc_for_info_gain=config.agent.params.mc_for_info_gain,
        mc_info_gain_samples=config.agent.params.mc_info_gain_samples,
        cv_idx=env._cvs_idx,
        state_dependent_precoder=config.agent.params.state_dependent_precoder,
        dropout_rate=config.agent.params.dropout_rate,
        num_dropout_samples=config.agent.params.num_dropout_samples,
        full_reset=False,
        loaded_obs_normalizer_params=maxinforl_params[0],
        loaded_precoder_params=maxinforl_params[3],
        loaded_dynamics_params=maxinforl_params[4],
        loaded_action_normalizer_params=maxinforl_params[5],
        linearization_point=config.agent.params.linearization_point,
        subspace_basis_method=config.agent.params.subspace_basis_method,
        progress_fn=progress,
        network_factory=network_factory,
        wrap_env_fn=wrapper.wrap_for_brax_training,
        num_eval_envs=ppo_params.pop("num_eval_envs"),
        **ppo_params,
    )

    # save trained model
    ckpt = {'maxinforl_params': maxinforl_params,
            'myodm_params': myodm_params}
    orbax_checkpointer = orbax.checkpoint.PyTreeCheckpointer()
    save_args = orbax_utils.save_args_from_target(ckpt)
    orbax_checkpointer.save(save_path, ckpt, save_args=save_args)
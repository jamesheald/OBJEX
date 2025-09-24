# import torch

# from mimic.rl.models.OBJEX.ppo import PPO as OBJEX_PPO
# from mimic.rl.models.OBJEX.policies import ActorCriticPolicy
from mimic.rl.models.OBJEX.util import make_env
# from mimic.rl.models.OBJEX.util import get_warm_start
# from mimic.rl.models.OBJEX.eval import make_eval_env

# from mimic.rl.trainers.util import make_policy_kwargs, \
#                                    InfoCallback, FallbackCheckpoint # , \
#                                    # get_warm_start #, setEnv
# from wandb.integration.sb3 import WandbCallback
# from mimic.rl.trainers.eval import EvalCallback
# from stable_baselines3.common.callbacks import CheckpointCallback

# from typing import Callable


import jax
# jax.config.update("jax_enable_x64", True)

from typing import Any, Dict, Optional, Union, Callable
from ml_collections import config_dict
import copy
from etils import epath
from jax import numpy as jp
from mujoco_playground import registry
from mujoco_playground._src import mjx_env
import mujoco
import functools

from mimic.envs.suite.dexman_myoarm import MjxMyoArmDMEnvV0

def objex_ppo_trainer(config, resume_model=None):
    # total_timesteps = config.total_timesteps
    # eval_freq = int(config.eval_freq // config.n_envs)
    # save_freq = int(config.save_freq // config.n_envs)
    # restore_freq = int(config.restore_checkpoint_freq // config.n_envs)
    # n_steps = int(config.agent.params.n_steps // config.n_envs)
    # env = make_env(multi_proc=False, controlled_variables=config.agent.controlled_variables, **config.env)

    env_config = config_dict.create(
        ctrl_dt=0.04,
        sim_dt=0.004,
        iterations=config.env.iterations,
        ls_iterations=config.env.ls_iterations,
        nconmax=config.env.nconmax,
        n_envs=config.n_envs,
        task_kwargs=config.env.task_kwargs,
        postprocessor=config.agent.params.postprocessor,
        model_path=epath.Path('/tmp/dummy.xml'),
        # warm_start_delta=0.2 if config.agent.params.warm_start_mean else 0.,
    )


    def config_callable(env_config) -> Callable[[], config_dict.ConfigDict]:
        fn = lambda : env_config
        return fn
    
    registry.manipulation.register_environment(config.env.name,
                                               MjxMyoArmDMEnvV0,
                                               config_callable(env_config))
    env = registry.load(config.env.name)

    # PYTHONPATH=/nfs/nhome/live/jheald/myosuite python train.py 
    # from myosuite.envs.myo.mjx import make
    # env = make("MjxHandReachFixed-v0")

    # import jax
    # # breakpoint()
    # mjx_state = jax.jit(env.reset)(jax.random.PRNGKey(0))
    # # from mujoco_playground import wrapper
    # # eval_env = wrapper.wrap_for_brax_training(env, episode_length=env._max_steps, action_repeat=1)
    # # mjx_state =  eval_env.reset(jax.random.PRNGKey(0)[None,:].repeat(3,axis=0))
    # # # frame = env.render(mjx_state, height=240, width=320, camera='skew_side')
    # # breakpoint()
    # # print([mjx_state.info['step'], mjx_state.info['obj_index'],  mjx_state.info['time_index']])
    # # mjx_state = env.step(mjx_state, jp.zeros(45))
    # # print([mjx_state.info['step'], mjx_state.info['obj_index'],  mjx_state.info['time_index']])
    # from mujoco import mjx
    # def cv_step(action, mjx_model, mjx_data):
    # # def cv_step(action, env, mjx_state):

    #     mjx_data = mjx_data.replace(qfrc_applied=action)
    #     mjx_data = mjx.step(mjx_model, mjx_data)
    
    #     # mjx_state = mjx_state.replace(data=mjx_state.data.replace(
    #     #     qfrc_applied=mjx_state.data.qfrc_applied.at[:38].set(mjx_state.data.qfrc_bias[:38])
    #     #                         )
    #     #                     )
    #     # data = mjx_env.step(env._mjx_model, mjx_state.data, action)

    #     # mjx_state = env.step(mjx_state, action)
    #     # return mjx_state.obs['controlled_variables']

    #     return mjx_data.qpos
    
    # get_jac = jax.jacrev(cv_step)
    # action = jp.ones(63) * 0.2
    # jac = get_jac(action, env.mjx_model, mjx_state.data)
    # jac = get_jac(action, env, mjx_state)

    # mjx_state = env.step(mjx_state, jp.ones(63))
    # breakpoint()

    ################################# state init #################################

    # from scipy.optimize import minimize
    # from mujoco import mjx
    # import numpy as np

    # goal0 = [np.array([ 0.04016034, -0.08774599,  0.03186686]), 
    #         np.array([-0.0354337 , -0.03419674,  0.07032249]),
    #         np.array([0.05925611, 0.0504067 , 0.0799898 ]),
    #         np.array([0.05229378, 0.05446996, 0.03052009]),
    #         np.array([0.05271888, 0.03996257, 0.01588775]),
    #         np.array([0.03352035, 0.00689575, 0.00536212])]
    
    # site_names = ['FDS_ellipsoid_site_FDS5_side', 'THtip', 'IFtip', 'MFtip', 'RFtip', 'LFtip']
    # site_ids = [mujoco.mj_name2id(env._mj_model, mujoco.mjtObj.mjOBJ_SITE, 'MyoArm_v0.01/' + site_name) for site_name in site_names]
    # joint_ids = [i for i in range(38)]
    # start_pos = np.array(env._start_state)
    # init_q = np.zeros(env.mjx_model.nq)
    # init_q[:15] = np.array([-0.41699846, 0.25120392, -0.14115392, 0.46906393, 0.16752153,
    #                         0.31315027, 0.24552869, -0.15945909, -0.52480217, 0.25199969,
    #                         0.40525918, 1.0433935, -0.080083252, 0.45493275, 0.90639948])
    # init_q[15:] = np.array(start_pos[6:])

    # equality_constraints = [
    #     (env._mj_model.joint('MyoArm_v0.01/sternoclavicular_r2').qposadr, env._mj_model.joint('MyoArm_v0.01/shoulder_elv').qposadr, -0.242),
    #     (env._mj_model.joint('MyoArm_v0.01/sternoclavicular_r3').qposadr, env._mj_model.joint('MyoArm_v0.01/shoulder_elv').qposadr, 0.1025),
    #     (env._mj_model.joint('MyoArm_v0.01/unrotscap_r2').qposadr, env._mj_model.joint('MyoArm_v0.01/shoulder_elv').qposadr, 0.242),
    #     (env._mj_model.joint('MyoArm_v0.01/unrotscap_r3').qposadr, env._mj_model.joint('MyoArm_v0.01/shoulder_elv').qposadr, -0.1025),
    #     (env._mj_model.joint('MyoArm_v0.01/acromioclavicular_r1').qposadr, env._mj_model.joint('MyoArm_v0.01/shoulder_elv').qposadr, 0.178),
    #     (env._mj_model.joint('MyoArm_v0.01/acromioclavicular_r2').qposadr, env._mj_model.joint('MyoArm_v0.01/shoulder_elv').qposadr, -0.049),
    #     (env._mj_model.joint('MyoArm_v0.01/acromioclavicular_r3').qposadr, env._mj_model.joint('MyoArm_v0.01/shoulder_elv').qposadr, 0.396),
    #     (env._mj_model.joint('MyoArm_v0.01/unrothum_r1').qposadr, env._mj_model.joint('MyoArm_v0.01/shoulder_elv').qposadr, -0.178),
    #     (env._mj_model.joint('MyoArm_v0.01/unrothum_r2').qposadr, env._mj_model.joint('MyoArm_v0.01/shoulder_elv').qposadr, 0.049),
    #     (env._mj_model.joint('MyoArm_v0.01/unrothum_r3').qposadr, env._mj_model.joint('MyoArm_v0.01/shoulder_elv').qposadr, -0.396),
    #     (env._mj_model.joint('MyoArm_v0.01/shoulder1_r2').qposadr, env._mj_model.joint('MyoArm_v0.01/elv_angle').qposadr, -1.0)
    # ]

    # class ConstrainedIKMJX:
    #     def __init__(self, mjx_model, data, mj_model):
    #         """
    #         mjx_model : mjx.Model
    #         state : mjx.Data (initial state, used as template)
    #         """
    #         self.mjx_model = mjx_model
    #         self.data = data  # keep as template
    #         self.mj_model = mj_model
    #         self.mj_data = mujoco.MjData(mj_model)

    #     def calculate_multi_site_ik(self, goals, init_q, site_ids, joint_ids, equality_constraints,
    #                                 tol=1e-10, max_iter=100_000):
    #         """
    #         goals : list of target positions for each site
    #         init_q : full initial qpos vector
    #         site_ids : list of site indices to track
    #         joint_ids : list of joints to optimize
    #         equality_constraints : list of tuples (j1, j2, coeff) representing j1 - coeff*j2 = 0
    #         """
    #         # initial guess (subset of joints)
    #         x0 = init_q[joint_ids]

    #         # --- Loss function ---
    #         def loss(x):
    #             qpos = init_q.copy()  # start from full fixed qpos
    #             qpos[joint_ids] = x
                
    #             # replace with numpy, not JAX array
    #             # data_new = self.data.replace(qpos=jp.array(qpos))
    #             # data_new = jax.jit(mjx.forward)(self.mjx_model, data_new)

    #             self.mj_data.qpos[:] = qpos
    #             mujoco.mj_forward(self.mj_model, self.mj_data)

    #             total_error = 0.0
    #             for site_id, goal in zip(site_ids, goals):
    #                 # current_pos = np.array(data_new.site_xpos[site_id])
    #                 current_pos = self.mj_data.site(site_id).xpos.copy()
    #                 total_error += np.linalg.norm(goal - current_pos)**2
    #             return total_error

    #         def build_constraint(j1, j2, coeff):
    #             return lambda qpos: qpos[j1] - coeff * qpos[j2]

    #         constraints = [{'type': 'eq', 'fun': build_constraint(j1, j2, c)} for (j1, j2, c) in equality_constraints]

    #         # --- Bounds for joints ---
    #         bounds = []
    #         for j in joint_ids:
    #             low, high = -np.inf, np.inf
    #             for i in range(self.mj_model.njnt):
    #                 if self.mj_model.jnt_qposadr[i] == j and self.mj_model.jnt_limited[i]:
    #                     low, high = self.mj_model.jnt_range[i]
    #                     break
    #             bounds.append((low, high))

    #         # --- Run optimizer ---
    #         result = minimize(
    #             loss,
    #             x0=x0,
    #             # method='trust-constr',
    #             method='SLSQP',
    #             constraints=constraints,
    #             # bounds=bounds,
    #             options={'maxiter': max_iter, 'ftol': tol, 'disp': True}
    #         )

    #         if not result.success:
    #             print("Optimization failed:", result.message)
    #         else:
    #             print("Optimization succeeded.")

    #         return result
        
    # import imageio
    # renderer = mujoco.Renderer(env._mj_model, height=240, width=320)
    # video_writer = imageio.get_writer('/nfs/nhome/live/jheald/myo_mimic/videoos7.mp4')
    # mj_data = mujoco.MjData(env._mj_model)
    # mj_data.qpos[:] = init_q
    # mujoco.mj_forward(env._mj_model, mj_data)
    # renderer.update_scene(mj_data, camera='skew_side')
    # video_writer.append_data(renderer.render())
    # video_writer.close()
        
    # # breakpoint()

    # ik_solver = ConstrainedIKMJX(env.mjx_model, mjx_state.data, env._mj_model)
    # result = ik_solver.calculate_multi_site_ik(goal0, init_q, site_ids, joint_ids, equality_constraints)

    # renderer = mujoco.Renderer(env._mj_model, height=240, width=320)
    # video_writer = imageio.get_writer('/nfs/nhome/live/jheald/myo_mimic/videoos9.mp4')
    # mj_data = mujoco.MjData(env._mj_model)
    # mj_data.qpos[:38] = result.x
    # mj_data.qpos[-6:] = np.array(start_pos[-6:])
    # mujoco.mj_forward(env._mj_model, mj_data)
    # renderer.update_scene(mj_data, camera='skew_side')
    # video_writer.append_data(renderer.render())
    # video_writer.close()

    # breakpoint()

    ################################# state init #################################

    # import mujoco.mjx as mjx
    # import numpy as np

    # # --- Load models ---
    # mj_model = env._mj_model
    # mjx_model = env._mjx_model

    # # --- Create mujoco data ---
    # mj_data = mujoco.MjData(mj_model)

    # # --- Copy MJX reset state into MuJoCo ---
    # mj_data.qpos[:] = np.array(mjx_state.data.qpos)
    # mj_data.qvel[:] = np.array(mjx_state.data.qvel)
    # mujoco.mj_forward(mj_model, mj_data)


    # # --- Run a rollout with random actions ---
    # n_steps = 70
    # rng = np.random.default_rng(0)

    # mujoco_traj = []
    # mjx_traj = []

    # for t in range(n_steps):
    #     action = rng.uniform(low=-1, high=1, size=mj_model.nu).astype(np.float32)
    #     norm_action = 1.0/(1.0+jp.exp(-5.0*(action-0.5))) 

    #     # Step MuJoCo
    #     for r in range(40):
    #         mj_data.ctrl[:] = norm_action
    #         mujoco.mj_step(mj_model, mj_data)
    #     mujoco_traj.append((mj_data.qpos.copy(), mj_data.qvel.copy()))

    #     # Step MJX
    #     mjx_state = jax.jit(env.step)(mjx_state, jp.array(action))
    #     mjx_traj.append((np.array(mjx_state.data.qpos), np.array(mjx_state.data.qvel)))


    # # --- Compare trajectories ---
    # for t, ((qpos_mj, qvel_mj), (qpos_mjx, qvel_mjx)) in enumerate(zip(mujoco_traj, mjx_traj)):
    #     pos_err = np.linalg.norm(qpos_mj - qpos_mjx)
    #     vel_err = np.linalg.norm(qvel_mj - qvel_mjx)
    #     print(f"Step {t:03d}: qpos err={pos_err:.6e}, qvel err={vel_err:.6e}")

    # breakpoint()

    import numpy as np

    from mujoco_playground import wrapper
    import os

    eval_env = wrapper.wrap_for_brax_training(env, episode_length=env._max_steps, action_repeat=1)
    jit_env_reset = jax.jit(eval_env.reset)
    jit_env_step = jax.jit(eval_env.step)
    def make_jit_policy(make_policy, params, deterministic):
        return jax.jit(make_policy(params, deterministic))

    import io
    import imageio

    # The function that generates the video, now outside of the Brax loop
    def policy_params_fn(num_steps, make_policy, params, eval_it=0, eval_env=None):

        if eval_it % 10 == 0:
            
            policy = make_jit_policy(make_policy, params, deterministic=True)

            key = jax.random.PRNGKey(seed=1)
            key, subkey = jax.random.split(key)
            state = jit_env_reset(rng=subkey[None,:])

            frames = []
            frame = eval_env.render(state, height=240, width=320, camera='skew_side')
            frames.append(frame)
            for _ in range(eval_env._max_steps):
                key, subkey = jax.random.split(key)
                action, _ = policy(state.obs, subkey[None, :])
                state = jit_env_step(state, action)   # JIT-safe step
                frame = eval_env.render(state, height=240, width=320, camera='skew_side')
                frames.append(frame)

            video_bytes = io.BytesIO()
            imageio.mimwrite(video_bytes, np.stack(frames, axis=0), format='mp4') #, codec='libx264')
            video_bytes.seek(0)

            wandb.log({"rollout_video": wandb.Video(video_bytes, format="mp4")}, step=num_steps)

    # # Now, define the function you pass to Brax.
    # # This function is just a simple wrapper that calls the video function.
    # def policy_params_fn(eval_it, num_steps, make_policy, params, eval_env):
    #     if eval_it % 4 == 0:
    #         policy = make_policy(params, deterministic=True)
    #         create_video(policy, eval_env, num_steps)

    import time
    if config.agent.params.distribution_type == 'normal':
        from brax.training.agents.ppo import networks as ppo_networks
        from brax.training.agents.ppo import train as ppo
    else:
        from mimic.rl.models.BRAX_PPO import ppo_networks as ppo_networks
        from mimic.rl.models.BRAX_PPO import train as ppo
        
    policy_params_fn = functools.partial(policy_params_fn, eval_env=eval_env)

    # clip actions (-1,1) before sigmoiding? ooo you should have sigmoid entropy not tanh bijection
    # warm start policy
    # REMEMBER YOU HAVE HARDCODED ORTHOGONAL INIT WITH SMALL GAIN!!!
    # current no gravity comp

    from flax import linen

    sac_config = config_dict.create(
      num_timesteps=config.total_timesteps,
      num_evals=200,
      num_eval_envs=128,
      reward_scaling=1.0,
      episode_length=env._max_steps,
      normalize_observations=config.env.normalize_observations,
      action_repeat=1,
      discounting=config.agent.params.gamma,
      tau=0.005,
      learning_rate=config.agent.params.learning_rate,
      num_envs=config.n_envs,
      batch_size=config.agent.params.batch_size,
    #   grad_updates_per_step=8,
      grad_updates_per_step=4,
      max_replay_size=1_048_576,
      min_replay_size=8192,
      deterministic_eval=True,
      policy_params_fn=policy_params_fn,
    #   checkpoint_logdir: Optional[str] = None,
    #   restore_checkpoint_path: Optional[str] = None,
        network_factory=config_dict.create(
            hidden_layer_sizes=(256, 128),
            activation=linen.relu, # activation: networks.ActivationFn = linen.relu,
            # preprocess_observations_fn
            distribution_type='tanh_normal', # Literal['normal', 'tanh_normal'] = 'tanh_normal',
            noise_std_type='log',
            init_noise_std=config.agent.params.init_noise_std,
            # noise_std_type='scalar',
            # init_noise_std=0.2,
            state_dependent_std=False,
            policy_network_layer_norm=False,
            q_network_layer_norm=False,
        )
  )
            
    ppo_config = config_dict.create(
        num_timesteps=config.total_timesteps,
        # log_training_metrics=True,
        # training_metrics_steps=100,
        num_envs=config.n_envs,
        batch_size=config.agent.params.batch_size,
        num_minibatches=config.agent.params.num_minibatches,
        unroll_length=config.agent.params.unroll_length,
        # unroll_length=96,
        num_updates_per_batch=config.agent.params.num_updates_per_batch,
        num_resets_per_eval=1,
        num_evals=200,
        num_eval_envs=128,
        reward_scaling=1,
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
        # policy_params_fn=policy_params_fn,
        # save_checkpoint_path=save_path,
        # restore_checkpoint_path='/nfs/nhome/live/jheald/myo_mimic/brax_outputs/000003686400',
        network_factory=config_dict.create(
            policy_hidden_layer_sizes=config.agent.policy_kwargs.net_arch.pi,
            value_hidden_layer_sizes=config.agent.policy_kwargs.net_arch.vf,
            # policy_hidden_layer_sizes=(32,) * 4,
            # value_hidden_layer_sizes=(256,) * 5,
            # activation=linen.tanh, # activation: networks.ActivationFn = linen.swish,
            activation=linen.swish if config.agent.params.activation == 'swish' else linen.tanh, # activation: networks.ActivationFn = linen.swish,
            policy_obs_key="state",
            value_obs_key="state",
            distribution_type='normal', # Literal['normal', 'tanh_normal'] = 'tanh_normal',
            noise_std_type=config.agent.params.noise_std_type,
            init_noise_std=config.agent.params.init_noise_std,
            # noise_std_type='scalar',
            # init_noise_std=0.2,
            state_dependent_std=config.agent.params.state_dependent_std,
        )
    )

    import wandb
    wandb_run = wandb.init(
                            project='myoarmdm_warp',
                            # config=dict(config),
                            config=dict(ppo_config),
                            # group=wandb_cfg.group,
                            # sync_tensorboard=True,
                            # monitor_gym=True,
                            save_code=True,
                            # name=name,
                            # notes=notes,
                            # id=None,
                            # resume=run_id is not None
                        )
    
    times = [time.monotonic()]
    # Progress function for logging
    def progress(num_steps, metrics):
        times.append(time.monotonic())
        # print(f"Step {num_steps} at {times[-1]}: reward={metrics['eval/episode_reward']:.3f}")
        print(f"Step {num_steps:_} at {(times[-1] - times[0]) / 60:.2f} minutes")

        # env_steps = int(num_steps / (ppo_config["action_repeat"]))

        # print(metrics)

        # # sps = num_steps / (times[-1] - times[0])

        wandb.log(metrics, step=num_steps)
        # wandb.log(metrics, step=env_steps)
        
        # Print the key metrics
        # def progress_fn(metrics):
        # wandb.log({"env_steps": int(metrics["env_steps"]), "epoch": metrics.get("epoch", 0)})

        # print(metrics)

        # print(f"--- Training Progress ---")
        # print(f"Total Steps: {num_steps}")
        # print(f"Wall Time: {times[-1] - times[0]:.2f}s")
        # # print(f"Steps Per Second (SPS): {sps:.2f}")
        # print(f"Eval com err: {metrics['eval/episode_obj_com_err']:.3f}")
        # print(f"Eval rot err: {metrics['eval/episode_obj_rot_err']:.3f}")
        # print(f"Eval obj reward: {metrics['eval/episode_obj_reward']:.3f}")
        # print(f"Eval success: {metrics['eval/episode_success']:.3f}")
        # # print(f"Eval env_steps: {env_steps:.3f}")
        # print("-------------------------")

    # breakpoint()

    import datetime
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d")
    BASE_SAVE_PATH = '/nfs/nhome/live/jheald/myo_mimic/brax_outputs'
    save_path = os.path.join(BASE_SAVE_PATH, timestamp, wandb_run.id)
    # ppo_config['save_checkpoint_path'] = save_path

    if config.agent.params.distribution_type != 'normal':
        ppo_config['network_factory']['num_controlled_variables'] = env._num_controlled_variables
        ppo_config['network_factory']['dynamics_hidden_layer_sizes'] = config.agent.params.net_arch_dyn
        ppo_config['network_factory']['dynamics_obs_key'] = 'state_no_time'
        ppo_config['network_factory']['distribution_type'] = config.agent.params.distribution_type
        ppo_config['network_factory']['keep_prob'] = config.agent.params.keep_prob
        ppo_config['network_factory']['subspace_basis_method'] = config.agent.params.subspace_basis_method
        ppo_config['network_factory']['linearization_point'] = config.agent.params.linearization_point
        ppo_config['network_factory']['dim_dependent_latent_std'] = config.agent.params.dim_dependent_latent_std
        ppo_config['network_factory']['postprocessor'] = config.agent.params.postprocessor
        ppo_config['network_factory']['warm_start_bias'] = config.agent.params.warm_start_bias
        ppo_config['network_factory']['pi_init'] = config.agent.params.pi_init
        ppo_config['end_learning_rate'] = config.agent.params.end_learning_rate
        ppo_config['save_final_checkpoint_path'] = save_path
        ppo_config['dynamics_update'] = config.agent.params.dynamics_update

    ppo_params = dict(ppo_config)
    network_factory = functools.partial(
        ppo_networks.make_ppo_networks, **ppo_params.pop("network_factory")
    )
    # Train the model
    make_inference_fn, params, _ = ppo.train(
        environment=env,
        progress_fn=progress,
        network_factory=network_factory,
        wrap_env_fn=wrapper.wrap_for_brax_training,
        num_eval_envs=ppo_params.pop("num_eval_envs"),
        **ppo_params,
    )

    # from brax.training.agents.sac import networks as sac_networks
    # # from brax.training.agents.sac import train as sac
    # from mimic.rl.models.BRAX_SAC import train as sac
    # sac_params = dict(sac_config)
    # network_factory = functools.partial(
    #     sac_networks.make_sac_networks, **sac_params.pop("network_factory")
    # )
    # make_inference_fn, params, _ = sac.train(
    #     environment=env,
    #     progress_fn=progress,
    #     network_factory=network_factory,
    #     wrap_env_fn=wrapper.wrap_for_brax_training,
    #     # num_eval_envs=sac_params.pop("num_eval_envs"),
    #     **sac_params,
    # )

    import imageio

    def render_offscreen_and_save_video(make_inference_fn, params, env, num_steps, video_path='output_video.mp4'):
        """
        Simulates the model and saves an offscreen rendering as a video.

        Args:
            mj_model (mujoco.MjModel): The standard MuJoCo model.
            mj_data (mujoco.MjData): The standard MuJoCo data.
            mjx_model (mjx.Model): The MJX model object.
            mjx_data (mjx.Data): The MJX data object.
            num_steps (int): The number of simulation steps to record.
            video_path (str): The path to save the video file.
        """

        print(f"\nRendering offscreen and saving video to '{video_path}' for {num_steps} steps...")

        # Create an offscreen renderer with a specific window size
        renderer = mujoco.Renderer(env._mj_model, height=240, width=320)
        video_writer = imageio.get_writer(video_path, fps=60)

        # Get the policy function from the factory and the trained parameters
        inference_fn = make_inference_fn(params)

        jit_reset = jax.jit(env.reset)
        jit_step = jax.jit(env.step)
        jit_inference_fn = jax.jit(make_inference_fn(params, deterministic=True))

        # Reset the environment to get the initial state
        rng = jax.random.PRNGKey(seed=1)
        state = jit_reset(rng=rng)

        # We use a standard loop because we need to update the scene at each step,
        # which is a side-effect that is incompatible with JAX JIT compilation.
        for i in range(num_steps):

            act_rng, rng = jax.random.split(rng)
            action, _ = jit_inference_fn(state.obs, act_rng)

            # Step the environment with the action
            state = jit_step(state, action)

            # Get the updated data from the GPU to the CPU for rendering.
            mj_data = mujoco.mjx.get_data(env._mj_model, state.data)

            # Update the renderer's scene and capture the image
            renderer.update_scene(mj_data, camera='skew_side')
            frame = renderer.render()
            video_writer.append_data(frame)

        video_writer.close()
        print(f"Video saved successfully to '{video_path}'.")

    state = env.reset(jax.random.PRNGKey(0))
    render_offscreen_and_save_video(make_inference_fn,
                                    params,
                                    env,
                                    env._max_steps,
                                    video_path=save_path+'trained_policy.mp4')
    
    breakpoint()

    def render_offscreen_and_save_video(
        make_inference_fn,
        params,
        env,
        episode_length,
        video_path='rollout.mp4',
        width=640,
        height=480,
        camera='track',
        fps=30
    ):
        """
        Renders a rollout of a trained policy offscreen and saves a video.

        Args:
            make_inference_fn: A function that creates the policy inference function.
            params: The parameters (weights) of the trained policy.
            env: The Brax environment to run the rollout in.
            episode_length: The maximum number of steps for the rollout.
            video_path: The path to save the output video file.
            width: The width of the video in pixels.
            height: The height of the video in pixels.
            camera: The name of the camera to render from.
            fps: The frames per second for the video.
        """
        print("Generating a rollout and rendering off-screen...")

        # Get the policy function from the factory and the trained parameters
        inference_fn = make_inference_fn(params)

        # Reset the environment to get the initial state
        rng = jax.random.PRNGKey(seed=1)
        state = env.reset(rng=rng)

        # Create a list to store the rendered frames
        frames = []

        # Get the MJX model from the environment
        mjx_model = env._mjx_model

        # Use the Brax HTML renderer to get the renderer object
        renderer = html.make_renderer(mjx_model, (width, height), camera)
        
        # Run the rollout loop
        for _ in range(episode_length):
            # Sample an action from the policy
            action = inference_fn(state.core, state.observation, rng=rng)

            # Step the environment with the action
            state = env.step(state, action)

            # Render the current state to a frame and convert to a NumPy array
            frame = jax.block_until_ready(renderer.render(state.pipeline_state))
            frames.append(frame)
        
        # Use imageio to save the frames as a video
        # The `fps` parameter controls the playback speed
        imageio.mimsave(video_path, frames, fps=fps)

        print(f"Video saved to {video_path}")

    render_offscreen_and_save_video(
        make_inference_fn=make_inference_fn,
        params=params,
        env=env,
        episode_length=env._max_steps,
        video_path='/nfs/nhome/live/jheald/myo_mimic/brax_ppo_rollout.mp4'
    )

    # _ = env.reset()
    # base_env = env.get_attr('env')[0].unwrapped._base_env
    # goals = [base_env.physics.named.data.site_xpos['FSWH/' + site_name] for site_name in ['THtip', 'IFtip', 'MFtip', 'RFtip', 'LFtip']]

    # config.env.name = config.env.name + '-arm'
    # config.env.prelift = False
    # env = make_env(multi_proc=True, controlled_variables=config.agent.controlled_variables, **config.env)

    # base_env = env.get_attr('env')[0].unwrapped._base_env
    # assert (base_env.physics.data.qpos == 0.).all()
    # shoulder_wrist_diff = base_env.physics.named.data.xpos['MyoArm_v0.01/lunate'] - base_env.physics.named.data.xpos['MyoArm_v0.01/full_body']
    
    # import numpy as np
    # shoulder_wrist_dist = np.linalg.norm(shoulder_wrist_diff)
    # print('shoulder_wrist_dist', shoulder_wrist_dist)
    # for t, obj_pos in enumerate(base_env.task.reference_motion._reference_motion['object_translation']):
    #     shoulder_object_diff = obj_pos - base_env.physics.named.data.xpos['MyoArm_v0.01/full_body']
    #     shoulder_object_dist = np.linalg.norm(shoulder_object_diff)
    #     if shoulder_object_dist < shoulder_wrist_dist:
    #         print("reachable", t, shoulder_object_dist)
    #     else:
    #         print("not reachable", t, shoulder_object_dist)
    #         break

    # # breakpoint()

    # import mujoco
    # site_ids = [mujoco.mj_name2id(base_env.physics.model.ptr, mujoco.mjtObj.mjOBJ_SITE, 'MyoArm_v0.01/' + site_name) for site_name in ['THtip', 'IFtip', 'MFtip', 'RFtip', 'LFtip']]
    # joint_ids = [i for i in range(15)]
    # # joint_ids = [i for i in range(44)]
    # start_pos = base_env.task.reference_motion.reset()['position']
    # init_q = np.zeros(44)
    # # init_q[:15] = np.array([-0.27804, 0.11771, -0.11772, 0.278047, -0.0564319,
    # #                         0.455158, 0.204836, -0.204794, -0.455214, 0.0564719,
    # #                         0.255888, 1.14817, -0.255887, 0.279129, 0.844823,])
    # init_q[:15] = np.array([-0.41699846, 0.25120392, -0.14115392, 0.46906393, 0.16752153,
    #                         0.31315027, 0.24552869, -0.15945909, -0.52480217, 0.25199969,
    #                         0.40525918, 1.0433935, -0.080083252, 0.45493275, 0.90639948])
    # init_q[15:] = start_pos[6:]
    # from scipy.optimize import minimize
    # import numpy as np
    # import mujoco

    # class ConstrainedIK:
    #     def __init__(self, model, data, jacp, jacr):
    #         self.model = model
    #         self.data = data
    #         self.jacp = jacp
    #         self.jacr = jacr

    #     def calculate_multi_site_ik(self, goals, init_q, site_ids, joint_ids, equality_constraints, tol=1e-4, max_iter=500):
    #         def loss(qpos):
    #             self.data.qpos[:] = qpos
    #             mujoco.mj_forward(self.model, self.data)
    #             total_error = 0.0
    #             for site_id, goal in zip(site_ids, goals):
    #                 current_pos = self.data.site(site_id).xpos
    #                 total_error += np.linalg.norm(goal - current_pos)**2
    #             return total_error

    #         def build_constraint(j1, j2, coeff):
    #             return lambda qpos: qpos[j1] - coeff * qpos[j2]

    #         constraints = [{'type': 'eq', 'fun': build_constraint(j1, j2, c)} for (j1, j2, c) in equality_constraints]

    #         # --- Build joint bounds from model
    #         n_qpos = self.model.nq
    #         bounds = []
    #         for j in range(n_qpos):
    #             # By default, allow unbounded motion
    #             low, high = -np.inf, np.inf
    #             for i in range(self.model.njnt):
    #                 if self.model.jnt_qposadr[i] == j and self.model.jnt_limited[i]:
    #                     low = self.model.jnt_range[i][0]
    #                     high = self.model.jnt_range[i][1]
    #                     break
    #             bounds.append((low, high))

    #         result = minimize(
    #             loss,
    #             x0=init_q.copy(),
    #             method='SLSQP',
    #             constraints=constraints,
    #             bounds=bounds,
    #             options={'maxiter': max_iter, 'ftol': tol, 'disp': True}
    #         )

    #         if not result.success:
    #             print("Optimization failed:", result.message)
    #         else:
    #             print("Optimization succeeded.")

    #         self.data.qpos[:] = result.x
    #         mujoco.mj_forward(self.model, self.data)
    #         return result.x
    # # class GradientDescentIK:
    # #     def __init__(self, model, data, step_size, tol, jacp, jacr):
    # #         self.model = model
    # #         self.data = data
    # #         self.step_size = step_size
    # #         self.tol = tol
    # #         self.jacp = jacp
    # #         self.jacr = jacr
    # #         self.mean_error = 0.
    # #     def calculate_multi_site_ik(self, goals, init_q, site_ids, joint_ids, max_steps=100_000):
    # #         """
    # #         Moves multiple MuJoCo sites to their corresponding goal positions.
            
    # #         Parameters:
    # #             goals: list of np.array shape (3,) – target world positions for each site
    # #             init_q: np.array – initial joint positions
    # #             site_ids: list of int – MuJoCo site IDs
    # #             prosthesis_ids: list of int – indices of joints to control
    # #             max_steps: int – max number of IK iterations
    # #         """
    # #         assert len(goals) == len(site_ids)
    # #         # assert len(init_q) == len(joint_ids)

    # #         # self.data.qpos[joint_ids] = init_q
    # #         self.data.qpos = init_q
    # #         mujoco.mj_forward(self.model, self.data)

    # #         step = 0
    # #         self.mean_error = float('inf')

    # #         while self.mean_error >= self.tol and step < max_steps:
    # #             step += 1

    # #             total_grad = np.zeros_like(self.data.qpos)
    # #             total_error = 0.0

    # #             for site_id, goal in zip(site_ids, goals):
    # #                 # Compute Jacobian for the site
    # #                 mujoco.mj_jacSite(self.model, self.data, self.jacp, self.jacr, site_id)
    # #                 current_pos = self.data.site(site_id).xpos.copy()
    # #                 error = goal - current_pos
    # #                 total_error += np.linalg.norm(error)

    # #                 # Accumulate gradient contribution from this site
    # #                 grad_i = self.jacp.T @ error
    # #                 total_grad += grad_i

    # #             # Compute mean gradient over all sites
    # #             mean_grad = (total_grad / len(site_ids))

    # #             # Apply update only to controlled joints
    # #             self.data.qpos[joint_ids] += self.step_size * mean_grad[joint_ids]

    # #             # Enforce joint limits
    # #             # check_joint_limits(self.model, self.data.qpos[joint_ids], joint_ids)

    # #             # Forward kinematics update
    # #             mujoco.mj_forward(self.model, self.data)

    # #             self.mean_error = total_error / len(site_ids)

    # #             print(f"Step: {step} | Mean error: {self.mean_error}")

    # model = base_env.physics.model.ptr
    # data = base_env.physics.data.ptr
    # jacp = np.zeros((3, model.nv))  # translation jacobian
    # jacr = np.zeros((3, model.nv))  # rotational jacobian
    # step_size = 1e-1
    # tol = 0.001

    # equality_constraints = [
    #     (model.joint('MyoArm_v0.01/sternoclavicular_r2').qposadr, model.joint('MyoArm_v0.01/shoulder_elv').qposadr, -0.242),
    #     (model.joint('MyoArm_v0.01/sternoclavicular_r3').qposadr, model.joint('MyoArm_v0.01/shoulder_elv').qposadr, 0.1025),
    #     (model.joint('MyoArm_v0.01/unrotscap_r2').qposadr, model.joint('MyoArm_v0.01/shoulder_elv').qposadr, 0.242),
    #     (model.joint('MyoArm_v0.01/unrotscap_r3').qposadr, model.joint('MyoArm_v0.01/shoulder_elv').qposadr, -0.1025),
    #     (model.joint('MyoArm_v0.01/acromioclavicular_r1').qposadr, model.joint('MyoArm_v0.01/shoulder_elv').qposadr, 0.178),
    #     (model.joint('MyoArm_v0.01/acromioclavicular_r2').qposadr, model.joint('MyoArm_v0.01/shoulder_elv').qposadr, -0.049),
    #     (model.joint('MyoArm_v0.01/acromioclavicular_r3').qposadr, model.joint('MyoArm_v0.01/shoulder_elv').qposadr, 0.396),
    #     (model.joint('MyoArm_v0.01/unrothum_r1').qposadr, model.joint('MyoArm_v0.01/shoulder_elv').qposadr, -0.178),
    #     (model.joint('MyoArm_v0.01/unrothum_r2').qposadr, model.joint('MyoArm_v0.01/shoulder_elv').qposadr, 0.049),
    #     (model.joint('MyoArm_v0.01/unrothum_r3').qposadr, model.joint('MyoArm_v0.01/shoulder_elv').qposadr, -0.396),
    #     (model.joint('MyoArm_v0.01/shoulder1_r2').qposadr, model.joint('MyoArm_v0.01/elv_angle').qposadr, -1.0)
    # ]
    # ik_solver = ConstrainedIK(model, data, jacp, jacr)
    # result = ik_solver.calculate_multi_site_ik(
    #     goals, init_q, site_ids, joint_ids, equality_constraints
    # )

    # # ik = GradientDescentIK(model, data, step_size, tol, jacp, jacr)
    # # ik.calculate_multi_site_ik(goals, init_q, site_ids, joint_ids)
    # # result = ik.data.qpos.copy()
    # qpos_str = ' '.join(f'{x:.8g}' for x in result)
    # key_str = f"<key name='start_pose' qpos='{qpos_str}'/>"

    # breakpoint()

    # hand_body_names = [
    #                         # 'MyoArm_v0.01/                                                                                                                                                                                        
    #                         # 'MyoArm_v0.01/full_body                                                                                                                                                                               
    #                         # 'MyoArm_v0.01/thorax                                                                                                                                                                                  
    #                         # 'MyoArm_v0.01//unnamed_body_2                                                                                                                                                                         
    #                         # 'MyoArm_v0.01/clavicle                                                                                                                                                                                
    #                         # 'MyoArm_v0.01/clavphant                                                                                                                                                                               
    #                         # 'MyoArm_v0.01/scapula
    #                         # 'MyoArm_v0.01/scapphant
    #                         # 'MyoArm_v0.01/humphant
    #                         # 'MyoArm_v0.01/humphant1
    #                         # 'MyoArm_v0.01/humerus
    #                         # 'MyoArm_v0.01/ulna
    #                         # 'MyoArm_v0.01/radius
    #                         'MyoArm_v0.01/lunate',
    #                         'MyoArm_v0.01/wrist_point',
    #                         'MyoArm_v0.01/scaphoid',
    #                         'MyoArm_v0.01/pisiform',
    #                         'MyoArm_v0.01/triquetrum',
    #                         'MyoArm_v0.01/capitate',
    #                         'MyoArm_v0.01/trapezium',
    #                         'MyoArm_v0.01/firstmc',
    #                         'MyoArm_v0.01/thknuckle_point',
    #                         'MyoArm_v0.01/proximal_thumb',
    #                         'MyoArm_v0.01/thmiddle_point',
    #                         'MyoArm_v0.01/distal_thumb',
    #                         'MyoArm_v0.01/thdistal_point',
    #                         'MyoArm_v0.01/trapezoid',
    #                         'MyoArm_v0.01/hamate',
    #                         'MyoArm_v0.01/secondmc',
    #                         'MyoArm_v0.01/proxph2',
    #                         'MyoArm_v0.01/ffknuckle_point',
    #                         'MyoArm_v0.01/midph2',
    #                         'MyoArm_v0.01/ffmiddle_point',
    #                         'MyoArm_v0.01/distph2',
    #                         'MyoArm_v0.01/ffdistal_point',
    #                         'MyoArm_v0.01/thirdmc',
    #                         'MyoArm_v0.01/proxph3',
    #                         'MyoArm_v0.01/mfknuckle_point',
    #                         'MyoArm_v0.01/midph3',
    #                         'MyoArm_v0.01/mfmiddle_point',
    #                         'MyoArm_v0.01/distph3',
    #                         'MyoArm_v0.01/mfdistal_point',
    #                         'MyoArm_v0.01/fourthmc',
    #                         'MyoArm_v0.01/proxph4',
    #                         'MyoArm_v0.01/rfknuckle_point',
    #                         'MyoArm_v0.01/midph4',
    #                         'MyoArm_v0.01/rfmiddle_point',
    #                         'MyoArm_v0.01/distph4',
    #                         'MyoArm_v0.01/rfdistal_point',
    #                         'MyoArm_v0.01/fifthmc',
    #                         'MyoArm_v0.01/proxph5',
    #                         'MyoArm_v0.01/lfknuckle_point',
    #                         'MyoArm_v0.01/midph5',
    #                         'MyoArm_v0.01/lfmiddle_point',
    #                         'MyoArm_v0.01/distph5',
    #                         'MyoArm_v0.01/lfdistal_point']
    # # hand_body_names = [hand_body_name.lower() for hand_body_name in hand_body_names]
    # import mujoco
    # from mujoco import viewer
    # import numpy as np
    # envv = env.get_attr('env')[0]
    # obs = envv.reset()
    # model = envv.unwrapped._base_env.physics.model.ptr
    # data = envv.unwrapped._base_env.physics.data.ptr
    # object_name = 'cup'
    # hand_geoms = []
    # object_geoms = []
    # for geom_id in range(model.ngeom):
    #     body_id = model.geom_bodyid[geom_id]
    #     body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)
    #     if body_name is None:
    #         continue  # skip unnamed bodies
    #     if body_name in hand_body_names:
    #         hand_geoms.append(geom_id)
    #     elif object_name.lower() in body_name.lower():
    #         object_geoms.append(geom_id)
    # _object_name = envv.unwrapped._base_env.task.reference_motion.object_name
    # def _contact_obs(data, hand_geoms, object_geoms):

    #     for con_id, contact in enumerate(data.contact):
    #         g1, g2 = contact.geom1, contact.geom2

    #         if g1 in hand_geoms and g2 in object_geoms:
    #             # contact_force = np.zeros((6,1))
    #             # mujoco.mj_contactForce(model, data, con_id, contact_force)
    #             # print(contact_force)
    #             return 1.
    #         elif g2 in hand_geoms and g1 in object_geoms:
    #             # contact_force = np.zeros((6,1))
    #             # mujoco.mj_contactForce(model, data, con_id, contact_force)
    #             # print(contact_force)
    #             return 1.
            
    #     return 0.
    # print("hand-object contact",_contact_obs(data, hand_geoms, object_geoms))
    # for i in range(model.ngeom):
    #     # Get geom name
    #     name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i)
    #     # Get parent body name
    #     body_id = model.geom_bodyid[i]
    #     body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id)

    #     contype = model.geom_contype[i]
    #     conaffinity = model.geom_conaffinity[i]
    #     if contype != 0 or conaffinity != 0:
    #         print(f"Geom: {name}, contype={contype}, conaffinity={conaffinity}, Parent Body: {body_name}")
    # breakpoint()
    # # for _ in range(100):
    # #     input("Press Enter to step...") # Pause between steps
    # #     data.ctrl[:] = 0
    # #     mujoco.mj_step(model, data)
    # #     print("hand-object contact",_contact_obs(data, hand_geoms, object_geoms))
    # # data.qpos[39] = 0.3
    # # mujoco.mj_forward(model, data)
    # with viewer.launch_passive(model, data) as v:
    #     for _ in range(100):
    #         print("hand-object contact",_contact_obs(data, hand_geoms, object_geoms))
    #         data.ctrl[:] = 1.0/(1.0+np.exp(-5.0*(0.2-0.5)))
    #         data.qfrc_applied[:38] = data.qfrc_bias[:38]
    #         # mujoco.mj_forward(model, data)
    #         mujoco.mj_step(model, data)
    #         print(np.linalg.norm(data.qfrc_passive),
    #               np.linalg.norm(data.qfrc_actuator),
    #               np.linalg.norm(data.qfrc_applied),
    #               np.linalg.norm(data.efc_force),
    #               np.linalg.norm(data.qfrc_bias))
    #         # Let the viewer update its state from env
    #         v.sync()

    #         for cont in data.contact:
    #             print('')
    #             print(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[cont.geom1]))
    #             print(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[cont.geom2]))

    #         # breakpoint()

    #         input("Press Enter to step...") # Pause between steps
    # # import imageio
    # renderer = mujoco.Renderer(model)
    # video_path = "/nfs/nhome/live/jheald/myo_mimic/with_equality_constraints.mp4"
    # fps = 30
    # frames = []
    # qfrc_actuator = []
    # qfrc_passive = []
    # qfrc_bias = []
    # efc_force = []
    # for step in range(100):
    #     data.ctrl[:] = 0
    #     mujoco.mj_step(model, data)
    #     # print(np.linalg.norm(data.qfrc_passive),
    #     #     np.linalg.norm(data.qfrc_actuator),
    #     #     np.linalg.norm(data.qfrc_applied),
    #     #     np.linalg.norm(data.efc_force),
    #     #     np.linalg.norm(data.qfrc_bias))
    #     qfrc_actuator.append(np.linalg.norm(data.qfrc_actuator).copy())
    #     qfrc_passive.append(np.linalg.norm(data.qfrc_passive).copy())
    #     qfrc_bias.append(np.linalg.norm(data.qfrc_bias).copy())
    #     efc_force.append(np.linalg.norm(data.efc_force).copy())
    #     renderer.update_scene(data, camera="side")
    #     rgb_image = renderer.render()
    #     frames.append(rgb_image)
    # # Save video
    # print(f"Saving video to {video_path}")
    # imageio.mimsave(video_path, frames, fps=fps)

    # from matplotlib import pyplot as plt
    # plt.plot(qfrc_actuator, label='actuator')
    # plt.plot(qfrc_passive, label='passive')
    # plt.plot(qfrc_bias, label='bias')
    # plt.plot(efc_force, label='efc (constraints)')
    # plt.legend()
    # plt.savefig('/nfs/nhome/live/jheald/myo_mimic/forces_with_constraints.png')
    # # plt.show()

    # breakpoint()

    # import trimesh
    # volumes = [trimesh.load_mesh('/nfs/nhome/live/jheald/myo_mimic/mimic/envs/assets/meshes/objects/cup/' + 'contact' + str(i) + '.stl').volume for i in range(11)]
    # V_total = sum(volumes)
    # M_target = 0.1  # desired total mass in kg
    # density = M_target / V_total
    # import mujoco
    # model = envv.unwrapped._base_env.physics.model.ptr  # this gives you the MjModel
    # # name = "cup/"
    # name = "cup/object"
    # body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
    # mass = model.body_mass[body_id]
    # print(mass)
    # breakpoint()

    if resume_model:
        model = OBJEX_PPO.load(resume_model, env)
        model._last_obs = None
        reset_num_timesteps = False
        total_timesteps -= model.num_timesteps
        if total_timesteps <= 0:
            return model
    else:

        policy_kwargs = make_policy_kwargs(config.agent.policy_kwargs)
        policy_kwargs['pi_and_Q_observations']=env.get_attr('pi_and_Q_observations')[0]
        policy_kwargs['state_dependent_std']=config.agent.params.state_dependent_std
        policy_kwargs['num_controlled_variables']=env.get_attr('num_controlled_variables')[0]
        policy_kwargs['subspace_basis_method']=config.agent.params.subspace_basis_method
        policy_kwargs['fixed_low_rank_std']=config.agent.params.fixed_low_rank_std
        policy_kwargs['use_tanh_bijector']=config.agent.params.use_tanh_bijector
        policy_kwargs['couple_muscles_only']=config.agent.params.couple_muscles_only
        policy_kwargs['full_mean']=config.agent.params.full_mean
        policy_kwargs['mixture_prior_init']=config.agent.params.mixture_prior_init
        policy_kwargs['state_dependent_mixture_weights']=config.agent.params.state_dependent_mixture_weights
        policy_kwargs['target_entropy']=config.agent.params.target_entropy
        policy_kwargs['learn_linearization']=config.agent.params.learn_linearization
        policy_kwargs['linearize_learning_rate']=config.agent.params.linearize_learning_rate

        def linear_schedule(initial_value: float, final_value: float) -> Callable[[float], float]:
            """
            Linear learning rate schedule.

            :param initial_value: Initial learning rate.
            :param final_value: Final learning rate.
            :return: schedule that computes
            current learning rate depending on remaining progress
            """
            def func(progress_remaining: float) -> float:
                """
                Progress will decrease from 1 (beginning) to 0.

                :param progress_remaining:
                :return: current learning rate
                """
                return progress_remaining * initial_value + (1.-progress_remaining) * final_value

            return func

        model = OBJEX_PPO(
                        ActorCriticPolicy,
                        env, verbose=1,
                        tensorboard_log=f"logs/",
                        n_steps=n_steps,
                        gamma=config.agent.params.gamma,
                        gae_lambda=config.agent.params.gae_lambda,
                        learning_rate=config.agent.params.learning_rate,
                        # learning_rate=linear_schedule(config.agent.params.learning_rate, config.agent.params.learning_rate*0.1),
                        ent_coef=config.agent.params.ent_coef,
                        vf_coef=config.agent.params.vf_coef,
                        clip_range=config.agent.params.clip_range,
                        batch_size=config.agent.params.batch_size,
                        n_epochs=config.agent.params.n_epochs,
                        dynamics_learning_rate=config.agent.params.dynamics_learning_rate,
                        dynamics_n_epochs=config.agent.params.dynamics_n_epochs,
                        net_arch_dyn=config.agent.params.net_arch_dyn,
                        dynamics_dropout=config.agent.params.dynamics_dropout,
                        subspace_basis_method=config.agent.params.subspace_basis_method,
                        bottleneck_actions=config.agent.params.bottleneck_actions,
                        mse_dynamics_loss=config.agent.params.mse_dynamics_loss,
                        # mse_dynamics_loss=False if config.agent.params.learn_linearization else config.agent.params.mse_dynamics_loss,
                        target_entropy=config.agent.params.target_entropy,
                        full_mean=config.agent.params.full_mean,
                        learn_ent_coef=config.agent.params.learn_ent_coef,
                        ent_coef_lr=config.agent.params.ent_coef_lr,
                        learn_linearization=config.agent.params.learn_linearization,
                        linearize_dropout=config.agent.params.linearize_dropout,
                        net_arch_lin=config.agent.params.net_arch_lin,
                        linearize_learning_rate=config.agent.params.linearize_learning_rate,
                        pi_and_Q_observations=env.get_attr('pi_and_Q_observations')[0],
                        controlled_variables=env.get_attr('controlled_variables')[0],
                        use_tanh_bijector=config.agent.params.use_tanh_bijector,
                        dynamics_update=config.agent.params.dynamics_update,
                        only_learn_linearization=config.agent.params.only_learn_linearization,
                        policy_kwargs=policy_kwargs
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
            model.policy.set_action_bias(bias, config.agent.params.full_mean, config.env.name)
        reset_num_timesteps = True

    # reload_env = make_env(multi_proc=True, controlled_variables='Shoulder3DoFObj', **config.env)
    # saved_model = OBJEX_PPO.load("/nfs/nhome/live/jheald/myo_mimic/outputs/2025-08-29/01-54-16/restore_checkpoint", env=reload_env, device="cuda")
    # # model.policy.load_state_dict(saved_model.policy.state_dict())
    # # for p1, p2 in zip(model.policy.parameters(), saved_model.policy.parameters()): assert torch.allclose(p1, p2) # print(torch.allclose(p1, p2))
    # saved_sd = saved_model.policy.state_dict()
    # current_sd = model.policy.state_dict()
    # # Patch log_std
    # if saved_sd["log_std"].shape != current_sd["log_std"].shape:
    #     old_log_std = saved_sd["log_std"]
    #     new_log_std = current_sd["log_std"].clone()  # keep current shape (78)
    #     # Copy as much as possible
    #     n = min(old_log_std.shape[0], new_log_std.shape[0])
    #     new_log_std[:n] = old_log_std[:n]
    #     new_log_std[n:] = -20
    #     saved_sd["log_std"] = new_log_std
    # # Now load everything strictly
    # model.policy.load_state_dict(saved_sd, strict=True)

    # date_str = '14-22-46'
    # print('RELOADING MODEL', date_str)
    # reload_env = make_env(multi_proc=True, controlled_variables='Shoulder3DoFObjSVsAllCont', **config.env)
    # saved_model = OBJEX_PPO.load("/nfs/nhome/live/jheald/myo_mimic/outputs/2025-08-31/" + date_str + "/restore_checkpoint", env=reload_env, device="cuda")
    # # saved_model = OBJEX_PPO.load("/nfs/nhome/live/jheald/myo_mimic/outputs/2025-08-29/01-54-16/restore_checkpoint", env=reload_env, device="cuda")
    # # saved_model = OBJEX_PPO.load("/nfs/nhome/live/jheald/myo_mimic/outputs/2025-08-31/" + date_str + "/restore_checkpoint", env=env, device="cuda")
    # # buffer = saved_model.rollout_buffer
    # # average_action = buffer.actions.mean(axis=0)
    # # average_action.mean()
    # saved_state_dict = saved_model.policy.dynamics.model.state_dict()
    # with torch.no_grad(): # Overwrite your model's dynamics network
    #     model.policy.dynamics.model.load_state_dict(saved_state_dict)
    # for p1, p2 in zip(model.policy.dynamics.model.parameters(), saved_model.policy.dynamics.model.parameters()): assert torch.allclose(p1, p2) # print(torch.allclose(p1, p2))
    # # with torch.no_grad(): # Overwrite your model's linearization network
    # #     model.policy.linearize.model.load_state_dict(saved_model.policy.linearize.model.state_dict())
    # # for p1, p2 in zip(model.policy.linearize.model.parameters(), saved_model.policy.linearize.model.parameters()): assert torch.allclose(p1, p2) # print(torch.allclose(p1, p2))
    
    # # print('NOT RELOADING MODEL')

    # saved_model = OBJEX_PPO.load("/nfs/nhome/live/jheald/myo_mimic/outputs/2025-08-24/19-32-35/models/model", env=env, device="cuda")
    # with torch.no_grad(): # Overwrite your model's dynamics network
    #     model.policy.dynamics.model.load_state_dict(saved_model.policy.dynamics.model.state_dict())
    # for p1, p2 in zip(model.policy.dynamics.model.parameters(), saved_model.policy.dynamics.model.parameters()): assert torch.allclose(p1, p2) # print(torch.allclose(p1, p2))
    # # below line overwrite mlp_extractor, value_net, action_net and log_std, but doesn't change optimizer state
    # model.policy.load_state_dict(saved_model.policy.state_dict())
    # for p1, p2 in zip(model.policy.parameters(), saved_model.policy.parameters()): assert torch.allclose(p1, p2) # print(torch.allclose(p1, p2))
    # with torch.no_grad():  # prevents autograd from tracking the assignment
    #     model.policy.linearize.model.linearize_out.bias.fill_(0.2)

    # rl_models_499968_steps
    # rl_models_749952_steps
    # rl_models_999936_steps
    # saved_model = OBJEX_PPO.load("/nfs/nhome/live/jheald/myo_mimic/outputs/2025-08-26/11-30-28/logs/rl_models_749952_steps", env=env, device="cuda")
    # saved_model = OBJEX_PPO.load("/nfs/nhome/live/jheald/myo_mimic/outputs/2025-08-26/11-30-28/logs/rl_models_1249920_steps", env=env, device="cuda")
    # with torch.no_grad(): # Overwrite your model's dynamics network
    #     model.policy.dynamics.model.load_state_dict(saved_model.policy.dynamics.model.state_dict())
    # for p1, p2 in zip(model.policy.dynamics.model.parameters(), saved_model.policy.dynamics.model.parameters()): assert torch.allclose(p1, p2) # print(torch.allclose(p1, p2))
    # with torch.no_grad(): # Overwrite your model's linearization network
    #     model.policy.linearize.model.load_state_dict(saved_model.policy.linearize.model.state_dict())
    # for p1, p2 in zip(model.policy.linearize.model.parameters(), saved_model.policy.linearize.model.parameters()): assert torch.allclose(p1, p2) # print(torch.allclose(p1, p2))

    # initialize callbacks and train
    # if config.env['name'] == 'set1':
    if not (type(config.env['name']) == str):
        setEnv = tuple(config.env['name'])
        eval_callback =[]
        config_env = config.env.copy()
        for s in setEnv:
            config_env['name'] = s
            eval_env = make_eval_env(True, config.agent.controlled_variables, config.n_eval_envs, **config.env)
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

import functools
# import gym
import numpy as np
from mimic import suite
from omegaconf import OmegaConf
# from stable_baselines3.common.monitor import Monitor
# from stable_baselines3.common.callbacks import BaseCallback
# from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, \
#                                              VecVideoRecorder

# from mimic.rl.models.OBJEX.wrapper import MyoDMPreLiftWrapper, myoDMContactObs, GraspReward, MyoDMNoTouchPenaltyWrapper

# class InfoCallback(BaseCallback):
#     def _on_rollout_end(self) -> None:
#         all_keys = {}
#         for info in self.model.ep_info_buffer:
#             for k, v in info.items():
#                 if k in ('r', 't', 'l'):
#                     continue
#                 elif k not in all_keys:
#                     all_keys[k] = []
#                 all_keys[k].append(v)

#         for k, v in all_keys.items():
#             self.model.logger.record(f'env/{k}', np.mean(v))

#     def _on_step(self) -> bool:
#         return True

# class _ObsExtractor(gym.Wrapper):
#     def __init__(self, env, state_keyword, info_keywords):
#         super().__init__(env=env)
#         self._state_keyword = state_keyword
#         self.observation_space = env.observation_space[state_keyword] 
#         self._info_keywords = info_keywords
    
#     def step(self, action):
#         o, r, done, info = self.env.step(action)
        
#         if isinstance(o, list) and not o: # Simulation instability detected
#             print(f"WARNING: _ObsExtractor received empty observation (type: {type(o)}) from underlying env. "
#                   f"Using distinct placeholder and marking bad transition.")
            
#             default_obs = np.full(self.observation_space.shape, 0.0, dtype=self.observation_space.dtype)
            
#             # r = -100.0 # Apply a large negative reward penalty
            
#             done = True 
            
#             info['bad_transition'] = True 

#             o = default_obs # Replace the empty list with the placeholder

#             r = 0.

#             for info_keyword in self._info_keywords:
#                 if info_keyword not in info:
#                     info[info_keyword] = np.nan
        
#         elif isinstance(o, dict):
#             o = o[self._state_keyword]

#         return o, r, done, info

#     def reset(self, **kwargs):
#         o = self.env.reset(**kwargs)
#         if isinstance(o, list) and not o:
#             print(f"WARNING: _ObsExtractor received empty observation on reset (type: {type(o)}). "
#                   f"Returning distinct placeholder.")
#             return np.full(self.observation_space.shape, 0.0, dtype=self.observation_space.dtype)
        
#         elif isinstance(o, dict):
#             return o[self._state_keyword]

# class _ObsExtractor(gym.Wrapper):
#     def __init__(self, env, state_keyword):
#         super().__init__(env=env)
#         self._state_keyword = state_keyword
#         self.observation_space = env.observation_space[state_keyword]
    
#     def step(self, action):
#         o, r, done, info = self.env.step(action)
#         return o[self._state_keyword], r, done, info

#     def reset(self, **kwargs):
#         return self.env.reset(**kwargs)[self._state_keyword]

# class FallbackCheckpoint(BaseCallback):
#     def __init__(self, checkpoint_freq=1, verbose=0):
#         super().__init__(verbose)
#         self.checkpoint_freq = checkpoint_freq

#     def _on_step(self) -> bool:
#         if self.n_calls % self.checkpoint_freq == 0 or self.n_calls <= 1:
#             self.model.save('restore_checkpoint')
#         return True


def _env_maker(controlled_variables, prelift, no_touch_penalty, penalty_inflection, name, task_kwargs, env_kwargs, state_keyword, info_keywords):
    np.random.seed()
    domain, task = name.split('-', 1)
    env = suite.load_myo(domain, task, OmegaConf.to_container(task_kwargs),
                     dict(env_kwargs), gym_wrap=True)
    # env = _ObsExtractor(env, state_keyword, info_keywords)
    # env = Monitor(env, info_keywords=tuple(info_keywords))
    # if prelift:
    #     env = MyoDMPreLiftWrapper(env)
    # if no_touch_penalty:
    #     # env = myoDMContactObs(env, domain)
    #     env = MyoDMNoTouchPenaltyWrapper(env, domain, no_touch_penalty, penalty_inflection)
    # if controlled_variables == 'WristFingertips':
    #     from mimic.rl.models.OBJEX.wrapper import MyoDMObsWrapperWristFingertips as CVWrapper
    # elif controlled_variables == 'ObjQvel':
    #     from mimic.rl.models.OBJEX.wrapper import PGDMObsWrapperObjQvel as CVWrapper
    # elif controlled_variables == 'ObjCvel':
    #     from mimic.rl.models.OBJEX.wrapper import PGDMObsWrapperObjCvel as CVWrapper
    # elif controlled_variables == 'Oppose':
    #     from mimic.rl.models.OBJEX.wrapper import MyoDMObsWrapperWristOppose as CVWrapper
    # elif controlled_variables == 'CvelGraspIsotropy':
    #     from mimic.rl.models.OBJEX.wrapper import PGDMObsWrapperObjCvelGraspIsotropy as CVWrapper
    # elif controlled_variables == 'QvelGraspIsotropy':
    #     from mimic.rl.models.OBJEX.wrapper import PGDMObsWrapperObjQvelGraspIsotropy as CVWrapper
    # elif controlled_variables == 'CvelGraspMinS':
    #     from mimic.rl.models.OBJEX.wrapper import PGDMObsWrapperObjCvelGraspMinS as CVWrapper
    # elif controlled_variables == 'QvelGraspMinS':
    #     from mimic.rl.models.OBJEX.wrapper import PGDMObsWrapperObjQvelGraspMinS as CVWrapper
    # elif controlled_variables == 'QvelGraspVol':
    #     from mimic.rl.models.OBJEX.wrapper import PGDMObsWrapperObjQvelGraspVolume as CVWrapper
    # elif controlled_variables == 'CvelGraspVol':
    #     from mimic.rl.models.OBJEX.wrapper import PGDMObsWrapperObjCvelGraspVolume as CVWrapper
    # elif controlled_variables == 'GraspSVsQvel':
    #     from mimic.rl.models.OBJEX.wrapper import PGDMObsWrapperObjGraspSVsQvel as CVWrapper
    # elif controlled_variables == 'GraspSVsCvel':
    #     from mimic.rl.models.OBJEX.wrapper import PGDMObsWrapperObjGraspSVsCvel as CVWrapper
    # elif controlled_variables == 'GraspQvelSVs':
    #     from mimic.rl.models.OBJEX.wrapper import PGDMObsWrapperObjQvelGraspSVs as CVWrapper
    # elif controlled_variables == 'GraspCvelSVs':
    #     from mimic.rl.models.OBJEX.wrapper import PGDMObsWrapperObjCvelGraspSVs as CVWrapper
    # elif controlled_variables == 'CVelSlip':
    #     from mimic.rl.models.OBJEX.wrapper import PGDMObsWrapperObjCvelSlippage as CVWrapper
    # elif controlled_variables == 'QVelSlip':
    #     from mimic.rl.models.OBJEX.wrapper import PGDMObsWrapperObjQvelSlippage as CVWrapper
    # elif controlled_variables == 'CvelArm':
    #     from mimic.rl.models.OBJEX.wrapper import PGDMObsWrapperObjCvelArm as CVWrapper
    # elif controlled_variables == 'CvelArmIsotropy':
    #     from mimic.rl.models.OBJEX.wrapper import PGDMObsWrapperObjCvelArmIsotropy as CVWrapper
    # elif controlled_variables == 'ArmWristTips':
    #     from mimic.rl.models.OBJEX.wrapper import PGDMObsWrapperArmWristTips as CVWrapper
    # elif controlled_variables == 'ArmWrist':
    #     from mimic.rl.models.OBJEX.wrapper import PGDMObsWrapperArmWrist as CVWrapper
    # elif controlled_variables == 'HumerusObjIsotropy':
    #     from mimic.rl.models.OBJEX.wrapper import PGDMObsWrapperHumerusObjIsotropy as CVWrapper
    # elif controlled_variables == 'HumerusObj':
    #     from mimic.rl.models.OBJEX.wrapper import PGDMObsWrapperHumerusObj as CVWrapper
    # elif controlled_variables == 'ObjIsotropy':
    #     from mimic.rl.models.OBJEX.wrapper import PGDMObsWrapperObjIsotropy as CVWrapper
    # elif controlled_variables == 'Qvel':
    #     from mimic.rl.models.OBJEX.wrapper import PGDMObsWrapperQvel as CVWrapper
    # elif controlled_variables == 'Shoulder3DoFObj':
    #     from mimic.rl.models.OBJEX.wrapper import PGDMObsWrapperShoulder3DoFObj as CVWrapper
    # elif controlled_variables == 'Shoulder3DoFObjMinSV':
    #     from mimic.rl.models.OBJEX.wrapper import PGDMObsWrapperShoulder3DoFObjMinSV as CVWrapper
    # elif controlled_variables == 'ObjMinSV':
    #     from mimic.rl.models.OBJEX.wrapper import PGDMObsWrapperObjMinSV as CVWrapper
    # elif controlled_variables == 'Shoulder3DoFObjSlip':
    #     from mimic.rl.models.OBJEX.wrapper import PGDMObsWrapperShoulder3DoFObjSlip as CVWrapper
    # elif controlled_variables == 'ObjSlip':
    #     from mimic.rl.models.OBJEX.wrapper import PGDMObsWrapperObjSlip as CVWrapper
    # elif controlled_variables == 'Shoulder3DoFObjSVs':
    #     from mimic.rl.models.OBJEX.wrapper import PGDMObsWrapperShoulder3DoFObjSVs as CVWrapper
    # elif controlled_variables == 'ObjSVs':
    #     from mimic.rl.models.OBJEX.wrapper import PGDMObsWrapperObjSVs as CVWrapper
    # elif controlled_variables == 'Shoulder3DoFObjIsotropy':
    #     from mimic.rl.models.OBJEX.wrapper import PGDMObsWrapperShoulder3DoFObjIsotropy as CVWrapper
    # elif controlled_variables == 'ObjIsotropy':
    #     from mimic.rl.models.OBJEX.wrapper import PGDMObsWrapperObjIsotropy as CVWrapper
    # elif controlled_variables == 'Shoulder3DoFObjMinSVSumForce':
    #     from mimic.rl.models.OBJEX.wrapper import PGDMObsWrapperShoulder3DoFObjMinSVSumForce as CVWrapper
    # elif controlled_variables == 'Shoulder3DoFObjSumForce':
    #     from mimic.rl.models.OBJEX.wrapper import PGDMObsWrapperShoulder3DoFObjSumForce as CVWrapper
    # elif controlled_variables == 'ObjQvelSumForce':
    #     from mimic.rl.models.OBJEX.wrapper import PGDMObsWrapperObjQvelSumForce as CVWrapper
    # elif controlled_variables == 'Shoulder3DoFObjTouchTable':
    #     from mimic.rl.models.OBJEX.wrapper import PGDMObsWrapperShoulder3DoFObjTouchTable as CVWrapper
    # elif controlled_variables == 'Shoulder3DoFObjSVsAllCont':
    #     from mimic.rl.models.OBJEX.wrapper import PGDMObsWrapperShoulder3DoFObjSVsAllCont as CVWrapper
    # elif controlled_variables == 'Shoulder3DoFObjSVsAllContTouchTable':
    #     from mimic.rl.models.OBJEX.wrapper import PGDMObsWrapperShoulder3DoFObjSVsAllContTouchTable as CVWrapper
    # env = CVWrapper(env, domain)
    # # env = GraspReward(env)
    return env

# setEnv = ["wineglass-drink2", "waterbottle-shake1",
#            "stamp-stamp1",  "scissors-use1", "airplane-pass1",
#            "mug-drink3", "toruslarge-inspect1", "banana-pass1",
#            "airplane-fly1", "cup-pour1", "train-play1", "alarmclock-see1",
#            "hammer-use1", "cup-drink1", "wineglass-toast1"]
# setEnv = ['wineglass-drink2', 'waterbottle-shake1',
#             'stamp-stamp1', 'scissors-use1']

def make_env(multi_proc, controlled_variables, prelift, no_touch_penalty, penalty_inflection, n_envs, vid_freq, vid_length, **kwargs):

    print(type(kwargs['name']),kwargs['name'])
    # import ipdb; ipdb.set_trace()
    if not (type(kwargs['name']) == str):
        setEnv = tuple(kwargs['name'])
        # kwargs['name'] == 'set1':
        c_kwargs = kwargs.copy()
        env_maker =[]
        for s in setEnv:
            c_kwargs['name'] = s
            env_maker.append(functools.partial(_env_maker, controlled_variables, prelift, no_touch_penalty, penalty_inflection, **c_kwargs))
        env = SubprocVecEnv([env_maker[i%len(setEnv)] for i in range(n_envs)])
    else:
        env_maker = functools.partial(_env_maker, controlled_variables, prelift, no_touch_penalty, penalty_inflection, **kwargs)
        return _env_maker(controlled_variables, prelift, no_touch_penalty, penalty_inflection, **kwargs)
        # if multi_proc:
        #     env = SubprocVecEnv([env_maker for _ in range(n_envs)])
        # else:
        #     env = DummyVecEnv([env_maker for _ in range(n_envs)])

    # env = VecExtractDictObs(env, key=state_keyword)

    # if vid_freq is not None:
    #     vid_freq = max(int(vid_freq // n_envs), 1)
    #     trigger = lambda x: x % vid_freq == 0 or x <= 1
    #     env = VecVideoRecorder(env, "videos/",
    #                         record_video_trigger=trigger,
    #                         video_length=vid_length)
    # return env

def get_warm_start(env_args):
    # e = _env_maker(controlled_variables, env_args.prelift,
    #                env_args.name, env_args.task_kwargs,
    #                env_args.env_kwargs, env_args.state_keyword, env_args.info_keywords)
    # zero_ac = e.reset()['zero_ac'].copy().astype(np.float32)
    _, task = env_args.name.split('-', 1)
    if task[-1][-4:] == '-arm':
        zero_ac = np.ones((63,)) * 0.2 
        # zero_ac = np.zeros((63,))
        # zero_ac[:39] = 0.2
    else:
        zero_ac = np.zeros((45,))
        zero_ac[1] += 0.2; zero_ac[6:] += 0.2
        # zero_ac[1] += 0.02; zero_ac[3] += 0.02; zero_ac[6+8:6+15] += 0.02; zero_ac[6+24] += 0.02
    return np.clip(zero_ac, -1, 1)


def make_policy_kwargs(policy_config):
    return OmegaConf.to_container(policy_config)

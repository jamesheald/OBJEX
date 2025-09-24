import functools, gym
import numpy as np
from mimic import suite
from omegaconf import OmegaConf
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, \
                                             VecVideoRecorder # VecExtractDictObs

from gym import spaces
from stable_baselines3.common.vec_env.base_vec_env import VecEnv, VecEnvStepReturn, VecEnvWrapper

from mimic.rl.models.OBJEX.wrapper import MyoDMPreLiftWrapper, myoDMContactObs, MyoDMNoTouchPenaltyWrapper

class VecExtractDictObs(VecEnvWrapper):
    """
    A vectorized wrapper for extracting dictionary observations.

    :param venv: The vectorized environment
    :param key: The key of the dictionary observation
    """

    def __init__(self, venv: VecEnv, key: str):
        self.key = key
        assert isinstance(
            venv.observation_space, spaces.Dict
        ), f"VecExtractDictObs can only be used with Dict obs space, not {venv.observation_space}"
        super().__init__(venv=venv, observation_space=venv.observation_space.spaces[self.key])

    def reset(self) -> np.ndarray:
        obs = self.venv.reset()
        assert isinstance(obs, dict)
        return obs[self.key]

    def step_wait(self) -> VecEnvStepReturn:
        obs, reward, done, infos = self.venv.step_wait()
        assert isinstance(obs, dict)
        for info in infos:
            if "terminal_observation" in info:
                info["terminal_observation"] = info["terminal_observation"][self.key]
        return obs[self.key], reward, done, infos

class InfoCallback(BaseCallback):
    def _on_rollout_end(self) -> None:
        all_keys = {}
        for info in self.model.ep_info_buffer:
            for k, v in info.items():
                if k in ('r', 't', 'l'):
                    continue
                elif k not in all_keys:
                    all_keys[k] = []
                all_keys[k].append(v)

        for k, v in all_keys.items():
            self.model.logger.record(f'env/{k}', np.mean(v))

    def _on_step(self) -> bool:
        return True

class _ObsExtractor(gym.Wrapper):
    def __init__(self, env, state_keyword, info_keywords):
        super().__init__(env=env)
        self._state_keyword = state_keyword
        self.observation_space = env.observation_space[state_keyword] 
        self._info_keywords = info_keywords
    
    def step(self, action):
        o, r, done, info = self.env.step(action)
        
        if isinstance(o, list) and not o: # Simulation instability detected
            print(f"WARNING: _ObsExtractor received empty observation (type: {type(o)}) from underlying env. "
                  f"Using distinct placeholder and marking bad transition.")
            
            default_obs = np.full(self.observation_space.shape, 0.0, dtype=self.observation_space.dtype)
            
            # r = -100.0 # Apply a large negative reward penalty
            
            done = True 
            
            info['bad_transition'] = True 

            o = default_obs # Replace the empty list with the placeholder

            r = 0.

            for info_keyword in self._info_keywords:
                if info_keyword not in info:
                    info[info_keyword] = np.nan
        
        elif isinstance(o, dict):
            o = o[self._state_keyword]

        return o, r, done, info

    def reset(self, **kwargs):
        o = self.env.reset(**kwargs)
        if isinstance(o, list) and not o:
            print(f"WARNING: _ObsExtractor received empty observation on reset (type: {type(o)}). "
                  f"Returning distinct placeholder.")
            return np.full(self.observation_space.shape, 0.0, dtype=self.observation_space.dtype)
        
        elif isinstance(o, dict):
            return o[self._state_keyword]

class FallbackCheckpoint(BaseCallback):
    def __init__(self, checkpoint_freq=1, verbose=0):
        super().__init__(verbose)
        self.checkpoint_freq = checkpoint_freq

    def _on_step(self) -> bool:
        if self.n_calls % self.checkpoint_freq == 0 or self.n_calls <= 1:
            self.model.save('restore_checkpoint')
        return True


def _env_maker(prelift, no_touch_penalty, penalty_inflection, state_keyword, name, task_kwargs, env_kwargs, info_keywords):
    np.random.seed()
    domain, task = name.split('-', 1)
    env = suite.load_myo(domain, task, OmegaConf.to_container(task_kwargs),
                     dict(env_kwargs), gym_wrap=True)
    env = _ObsExtractor(env, state_keyword, info_keywords)
    env = Monitor(env, info_keywords=tuple(info_keywords))
    if prelift:
        env = MyoDMPreLiftWrapper(env)
    if no_touch_penalty:
        env = MyoDMNoTouchPenaltyWrapper(env, domain, no_touch_penalty, penalty_inflection)
        # env = myoDMContactObs(env, domain)
    return env

# setEnv = ["wineglass-drink2", "waterbottle-shake1",
#            "stamp-stamp1",  "scissors-use1", "airplane-pass1",
#            "mug-drink3", "toruslarge-inspect1", "banana-pass1",
#            "airplane-fly1", "cup-pour1", "train-play1", "alarmclock-see1",
#            "hammer-use1", "cup-drink1", "wineglass-toast1"]
# setEnv = ['wineglass-drink2', 'waterbottle-shake1',
#             'stamp-stamp1', 'scissors-use1']

def make_env(multi_proc, prelift, no_touch_penalty, penalty_inflection, n_envs, state_keyword, vid_freq, vid_length, **kwargs):
    print(type(kwargs['name']),kwargs['name'])
    # import ipdb; ipdb.set_trace()
    if not (type(kwargs['name']) == str):
        setEnv = tuple(kwargs['name'])
        # kwargs['name'] == 'set1':
        c_kwargs = kwargs.copy()
        env_maker =[]
        for s in setEnv:
            c_kwargs['name'] = s
            env_maker.append(functools.partial(_env_maker, prelift, no_touch_penalty, penalty_inflection, **c_kwargs))
        env = SubprocVecEnv([env_maker[i%len(setEnv)] for i in range(n_envs)])
    else:
        env_maker = functools.partial(_env_maker, prelift, no_touch_penalty, penalty_inflection, state_keyword, **kwargs)
        if multi_proc:
            env = SubprocVecEnv([env_maker for _ in range(n_envs)])
        else:
            env = DummyVecEnv([env_maker for _ in range(n_envs)])

    # env = VecExtractDictObs(env, key=state_keyword)

    if vid_freq is not None:
        vid_freq = max(int(vid_freq // n_envs), 1)
        trigger = lambda x: x % vid_freq == 0 or x <= 1
        env = VecVideoRecorder(env, "videos/",
                            record_video_trigger=trigger,
                            video_length=vid_length)
    return env


def get_warm_start(env_args):
    e = _env_maker(env_args.prelift, env_args.no_touch_penalty, env_args.penalty_inflection, env_args.state_keyword,
                   env_args.name, env_args.task_kwargs, env_args.env_kwargs, env_args.info_keywords)
    # zero_ac = e.reset()['zero_ac'].copy().astype(np.float32)
    _, task = env_args.name.split('-', 1)
    if task[-4:] == '-arm':
        zero_ac = np.ones((e.action_space.shape[0],)) * 0.2
    else:
        zero_ac = np.zeros((45,))
        zero_ac[1] += 0.2; zero_ac[6:] += 0.2
        # zero_ac[1] += 0.02; zero_ac[3] += 0.02; zero_ac[6+8:6+15] += 0.02; zero_ac[6+24] += 0.02
    return np.clip(zero_ac, -1, 1)


def make_policy_kwargs(policy_config):
    return OmegaConf.to_container(policy_config)

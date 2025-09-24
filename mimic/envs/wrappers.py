"""
DeepMind Control Suite Wrapper directly sourced from:
https://github.com/denisyarats/dmc2gym

Modified by Sudeep Dasari

MIT License
Copyright (c) 2020 Denis Yarats
Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:
The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.
THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
from gym import core, spaces
import numpy as np
from dm_env import specs
import collections


def _spec_to_box(spec):
    def extract_min_max(s):
        assert s.dtype == np.float64 or s.dtype == np.float32
        dim = np.int(np.prod(s.shape))
        if type(s) == specs.Array:
            bound = np.inf * np.ones(dim, dtype=np.float32)
            return -bound, bound
        elif type(s) == specs.BoundedArray:
            zeros = np.zeros(dim, dtype=np.float32)
            return s.minimum + zeros, s.maximum + zeros

    mins, maxs = [], []
    for s in spec:
        mn, mx = extract_min_max(s)
        mins.append(mn)
        maxs.append(mx)
    low = np.concatenate(mins, axis=0)
    high = np.concatenate(maxs, axis=0)
    assert low.shape == high.shape
    return spaces.Box(low, high, dtype=np.float32)


class GymWrapper(core.Env):
    metadata = {"render.modes": ['rgb_array'], "video.frames_per_second": 25}

    def __init__(self, base_env):
        """
        Initializes
        """
        self._base_env = base_env
        self._flat_dict = False

        # parses and stores action space
        self.action_space = _spec_to_box([base_env.action_spec()])
        # parses and stores (possibly nested) observation space
        if isinstance(base_env.observation_spec(), (dict, collections.OrderedDict)):
            obs_space = collections.OrderedDict()
            for k, v in base_env.observation_spec().items():
                obs_space[k] = _spec_to_box([v])
            self.observation_space = spaces.Dict(obs_space)
            if base_env.flat_obs:
                self.observation_space = self.observation_space['observations']
                self._flat_dict = True
        else:
            self.observation_space = _spec_to_box([base_env.observation_spec()])

    def reset(self):
        step = self._base_env.reset()
        obs = step.observation
        obs = obs['observations'] if self._flat_dict else obs
        return obs


    def step(self, action):
        try:
            step = self._base_env.step(action.astype(self.action_space.dtype))
            o = step.observation
            o = o['observations'] if self._flat_dict else o
            r = step.reward
            done = step.last()
        except:
            print('EXCEPTION')
            #     print(action)
            # import ipdb; ipdb.set_trace()
            return [], -10000000, True, self._base_env._task.step_info

        info = self._base_env._task.step_info
        
        return o, r, done, info

    def render(self, mode='rgb_array', height=240, width=320, camera_id=0):
        assert mode == 'rgb_array', "env only supports rgb_array rendering"
        return self._base_env._physics.render(height=height, width=width,
                                                camera_id=camera_id)

    @property
    def wrapped(self):
        return self._base_env

import yaml
import numpy as np
from dm_env import specs
from mimic.envs import mj_models, traj_abspath
from mimic.envs import asset_abspath
from dm_control.utils import containers
from mimic.envs.control import Environment, ReferenceMotionTask
from mimic.envs.reference import HandObjectReferenceMotion
from mimic.envs.rewards import ObjectMimic
from mimic.envs.mujoco.adroit import Physics


class ObjMimicTask(ReferenceMotionTask):
    def __init__(self, object_name, data_path, reward_kwargs, append_time):
        reference_motion = HandObjectReferenceMotion(object_name, data_path)
        reward_fn = ObjectMimic(**reward_kwargs)
        self._append_time = append_time
        super().__init__(reference_motion, [reward_fn])
    
    def get_observation(self, physics):
        obs = super().get_observation(physics)
        
        # append time to observation if needed
        if self._append_time:
            t = self.reference_motion.time
            t = np.array([1, 4, 6, 8]) * t
            t = np.concatenate((np.sin(t), np.cos(t)))
            obs['state'] = np.concatenate((obs['state'], t))
        return obs


def _deman_task_factory(name, object_class, target_path):
    def task(append_time=True, reward_kwargs={}, environment_kwargs={}):
        # load target data and construct environment
        object_model = object_class()
        object_name = '{}/object'.format(object_model.mjcf_model.model)
        env = mj_models.TableEnv()
        env.attach(mj_models.Adroit(limp=False))
        env.attach(object_model)

        # build task using reference motion data
        data_path = traj_abspath(target_path)
        object_name, data_path, reward_kwargs, append_time
        task = ObjMimicTask(object_name, data_path, reward_kwargs, append_time)

        # build physics object (w/ object_name) and create environment
        physics = Physics.from_mjcf_model(env.mjcf_model)
        return Environment(physics, task,
                           n_sub_steps=task.substeps,
                           **environment_kwargs)
    task.__name__ = name
    return task


DEXMAN_DOMAINS = {}
with open(asset_abspath('task_trajs.yaml'), 'r') as g:
    _DEXMAN_TRAJS = yaml.safe_load(g)['dexman']

for target_fname in _DEXMAN_TRAJS:
    target = target_fname.split('/')[-1][:-4]
    obj_name = target.split('_')[0]
    task_name = ''.join(target.split('_')[1:])
    
    if obj_name not in DEXMAN_DOMAINS:
        DEXMAN_DOMAINS[obj_name] = containers.TaggedTasks()
    
    object_class = mj_models.get_object(obj_name)
    task = _deman_task_factory(task_name, object_class, 
                               target_fname)
    DEXMAN_DOMAINS[obj_name].add('mimic')(task)

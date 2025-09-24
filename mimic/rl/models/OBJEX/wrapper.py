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

import gym
import mujoco

from scipy.spatial import ConvexHull
from scipy.optimize import linprog # For the epsilon-metric calculation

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

class PGDMObsWrapperObjCvelArmIsotropy(gym.ObservationWrapper):
    def __init__(self, env, domain):
        super().__init__(env)

        self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
        self.num_controlled_variables = 12

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                                shape=(self.num_pi_and_Q_observations + self.num_controlled_variables,),
                                                dtype=self.env.observation_space.dtype)

        # indices of observations that will be passed as input to the policy and the Q-function networks
        self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

        # indices of the controlled variables
        self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

        self.model = self.env.unwrapped._base_env.physics.model

        self.object_body_id = self.env.unwrapped._base_env.physics.model.name2id(domain + '/object', 'body')

        hand_body_names = [
                    # 'MyoArm_v0.01/                                                                                                                                                                                        
                    # 'MyoArm_v0.01/full_body                                                                                                                                                                               
                    # 'MyoArm_v0.01/thorax                                                                                                                                                                                  
                    # 'MyoArm_v0.01//unnamed_body_2                                                                                                                                                                         
                    # 'MyoArm_v0.01/clavicle                                                                                                                                                                                
                    # 'MyoArm_v0.01/clavphant                                                                                                                                                                               
                    # 'MyoArm_v0.01/scapula
                    # 'MyoArm_v0.01/scapphant
                    # 'MyoArm_v0.01/humphant
                    # 'MyoArm_v0.01/humphant1
                    # 'MyoArm_v0.01/humerus
                    # 'MyoArm_v0.01/ulna
                    # 'MyoArm_v0.01/radius
                    'MyoArm_v0.01/lunate',
                    'MyoArm_v0.01/wrist_point',
                    'MyoArm_v0.01/scaphoid',
                    'MyoArm_v0.01/pisiform',
                    'MyoArm_v0.01/triquetrum',
                    'MyoArm_v0.01/capitate',
                    'MyoArm_v0.01/trapezium',
                    'MyoArm_v0.01/firstmc',
                    'MyoArm_v0.01/thknuckle_point',
                    'MyoArm_v0.01/proximal_thumb',
                    'MyoArm_v0.01/thmiddle_point',
                    'MyoArm_v0.01/distal_thumb',
                    'MyoArm_v0.01/thdistal_point',
                    'MyoArm_v0.01/trapezoid',
                    'MyoArm_v0.01/hamate',
                    'MyoArm_v0.01/secondmc',
                    'MyoArm_v0.01/proxph2',
                    'MyoArm_v0.01/ffknuckle_point',
                    'MyoArm_v0.01/midph2',
                    'MyoArm_v0.01/ffmiddle_point',
                    'MyoArm_v0.01/distph2',
                    'MyoArm_v0.01/ffdistal_point',
                    'MyoArm_v0.01/thirdmc',
                    'MyoArm_v0.01/proxph3',
                    'MyoArm_v0.01/mfknuckle_point',
                    'MyoArm_v0.01/midph3',
                    'MyoArm_v0.01/mfmiddle_point',
                    'MyoArm_v0.01/distph3',
                    'MyoArm_v0.01/mfdistal_point',
                    'MyoArm_v0.01/fourthmc',
                    'MyoArm_v0.01/proxph4',
                    'MyoArm_v0.01/rfknuckle_point',
                    'MyoArm_v0.01/midph4',
                    'MyoArm_v0.01/rfmiddle_point',
                    'MyoArm_v0.01/distph4',
                    'MyoArm_v0.01/rfdistal_point',
                    'MyoArm_v0.01/fifthmc',
                    'MyoArm_v0.01/proxph5',
                    'MyoArm_v0.01/lfknuckle_point',
                    'MyoArm_v0.01/midph5',
                    'MyoArm_v0.01/lfmiddle_point',
                    'MyoArm_v0.01/distph5',
                    'MyoArm_v0.01/lfdistal_point']

        object_geom_name_to_id = {}
        myo_geom_name_to_id = {}
        object_name = domain + "/"
        for i in range(self.model.ngeom):
            geom_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_GEOM, i)
            body_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[i])
            if object_name in body_name:
                object_geom_name_to_id[geom_name] = i
            elif body_name in hand_body_names:
                pass
            else:
                myo_geom_name_to_id[geom_name] = i

        self.myo_geom_ids = set(myo_geom_name_to_id.values())
        self.object_geom_ids = set(object_geom_name_to_id.values())

    def compute_grasp_metric(self, num_directions=8, max_finger_force=1.0):
        wrench_generators_for_G = []  # These will form the columns of G for SVD
        wrench_points_for_GWS = []    # These will be the vertices of the GWS for epsilon metric

        # Add the origin to the GWS vertices (the object can resist zero wrench with zero effort)
        wrench_points_for_GWS.append(np.zeros(6))

        for contact in self.env.unwrapped._base_env.physics.data.contact:
            geom1 = contact.geom1
            geom2 = contact.geom2

            is_myo_on_object = (geom1 in self.myo_geom_ids and geom2 in self.object_geom_ids)
            is_object_on_myo = (geom1 in self.object_geom_ids and geom2 in self.myo_geom_ids)

            if not (is_myo_on_object or is_object_on_myo):
                continue

            # Determine the contact normal and position
            normal = contact.frame[0:3]
            if is_object_on_myo: # Ensure normal points from object into hand
                normal = -normal
            
            pos = contact.pos.copy()
            
            # Calculate vector from object CoM to contact point
            r = pos - self.env.unwrapped._base_env.physics.data.xpos[self.object_body_id]

            # Get tangent vectors directly from contact.frame's second and third columns
            # These are already orthogonal to the normal and to each other
            tangent_vec1 = contact.frame[3:6]
            tangent_vec2 = contact.frame[6:9]

            # --- Discretize friction cone and generate basis wrenches ---
            # Add the pure normal force as a basis wrench
            force_normal = normal
            wrench_normal = np.concatenate([force_normal, np.cross(r, force_normal)])
            wrench_generators_for_G.append(wrench_normal)
            wrench_points_for_GWS.append(max_finger_force * wrench_normal)

            # Access geom frictions directly from the model
            # model.geom_friction is an (n_geom, 3) array
            friction_geom1 = self.env.unwrapped._base_env.physics.model.geom_friction[geom1, 0] # Sliding friction (first component)
            friction_geom2 = self.env.unwrapped._base_env.physics.model.geom_friction[geom2, 0]

            # Use the minimum of the two geoms' sliding friction coefficients as the effective friction.
            # This is a common heuristic for grasp quality metrics, implying the grasp is limited by the weaker friction.
            friction_coeff = min(friction_geom1, friction_geom2)

            # Add forces along the edges of the friction cone
            for i in range(num_directions):
                angle = i * (2 * np.pi / num_directions)
                
                tangential_component = np.cos(angle) * tangent_vec1 + np.sin(angle) * tangent_vec2
                force_dir = normal + friction_coeff * tangential_component
                
                force_dir_normalized = force_dir / np.linalg.norm(force_dir)
                
                wrench = np.concatenate([force_dir_normalized, np.cross(r, force_dir_normalized)])
                
                wrench_generators_for_G.append(wrench)
                wrench_points_for_GWS.append(max_finger_force * wrench)

        if len(wrench_generators_for_G) < 6:
            # return 0.0, 0.0, 0.0
            return np.array([0.0])

        G = np.array(wrench_generators_for_G).T
        _, S, _ = np.linalg.svd(G, full_matrices=False)
        
        min_singular_value = S.min() if len(S) > 0 else 0.0
        max_singular_value = S.max() if len(S) > 0 else 0.0
        grasp_isotropy_inv_cond_num = min_singular_value / max_singular_value if max_singular_value > 0 else 0.0

        return np.array([grasp_isotropy_inv_cond_num]) # grasp_isotropy_inv_cond_num, epsilon_metric, min_singular_value

    def observation(self, obs):

        grasp_metric = self.compute_grasp_metric()

        humerus_ang_vel = self.env.unwrapped._base_env.physics.named.data.cvel['MyoArm_v0.01/humerus'][:3] # rot:lin velocity
        elbow_flexion_qvel = self.env.unwrapped._base_env.physics.named.data.qvel['MyoArm_v0.01/elbow_flexion']
        pro_sup_qvel = self.env.unwrapped._base_env.physics.named.data.qvel['MyoArm_v0.01/pro_sup']
        object_cvel = self.env.unwrapped._base_env.physics.data.cvel[self.object_body_id]

        new_obs = np.concatenate((obs,
                                  humerus_ang_vel,
                                  elbow_flexion_qvel,
                                  pro_sup_qvel,
                                  grasp_metric,
                                  object_cvel), 
                                  axis=0).astype(np.float32)
        
        return new_obs

class PGDMObsWrapperHumerusObj(gym.ObservationWrapper):
    def __init__(self, env, domain):
        super().__init__(env)

        self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
        self.num_controlled_variables = 9

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                                shape=(self.num_pi_and_Q_observations + self.num_controlled_variables,),
                                                dtype=self.env.observation_space.dtype)

        # indices of observations that will be passed as input to the policy and the Q-function networks
        self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

        # indices of the controlled variables
        self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

        self.model = self.env.unwrapped._base_env.physics.model

        self.object_body_id = self.env.unwrapped._base_env.physics.model.name2id(domain + '/object', 'body')

    def object_relative_twist(self):

        obj_vel = self.env.unwrapped._base_env.physics.data.cvel[self.object_body_id]
        v_obj_ang = obj_vel[:3]  # angular velocity
        v_obj_lin = obj_vel[3:]  # linear velocity
        obj_pos = self.env.unwrapped._base_env.physics.data.xpos[self.object_body_id]

        humerus_vel = self.env.unwrapped._base_env.physics.named.data.cvel['MyoArm_v0.01/humerus'] # rot:lin velocity
        w_h = humerus_vel[:3]    # humerus angular velocity
        v_h = humerus_vel[3:]    # humerus linear velocity
        humerus_pos = self.env.unwrapped._base_env.physics.named.data.xpos['MyoArm_v0.01/humerus']

        r = obj_pos - humerus_pos
        v_due_to_humerus = v_h + np.cross(w_h, r)
        v_obj_resid = v_obj_lin - v_due_to_humerus
        w_obj_resid = v_obj_ang - w_h
        twist = np.concatenate((w_obj_resid, v_obj_resid))

        return w_h, twist

    def observation(self, obs):

        humerus_ang_vel, obj_twist = self.object_relative_twist()

        new_obs = np.concatenate((obs,
                                  humerus_ang_vel,
                                  obj_twist), 
                                  axis=0).astype(np.float32)
        
        return new_obs
    
class PGDMObsWrapperShoulder3DoFObjIsotropy(gym.ObservationWrapper):
    def __init__(self, env, domain):
        super().__init__(env)

        self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
        self.num_controlled_variables = 10

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                                shape=(self.num_pi_and_Q_observations + self.num_controlled_variables,),
                                                dtype=self.env.observation_space.dtype)

        # indices of observations that will be passed as input to the policy and the Q-function networks
        self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

        # indices of the controlled variables
        self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

        self.model = self.env.unwrapped._base_env.physics.model

        self.object_body_id = self.env.unwrapped._base_env.physics.model.name2id(domain + '/object', 'body')

        joint_names = [
        # 'MyoArm_v0.01/sternoclavicular_r2'
        # 'MyoArm_v0.01/sternoclavicular_r3'
        # 'MyoArm_v0.01/unrotscap_r3'
        # 'MyoArm_v0.01/unrotscap_r2'
        # 'MyoArm_v0.01/acromioclavicular_r2'
        # 'MyoArm_v0.01/acromioclavicular_r3'
        # 'MyoArm_v0.01/acromioclavicular_r1'
        # 'MyoArm_v0.01/unrothum_r1'
        # 'MyoArm_v0.01/unrothum_r3'
        # 'MyoArm_v0.01/unrothum_r2'
        'MyoArm_v0.01/elv_angle',
        'MyoArm_v0.01/shoulder_elv',
        # 'MyoArm_v0.01/shoulder1_r2'
        'MyoArm_v0.01/shoulder_rot']

        self.joint_ids = [mujoco.mj_name2id(self.model.ptr, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names]

        hand_body_names = [
                    # 'MyoArm_v0.01/                                                                                                                                                                                        
                    # 'MyoArm_v0.01/full_body                                                                                                                                                                               
                    # 'MyoArm_v0.01/thorax                                                                                                                                                                                  
                    # 'MyoArm_v0.01//unnamed_body_2                                                                                                                                                                         
                    # 'MyoArm_v0.01/clavicle                                                                                                                                                                                
                    # 'MyoArm_v0.01/clavphant                                                                                                                                                                               
                    # 'MyoArm_v0.01/scapula
                    # 'MyoArm_v0.01/scapphant
                    # 'MyoArm_v0.01/humphant
                    # 'MyoArm_v0.01/humphant1
                    # 'MyoArm_v0.01/humerus
                    # 'MyoArm_v0.01/ulna
                    # 'MyoArm_v0.01/radius
                    # 'MyoArm_v0.01/lunate',
                    # 'MyoArm_v0.01/wrist_point',
                    # 'MyoArm_v0.01/scaphoid',
                    # 'MyoArm_v0.01/pisiform',
                    # 'MyoArm_v0.01/triquetrum',
                    # 'MyoArm_v0.01/capitate',
                    # 'MyoArm_v0.01/trapezium',
                    'MyoArm_v0.01/firstmc',
                    'MyoArm_v0.01/thknuckle_point',
                    'MyoArm_v0.01/proximal_thumb',
                    'MyoArm_v0.01/thmiddle_point',
                    'MyoArm_v0.01/distal_thumb',
                    'MyoArm_v0.01/thdistal_point',
                    # 'MyoArm_v0.01/trapezoid',
                    # 'MyoArm_v0.01/hamate',
                    'MyoArm_v0.01/secondmc',
                    'MyoArm_v0.01/proxph2',
                    'MyoArm_v0.01/ffknuckle_point',
                    'MyoArm_v0.01/midph2',
                    'MyoArm_v0.01/ffmiddle_point',
                    'MyoArm_v0.01/distph2',
                    'MyoArm_v0.01/ffdistal_point',
                    'MyoArm_v0.01/thirdmc',
                    'MyoArm_v0.01/proxph3',
                    'MyoArm_v0.01/mfknuckle_point',
                    'MyoArm_v0.01/midph3',
                    'MyoArm_v0.01/mfmiddle_point',
                    'MyoArm_v0.01/distph3',
                    'MyoArm_v0.01/mfdistal_point',
                    'MyoArm_v0.01/fourthmc',
                    'MyoArm_v0.01/proxph4',
                    'MyoArm_v0.01/rfknuckle_point',
                    'MyoArm_v0.01/midph4',
                    'MyoArm_v0.01/rfmiddle_point',
                    'MyoArm_v0.01/distph4',
                    'MyoArm_v0.01/rfdistal_point',
                    'MyoArm_v0.01/fifthmc',
                    'MyoArm_v0.01/proxph5',
                    'MyoArm_v0.01/lfknuckle_point',
                    'MyoArm_v0.01/midph5',
                    'MyoArm_v0.01/lfmiddle_point',
                    'MyoArm_v0.01/distph5',
                    'MyoArm_v0.01/lfdistal_point']
        
        # hand_body_names = [
        #     'MyoArm_v0.01/distal_thumb',
        #     'MyoArm_v0.01/distph2',
        #     'MyoArm_v0.01/distph3',
        #     'MyoArm_v0.01/distph4',
        #     'MyoArm_v0.01/distph5',
        #     ]
        
        # self.no_force_geoms = []
        # for geom_id in range(self.model.ngeom):
        #     solref = self.model.geom_solref[geom_id]  # (2,)
        #     solimp = self.model.geom_solimp[geom_id]  # shape (5,)
        #     if np.allclose(solref, [0, 0]) and np.allclose(solimp, [0, 0, 0, 0, 0]):
        #         self.no_force_geoms.append(geom_id)

        object_geom_name_to_id = {}
        myo_geom_name_to_id = {}
        object_name = domain + "/"
        for i in range(self.model.ngeom):
            geom_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_GEOM, i)
            body_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[i])
            if object_name in body_name:
                object_geom_name_to_id[geom_name] = i
            elif body_name in hand_body_names:
                pass
            else:
                myo_geom_name_to_id[geom_name] = i

        self.myo_geom_ids = set(myo_geom_name_to_id.values())
        self.object_geom_ids = set(object_geom_name_to_id.values())

    def compute_grasp_metric(self, num_directions=8, max_finger_force=1.0):
        wrench_generators_for_G = []  # These will form the columns of G for SVD
        wrench_points_for_GWS = []    # These will be the vertices of the GWS for epsilon metric

        # Add the origin to the GWS vertices (the object can resist zero wrench with zero effort)
        wrench_points_for_GWS.append(np.zeros(6))

        for contact in self.env.unwrapped._base_env.physics.data.contact:
            geom1 = contact.geom1
            geom2 = contact.geom2

            is_myo_on_object = (geom1 in self.myo_geom_ids and geom2 in self.object_geom_ids)
            is_object_on_myo = (geom1 in self.object_geom_ids and geom2 in self.myo_geom_ids)

            if not (is_myo_on_object or is_object_on_myo):
                continue

            # Determine the contact normal and position
            normal = contact.frame[0:3]
            if is_object_on_myo: # Ensure normal points from object into hand
                normal = -normal
            
            pos = contact.pos.copy()
            
            # Calculate vector from object CoM to contact point
            r = pos - self.env.unwrapped._base_env.physics.data.xpos[self.object_body_id]

            # Get tangent vectors directly from contact.frame's second and third columns
            # These are already orthogonal to the normal and to each other
            tangent_vec1 = contact.frame[3:6]
            tangent_vec2 = contact.frame[6:9]

            # --- Discretize friction cone and generate basis wrenches ---
            # Add the pure normal force as a basis wrench
            force_normal = normal
            wrench_normal = np.concatenate([force_normal, np.cross(r, force_normal)])
            wrench_generators_for_G.append(wrench_normal)
            wrench_points_for_GWS.append(max_finger_force * wrench_normal)

            # Access geom frictions directly from the model
            # model.geom_friction is an (n_geom, 3) array
            friction_geom1 = self.env.unwrapped._base_env.physics.model.geom_friction[geom1, 0] # Sliding friction (first component)
            friction_geom2 = self.env.unwrapped._base_env.physics.model.geom_friction[geom2, 0]

            # Use the minimum of the two geoms' sliding friction coefficients as the effective friction.
            # This is a common heuristic for grasp quality metrics, implying the grasp is limited by the weaker friction.
            friction_coeff = min(friction_geom1, friction_geom2)

            # Add forces along the edges of the friction cone
            for i in range(num_directions):
                angle = i * (2 * np.pi / num_directions)
                
                tangential_component = np.cos(angle) * tangent_vec1 + np.sin(angle) * tangent_vec2
                force_dir = normal + friction_coeff * tangential_component
                
                force_dir_normalized = force_dir / np.linalg.norm(force_dir)
                
                wrench = np.concatenate([force_dir_normalized, np.cross(r, force_dir_normalized)])
                
                wrench_generators_for_G.append(wrench)
                wrench_points_for_GWS.append(max_finger_force * wrench)

        if len(wrench_generators_for_G) < 6:
            # return 0.0, 0.0, 0.0
            return np.array([0.0])

        G = np.array(wrench_generators_for_G).T
        _, S, _ = np.linalg.svd(G, full_matrices=False)
        
        min_singular_value = S.min() if len(S) > 0 else 0.0
        max_singular_value = S.max() if len(S) > 0 else 0.0
        grasp_isotropy_inv_cond_num = min_singular_value / max_singular_value if max_singular_value > 0 else 0.0

        return np.array([grasp_isotropy_inv_cond_num]) # grasp_isotropy_inv_cond_num, epsilon_metric, min_singular_value

    def object_relative_twist(self):

        obj_vel = self.env.unwrapped._base_env.physics.data.cvel[self.object_body_id]
        v_obj_ang = obj_vel[:3]  # angular velocity
        v_obj_lin = obj_vel[3:]  # linear velocity
        obj_pos = self.env.unwrapped._base_env.physics.data.xpos[self.object_body_id]

        humerus_vel = self.env.unwrapped._base_env.physics.named.data.cvel['MyoArm_v0.01/humerus'] # rot:lin velocity
        w_h = humerus_vel[:3]    # humerus angular velocity
        v_h = humerus_vel[3:]    # humerus linear velocity
        humerus_pos = self.env.unwrapped._base_env.physics.named.data.xpos['MyoArm_v0.01/humerus']

        r = obj_pos - humerus_pos
        v_due_to_humerus = v_h + np.cross(w_h, r)
        v_obj_resid = v_obj_lin - v_due_to_humerus
        w_obj_resid = v_obj_ang - w_h
        twist = np.concatenate((w_obj_resid, v_obj_resid))

        return w_h, twist

    def observation(self, obs):

        grasp_metric = self.compute_grasp_metric()

        _, obj_twist = self.object_relative_twist()

        shoulder_qvels = self.env.unwrapped._base_env.physics.data.qvel[self.joint_ids]

        new_obs = np.concatenate((obs,
                                  shoulder_qvels,
                                  grasp_metric,
                                  obj_twist), 
                                  axis=0).astype(np.float32)
        
        return new_obs
    
class PGDMObsWrapperObjIsotropy(gym.ObservationWrapper):
    def __init__(self, env, domain):
        super().__init__(env)

        self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
        self.num_controlled_variables = 7

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                                shape=(self.num_pi_and_Q_observations + self.num_controlled_variables,),
                                                dtype=self.env.observation_space.dtype)

        # indices of observations that will be passed as input to the policy and the Q-function networks
        self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

        # indices of the controlled variables
        self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

        self.model = self.env.unwrapped._base_env.physics.model

        self.object_body_id = self.env.unwrapped._base_env.physics.model.name2id(domain + '/object', 'body')

        joint_names = [
        # 'MyoArm_v0.01/sternoclavicular_r2'
        # 'MyoArm_v0.01/sternoclavicular_r3'
        # 'MyoArm_v0.01/unrotscap_r3'
        # 'MyoArm_v0.01/unrotscap_r2'
        # 'MyoArm_v0.01/acromioclavicular_r2'
        # 'MyoArm_v0.01/acromioclavicular_r3'
        # 'MyoArm_v0.01/acromioclavicular_r1'
        # 'MyoArm_v0.01/unrothum_r1'
        # 'MyoArm_v0.01/unrothum_r3'
        # 'MyoArm_v0.01/unrothum_r2'
        'MyoArm_v0.01/elv_angle',
        'MyoArm_v0.01/shoulder_elv',
        # 'MyoArm_v0.01/shoulder1_r2'
        'MyoArm_v0.01/shoulder_rot']

        self.joint_ids = [mujoco.mj_name2id(self.model.ptr, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names]

        hand_body_names = [
                    # 'MyoArm_v0.01/                                                                                                                                                                                        
                    # 'MyoArm_v0.01/full_body                                                                                                                                                                               
                    # 'MyoArm_v0.01/thorax                                                                                                                                                                                  
                    # 'MyoArm_v0.01//unnamed_body_2                                                                                                                                                                         
                    # 'MyoArm_v0.01/clavicle                                                                                                                                                                                
                    # 'MyoArm_v0.01/clavphant                                                                                                                                                                               
                    # 'MyoArm_v0.01/scapula
                    # 'MyoArm_v0.01/scapphant
                    # 'MyoArm_v0.01/humphant
                    # 'MyoArm_v0.01/humphant1
                    # 'MyoArm_v0.01/humerus
                    # 'MyoArm_v0.01/ulna
                    # 'MyoArm_v0.01/radius
                    # 'MyoArm_v0.01/lunate',
                    # 'MyoArm_v0.01/wrist_point',
                    # 'MyoArm_v0.01/scaphoid',
                    # 'MyoArm_v0.01/pisiform',
                    # 'MyoArm_v0.01/triquetrum',
                    # 'MyoArm_v0.01/capitate',
                    # 'MyoArm_v0.01/trapezium',
                    'MyoArm_v0.01/firstmc',
                    'MyoArm_v0.01/thknuckle_point',
                    'MyoArm_v0.01/proximal_thumb',
                    'MyoArm_v0.01/thmiddle_point',
                    'MyoArm_v0.01/distal_thumb',
                    'MyoArm_v0.01/thdistal_point',
                    # 'MyoArm_v0.01/trapezoid',
                    # 'MyoArm_v0.01/hamate',
                    'MyoArm_v0.01/secondmc',
                    'MyoArm_v0.01/proxph2',
                    'MyoArm_v0.01/ffknuckle_point',
                    'MyoArm_v0.01/midph2',
                    'MyoArm_v0.01/ffmiddle_point',
                    'MyoArm_v0.01/distph2',
                    'MyoArm_v0.01/ffdistal_point',
                    'MyoArm_v0.01/thirdmc',
                    'MyoArm_v0.01/proxph3',
                    'MyoArm_v0.01/mfknuckle_point',
                    'MyoArm_v0.01/midph3',
                    'MyoArm_v0.01/mfmiddle_point',
                    'MyoArm_v0.01/distph3',
                    'MyoArm_v0.01/mfdistal_point',
                    'MyoArm_v0.01/fourthmc',
                    'MyoArm_v0.01/proxph4',
                    'MyoArm_v0.01/rfknuckle_point',
                    'MyoArm_v0.01/midph4',
                    'MyoArm_v0.01/rfmiddle_point',
                    'MyoArm_v0.01/distph4',
                    'MyoArm_v0.01/rfdistal_point',
                    'MyoArm_v0.01/fifthmc',
                    'MyoArm_v0.01/proxph5',
                    'MyoArm_v0.01/lfknuckle_point',
                    'MyoArm_v0.01/midph5',
                    'MyoArm_v0.01/lfmiddle_point',
                    'MyoArm_v0.01/distph5',
                    'MyoArm_v0.01/lfdistal_point']
        
        # hand_body_names = [
        #     'MyoArm_v0.01/distal_thumb',
        #     'MyoArm_v0.01/distph2',
        #     'MyoArm_v0.01/distph3',
        #     'MyoArm_v0.01/distph4',
        #     'MyoArm_v0.01/distph5',
        #     ]
        
        # self.no_force_geoms = []
        # for geom_id in range(self.model.ngeom):
        #     solref = self.model.geom_solref[geom_id]  # (2,)
        #     solimp = self.model.geom_solimp[geom_id]  # shape (5,)
        #     if np.allclose(solref, [0, 0]) and np.allclose(solimp, [0, 0, 0, 0, 0]):
        #         self.no_force_geoms.append(geom_id)

        object_geom_name_to_id = {}
        myo_geom_name_to_id = {}
        object_name = domain + "/"
        for i in range(self.model.ngeom):
            geom_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_GEOM, i)
            body_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[i])
            if object_name in body_name:
                object_geom_name_to_id[geom_name] = i
            elif body_name in hand_body_names:
                pass
            else:
                myo_geom_name_to_id[geom_name] = i

        self.myo_geom_ids = set(myo_geom_name_to_id.values())
        self.object_geom_ids = set(object_geom_name_to_id.values())

    def compute_grasp_metric(self, num_directions=8, max_finger_force=1.0):
        wrench_generators_for_G = []  # These will form the columns of G for SVD
        wrench_points_for_GWS = []    # These will be the vertices of the GWS for epsilon metric

        # Add the origin to the GWS vertices (the object can resist zero wrench with zero effort)
        wrench_points_for_GWS.append(np.zeros(6))

        for contact in self.env.unwrapped._base_env.physics.data.contact:
            geom1 = contact.geom1
            geom2 = contact.geom2

            is_myo_on_object = (geom1 in self.myo_geom_ids and geom2 in self.object_geom_ids)
            is_object_on_myo = (geom1 in self.object_geom_ids and geom2 in self.myo_geom_ids)

            if not (is_myo_on_object or is_object_on_myo):
                continue

            # Determine the contact normal and position
            normal = contact.frame[0:3]
            if is_object_on_myo: # Ensure normal points from object into hand
                normal = -normal
            
            pos = contact.pos.copy()
            
            # Calculate vector from object CoM to contact point
            r = pos - self.env.unwrapped._base_env.physics.data.xpos[self.object_body_id]

            # Get tangent vectors directly from contact.frame's second and third columns
            # These are already orthogonal to the normal and to each other
            tangent_vec1 = contact.frame[3:6]
            tangent_vec2 = contact.frame[6:9]

            # --- Discretize friction cone and generate basis wrenches ---
            # Add the pure normal force as a basis wrench
            force_normal = normal
            wrench_normal = np.concatenate([force_normal, np.cross(r, force_normal)])
            wrench_generators_for_G.append(wrench_normal)
            wrench_points_for_GWS.append(max_finger_force * wrench_normal)

            # Access geom frictions directly from the model
            # model.geom_friction is an (n_geom, 3) array
            friction_geom1 = self.env.unwrapped._base_env.physics.model.geom_friction[geom1, 0] # Sliding friction (first component)
            friction_geom2 = self.env.unwrapped._base_env.physics.model.geom_friction[geom2, 0]

            # Use the minimum of the two geoms' sliding friction coefficients as the effective friction.
            # This is a common heuristic for grasp quality metrics, implying the grasp is limited by the weaker friction.
            friction_coeff = min(friction_geom1, friction_geom2)

            # Add forces along the edges of the friction cone
            for i in range(num_directions):
                angle = i * (2 * np.pi / num_directions)
                
                tangential_component = np.cos(angle) * tangent_vec1 + np.sin(angle) * tangent_vec2
                force_dir = normal + friction_coeff * tangential_component
                
                force_dir_normalized = force_dir / np.linalg.norm(force_dir)
                
                wrench = np.concatenate([force_dir_normalized, np.cross(r, force_dir_normalized)])
                
                wrench_generators_for_G.append(wrench)
                wrench_points_for_GWS.append(max_finger_force * wrench)

        if len(wrench_generators_for_G) < 6:
            # return 0.0, 0.0, 0.0
            return np.array([0.0])

        G = np.array(wrench_generators_for_G).T
        _, S, _ = np.linalg.svd(G, full_matrices=False)
        
        min_singular_value = S.min() if len(S) > 0 else 0.0
        max_singular_value = S.max() if len(S) > 0 else 0.0
        grasp_isotropy_inv_cond_num = min_singular_value / max_singular_value if max_singular_value > 0 else 0.0

        return np.array([grasp_isotropy_inv_cond_num]) # grasp_isotropy_inv_cond_num, epsilon_metric, min_singular_value

    def observation(self, obs):

        grasp_metric = self.compute_grasp_metric()

        new_obs = np.concatenate((obs,
                                  grasp_metric,
                                  self.env.unwrapped._base_env.physics.data.cvel[self.object_body_id]), 
                                  axis=0).astype(np.float32)
        
        return new_obs

class PGDMObsWrapperShoulder3DoFObjMinSV(gym.ObservationWrapper):
    def __init__(self, env, domain):
        super().__init__(env)

        self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
        self.num_controlled_variables = 10

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                                shape=(self.num_pi_and_Q_observations + self.num_controlled_variables,),
                                                dtype=self.env.observation_space.dtype)

        # indices of observations that will be passed as input to the policy and the Q-function networks
        self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

        # indices of the controlled variables
        self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

        self.model = self.env.unwrapped._base_env.physics.model

        self.object_body_id = self.env.unwrapped._base_env.physics.model.name2id(domain + '/object', 'body')

        joint_names = [
        # 'MyoArm_v0.01/sternoclavicular_r2'
        # 'MyoArm_v0.01/sternoclavicular_r3'
        # 'MyoArm_v0.01/unrotscap_r3'
        # 'MyoArm_v0.01/unrotscap_r2'
        # 'MyoArm_v0.01/acromioclavicular_r2'
        # 'MyoArm_v0.01/acromioclavicular_r3'
        # 'MyoArm_v0.01/acromioclavicular_r1'
        # 'MyoArm_v0.01/unrothum_r1'
        # 'MyoArm_v0.01/unrothum_r3'
        # 'MyoArm_v0.01/unrothum_r2'
        'MyoArm_v0.01/elv_angle',
        'MyoArm_v0.01/shoulder_elv',
        # 'MyoArm_v0.01/shoulder1_r2'
        'MyoArm_v0.01/shoulder_rot']

        self.joint_ids = [mujoco.mj_name2id(self.model.ptr, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names]

        hand_body_names = [
                    # 'MyoArm_v0.01/                                                                                                                                                                                        
                    # 'MyoArm_v0.01/full_body                                                                                                                                                                               
                    # 'MyoArm_v0.01/thorax                                                                                                                                                                                  
                    # 'MyoArm_v0.01//unnamed_body_2                                                                                                                                                                         
                    # 'MyoArm_v0.01/clavicle                                                                                                                                                                                
                    # 'MyoArm_v0.01/clavphant                                                                                                                                                                               
                    # 'MyoArm_v0.01/scapula
                    # 'MyoArm_v0.01/scapphant
                    # 'MyoArm_v0.01/humphant
                    # 'MyoArm_v0.01/humphant1
                    # 'MyoArm_v0.01/humerus
                    # 'MyoArm_v0.01/ulna
                    # 'MyoArm_v0.01/radius
                    # 'MyoArm_v0.01/lunate',
                    # 'MyoArm_v0.01/wrist_point',
                    # 'MyoArm_v0.01/scaphoid',
                    # 'MyoArm_v0.01/pisiform',
                    # 'MyoArm_v0.01/triquetrum',
                    # 'MyoArm_v0.01/capitate',
                    # 'MyoArm_v0.01/trapezium',
                    'MyoArm_v0.01/firstmc',
                    'MyoArm_v0.01/thknuckle_point',
                    'MyoArm_v0.01/proximal_thumb',
                    'MyoArm_v0.01/thmiddle_point',
                    'MyoArm_v0.01/distal_thumb',
                    'MyoArm_v0.01/thdistal_point',
                    # 'MyoArm_v0.01/trapezoid',
                    # 'MyoArm_v0.01/hamate',
                    'MyoArm_v0.01/secondmc',
                    'MyoArm_v0.01/proxph2',
                    'MyoArm_v0.01/ffknuckle_point',
                    'MyoArm_v0.01/midph2',
                    'MyoArm_v0.01/ffmiddle_point',
                    'MyoArm_v0.01/distph2',
                    'MyoArm_v0.01/ffdistal_point',
                    'MyoArm_v0.01/thirdmc',
                    'MyoArm_v0.01/proxph3',
                    'MyoArm_v0.01/mfknuckle_point',
                    'MyoArm_v0.01/midph3',
                    'MyoArm_v0.01/mfmiddle_point',
                    'MyoArm_v0.01/distph3',
                    'MyoArm_v0.01/mfdistal_point',
                    'MyoArm_v0.01/fourthmc',
                    'MyoArm_v0.01/proxph4',
                    'MyoArm_v0.01/rfknuckle_point',
                    'MyoArm_v0.01/midph4',
                    'MyoArm_v0.01/rfmiddle_point',
                    'MyoArm_v0.01/distph4',
                    'MyoArm_v0.01/rfdistal_point',
                    'MyoArm_v0.01/fifthmc',
                    'MyoArm_v0.01/proxph5',
                    'MyoArm_v0.01/lfknuckle_point',
                    'MyoArm_v0.01/midph5',
                    'MyoArm_v0.01/lfmiddle_point',
                    'MyoArm_v0.01/distph5',
                    'MyoArm_v0.01/lfdistal_point']
        
        # hand_body_names = [
        #     'MyoArm_v0.01/distal_thumb',
        #     'MyoArm_v0.01/distph2',
        #     'MyoArm_v0.01/distph3',
        #     'MyoArm_v0.01/distph4',
        #     'MyoArm_v0.01/distph5',
        #     ]
        
        # self.no_force_geoms = []
        # for geom_id in range(self.model.ngeom):
        #     solref = self.model.geom_solref[geom_id]  # (2,)
        #     solimp = self.model.geom_solimp[geom_id]  # shape (5,)
        #     if np.allclose(solref, [0, 0]) and np.allclose(solimp, [0, 0, 0, 0, 0]):
        #         self.no_force_geoms.append(geom_id)

        object_geom_name_to_id = {}
        myo_geom_name_to_id = {}
        object_name = domain + "/"
        for i in range(self.model.ngeom):
            geom_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_GEOM, i)
            body_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[i])
            if object_name in body_name:
                object_geom_name_to_id[geom_name] = i
            elif body_name in hand_body_names:
                pass
            else:
                myo_geom_name_to_id[geom_name] = i

        self.myo_geom_ids = set(myo_geom_name_to_id.values())
        self.object_geom_ids = set(object_geom_name_to_id.values())

    def compute_grasp_metric(self, num_directions=8, max_finger_force=1.0):
        wrench_generators_for_G = []  # These will form the columns of G for SVD
        wrench_points_for_GWS = []    # These will be the vertices of the GWS for epsilon metric

        # Add the origin to the GWS vertices (the object can resist zero wrench with zero effort)
        wrench_points_for_GWS.append(np.zeros(6))

        for contact in self.env.unwrapped._base_env.physics.data.contact:
            geom1 = contact.geom1
            geom2 = contact.geom2

            is_myo_on_object = (geom1 in self.myo_geom_ids and geom2 in self.object_geom_ids)
            is_object_on_myo = (geom1 in self.object_geom_ids and geom2 in self.myo_geom_ids)

            if not (is_myo_on_object or is_object_on_myo):
                continue

            # Determine the contact normal and position
            normal = contact.frame[0:3]
            if is_object_on_myo: # Ensure normal points from object into hand
                normal = -normal
            
            pos = contact.pos.copy()
            
            # Calculate vector from object CoM to contact point
            r = pos - self.env.unwrapped._base_env.physics.data.xpos[self.object_body_id]

            # Get tangent vectors directly from contact.frame's second and third columns
            # These are already orthogonal to the normal and to each other
            tangent_vec1 = contact.frame[3:6]
            tangent_vec2 = contact.frame[6:9]

            # --- Discretize friction cone and generate basis wrenches ---
            # Add the pure normal force as a basis wrench
            force_normal = normal
            wrench_normal = np.concatenate([force_normal, np.cross(r, force_normal)])
            wrench_generators_for_G.append(wrench_normal)
            wrench_points_for_GWS.append(max_finger_force * wrench_normal)

            # Access geom frictions directly from the model
            # model.geom_friction is an (n_geom, 3) array
            friction_geom1 = self.env.unwrapped._base_env.physics.model.geom_friction[geom1, 0] # Sliding friction (first component)
            friction_geom2 = self.env.unwrapped._base_env.physics.model.geom_friction[geom2, 0]

            # Use the minimum of the two geoms' sliding friction coefficients as the effective friction.
            # This is a common heuristic for grasp quality metrics, implying the grasp is limited by the weaker friction.
            friction_coeff = min(friction_geom1, friction_geom2)

            # Add forces along the edges of the friction cone
            for i in range(num_directions):
                angle = i * (2 * np.pi / num_directions)
                
                tangential_component = np.cos(angle) * tangent_vec1 + np.sin(angle) * tangent_vec2
                force_dir = normal + friction_coeff * tangential_component
                
                force_dir_normalized = force_dir / np.linalg.norm(force_dir)
                
                wrench = np.concatenate([force_dir_normalized, np.cross(r, force_dir_normalized)])
                
                wrench_generators_for_G.append(wrench)
                wrench_points_for_GWS.append(max_finger_force * wrench)

        if len(wrench_generators_for_G) < 6:
            # return 0.0, 0.0, 0.0
            return np.array([0.0])

        G = np.array(wrench_generators_for_G).T
        _, S, _ = np.linalg.svd(G, full_matrices=False)
        
        min_singular_value = S.min() if len(S) > 0 else 0.0
        max_singular_value = S.max() if len(S) > 0 else 0.0
        grasp_isotropy_inv_cond_num = min_singular_value / max_singular_value if max_singular_value > 0 else 0.0

        return np.array([min_singular_value]) # grasp_isotropy_inv_cond_num, epsilon_metric, min_singular_value

    def object_relative_twist(self):

        obj_vel = self.env.unwrapped._base_env.physics.data.cvel[self.object_body_id]
        v_obj_ang = obj_vel[:3]  # angular velocity
        v_obj_lin = obj_vel[3:]  # linear velocity
        obj_pos = self.env.unwrapped._base_env.physics.data.xpos[self.object_body_id]

        humerus_vel = self.env.unwrapped._base_env.physics.named.data.cvel['MyoArm_v0.01/humerus'] # rot:lin velocity
        w_h = humerus_vel[:3]    # humerus angular velocity
        v_h = humerus_vel[3:]    # humerus linear velocity
        humerus_pos = self.env.unwrapped._base_env.physics.named.data.xpos['MyoArm_v0.01/humerus']

        r = obj_pos - humerus_pos
        v_due_to_humerus = v_h + np.cross(w_h, r)
        v_obj_resid = v_obj_lin - v_due_to_humerus
        w_obj_resid = v_obj_ang - w_h
        twist = np.concatenate((w_obj_resid, v_obj_resid))

        return w_h, twist

    def observation(self, obs):

        grasp_metric = self.compute_grasp_metric()

        _, obj_twist = self.object_relative_twist()

        shoulder_qvels = self.env.unwrapped._base_env.physics.data.qvel[self.joint_ids]

        new_obs = np.concatenate((obs,
                                  shoulder_qvels,
                                  grasp_metric,
                                  obj_twist), 
                                  axis=0).astype(np.float32)
        
        return new_obs

class PGDMObsWrapperObjMinSV(gym.ObservationWrapper):
    def __init__(self, env, domain):
        super().__init__(env)

        self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
        self.num_controlled_variables = 7

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                                shape=(self.num_pi_and_Q_observations + self.num_controlled_variables,),
                                                dtype=self.env.observation_space.dtype)

        # indices of observations that will be passed as input to the policy and the Q-function networks
        self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

        # indices of the controlled variables
        self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

        self.model = self.env.unwrapped._base_env.physics.model

        self.object_body_id = self.env.unwrapped._base_env.physics.model.name2id(domain + '/object', 'body')

        joint_names = [
        # 'MyoArm_v0.01/sternoclavicular_r2'
        # 'MyoArm_v0.01/sternoclavicular_r3'
        # 'MyoArm_v0.01/unrotscap_r3'
        # 'MyoArm_v0.01/unrotscap_r2'
        # 'MyoArm_v0.01/acromioclavicular_r2'
        # 'MyoArm_v0.01/acromioclavicular_r3'
        # 'MyoArm_v0.01/acromioclavicular_r1'
        # 'MyoArm_v0.01/unrothum_r1'
        # 'MyoArm_v0.01/unrothum_r3'
        # 'MyoArm_v0.01/unrothum_r2'
        'MyoArm_v0.01/elv_angle',
        'MyoArm_v0.01/shoulder_elv',
        # 'MyoArm_v0.01/shoulder1_r2'
        'MyoArm_v0.01/shoulder_rot']

        self.joint_ids = [mujoco.mj_name2id(self.model.ptr, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names]

        hand_body_names = [
                    # 'MyoArm_v0.01/                                                                                                                                                                                        
                    # 'MyoArm_v0.01/full_body                                                                                                                                                                               
                    # 'MyoArm_v0.01/thorax                                                                                                                                                                                  
                    # 'MyoArm_v0.01//unnamed_body_2                                                                                                                                                                         
                    # 'MyoArm_v0.01/clavicle                                                                                                                                                                                
                    # 'MyoArm_v0.01/clavphant                                                                                                                                                                               
                    # 'MyoArm_v0.01/scapula
                    # 'MyoArm_v0.01/scapphant
                    # 'MyoArm_v0.01/humphant
                    # 'MyoArm_v0.01/humphant1
                    # 'MyoArm_v0.01/humerus
                    # 'MyoArm_v0.01/ulna
                    # 'MyoArm_v0.01/radius
                    # 'MyoArm_v0.01/lunate',
                    # 'MyoArm_v0.01/wrist_point',
                    # 'MyoArm_v0.01/scaphoid',
                    # 'MyoArm_v0.01/pisiform',
                    # 'MyoArm_v0.01/triquetrum',
                    # 'MyoArm_v0.01/capitate',
                    # 'MyoArm_v0.01/trapezium',
                    'MyoArm_v0.01/firstmc',
                    'MyoArm_v0.01/thknuckle_point',
                    'MyoArm_v0.01/proximal_thumb',
                    'MyoArm_v0.01/thmiddle_point',
                    'MyoArm_v0.01/distal_thumb',
                    'MyoArm_v0.01/thdistal_point',
                    # 'MyoArm_v0.01/trapezoid',
                    # 'MyoArm_v0.01/hamate',
                    'MyoArm_v0.01/secondmc',
                    'MyoArm_v0.01/proxph2',
                    'MyoArm_v0.01/ffknuckle_point',
                    'MyoArm_v0.01/midph2',
                    'MyoArm_v0.01/ffmiddle_point',
                    'MyoArm_v0.01/distph2',
                    'MyoArm_v0.01/ffdistal_point',
                    'MyoArm_v0.01/thirdmc',
                    'MyoArm_v0.01/proxph3',
                    'MyoArm_v0.01/mfknuckle_point',
                    'MyoArm_v0.01/midph3',
                    'MyoArm_v0.01/mfmiddle_point',
                    'MyoArm_v0.01/distph3',
                    'MyoArm_v0.01/mfdistal_point',
                    'MyoArm_v0.01/fourthmc',
                    'MyoArm_v0.01/proxph4',
                    'MyoArm_v0.01/rfknuckle_point',
                    'MyoArm_v0.01/midph4',
                    'MyoArm_v0.01/rfmiddle_point',
                    'MyoArm_v0.01/distph4',
                    'MyoArm_v0.01/rfdistal_point',
                    'MyoArm_v0.01/fifthmc',
                    'MyoArm_v0.01/proxph5',
                    'MyoArm_v0.01/lfknuckle_point',
                    'MyoArm_v0.01/midph5',
                    'MyoArm_v0.01/lfmiddle_point',
                    'MyoArm_v0.01/distph5',
                    'MyoArm_v0.01/lfdistal_point']
        
        # hand_body_names = [
        #     'MyoArm_v0.01/distal_thumb',
        #     'MyoArm_v0.01/distph2',
        #     'MyoArm_v0.01/distph3',
        #     'MyoArm_v0.01/distph4',
        #     'MyoArm_v0.01/distph5',
        #     ]
        
        # self.no_force_geoms = []
        # for geom_id in range(self.model.ngeom):
        #     solref = self.model.geom_solref[geom_id]  # (2,)
        #     solimp = self.model.geom_solimp[geom_id]  # shape (5,)
        #     if np.allclose(solref, [0, 0]) and np.allclose(solimp, [0, 0, 0, 0, 0]):
        #         self.no_force_geoms.append(geom_id)

        object_geom_name_to_id = {}
        myo_geom_name_to_id = {}
        object_name = domain + "/"
        for i in range(self.model.ngeom):
            geom_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_GEOM, i)
            body_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[i])
            if object_name in body_name:
                object_geom_name_to_id[geom_name] = i
            elif body_name in hand_body_names:
                pass
            else:
                myo_geom_name_to_id[geom_name] = i

        self.myo_geom_ids = set(myo_geom_name_to_id.values())
        self.object_geom_ids = set(object_geom_name_to_id.values())

    def compute_grasp_metric(self, num_directions=8, max_finger_force=1.0):
        wrench_generators_for_G = []  # These will form the columns of G for SVD
        wrench_points_for_GWS = []    # These will be the vertices of the GWS for epsilon metric

        # Add the origin to the GWS vertices (the object can resist zero wrench with zero effort)
        wrench_points_for_GWS.append(np.zeros(6))

        for contact in self.env.unwrapped._base_env.physics.data.contact:
            geom1 = contact.geom1
            geom2 = contact.geom2

            is_myo_on_object = (geom1 in self.myo_geom_ids and geom2 in self.object_geom_ids)
            is_object_on_myo = (geom1 in self.object_geom_ids and geom2 in self.myo_geom_ids)

            if not (is_myo_on_object or is_object_on_myo):
                continue

            # Determine the contact normal and position
            normal = contact.frame[0:3]
            if is_object_on_myo: # Ensure normal points from object into hand
                normal = -normal
            
            pos = contact.pos.copy()
            
            # Calculate vector from object CoM to contact point
            r = pos - self.env.unwrapped._base_env.physics.data.xpos[self.object_body_id]

            # Get tangent vectors directly from contact.frame's second and third columns
            # These are already orthogonal to the normal and to each other
            tangent_vec1 = contact.frame[3:6]
            tangent_vec2 = contact.frame[6:9]

            # --- Discretize friction cone and generate basis wrenches ---
            # Add the pure normal force as a basis wrench
            force_normal = normal
            wrench_normal = np.concatenate([force_normal, np.cross(r, force_normal)])
            wrench_generators_for_G.append(wrench_normal)
            wrench_points_for_GWS.append(max_finger_force * wrench_normal)

            # Access geom frictions directly from the model
            # model.geom_friction is an (n_geom, 3) array
            friction_geom1 = self.env.unwrapped._base_env.physics.model.geom_friction[geom1, 0] # Sliding friction (first component)
            friction_geom2 = self.env.unwrapped._base_env.physics.model.geom_friction[geom2, 0]

            # Use the minimum of the two geoms' sliding friction coefficients as the effective friction.
            # This is a common heuristic for grasp quality metrics, implying the grasp is limited by the weaker friction.
            friction_coeff = min(friction_geom1, friction_geom2)

            # Add forces along the edges of the friction cone
            for i in range(num_directions):
                angle = i * (2 * np.pi / num_directions)
                
                tangential_component = np.cos(angle) * tangent_vec1 + np.sin(angle) * tangent_vec2
                force_dir = normal + friction_coeff * tangential_component
                
                force_dir_normalized = force_dir / np.linalg.norm(force_dir)
                
                wrench = np.concatenate([force_dir_normalized, np.cross(r, force_dir_normalized)])
                
                wrench_generators_for_G.append(wrench)
                wrench_points_for_GWS.append(max_finger_force * wrench)

        if len(wrench_generators_for_G) < 6:
            # return 0.0, 0.0, 0.0
            return np.array([0.0])

        G = np.array(wrench_generators_for_G).T
        _, S, _ = np.linalg.svd(G, full_matrices=False)
        
        min_singular_value = S.min() if len(S) > 0 else 0.0
        max_singular_value = S.max() if len(S) > 0 else 0.0
        grasp_isotropy_inv_cond_num = min_singular_value / max_singular_value if max_singular_value > 0 else 0.0

        return np.array([min_singular_value]) # grasp_isotropy_inv_cond_num, epsilon_metric, min_singular_value

    def observation(self, obs):

        grasp_metric = self.compute_grasp_metric()

        new_obs = np.concatenate((obs,
                                  grasp_metric,
                                  self.env.unwrapped._base_env.physics.data.cvel[self.object_body_id]), 
                                  axis=0).astype(np.float32)
        
        return new_obs

class PGDMObsWrapperShoulder3DoFObjMinSVSumForce(gym.ObservationWrapper):
    def __init__(self, env, domain):
        super().__init__(env)

        self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
        self.num_controlled_variables = 11

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                                shape=(self.num_pi_and_Q_observations + self.num_controlled_variables,),
                                                dtype=self.env.observation_space.dtype)

        # indices of observations that will be passed as input to the policy and the Q-function networks
        self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

        # indices of the controlled variables
        self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

        self.model = self.env.unwrapped._base_env.physics.model

        self.object_body_id = self.env.unwrapped._base_env.physics.model.name2id(domain + '/object', 'body')

        joint_names = [
        # 'MyoArm_v0.01/sternoclavicular_r2'
        # 'MyoArm_v0.01/sternoclavicular_r3'
        # 'MyoArm_v0.01/unrotscap_r3'
        # 'MyoArm_v0.01/unrotscap_r2'
        # 'MyoArm_v0.01/acromioclavicular_r2'
        # 'MyoArm_v0.01/acromioclavicular_r3'
        # 'MyoArm_v0.01/acromioclavicular_r1'
        # 'MyoArm_v0.01/unrothum_r1'
        # 'MyoArm_v0.01/unrothum_r3'
        # 'MyoArm_v0.01/unrothum_r2'
        'MyoArm_v0.01/elv_angle',
        'MyoArm_v0.01/shoulder_elv',
        # 'MyoArm_v0.01/shoulder1_r2'
        'MyoArm_v0.01/shoulder_rot']

        self.joint_ids = [mujoco.mj_name2id(self.model.ptr, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names]

        hand_body_names = [
                    # 'MyoArm_v0.01/                                                                                                                                                                                        
                    # 'MyoArm_v0.01/full_body                                                                                                                                                                               
                    # 'MyoArm_v0.01/thorax                                                                                                                                                                                  
                    # 'MyoArm_v0.01//unnamed_body_2                                                                                                                                                                         
                    # 'MyoArm_v0.01/clavicle                                                                                                                                                                                
                    # 'MyoArm_v0.01/clavphant                                                                                                                                                                               
                    # 'MyoArm_v0.01/scapula
                    # 'MyoArm_v0.01/scapphant
                    # 'MyoArm_v0.01/humphant
                    # 'MyoArm_v0.01/humphant1
                    # 'MyoArm_v0.01/humerus
                    # 'MyoArm_v0.01/ulna
                    # 'MyoArm_v0.01/radius
                    # 'MyoArm_v0.01/lunate',
                    # 'MyoArm_v0.01/wrist_point',
                    # 'MyoArm_v0.01/scaphoid',
                    # 'MyoArm_v0.01/pisiform',
                    # 'MyoArm_v0.01/triquetrum',
                    # 'MyoArm_v0.01/capitate',
                    # 'MyoArm_v0.01/trapezium',
                    'MyoArm_v0.01/firstmc',
                    'MyoArm_v0.01/thknuckle_point',
                    'MyoArm_v0.01/proximal_thumb',
                    'MyoArm_v0.01/thmiddle_point',
                    'MyoArm_v0.01/distal_thumb',
                    'MyoArm_v0.01/thdistal_point',
                    # 'MyoArm_v0.01/trapezoid',
                    # 'MyoArm_v0.01/hamate',
                    'MyoArm_v0.01/secondmc',
                    'MyoArm_v0.01/proxph2',
                    'MyoArm_v0.01/ffknuckle_point',
                    'MyoArm_v0.01/midph2',
                    'MyoArm_v0.01/ffmiddle_point',
                    'MyoArm_v0.01/distph2',
                    'MyoArm_v0.01/ffdistal_point',
                    'MyoArm_v0.01/thirdmc',
                    'MyoArm_v0.01/proxph3',
                    'MyoArm_v0.01/mfknuckle_point',
                    'MyoArm_v0.01/midph3',
                    'MyoArm_v0.01/mfmiddle_point',
                    'MyoArm_v0.01/distph3',
                    'MyoArm_v0.01/mfdistal_point',
                    'MyoArm_v0.01/fourthmc',
                    'MyoArm_v0.01/proxph4',
                    'MyoArm_v0.01/rfknuckle_point',
                    'MyoArm_v0.01/midph4',
                    'MyoArm_v0.01/rfmiddle_point',
                    'MyoArm_v0.01/distph4',
                    'MyoArm_v0.01/rfdistal_point',
                    'MyoArm_v0.01/fifthmc',
                    'MyoArm_v0.01/proxph5',
                    'MyoArm_v0.01/lfknuckle_point',
                    'MyoArm_v0.01/midph5',
                    'MyoArm_v0.01/lfmiddle_point',
                    'MyoArm_v0.01/distph5',
                    'MyoArm_v0.01/lfdistal_point']
        
        # hand_body_names = [
        #     'MyoArm_v0.01/distal_thumb',
        #     'MyoArm_v0.01/distph2',
        #     'MyoArm_v0.01/distph3',
        #     'MyoArm_v0.01/distph4',
        #     'MyoArm_v0.01/distph5',
        #     ]
        
        # self.no_force_geoms = []
        # for geom_id in range(self.model.ngeom):
        #     solref = self.model.geom_solref[geom_id]  # (2,)
        #     solimp = self.model.geom_solimp[geom_id]  # shape (5,)
        #     if np.allclose(solref, [0, 0]) and np.allclose(solimp, [0, 0, 0, 0, 0]):
        #         self.no_force_geoms.append(geom_id)

        object_geom_name_to_id = {}
        myo_geom_name_to_id = {}
        object_name = domain + "/"
        for i in range(self.model.ngeom):
            geom_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_GEOM, i)
            body_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[i])
            if object_name in body_name:
                object_geom_name_to_id[geom_name] = i
            elif body_name in hand_body_names:
                pass
            else:
                myo_geom_name_to_id[geom_name] = i

        self.myo_geom_ids = set(myo_geom_name_to_id.values())
        self.object_geom_ids = set(object_geom_name_to_id.values())

    def compute_grasp_metric(self, num_directions=8, max_finger_force=1.0):
        wrench_generators_for_G = []  # These will form the columns of G for SVD
        wrench_points_for_GWS = []    # These will be the vertices of the GWS for epsilon metric

        # Add the origin to the GWS vertices (the object can resist zero wrench with zero effort)
        wrench_points_for_GWS.append(np.zeros(6))

        for contact in self.env.unwrapped._base_env.physics.data.contact:
            geom1 = contact.geom1
            geom2 = contact.geom2

            is_myo_on_object = (geom1 in self.myo_geom_ids and geom2 in self.object_geom_ids)
            is_object_on_myo = (geom1 in self.object_geom_ids and geom2 in self.myo_geom_ids)

            if not (is_myo_on_object or is_object_on_myo):
                continue

            # Determine the contact normal and position
            normal = contact.frame[0:3]
            if is_object_on_myo: # Ensure normal points from object into hand
                normal = -normal
            
            pos = contact.pos.copy()
            
            # Calculate vector from object CoM to contact point
            r = pos - self.env.unwrapped._base_env.physics.data.xpos[self.object_body_id]

            # Get tangent vectors directly from contact.frame's second and third columns
            # These are already orthogonal to the normal and to each other
            tangent_vec1 = contact.frame[3:6]
            tangent_vec2 = contact.frame[6:9]

            # --- Discretize friction cone and generate basis wrenches ---
            # Add the pure normal force as a basis wrench
            force_normal = normal
            wrench_normal = np.concatenate([force_normal, np.cross(r, force_normal)])
            wrench_generators_for_G.append(wrench_normal)
            wrench_points_for_GWS.append(max_finger_force * wrench_normal)

            # Access geom frictions directly from the model
            # model.geom_friction is an (n_geom, 3) array
            friction_geom1 = self.env.unwrapped._base_env.physics.model.geom_friction[geom1, 0] # Sliding friction (first component)
            friction_geom2 = self.env.unwrapped._base_env.physics.model.geom_friction[geom2, 0]

            # Use the minimum of the two geoms' sliding friction coefficients as the effective friction.
            # This is a common heuristic for grasp quality metrics, implying the grasp is limited by the weaker friction.
            friction_coeff = min(friction_geom1, friction_geom2)

            # Add forces along the edges of the friction cone
            for i in range(num_directions):
                angle = i * (2 * np.pi / num_directions)
                
                tangential_component = np.cos(angle) * tangent_vec1 + np.sin(angle) * tangent_vec2
                force_dir = normal + friction_coeff * tangential_component
                
                force_dir_normalized = force_dir / np.linalg.norm(force_dir)
                
                wrench = np.concatenate([force_dir_normalized, np.cross(r, force_dir_normalized)])
                
                wrench_generators_for_G.append(wrench)
                wrench_points_for_GWS.append(max_finger_force * wrench)

        if len(wrench_generators_for_G) < 6:
            # return 0.0, 0.0, 0.0
            return np.array([0.0])

        G = np.array(wrench_generators_for_G).T
        _, S, _ = np.linalg.svd(G, full_matrices=False)
        
        min_singular_value = S.min() if len(S) > 0 else 0.0
        max_singular_value = S.max() if len(S) > 0 else 0.0
        grasp_isotropy_inv_cond_num = min_singular_value / max_singular_value if max_singular_value > 0 else 0.0

        return np.array([min_singular_value]) # grasp_isotropy_inv_cond_num, epsilon_metric, min_singular_value

    def object_relative_twist(self):

        obj_vel = self.env.unwrapped._base_env.physics.data.cvel[self.object_body_id]
        v_obj_ang = obj_vel[:3]  # angular velocity
        v_obj_lin = obj_vel[3:]  # linear velocity
        obj_pos = self.env.unwrapped._base_env.physics.data.xpos[self.object_body_id]

        humerus_vel = self.env.unwrapped._base_env.physics.named.data.cvel['MyoArm_v0.01/humerus'] # rot:lin velocity
        w_h = humerus_vel[:3]    # humerus angular velocity
        v_h = humerus_vel[3:]    # humerus linear velocity
        humerus_pos = self.env.unwrapped._base_env.physics.named.data.xpos['MyoArm_v0.01/humerus']

        r = obj_pos - humerus_pos
        v_due_to_humerus = v_h + np.cross(w_h, r)
        v_obj_resid = v_obj_lin - v_due_to_humerus
        w_obj_resid = v_obj_ang - w_h
        twist = np.concatenate((w_obj_resid, v_obj_resid))

        return w_h, twist

    def observation(self, obs):

        grasp_metric = self.compute_grasp_metric()

        sum_force = self.env.unwrapped._base_env.physics.data.sensordata.sum(keepdims=True)

        _, obj_twist = self.object_relative_twist()

        shoulder_qvels = self.env.unwrapped._base_env.physics.data.qvel[self.joint_ids]

        new_obs = np.concatenate((obs,
                                  shoulder_qvels,
                                  grasp_metric,
                                  sum_force,
                                  obj_twist), 
                                  axis=0).astype(np.float32)
        
        return new_obs

class PGDMObsWrapperShoulder3DoFObjSumForce(gym.ObservationWrapper):
    def __init__(self, env, domain):
        super().__init__(env)

        self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
        self.num_controlled_variables = 10

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                                shape=(self.num_pi_and_Q_observations + self.num_controlled_variables,),
                                                dtype=self.env.observation_space.dtype)

        # indices of observations that will be passed as input to the policy and the Q-function networks
        self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

        # indices of the controlled variables
        self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

        self.model = self.env.unwrapped._base_env.physics.model

        self.object_body_id = self.env.unwrapped._base_env.physics.model.name2id(domain + '/object', 'body')

        joint_names = [
        # 'MyoArm_v0.01/sternoclavicular_r2'
        # 'MyoArm_v0.01/sternoclavicular_r3'
        # 'MyoArm_v0.01/unrotscap_r3'
        # 'MyoArm_v0.01/unrotscap_r2'
        # 'MyoArm_v0.01/acromioclavicular_r2'
        # 'MyoArm_v0.01/acromioclavicular_r3'
        # 'MyoArm_v0.01/acromioclavicular_r1'
        # 'MyoArm_v0.01/unrothum_r1'
        # 'MyoArm_v0.01/unrothum_r3'
        # 'MyoArm_v0.01/unrothum_r2'
        'MyoArm_v0.01/elv_angle',
        'MyoArm_v0.01/shoulder_elv',
        # 'MyoArm_v0.01/shoulder1_r2'
        'MyoArm_v0.01/shoulder_rot']

        self.joint_ids = [mujoco.mj_name2id(self.model.ptr, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names]

        hand_body_names = [
                    # 'MyoArm_v0.01/                                                                                                                                                                                        
                    # 'MyoArm_v0.01/full_body                                                                                                                                                                               
                    # 'MyoArm_v0.01/thorax                                                                                                                                                                                  
                    # 'MyoArm_v0.01//unnamed_body_2                                                                                                                                                                         
                    # 'MyoArm_v0.01/clavicle                                                                                                                                                                                
                    # 'MyoArm_v0.01/clavphant                                                                                                                                                                               
                    # 'MyoArm_v0.01/scapula
                    # 'MyoArm_v0.01/scapphant
                    # 'MyoArm_v0.01/humphant
                    # 'MyoArm_v0.01/humphant1
                    # 'MyoArm_v0.01/humerus
                    # 'MyoArm_v0.01/ulna
                    # 'MyoArm_v0.01/radius
                    # 'MyoArm_v0.01/lunate',
                    # 'MyoArm_v0.01/wrist_point',
                    # 'MyoArm_v0.01/scaphoid',
                    # 'MyoArm_v0.01/pisiform',
                    # 'MyoArm_v0.01/triquetrum',
                    # 'MyoArm_v0.01/capitate',
                    # 'MyoArm_v0.01/trapezium',
                    'MyoArm_v0.01/firstmc',
                    'MyoArm_v0.01/thknuckle_point',
                    'MyoArm_v0.01/proximal_thumb',
                    'MyoArm_v0.01/thmiddle_point',
                    'MyoArm_v0.01/distal_thumb',
                    'MyoArm_v0.01/thdistal_point',
                    # 'MyoArm_v0.01/trapezoid',
                    # 'MyoArm_v0.01/hamate',
                    'MyoArm_v0.01/secondmc',
                    'MyoArm_v0.01/proxph2',
                    'MyoArm_v0.01/ffknuckle_point',
                    'MyoArm_v0.01/midph2',
                    'MyoArm_v0.01/ffmiddle_point',
                    'MyoArm_v0.01/distph2',
                    'MyoArm_v0.01/ffdistal_point',
                    'MyoArm_v0.01/thirdmc',
                    'MyoArm_v0.01/proxph3',
                    'MyoArm_v0.01/mfknuckle_point',
                    'MyoArm_v0.01/midph3',
                    'MyoArm_v0.01/mfmiddle_point',
                    'MyoArm_v0.01/distph3',
                    'MyoArm_v0.01/mfdistal_point',
                    'MyoArm_v0.01/fourthmc',
                    'MyoArm_v0.01/proxph4',
                    'MyoArm_v0.01/rfknuckle_point',
                    'MyoArm_v0.01/midph4',
                    'MyoArm_v0.01/rfmiddle_point',
                    'MyoArm_v0.01/distph4',
                    'MyoArm_v0.01/rfdistal_point',
                    'MyoArm_v0.01/fifthmc',
                    'MyoArm_v0.01/proxph5',
                    'MyoArm_v0.01/lfknuckle_point',
                    'MyoArm_v0.01/midph5',
                    'MyoArm_v0.01/lfmiddle_point',
                    'MyoArm_v0.01/distph5',
                    'MyoArm_v0.01/lfdistal_point']
        
        # hand_body_names = [
        #     'MyoArm_v0.01/distal_thumb',
        #     'MyoArm_v0.01/distph2',
        #     'MyoArm_v0.01/distph3',
        #     'MyoArm_v0.01/distph4',
        #     'MyoArm_v0.01/distph5',
        #     ]
        
        # self.no_force_geoms = []
        # for geom_id in range(self.model.ngeom):
        #     solref = self.model.geom_solref[geom_id]  # (2,)
        #     solimp = self.model.geom_solimp[geom_id]  # shape (5,)
        #     if np.allclose(solref, [0, 0]) and np.allclose(solimp, [0, 0, 0, 0, 0]):
        #         self.no_force_geoms.append(geom_id)

        object_geom_name_to_id = {}
        myo_geom_name_to_id = {}
        object_name = domain + "/"
        for i in range(self.model.ngeom):
            geom_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_GEOM, i)
            body_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[i])
            if object_name in body_name:
                object_geom_name_to_id[geom_name] = i
            elif body_name in hand_body_names:
                pass
            else:
                myo_geom_name_to_id[geom_name] = i

        self.myo_geom_ids = set(myo_geom_name_to_id.values())
        self.object_geom_ids = set(object_geom_name_to_id.values())

    def object_relative_twist(self):

        obj_vel = self.env.unwrapped._base_env.physics.data.cvel[self.object_body_id]
        v_obj_ang = obj_vel[:3]  # angular velocity
        v_obj_lin = obj_vel[3:]  # linear velocity
        obj_pos = self.env.unwrapped._base_env.physics.data.xpos[self.object_body_id]

        humerus_vel = self.env.unwrapped._base_env.physics.named.data.cvel['MyoArm_v0.01/humerus'] # rot:lin velocity
        w_h = humerus_vel[:3]    # humerus angular velocity
        v_h = humerus_vel[3:]    # humerus linear velocity
        humerus_pos = self.env.unwrapped._base_env.physics.named.data.xpos['MyoArm_v0.01/humerus']

        r = obj_pos - humerus_pos
        v_due_to_humerus = v_h + np.cross(w_h, r)
        v_obj_resid = v_obj_lin - v_due_to_humerus
        w_obj_resid = v_obj_ang - w_h
        twist = np.concatenate((w_obj_resid, v_obj_resid))

        return w_h, twist

    def observation(self, obs):

        sum_force = self.env.unwrapped._base_env.physics.data.sensordata.sum(keepdims=True)

        _, obj_twist = self.object_relative_twist()

        shoulder_qvels = self.env.unwrapped._base_env.physics.data.qvel[self.joint_ids]

        new_obs = np.concatenate((obs,
                                  shoulder_qvels,
                                  sum_force,
                                  obj_twist), 
                                  axis=0).astype(np.float32)
        
        return new_obs

class PGDMObsWrapperShoulder3DoFObjSVsAllCont(gym.ObservationWrapper):
    def __init__(self, env, domain):
        super().__init__(env)

        self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
        self.num_controlled_variables = 15

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                                shape=(self.num_pi_and_Q_observations + self.num_controlled_variables,),
                                                dtype=self.env.observation_space.dtype)

        # indices of observations that will be passed as input to the policy and the Q-function networks
        self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

        # indices of the controlled variables
        self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

        self.model = self.env.unwrapped._base_env.physics.model

        self.object_body_id = self.env.unwrapped._base_env.physics.model.name2id(domain + '/object', 'body')

        joint_names = [
        # 'MyoArm_v0.01/sternoclavicular_r2'
        # 'MyoArm_v0.01/sternoclavicular_r3'
        # 'MyoArm_v0.01/unrotscap_r3'
        # 'MyoArm_v0.01/unrotscap_r2'
        # 'MyoArm_v0.01/acromioclavicular_r2'
        # 'MyoArm_v0.01/acromioclavicular_r3'
        # 'MyoArm_v0.01/acromioclavicular_r1'
        # 'MyoArm_v0.01/unrothum_r1'
        # 'MyoArm_v0.01/unrothum_r3'
        # 'MyoArm_v0.01/unrothum_r2'
        'MyoArm_v0.01/elv_angle',
        'MyoArm_v0.01/shoulder_elv',
        # 'MyoArm_v0.01/shoulder1_r2'
        'MyoArm_v0.01/shoulder_rot']

        self.joint_ids = [mujoco.mj_name2id(self.model.ptr, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names]

        hand_body_names = [
                    # 'MyoArm_v0.01/                                                                                                                                                                                        
                    # 'MyoArm_v0.01/full_body                                                                                                                                                                               
                    # 'MyoArm_v0.01/thorax                                                                                                                                                                                  
                    # 'MyoArm_v0.01//unnamed_body_2                                                                                                                                                                         
                    # 'MyoArm_v0.01/clavicle                                                                                                                                                                                
                    # 'MyoArm_v0.01/clavphant                                                                                                                                                                               
                    # 'MyoArm_v0.01/scapula
                    # 'MyoArm_v0.01/scapphant
                    # 'MyoArm_v0.01/humphant
                    # 'MyoArm_v0.01/humphant1
                    # 'MyoArm_v0.01/humerus
                    'MyoArm_v0.01/ulna',
                    'MyoArm_v0.01/radius',
                    'MyoArm_v0.01/lunate',
                    'MyoArm_v0.01/wrist_point',
                    'MyoArm_v0.01/scaphoid',
                    'MyoArm_v0.01/pisiform',
                    'MyoArm_v0.01/triquetrum',
                    'MyoArm_v0.01/capitate',
                    'MyoArm_v0.01/trapezium',
                    'MyoArm_v0.01/firstmc',
                    'MyoArm_v0.01/thknuckle_point',
                    'MyoArm_v0.01/proximal_thumb',
                    'MyoArm_v0.01/thmiddle_point',
                    'MyoArm_v0.01/distal_thumb',
                    'MyoArm_v0.01/thdistal_point',
                    'MyoArm_v0.01/trapezoid',
                    'MyoArm_v0.01/hamate',
                    'MyoArm_v0.01/secondmc',
                    'MyoArm_v0.01/proxph2',
                    'MyoArm_v0.01/ffknuckle_point',
                    'MyoArm_v0.01/midph2',
                    'MyoArm_v0.01/ffmiddle_point',
                    'MyoArm_v0.01/distph2',
                    'MyoArm_v0.01/ffdistal_point',
                    'MyoArm_v0.01/thirdmc',
                    'MyoArm_v0.01/proxph3',
                    'MyoArm_v0.01/mfknuckle_point',
                    'MyoArm_v0.01/midph3',
                    'MyoArm_v0.01/mfmiddle_point',
                    'MyoArm_v0.01/distph3',
                    'MyoArm_v0.01/mfdistal_point',
                    'MyoArm_v0.01/fourthmc',
                    'MyoArm_v0.01/proxph4',
                    'MyoArm_v0.01/rfknuckle_point',
                    'MyoArm_v0.01/midph4',
                    'MyoArm_v0.01/rfmiddle_point',
                    'MyoArm_v0.01/distph4',
                    'MyoArm_v0.01/rfdistal_point',
                    'MyoArm_v0.01/fifthmc',
                    'MyoArm_v0.01/proxph5',
                    'MyoArm_v0.01/lfknuckle_point',
                    'MyoArm_v0.01/midph5',
                    'MyoArm_v0.01/lfmiddle_point',
                    'MyoArm_v0.01/distph5',
                    'MyoArm_v0.01/lfdistal_point']

        # hand_body_names = [
        #     'MyoArm_v0.01/distal_thumb',
        #     'MyoArm_v0.01/distph2',
        #     'MyoArm_v0.01/distph3',
        #     'MyoArm_v0.01/distph4',
        #     'MyoArm_v0.01/distph5',
        #     ]

        object_geom_name_to_id = {}
        myo_geom_name_to_id = {}
        object_name = domain + "/"
        for i in range(self.model.ngeom):
            geom_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_GEOM, i)
            body_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[i])
            if object_name in body_name:
                object_geom_name_to_id[geom_name] = i
            elif body_name in hand_body_names:
                pass
            else:
                myo_geom_name_to_id[geom_name] = i

        self.myo_geom_ids = set(myo_geom_name_to_id.values())
        self.object_geom_ids = set(object_geom_name_to_id.values())

    def object_relative_twist(self):

        obj_vel = self.env.unwrapped._base_env.physics.data.cvel[self.object_body_id]
        v_obj_ang = obj_vel[:3]  # angular velocity
        v_obj_lin = obj_vel[3:]  # linear velocity
        obj_pos = self.env.unwrapped._base_env.physics.data.xpos[self.object_body_id]

        humerus_vel = self.env.unwrapped._base_env.physics.named.data.cvel['MyoArm_v0.01/humerus'] # rot:lin velocity
        w_h = humerus_vel[:3]    # humerus angular velocity
        v_h = humerus_vel[3:]    # humerus linear velocity
        humerus_pos = self.env.unwrapped._base_env.physics.named.data.xpos['MyoArm_v0.01/humerus']

        r = obj_pos - humerus_pos
        v_due_to_humerus = v_h + np.cross(w_h, r)
        v_obj_resid = v_obj_lin - v_due_to_humerus
        w_obj_resid = v_obj_ang - w_h
        twist = np.concatenate((w_obj_resid, v_obj_resid))

        return w_h, twist

    def compute_grasp_metric(self, num_directions=8, max_finger_force=1.0):
        """
        Computes grasp quality metrics based on the grasp matrix and Grasp Wrench Space.
        Fully addresses previous concerns, including proper friction cone representation
        and a correct calculation of the epsilon-metric using linear programming.

        Args:
            self: The object instance (e.g., your environment/robot handler).
            num_directions (int): Number of directions to discretize the friction cone.
                                More directions give a better approximation but are slower.
            max_finger_force (float): Maximum force that each finger can apply at a contact point.

        Returns:
            tuple: (grasp_isotropy_inv_cond_num, epsilon_metric, min_singular_value)
                - grasp_isotropy_inv_cond_num: Inverse condition number (0 to 1, higher is better).
                - epsilon_metric: Radius of the largest inscribed ball in the Grasp Wrench Space (GWS).
                                    A direct measure of grasp robustness against external wrenches.
                - min_singular_value: Smallest singular value of the grasp matrix G.
        """
        wrench_generators_for_G = []  # These will form the columns of G for SVD
        wrench_points_for_GWS = []    # These will be the vertices of the GWS for epsilon metric

        # Add the origin to the GWS vertices (the object can resist zero wrench with zero effort)
        wrench_points_for_GWS.append(np.zeros(6))

        for contact in self.env.unwrapped._base_env.physics.data.contact:
            geom1 = contact.geom1
            geom2 = contact.geom2

            is_myo_on_object = (geom1 in self.myo_geom_ids and geom2 in self.object_geom_ids)
            is_object_on_myo = (geom1 in self.object_geom_ids and geom2 in self.myo_geom_ids)

            if not (is_myo_on_object or is_object_on_myo):
                continue

            # Determine the contact normal and position
            normal = contact.frame[0:3]
            if is_object_on_myo: # Ensure normal points from object into hand
                normal = -normal
            
            pos = contact.pos.copy()
            
            # Calculate vector from object CoM to contact point
            r = pos - self.env.unwrapped._base_env.physics.data.xpos[self.object_body_id]

            # Get tangent vectors directly from contact.frame's second and third columns
            # These are already orthogonal to the normal and to each other
            tangent_vec1 = contact.frame[3:6]
            tangent_vec2 = contact.frame[6:9]

            # --- Discretize friction cone and generate basis wrenches ---
            # Add the pure normal force as a basis wrench
            force_normal = normal
            wrench_normal = np.concatenate([force_normal, np.cross(r, force_normal)])
            wrench_generators_for_G.append(wrench_normal)
            wrench_points_for_GWS.append(max_finger_force * wrench_normal)

            # Access geom frictions directly from the model
            # model.geom_friction is an (n_geom, 3) array
            friction_geom1 = self.env.unwrapped._base_env.physics.model.geom_friction[geom1, 0] # Sliding friction (first component)
            friction_geom2 = self.env.unwrapped._base_env.physics.model.geom_friction[geom2, 0]

            # Use the minimum of the two geoms' sliding friction coefficients as the effective friction.
            # This is a common heuristic for grasp quality metrics, implying the grasp is limited by the weaker friction.
            friction_coeff = min(friction_geom1, friction_geom2)

            # Add forces along the edges of the friction cone
            for i in range(num_directions):
                angle = i * (2 * np.pi / num_directions)
                
                tangential_component = np.cos(angle) * tangent_vec1 + np.sin(angle) * tangent_vec2
                force_dir = normal + friction_coeff * tangential_component
                
                force_dir_normalized = force_dir / np.linalg.norm(force_dir)
                
                wrench = np.concatenate([force_dir_normalized, np.cross(r, force_dir_normalized)])
                
                wrench_generators_for_G.append(wrench)
                wrench_points_for_GWS.append(max_finger_force * wrench)

        G = np.array(wrench_generators_for_G).T

        if G is None or G.size == 0:
            return np.zeros(6)
        else:
            _, S, _ = np.linalg.svd(G, full_matrices=False)

            # Always return 6 values
            padded_S = np.zeros(6)
            padded_S[:len(S)] = S

            return padded_S
    
    def observation(self, obs):

        grasp_metric = self.compute_grasp_metric()

        _, obj_twist = self.object_relative_twist()

        shoulder_qvels = self.env.unwrapped._base_env.physics.data.qvel[self.joint_ids]

        new_obs = np.concatenate((obs,
                                  shoulder_qvels,
                                  grasp_metric,
                                  obj_twist), 
                                  axis=0).astype(np.float32)
        
        return new_obs

class PGDMObsWrapperShoulder3DoFObjSVsAllContTouchTable(gym.ObservationWrapper):
    def __init__(self, env, domain):
        super().__init__(env)

        self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
        self.num_controlled_variables = 15

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                                shape=(self.num_pi_and_Q_observations + self.num_controlled_variables + 1,),
                                                dtype=self.env.observation_space.dtype)

        # indices of observations that will be passed as input to the policy and the Q-function networks
        self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

        # indices of the controlled variables
        self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

        self.model = self.env.unwrapped._base_env.physics.model

        self.object_body_id = self.env.unwrapped._base_env.physics.model.name2id(domain + '/object', 'body')

        joint_names = [
        # 'MyoArm_v0.01/sternoclavicular_r2'
        # 'MyoArm_v0.01/sternoclavicular_r3'
        # 'MyoArm_v0.01/unrotscap_r3'
        # 'MyoArm_v0.01/unrotscap_r2'
        # 'MyoArm_v0.01/acromioclavicular_r2'
        # 'MyoArm_v0.01/acromioclavicular_r3'
        # 'MyoArm_v0.01/acromioclavicular_r1'
        # 'MyoArm_v0.01/unrothum_r1'
        # 'MyoArm_v0.01/unrothum_r3'
        # 'MyoArm_v0.01/unrothum_r2'
        'MyoArm_v0.01/elv_angle',
        'MyoArm_v0.01/shoulder_elv',
        # 'MyoArm_v0.01/shoulder1_r2'
        'MyoArm_v0.01/shoulder_rot']

        self.joint_ids = [mujoco.mj_name2id(self.model.ptr, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names]

        hand_body_names = [
                    # 'MyoArm_v0.01/                                                                                                                                                                                        
                    # 'MyoArm_v0.01/full_body                                                                                                                                                                               
                    # 'MyoArm_v0.01/thorax                                                                                                                                                                                  
                    # 'MyoArm_v0.01//unnamed_body_2                                                                                                                                                                         
                    # 'MyoArm_v0.01/clavicle                                                                                                                                                                                
                    # 'MyoArm_v0.01/clavphant                                                                                                                                                                               
                    # 'MyoArm_v0.01/scapula
                    # 'MyoArm_v0.01/scapphant
                    # 'MyoArm_v0.01/humphant
                    # 'MyoArm_v0.01/humphant1
                    # 'MyoArm_v0.01/humerus
                    'MyoArm_v0.01/ulna',
                    'MyoArm_v0.01/radius',
                    'MyoArm_v0.01/lunate',
                    'MyoArm_v0.01/wrist_point',
                    'MyoArm_v0.01/scaphoid',
                    'MyoArm_v0.01/pisiform',
                    'MyoArm_v0.01/triquetrum',
                    'MyoArm_v0.01/capitate',
                    'MyoArm_v0.01/trapezium',
                    'MyoArm_v0.01/firstmc',
                    'MyoArm_v0.01/thknuckle_point',
                    'MyoArm_v0.01/proximal_thumb',
                    'MyoArm_v0.01/thmiddle_point',
                    'MyoArm_v0.01/distal_thumb',
                    'MyoArm_v0.01/thdistal_point',
                    'MyoArm_v0.01/trapezoid',
                    'MyoArm_v0.01/hamate',
                    'MyoArm_v0.01/secondmc',
                    'MyoArm_v0.01/proxph2',
                    'MyoArm_v0.01/ffknuckle_point',
                    'MyoArm_v0.01/midph2',
                    'MyoArm_v0.01/ffmiddle_point',
                    'MyoArm_v0.01/distph2',
                    'MyoArm_v0.01/ffdistal_point',
                    'MyoArm_v0.01/thirdmc',
                    'MyoArm_v0.01/proxph3',
                    'MyoArm_v0.01/mfknuckle_point',
                    'MyoArm_v0.01/midph3',
                    'MyoArm_v0.01/mfmiddle_point',
                    'MyoArm_v0.01/distph3',
                    'MyoArm_v0.01/mfdistal_point',
                    'MyoArm_v0.01/fourthmc',
                    'MyoArm_v0.01/proxph4',
                    'MyoArm_v0.01/rfknuckle_point',
                    'MyoArm_v0.01/midph4',
                    'MyoArm_v0.01/rfmiddle_point',
                    'MyoArm_v0.01/distph4',
                    'MyoArm_v0.01/rfdistal_point',
                    'MyoArm_v0.01/fifthmc',
                    'MyoArm_v0.01/proxph5',
                    'MyoArm_v0.01/lfknuckle_point',
                    'MyoArm_v0.01/midph5',
                    'MyoArm_v0.01/lfmiddle_point',
                    'MyoArm_v0.01/distph5',
                    'MyoArm_v0.01/lfdistal_point']

        # hand_body_names = [
        #     'MyoArm_v0.01/distal_thumb',
        #     'MyoArm_v0.01/distph2',
        #     'MyoArm_v0.01/distph3',
        #     'MyoArm_v0.01/distph4',
        #     'MyoArm_v0.01/distph5',
        #     ]

        object_geom_name_to_id = {}
        myo_geom_name_to_id = {}
        object_name = domain + "/"
        for i in range(self.model.ngeom):
            geom_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_GEOM, i)
            body_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[i])
            if object_name in body_name:
                object_geom_name_to_id[geom_name] = i
            elif body_name in hand_body_names:
                pass
            else:
                myo_geom_name_to_id[geom_name] = i

        self.myo_geom_ids = set(myo_geom_name_to_id.values())
        self.object_geom_ids = set(object_geom_name_to_id.values())

        self.table_geoms = []
        self.object_geoms = []
        for geom_id in range(self.model.ptr.ngeom):
            body_id = self.model.ptr.geom_bodyid[geom_id]
            body_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_BODY, body_id)
            if body_name is None:
                continue  # skip unnamed bodies
            if 'table' in body_name:
                self.table_geoms.append(geom_id)
            elif domain.lower() in body_name.lower():
                self.object_geoms.append(geom_id)

    def obs_touching_table(self, data):

        for i_con, contact in enumerate(data.contact):
            g1, g2 = contact.geom1, contact.geom2
            if (g1 in self.table_geoms and g2 in self.object_geoms) or (g2 in self.table_geoms and g1 in self.object_geoms):
                return np.ones(1)
        return np.zeros(1)

    def object_relative_twist(self):

        obj_vel = self.env.unwrapped._base_env.physics.data.cvel[self.object_body_id]
        v_obj_ang = obj_vel[:3]  # angular velocity
        v_obj_lin = obj_vel[3:]  # linear velocity
        obj_pos = self.env.unwrapped._base_env.physics.data.xpos[self.object_body_id]

        humerus_vel = self.env.unwrapped._base_env.physics.named.data.cvel['MyoArm_v0.01/humerus'] # rot:lin velocity
        w_h = humerus_vel[:3]    # humerus angular velocity
        v_h = humerus_vel[3:]    # humerus linear velocity
        humerus_pos = self.env.unwrapped._base_env.physics.named.data.xpos['MyoArm_v0.01/humerus']

        r = obj_pos - humerus_pos
        v_due_to_humerus = v_h + np.cross(w_h, r)
        v_obj_resid = v_obj_lin - v_due_to_humerus
        w_obj_resid = v_obj_ang - w_h
        twist = np.concatenate((w_obj_resid, v_obj_resid))

        return w_h, twist

    def compute_grasp_metric(self, num_directions=8, max_finger_force=1.0):
        """
        Computes grasp quality metrics based on the grasp matrix and Grasp Wrench Space.
        Fully addresses previous concerns, including proper friction cone representation
        and a correct calculation of the epsilon-metric using linear programming.

        Args:
            self: The object instance (e.g., your environment/robot handler).
            num_directions (int): Number of directions to discretize the friction cone.
                                More directions give a better approximation but are slower.
            max_finger_force (float): Maximum force that each finger can apply at a contact point.

        Returns:
            tuple: (grasp_isotropy_inv_cond_num, epsilon_metric, min_singular_value)
                - grasp_isotropy_inv_cond_num: Inverse condition number (0 to 1, higher is better).
                - epsilon_metric: Radius of the largest inscribed ball in the Grasp Wrench Space (GWS).
                                    A direct measure of grasp robustness against external wrenches.
                - min_singular_value: Smallest singular value of the grasp matrix G.
        """
        wrench_generators_for_G = []  # These will form the columns of G for SVD
        wrench_points_for_GWS = []    # These will be the vertices of the GWS for epsilon metric

        # Add the origin to the GWS vertices (the object can resist zero wrench with zero effort)
        wrench_points_for_GWS.append(np.zeros(6))

        for contact in self.env.unwrapped._base_env.physics.data.contact:
            geom1 = contact.geom1
            geom2 = contact.geom2

            is_myo_on_object = (geom1 in self.myo_geom_ids and geom2 in self.object_geom_ids)
            is_object_on_myo = (geom1 in self.object_geom_ids and geom2 in self.myo_geom_ids)

            if not (is_myo_on_object or is_object_on_myo):
                continue

            # Determine the contact normal and position
            normal = contact.frame[0:3]
            if is_object_on_myo: # Ensure normal points from object into hand
                normal = -normal
            
            pos = contact.pos.copy()
            
            # Calculate vector from object CoM to contact point
            r = pos - self.env.unwrapped._base_env.physics.data.xpos[self.object_body_id]

            # Get tangent vectors directly from contact.frame's second and third columns
            # These are already orthogonal to the normal and to each other
            tangent_vec1 = contact.frame[3:6]
            tangent_vec2 = contact.frame[6:9]

            # --- Discretize friction cone and generate basis wrenches ---
            # Add the pure normal force as a basis wrench
            force_normal = normal
            wrench_normal = np.concatenate([force_normal, np.cross(r, force_normal)])
            wrench_generators_for_G.append(wrench_normal)
            wrench_points_for_GWS.append(max_finger_force * wrench_normal)

            # Access geom frictions directly from the model
            # model.geom_friction is an (n_geom, 3) array
            friction_geom1 = self.env.unwrapped._base_env.physics.model.geom_friction[geom1, 0] # Sliding friction (first component)
            friction_geom2 = self.env.unwrapped._base_env.physics.model.geom_friction[geom2, 0]

            # Use the minimum of the two geoms' sliding friction coefficients as the effective friction.
            # This is a common heuristic for grasp quality metrics, implying the grasp is limited by the weaker friction.
            friction_coeff = min(friction_geom1, friction_geom2)

            # Add forces along the edges of the friction cone
            for i in range(num_directions):
                angle = i * (2 * np.pi / num_directions)
                
                tangential_component = np.cos(angle) * tangent_vec1 + np.sin(angle) * tangent_vec2
                force_dir = normal + friction_coeff * tangential_component
                
                force_dir_normalized = force_dir / np.linalg.norm(force_dir)
                
                wrench = np.concatenate([force_dir_normalized, np.cross(r, force_dir_normalized)])
                
                wrench_generators_for_G.append(wrench)
                wrench_points_for_GWS.append(max_finger_force * wrench)

        G = np.array(wrench_generators_for_G).T

        if G is None or G.size == 0:
            return np.zeros(6)
        else:
            _, S, _ = np.linalg.svd(G, full_matrices=False)

            # Always return 6 values
            padded_S = np.zeros(6)
            padded_S[:len(S)] = S

            return padded_S
    
    def observation(self, obs):

        grasp_metric = self.compute_grasp_metric()

        _, obj_twist = self.object_relative_twist()

        touching_table = self.obs_touching_table(self.env.unwrapped._base_env.physics.data)

        shoulder_qvels = self.env.unwrapped._base_env.physics.data.qvel[self.joint_ids]

        new_obs = np.concatenate((obs,
                                  shoulder_qvels,
                                  grasp_metric,
                                  obj_twist,
                                  touching_table), 
                                  axis=0).astype(np.float32)
        
        return new_obs

class PGDMObsWrapperShoulder3DoFObjSVs(gym.ObservationWrapper):
    def __init__(self, env, domain):
        super().__init__(env)

        self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
        self.num_controlled_variables = 15

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                                shape=(self.num_pi_and_Q_observations + self.num_controlled_variables,),
                                                dtype=self.env.observation_space.dtype)

        # indices of observations that will be passed as input to the policy and the Q-function networks
        self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

        # indices of the controlled variables
        self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

        self.model = self.env.unwrapped._base_env.physics.model

        self.object_body_id = self.env.unwrapped._base_env.physics.model.name2id(domain + '/object', 'body')

        joint_names = [
        # 'MyoArm_v0.01/sternoclavicular_r2'
        # 'MyoArm_v0.01/sternoclavicular_r3'
        # 'MyoArm_v0.01/unrotscap_r3'
        # 'MyoArm_v0.01/unrotscap_r2'
        # 'MyoArm_v0.01/acromioclavicular_r2'
        # 'MyoArm_v0.01/acromioclavicular_r3'
        # 'MyoArm_v0.01/acromioclavicular_r1'
        # 'MyoArm_v0.01/unrothum_r1'
        # 'MyoArm_v0.01/unrothum_r3'
        # 'MyoArm_v0.01/unrothum_r2'
        'MyoArm_v0.01/elv_angle',
        'MyoArm_v0.01/shoulder_elv',
        # 'MyoArm_v0.01/shoulder1_r2'
        'MyoArm_v0.01/shoulder_rot']

        self.joint_ids = [mujoco.mj_name2id(self.model.ptr, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names]

        # hand_body_names = [
        #             # 'MyoArm_v0.01/                                                                                                                                                                                        
        #             # 'MyoArm_v0.01/full_body                                                                                                                                                                               
        #             # 'MyoArm_v0.01/thorax                                                                                                                                                                                  
        #             # 'MyoArm_v0.01//unnamed_body_2                                                                                                                                                                         
        #             # 'MyoArm_v0.01/clavicle                                                                                                                                                                                
        #             # 'MyoArm_v0.01/clavphant                                                                                                                                                                               
        #             # 'MyoArm_v0.01/scapula
        #             # 'MyoArm_v0.01/scapphant
        #             # 'MyoArm_v0.01/humphant
        #             # 'MyoArm_v0.01/humphant1
        #             # 'MyoArm_v0.01/humerus
        #             # 'MyoArm_v0.01/ulna
        #             # 'MyoArm_v0.01/radius
        #             'MyoArm_v0.01/lunate',
        #             'MyoArm_v0.01/wrist_point',
        #             'MyoArm_v0.01/scaphoid',
        #             'MyoArm_v0.01/pisiform',
        #             'MyoArm_v0.01/triquetrum',
        #             'MyoArm_v0.01/capitate',
        #             'MyoArm_v0.01/trapezium',
        #             'MyoArm_v0.01/firstmc',
        #             'MyoArm_v0.01/thknuckle_point',
        #             'MyoArm_v0.01/proximal_thumb',
        #             'MyoArm_v0.01/thmiddle_point',
        #             'MyoArm_v0.01/distal_thumb',
        #             'MyoArm_v0.01/thdistal_point',
        #             'MyoArm_v0.01/trapezoid',
        #             'MyoArm_v0.01/hamate',
        #             'MyoArm_v0.01/secondmc',
        #             'MyoArm_v0.01/proxph2',
        #             'MyoArm_v0.01/ffknuckle_point',
        #             'MyoArm_v0.01/midph2',
        #             'MyoArm_v0.01/ffmiddle_point',
        #             'MyoArm_v0.01/distph2',
        #             'MyoArm_v0.01/ffdistal_point',
        #             'MyoArm_v0.01/thirdmc',
        #             'MyoArm_v0.01/proxph3',
        #             'MyoArm_v0.01/mfknuckle_point',
        #             'MyoArm_v0.01/midph3',
        #             'MyoArm_v0.01/mfmiddle_point',
        #             'MyoArm_v0.01/distph3',
        #             'MyoArm_v0.01/mfdistal_point',
        #             'MyoArm_v0.01/fourthmc',
        #             'MyoArm_v0.01/proxph4',
        #             'MyoArm_v0.01/rfknuckle_point',
        #             'MyoArm_v0.01/midph4',
        #             'MyoArm_v0.01/rfmiddle_point',
        #             'MyoArm_v0.01/distph4',
        #             'MyoArm_v0.01/rfdistal_point',
        #             'MyoArm_v0.01/fifthmc',
        #             'MyoArm_v0.01/proxph5',
        #             'MyoArm_v0.01/lfknuckle_point',
        #             'MyoArm_v0.01/midph5',
        #             'MyoArm_v0.01/lfmiddle_point',
        #             'MyoArm_v0.01/distph5',
        #             'MyoArm_v0.01/lfdistal_point']

        hand_body_names = [
            'MyoArm_v0.01/distal_thumb',
            'MyoArm_v0.01/distph2',
            'MyoArm_v0.01/distph3',
            'MyoArm_v0.01/distph4',
            'MyoArm_v0.01/distph5',
            ]

        object_geom_name_to_id = {}
        myo_geom_name_to_id = {}
        object_name = domain + "/"
        for i in range(self.model.ngeom):
            geom_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_GEOM, i)
            body_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[i])
            if object_name in body_name:
                object_geom_name_to_id[geom_name] = i
            elif body_name in hand_body_names:
                pass
            else:
                myo_geom_name_to_id[geom_name] = i

        self.myo_geom_ids = set(myo_geom_name_to_id.values())
        self.object_geom_ids = set(object_geom_name_to_id.values())

    def object_relative_twist(self):

        obj_vel = self.env.unwrapped._base_env.physics.data.cvel[self.object_body_id]
        v_obj_ang = obj_vel[:3]  # angular velocity
        v_obj_lin = obj_vel[3:]  # linear velocity
        obj_pos = self.env.unwrapped._base_env.physics.data.xpos[self.object_body_id]

        humerus_vel = self.env.unwrapped._base_env.physics.named.data.cvel['MyoArm_v0.01/humerus'] # rot:lin velocity
        w_h = humerus_vel[:3]    # humerus angular velocity
        v_h = humerus_vel[3:]    # humerus linear velocity
        humerus_pos = self.env.unwrapped._base_env.physics.named.data.xpos['MyoArm_v0.01/humerus']

        r = obj_pos - humerus_pos
        v_due_to_humerus = v_h + np.cross(w_h, r)
        v_obj_resid = v_obj_lin - v_due_to_humerus
        w_obj_resid = v_obj_ang - w_h
        twist = np.concatenate((w_obj_resid, v_obj_resid))

        return w_h, twist

    def compute_grasp_metric(self, num_directions=8, max_finger_force=1.0):
        """
        Computes grasp quality metrics based on the grasp matrix and Grasp Wrench Space.
        Fully addresses previous concerns, including proper friction cone representation
        and a correct calculation of the epsilon-metric using linear programming.

        Args:
            self: The object instance (e.g., your environment/robot handler).
            num_directions (int): Number of directions to discretize the friction cone.
                                More directions give a better approximation but are slower.
            max_finger_force (float): Maximum force that each finger can apply at a contact point.

        Returns:
            tuple: (grasp_isotropy_inv_cond_num, epsilon_metric, min_singular_value)
                - grasp_isotropy_inv_cond_num: Inverse condition number (0 to 1, higher is better).
                - epsilon_metric: Radius of the largest inscribed ball in the Grasp Wrench Space (GWS).
                                    A direct measure of grasp robustness against external wrenches.
                - min_singular_value: Smallest singular value of the grasp matrix G.
        """
        wrench_generators_for_G = []  # These will form the columns of G for SVD
        wrench_points_for_GWS = []    # These will be the vertices of the GWS for epsilon metric

        # Add the origin to the GWS vertices (the object can resist zero wrench with zero effort)
        wrench_points_for_GWS.append(np.zeros(6))

        for contact in self.env.unwrapped._base_env.physics.data.contact:
            geom1 = contact.geom1
            geom2 = contact.geom2

            is_myo_on_object = (geom1 in self.myo_geom_ids and geom2 in self.object_geom_ids)
            is_object_on_myo = (geom1 in self.object_geom_ids and geom2 in self.myo_geom_ids)

            if not (is_myo_on_object or is_object_on_myo):
                continue

            # Determine the contact normal and position
            normal = contact.frame[0:3]
            if is_object_on_myo: # Ensure normal points from object into hand
                normal = -normal
            
            pos = contact.pos.copy()
            
            # Calculate vector from object CoM to contact point
            r = pos - self.env.unwrapped._base_env.physics.data.xpos[self.object_body_id]

            # Get tangent vectors directly from contact.frame's second and third columns
            # These are already orthogonal to the normal and to each other
            tangent_vec1 = contact.frame[3:6]
            tangent_vec2 = contact.frame[6:9]

            # --- Discretize friction cone and generate basis wrenches ---
            # Add the pure normal force as a basis wrench
            force_normal = normal
            wrench_normal = np.concatenate([force_normal, np.cross(r, force_normal)])
            wrench_generators_for_G.append(wrench_normal)
            wrench_points_for_GWS.append(max_finger_force * wrench_normal)

            # Access geom frictions directly from the model
            # model.geom_friction is an (n_geom, 3) array
            friction_geom1 = self.env.unwrapped._base_env.physics.model.geom_friction[geom1, 0] # Sliding friction (first component)
            friction_geom2 = self.env.unwrapped._base_env.physics.model.geom_friction[geom2, 0]

            # Use the minimum of the two geoms' sliding friction coefficients as the effective friction.
            # This is a common heuristic for grasp quality metrics, implying the grasp is limited by the weaker friction.
            friction_coeff = min(friction_geom1, friction_geom2)

            # Add forces along the edges of the friction cone
            for i in range(num_directions):
                angle = i * (2 * np.pi / num_directions)
                
                tangential_component = np.cos(angle) * tangent_vec1 + np.sin(angle) * tangent_vec2
                force_dir = normal + friction_coeff * tangential_component
                
                force_dir_normalized = force_dir / np.linalg.norm(force_dir)
                
                wrench = np.concatenate([force_dir_normalized, np.cross(r, force_dir_normalized)])
                
                wrench_generators_for_G.append(wrench)
                wrench_points_for_GWS.append(max_finger_force * wrench)

        G = np.array(wrench_generators_for_G).T

        if G is None or G.size == 0:
            return np.zeros(6)
        else:
            _, S, _ = np.linalg.svd(G, full_matrices=False)

            # Always return 6 values
            padded_S = np.zeros(6)
            padded_S[:len(S)] = S

            return padded_S
    
    def observation(self, obs):

        grasp_metric = self.compute_grasp_metric()

        _, obj_twist = self.object_relative_twist()

        shoulder_qvels = self.env.unwrapped._base_env.physics.data.qvel[self.joint_ids]

        new_obs = np.concatenate((obs,
                                  shoulder_qvels,
                                  grasp_metric,
                                  obj_twist), 
                                  axis=0).astype(np.float32)
        
        return new_obs

class PGDMObsWrapperObjSVs(gym.ObservationWrapper):
    def __init__(self, env, domain):
        super().__init__(env)

        self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
        self.num_controlled_variables = 12

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                                shape=(self.num_pi_and_Q_observations + self.num_controlled_variables,),
                                                dtype=self.env.observation_space.dtype)

        # indices of observations that will be passed as input to the policy and the Q-function networks
        self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

        # indices of the controlled variables
        self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

        self.model = self.env.unwrapped._base_env.physics.model

        self.object_body_id = self.env.unwrapped._base_env.physics.model.name2id(domain + '/object', 'body')

        joint_names = [
        # 'MyoArm_v0.01/sternoclavicular_r2'
        # 'MyoArm_v0.01/sternoclavicular_r3'
        # 'MyoArm_v0.01/unrotscap_r3'
        # 'MyoArm_v0.01/unrotscap_r2'
        # 'MyoArm_v0.01/acromioclavicular_r2'
        # 'MyoArm_v0.01/acromioclavicular_r3'
        # 'MyoArm_v0.01/acromioclavicular_r1'
        # 'MyoArm_v0.01/unrothum_r1'
        # 'MyoArm_v0.01/unrothum_r3'
        # 'MyoArm_v0.01/unrothum_r2'
        'MyoArm_v0.01/elv_angle',
        'MyoArm_v0.01/shoulder_elv',
        # 'MyoArm_v0.01/shoulder1_r2'
        'MyoArm_v0.01/shoulder_rot']

        self.joint_ids = [mujoco.mj_name2id(self.model.ptr, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names]

        # hand_body_names = [
        #             # 'MyoArm_v0.01/                                                                                                                                                                                        
        #             # 'MyoArm_v0.01/full_body                                                                                                                                                                               
        #             # 'MyoArm_v0.01/thorax                                                                                                                                                                                  
        #             # 'MyoArm_v0.01//unnamed_body_2                                                                                                                                                                         
        #             # 'MyoArm_v0.01/clavicle                                                                                                                                                                                
        #             # 'MyoArm_v0.01/clavphant                                                                                                                                                                               
        #             # 'MyoArm_v0.01/scapula
        #             # 'MyoArm_v0.01/scapphant
        #             # 'MyoArm_v0.01/humphant
        #             # 'MyoArm_v0.01/humphant1
        #             # 'MyoArm_v0.01/humerus
        #             # 'MyoArm_v0.01/ulna
        #             # 'MyoArm_v0.01/radius
        #             'MyoArm_v0.01/lunate',
        #             'MyoArm_v0.01/wrist_point',
        #             'MyoArm_v0.01/scaphoid',
        #             'MyoArm_v0.01/pisiform',
        #             'MyoArm_v0.01/triquetrum',
        #             'MyoArm_v0.01/capitate',
        #             'MyoArm_v0.01/trapezium',
        #             'MyoArm_v0.01/firstmc',
        #             'MyoArm_v0.01/thknuckle_point',
        #             'MyoArm_v0.01/proximal_thumb',
        #             'MyoArm_v0.01/thmiddle_point',
        #             'MyoArm_v0.01/distal_thumb',
        #             'MyoArm_v0.01/thdistal_point',
        #             'MyoArm_v0.01/trapezoid',
        #             'MyoArm_v0.01/hamate',
        #             'MyoArm_v0.01/secondmc',
        #             'MyoArm_v0.01/proxph2',
        #             'MyoArm_v0.01/ffknuckle_point',
        #             'MyoArm_v0.01/midph2',
        #             'MyoArm_v0.01/ffmiddle_point',
        #             'MyoArm_v0.01/distph2',
        #             'MyoArm_v0.01/ffdistal_point',
        #             'MyoArm_v0.01/thirdmc',
        #             'MyoArm_v0.01/proxph3',
        #             'MyoArm_v0.01/mfknuckle_point',
        #             'MyoArm_v0.01/midph3',
        #             'MyoArm_v0.01/mfmiddle_point',
        #             'MyoArm_v0.01/distph3',
        #             'MyoArm_v0.01/mfdistal_point',
        #             'MyoArm_v0.01/fourthmc',
        #             'MyoArm_v0.01/proxph4',
        #             'MyoArm_v0.01/rfknuckle_point',
        #             'MyoArm_v0.01/midph4',
        #             'MyoArm_v0.01/rfmiddle_point',
        #             'MyoArm_v0.01/distph4',
        #             'MyoArm_v0.01/rfdistal_point',
        #             'MyoArm_v0.01/fifthmc',
        #             'MyoArm_v0.01/proxph5',
        #             'MyoArm_v0.01/lfknuckle_point',
        #             'MyoArm_v0.01/midph5',
        #             'MyoArm_v0.01/lfmiddle_point',
        #             'MyoArm_v0.01/distph5',
        #             'MyoArm_v0.01/lfdistal_point']

        hand_body_names = [
            'MyoArm_v0.01/distal_thumb',
            'MyoArm_v0.01/distph2',
            'MyoArm_v0.01/distph3',
            'MyoArm_v0.01/distph4',
            'MyoArm_v0.01/distph5',
            ]

        object_geom_name_to_id = {}
        myo_geom_name_to_id = {}
        object_name = domain + "/"
        for i in range(self.model.ngeom):
            geom_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_GEOM, i)
            body_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[i])
            if object_name in body_name:
                object_geom_name_to_id[geom_name] = i
            elif body_name in hand_body_names:
                pass
            else:
                myo_geom_name_to_id[geom_name] = i

        self.myo_geom_ids = set(myo_geom_name_to_id.values())
        self.object_geom_ids = set(object_geom_name_to_id.values())

    def compute_grasp_metric(self, num_directions=8, max_finger_force=1.0):
        """
        Computes grasp quality metrics based on the grasp matrix and Grasp Wrench Space.
        Fully addresses previous concerns, including proper friction cone representation
        and a correct calculation of the epsilon-metric using linear programming.

        Args:
            self: The object instance (e.g., your environment/robot handler).
            num_directions (int): Number of directions to discretize the friction cone.
                                More directions give a better approximation but are slower.
            max_finger_force (float): Maximum force that each finger can apply at a contact point.

        Returns:
            tuple: (grasp_isotropy_inv_cond_num, epsilon_metric, min_singular_value)
                - grasp_isotropy_inv_cond_num: Inverse condition number (0 to 1, higher is better).
                - epsilon_metric: Radius of the largest inscribed ball in the Grasp Wrench Space (GWS).
                                    A direct measure of grasp robustness against external wrenches.
                - min_singular_value: Smallest singular value of the grasp matrix G.
        """
        wrench_generators_for_G = []  # These will form the columns of G for SVD
        wrench_points_for_GWS = []    # These will be the vertices of the GWS for epsilon metric

        # Add the origin to the GWS vertices (the object can resist zero wrench with zero effort)
        wrench_points_for_GWS.append(np.zeros(6))

        for contact in self.env.unwrapped._base_env.physics.data.contact:
            geom1 = contact.geom1
            geom2 = contact.geom2

            is_myo_on_object = (geom1 in self.myo_geom_ids and geom2 in self.object_geom_ids)
            is_object_on_myo = (geom1 in self.object_geom_ids and geom2 in self.myo_geom_ids)

            if not (is_myo_on_object or is_object_on_myo):
                continue

            # Determine the contact normal and position
            normal = contact.frame[0:3]
            if is_object_on_myo: # Ensure normal points from object into hand
                normal = -normal
            
            pos = contact.pos.copy()
            
            # Calculate vector from object CoM to contact point
            r = pos - self.env.unwrapped._base_env.physics.data.xpos[self.object_body_id]

            # Get tangent vectors directly from contact.frame's second and third columns
            # These are already orthogonal to the normal and to each other
            tangent_vec1 = contact.frame[3:6]
            tangent_vec2 = contact.frame[6:9]

            # --- Discretize friction cone and generate basis wrenches ---
            # Add the pure normal force as a basis wrench
            force_normal = normal
            wrench_normal = np.concatenate([force_normal, np.cross(r, force_normal)])
            wrench_generators_for_G.append(wrench_normal)
            wrench_points_for_GWS.append(max_finger_force * wrench_normal)

            # Access geom frictions directly from the model
            # model.geom_friction is an (n_geom, 3) array
            friction_geom1 = self.env.unwrapped._base_env.physics.model.geom_friction[geom1, 0] # Sliding friction (first component)
            friction_geom2 = self.env.unwrapped._base_env.physics.model.geom_friction[geom2, 0]

            # Use the minimum of the two geoms' sliding friction coefficients as the effective friction.
            # This is a common heuristic for grasp quality metrics, implying the grasp is limited by the weaker friction.
            friction_coeff = min(friction_geom1, friction_geom2)

            # Add forces along the edges of the friction cone
            for i in range(num_directions):
                angle = i * (2 * np.pi / num_directions)
                
                tangential_component = np.cos(angle) * tangent_vec1 + np.sin(angle) * tangent_vec2
                force_dir = normal + friction_coeff * tangential_component
                
                force_dir_normalized = force_dir / np.linalg.norm(force_dir)
                
                wrench = np.concatenate([force_dir_normalized, np.cross(r, force_dir_normalized)])
                
                wrench_generators_for_G.append(wrench)
                wrench_points_for_GWS.append(max_finger_force * wrench)

        G = np.array(wrench_generators_for_G).T

        if G is None or G.size == 0:
            return np.zeros(6)
        else:
            _, S, _ = np.linalg.svd(G, full_matrices=False)

            # Always return 6 values
            padded_S = np.zeros(6)
            padded_S[:len(S)] = S

            return padded_S
    
    def observation(self, obs):

        grasp_metric = self.compute_grasp_metric()

        new_obs = np.concatenate((obs,
                                  grasp_metric,
                                  self.env.unwrapped._base_env.physics.data.cvel[self.object_body_id]), 
                                  axis=0).astype(np.float32)
        
        return new_obs

class PGDMObsWrapperShoulder3DoFObjSlip(gym.ObservationWrapper):
    def __init__(self, env, domain):
        super().__init__(env)

        self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
        self.num_controlled_variables = 10

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                                shape=(self.num_pi_and_Q_observations + self.num_controlled_variables,),
                                                dtype=self.env.observation_space.dtype)

        # indices of observations that will be passed as input to the policy and the Q-function networks
        self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

        # indices of the controlled variables
        self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

        self.model = self.env.unwrapped._base_env.physics.model

        self.object_body_id = self.env.unwrapped._base_env.physics.model.name2id(domain + '/object', 'body')

        joint_names = [
        # 'MyoArm_v0.01/sternoclavicular_r2'
        # 'MyoArm_v0.01/sternoclavicular_r3'
        # 'MyoArm_v0.01/unrotscap_r3'
        # 'MyoArm_v0.01/unrotscap_r2'
        # 'MyoArm_v0.01/acromioclavicular_r2'
        # 'MyoArm_v0.01/acromioclavicular_r3'
        # 'MyoArm_v0.01/acromioclavicular_r1'
        # 'MyoArm_v0.01/unrothum_r1'
        # 'MyoArm_v0.01/unrothum_r3'
        # 'MyoArm_v0.01/unrothum_r2'
        'MyoArm_v0.01/elv_angle',
        'MyoArm_v0.01/shoulder_elv',
        # 'MyoArm_v0.01/shoulder1_r2'
        'MyoArm_v0.01/shoulder_rot']

        self.joint_ids = [mujoco.mj_name2id(self.model.ptr, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names]

        hand_body_names = [
                    # 'MyoArm_v0.01/                                                                                                                                                                                        
                    # 'MyoArm_v0.01/full_body                                                                                                                                                                               
                    # 'MyoArm_v0.01/thorax                                                                                                                                                                                  
                    # 'MyoArm_v0.01//unnamed_body_2                                                                                                                                                                         
                    # 'MyoArm_v0.01/clavicle                                                                                                                                                                                
                    # 'MyoArm_v0.01/clavphant                                                                                                                                                                               
                    # 'MyoArm_v0.01/scapula
                    # 'MyoArm_v0.01/scapphant
                    # 'MyoArm_v0.01/humphant
                    # 'MyoArm_v0.01/humphant1
                    # 'MyoArm_v0.01/humerus
                    # 'MyoArm_v0.01/ulna
                    # 'MyoArm_v0.01/radius
                    # 'MyoArm_v0.01/lunate',
                    # 'MyoArm_v0.01/wrist_point',
                    # 'MyoArm_v0.01/scaphoid',
                    # 'MyoArm_v0.01/pisiform',
                    # 'MyoArm_v0.01/triquetrum',
                    # 'MyoArm_v0.01/capitate',
                    # 'MyoArm_v0.01/trapezium',
                    'MyoArm_v0.01/firstmc',
                    'MyoArm_v0.01/thknuckle_point',
                    'MyoArm_v0.01/proximal_thumb',
                    'MyoArm_v0.01/thmiddle_point',
                    'MyoArm_v0.01/distal_thumb',
                    'MyoArm_v0.01/thdistal_point',
                    # 'MyoArm_v0.01/trapezoid',
                    # 'MyoArm_v0.01/hamate',
                    'MyoArm_v0.01/secondmc',
                    'MyoArm_v0.01/proxph2',
                    'MyoArm_v0.01/ffknuckle_point',
                    'MyoArm_v0.01/midph2',
                    'MyoArm_v0.01/ffmiddle_point',
                    'MyoArm_v0.01/distph2',
                    'MyoArm_v0.01/ffdistal_point',
                    'MyoArm_v0.01/thirdmc',
                    'MyoArm_v0.01/proxph3',
                    'MyoArm_v0.01/mfknuckle_point',
                    'MyoArm_v0.01/midph3',
                    'MyoArm_v0.01/mfmiddle_point',
                    'MyoArm_v0.01/distph3',
                    'MyoArm_v0.01/mfdistal_point',
                    'MyoArm_v0.01/fourthmc',
                    'MyoArm_v0.01/proxph4',
                    'MyoArm_v0.01/rfknuckle_point',
                    'MyoArm_v0.01/midph4',
                    'MyoArm_v0.01/rfmiddle_point',
                    'MyoArm_v0.01/distph4',
                    'MyoArm_v0.01/rfdistal_point',
                    'MyoArm_v0.01/fifthmc',
                    'MyoArm_v0.01/proxph5',
                    'MyoArm_v0.01/lfknuckle_point',
                    'MyoArm_v0.01/midph5',
                    'MyoArm_v0.01/lfmiddle_point',
                    'MyoArm_v0.01/distph5',
                    'MyoArm_v0.01/lfdistal_point']

        object_geom_name_to_id = {}
        myo_geom_name_to_id = {}
        object_name = domain + "/"
        for i in range(self.model.ngeom):
            geom_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_GEOM, i)
            body_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[i])
            if object_name in body_name:
                object_geom_name_to_id[geom_name] = i
            elif body_name in hand_body_names:
                pass
            else:
                myo_geom_name_to_id[geom_name] = i

        self.myo_geom_ids = set(myo_geom_name_to_id.values())
        self.object_geom_ids = set(object_geom_name_to_id.values())

    def get_slipping_margins(self):
        margins = 0.
        self.env.unwrapped._base_env.physics.forward()
        for i_con, contact in enumerate(self.env.unwrapped._base_env.physics.data.contact):
            geom1 = contact.geom1
            geom2 = contact.geom2

            is_myo_on_object = (geom1 in self.myo_geom_ids and geom2 in self.object_geom_ids)
            is_object_on_myo = (geom1 in self.object_geom_ids and geom2 in self.myo_geom_ids)

            if not (is_myo_on_object or is_object_on_myo):
                continue

            # https://roboti.us/book/programming.html
            contact_force = np.zeros((6,1))
            mujoco.mj_contactForce(self.model.ptr, self.env.unwrapped._base_env.physics.data.ptr, i_con, contact_force)

            if np.linalg.norm(contact_force) == 0:
                continue

            # Extract components in the contact frame
            normal_force_vector = contact_force[0,0] # The x-component is the normal force
            tangential_force_vector = contact_force[1:3,0] # The y and z components are the tangential forces

            # Calculate magnitudes
            normal_force_magnitude = abs(normal_force_vector) # Use absolute value as normal force can be positive or negative depending on the direction of geom[0] to geom[1]
            tangential_force_magnitude = np.linalg.norm(tangential_force_vector)

            # Access geom frictions directly from the model
            # model.geom_friction is an (n_geom, 3) array
            friction_geom1 = self.env.unwrapped._base_env.physics.model.geom_friction[geom1, 0] # Sliding friction (first component)
            friction_geom2 = self.env.unwrapped._base_env.physics.model.geom_friction[geom2, 0]

            # Use the minimum of the two geoms' sliding friction coefficients as the effective friction.
            # This is a common heuristic for grasp quality metrics, implying the grasp is limited by the weaker friction.
            friction_coeff = min(friction_geom1, friction_geom2)

            margin = friction_coeff * normal_force_magnitude - tangential_force_magnitude

            margins += margin
        
        return np.array([margins])

    def object_relative_twist(self):

        obj_vel = self.env.unwrapped._base_env.physics.data.cvel[self.object_body_id]
        v_obj_ang = obj_vel[:3]  # angular velocity
        v_obj_lin = obj_vel[3:]  # linear velocity
        obj_pos = self.env.unwrapped._base_env.physics.data.xpos[self.object_body_id]

        humerus_vel = self.env.unwrapped._base_env.physics.named.data.cvel['MyoArm_v0.01/humerus'] # rot:lin velocity
        w_h = humerus_vel[:3]    # humerus angular velocity
        v_h = humerus_vel[3:]    # humerus linear velocity
        humerus_pos = self.env.unwrapped._base_env.physics.named.data.xpos['MyoArm_v0.01/humerus']

        r = obj_pos - humerus_pos
        v_due_to_humerus = v_h + np.cross(w_h, r)
        v_obj_resid = v_obj_lin - v_due_to_humerus
        w_obj_resid = v_obj_ang - w_h
        twist = np.concatenate((w_obj_resid, v_obj_resid))

        return w_h, twist

    def observation(self, obs):

        grasp_metric = self.get_slipping_margins()

        _, obj_twist = self.object_relative_twist()

        shoulder_qvels = self.env.unwrapped._base_env.physics.data.qvel[self.joint_ids]

        new_obs = np.concatenate((obs,
                                  shoulder_qvels,
                                  grasp_metric,
                                  obj_twist), 
                                  axis=0).astype(np.float32)
        
        return new_obs
    
class PGDMObsWrapperObjSlip(gym.ObservationWrapper):
    def __init__(self, env, domain):
        super().__init__(env)

        self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
        self.num_controlled_variables = 7

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                                shape=(self.num_pi_and_Q_observations + self.num_controlled_variables,),
                                                dtype=self.env.observation_space.dtype)

        # indices of observations that will be passed as input to the policy and the Q-function networks
        self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

        # indices of the controlled variables
        self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

        self.model = self.env.unwrapped._base_env.physics.model

        self.object_body_id = self.env.unwrapped._base_env.physics.model.name2id(domain + '/object', 'body')

        joint_names = [
        # 'MyoArm_v0.01/sternoclavicular_r2'
        # 'MyoArm_v0.01/sternoclavicular_r3'
        # 'MyoArm_v0.01/unrotscap_r3'
        # 'MyoArm_v0.01/unrotscap_r2'
        # 'MyoArm_v0.01/acromioclavicular_r2'
        # 'MyoArm_v0.01/acromioclavicular_r3'
        # 'MyoArm_v0.01/acromioclavicular_r1'
        # 'MyoArm_v0.01/unrothum_r1'
        # 'MyoArm_v0.01/unrothum_r3'
        # 'MyoArm_v0.01/unrothum_r2'
        'MyoArm_v0.01/elv_angle',
        'MyoArm_v0.01/shoulder_elv',
        # 'MyoArm_v0.01/shoulder1_r2'
        'MyoArm_v0.01/shoulder_rot']

        self.joint_ids = [mujoco.mj_name2id(self.model.ptr, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names]

        hand_body_names = [
                    # 'MyoArm_v0.01/                                                                                                                                                                                        
                    # 'MyoArm_v0.01/full_body                                                                                                                                                                               
                    # 'MyoArm_v0.01/thorax                                                                                                                                                                                  
                    # 'MyoArm_v0.01//unnamed_body_2                                                                                                                                                                         
                    # 'MyoArm_v0.01/clavicle                                                                                                                                                                                
                    # 'MyoArm_v0.01/clavphant                                                                                                                                                                               
                    # 'MyoArm_v0.01/scapula
                    # 'MyoArm_v0.01/scapphant
                    # 'MyoArm_v0.01/humphant
                    # 'MyoArm_v0.01/humphant1
                    # 'MyoArm_v0.01/humerus
                    # 'MyoArm_v0.01/ulna
                    # 'MyoArm_v0.01/radius
                    # 'MyoArm_v0.01/lunate',
                    # 'MyoArm_v0.01/wrist_point',
                    # 'MyoArm_v0.01/scaphoid',
                    # 'MyoArm_v0.01/pisiform',
                    # 'MyoArm_v0.01/triquetrum',
                    # 'MyoArm_v0.01/capitate',
                    # 'MyoArm_v0.01/trapezium',
                    'MyoArm_v0.01/firstmc',
                    'MyoArm_v0.01/thknuckle_point',
                    'MyoArm_v0.01/proximal_thumb',
                    'MyoArm_v0.01/thmiddle_point',
                    'MyoArm_v0.01/distal_thumb',
                    'MyoArm_v0.01/thdistal_point',
                    # 'MyoArm_v0.01/trapezoid',
                    # 'MyoArm_v0.01/hamate',
                    'MyoArm_v0.01/secondmc',
                    'MyoArm_v0.01/proxph2',
                    'MyoArm_v0.01/ffknuckle_point',
                    'MyoArm_v0.01/midph2',
                    'MyoArm_v0.01/ffmiddle_point',
                    'MyoArm_v0.01/distph2',
                    'MyoArm_v0.01/ffdistal_point',
                    'MyoArm_v0.01/thirdmc',
                    'MyoArm_v0.01/proxph3',
                    'MyoArm_v0.01/mfknuckle_point',
                    'MyoArm_v0.01/midph3',
                    'MyoArm_v0.01/mfmiddle_point',
                    'MyoArm_v0.01/distph3',
                    'MyoArm_v0.01/mfdistal_point',
                    'MyoArm_v0.01/fourthmc',
                    'MyoArm_v0.01/proxph4',
                    'MyoArm_v0.01/rfknuckle_point',
                    'MyoArm_v0.01/midph4',
                    'MyoArm_v0.01/rfmiddle_point',
                    'MyoArm_v0.01/distph4',
                    'MyoArm_v0.01/rfdistal_point',
                    'MyoArm_v0.01/fifthmc',
                    'MyoArm_v0.01/proxph5',
                    'MyoArm_v0.01/lfknuckle_point',
                    'MyoArm_v0.01/midph5',
                    'MyoArm_v0.01/lfmiddle_point',
                    'MyoArm_v0.01/distph5',
                    'MyoArm_v0.01/lfdistal_point']

        object_geom_name_to_id = {}
        myo_geom_name_to_id = {}
        object_name = domain + "/"
        for i in range(self.model.ngeom):
            geom_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_GEOM, i)
            body_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[i])
            if object_name in body_name:
                object_geom_name_to_id[geom_name] = i
            elif body_name in hand_body_names:
                pass
            else:
                myo_geom_name_to_id[geom_name] = i

        self.myo_geom_ids = set(myo_geom_name_to_id.values())
        self.object_geom_ids = set(object_geom_name_to_id.values())

    def get_slipping_margins(self):
        margins = 0.
        self.env.unwrapped._base_env.physics.forward()
        for i_con, contact in enumerate(self.env.unwrapped._base_env.physics.data.contact):
            geom1 = contact.geom1
            geom2 = contact.geom2

            is_myo_on_object = (geom1 in self.myo_geom_ids and geom2 in self.object_geom_ids)
            is_object_on_myo = (geom1 in self.object_geom_ids and geom2 in self.myo_geom_ids)

            if not (is_myo_on_object or is_object_on_myo):
                continue

            # https://roboti.us/book/programming.html
            contact_force = np.zeros((6,1))
            mujoco.mj_contactForce(self.model.ptr, self.env.unwrapped._base_env.physics.data.ptr, i_con, contact_force)

            if np.linalg.norm(contact_force) == 0:
                continue

            # Extract components in the contact frame
            normal_force_vector = contact_force[0,0] # The x-component is the normal force
            tangential_force_vector = contact_force[1:3,0] # The y and z components are the tangential forces

            # Calculate magnitudes
            normal_force_magnitude = abs(normal_force_vector) # Use absolute value as normal force can be positive or negative depending on the direction of geom[0] to geom[1]
            tangential_force_magnitude = np.linalg.norm(tangential_force_vector)

            # Access geom frictions directly from the model
            # model.geom_friction is an (n_geom, 3) array
            friction_geom1 = self.env.unwrapped._base_env.physics.model.geom_friction[geom1, 0] # Sliding friction (first component)
            friction_geom2 = self.env.unwrapped._base_env.physics.model.geom_friction[geom2, 0]

            # Use the minimum of the two geoms' sliding friction coefficients as the effective friction.
            # This is a common heuristic for grasp quality metrics, implying the grasp is limited by the weaker friction.
            friction_coeff = min(friction_geom1, friction_geom2)

            margin = friction_coeff * normal_force_magnitude - tangential_force_magnitude

            margins += margin
        
        return np.array([margins])

    def observation(self, obs):

        grasp_metric = self.get_slipping_margins()

        new_obs = np.concatenate((obs,
                                  grasp_metric,
                                  self.env.unwrapped._base_env.physics.data.cvel[self.object_body_id]), 
                                  axis=0).astype(np.float32)
        
        return new_obs

class PGDMObsWrapperShoulder3DoFObjTouchTable(gym.ObservationWrapper):
    def __init__(self, env, domain):
        super().__init__(env)

        self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
        self.num_controlled_variables = 9

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                                shape=(self.num_pi_and_Q_observations + self.num_controlled_variables + 1,),
                                                dtype=self.env.observation_space.dtype)

        # indices of observations that will be passed as input to the policy and the Q-function networks
        self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

        # indices of the controlled variables
        self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

        self.model = self.env.unwrapped._base_env.physics.model

        self.object_body_id = self.env.unwrapped._base_env.physics.model.name2id(domain + '/object', 'body')

        joint_names = [
        # 'MyoArm_v0.01/sternoclavicular_r2'
        # 'MyoArm_v0.01/sternoclavicular_r3'
        # 'MyoArm_v0.01/unrotscap_r3'
        # 'MyoArm_v0.01/unrotscap_r2'
        # 'MyoArm_v0.01/acromioclavicular_r2'
        # 'MyoArm_v0.01/acromioclavicular_r3'
        # 'MyoArm_v0.01/acromioclavicular_r1'
        # 'MyoArm_v0.01/unrothum_r1'
        # 'MyoArm_v0.01/unrothum_r3'
        # 'MyoArm_v0.01/unrothum_r2'
        'MyoArm_v0.01/elv_angle',
        'MyoArm_v0.01/shoulder_elv',
        # 'MyoArm_v0.01/shoulder1_r2'
        'MyoArm_v0.01/shoulder_rot']

        self.joint_ids = [mujoco.mj_name2id(self.model.ptr, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names]

        self.table_geoms = []
        self.object_geoms = []
        for geom_id in range(self.model.ptr.ngeom):
            body_id = self.model.ptr.geom_bodyid[geom_id]
            body_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_BODY, body_id)
            if body_name is None:
                continue  # skip unnamed bodies
            if 'table' in body_name:
                self.table_geoms.append(geom_id)
            elif domain.lower() in body_name.lower():
                self.object_geoms.append(geom_id)

    def obs_touching_table(self, data):

        for i_con, contact in enumerate(data.contact):
            g1, g2 = contact.geom1, contact.geom2
            if (g1 in self.table_geoms and g2 in self.object_geoms) or (g2 in self.table_geoms and g1 in self.object_geoms):
                return np.ones(1)
        return np.zeros(1)

    def object_relative_twist(self):

        obj_vel = self.env.unwrapped._base_env.physics.data.cvel[self.object_body_id]
        v_obj_ang = obj_vel[:3]  # angular velocity
        v_obj_lin = obj_vel[3:]  # linear velocity
        obj_pos = self.env.unwrapped._base_env.physics.data.xpos[self.object_body_id]

        humerus_vel = self.env.unwrapped._base_env.physics.named.data.cvel['MyoArm_v0.01/humerus'] # rot:lin velocity
        w_h = humerus_vel[:3]    # humerus angular velocity
        v_h = humerus_vel[3:]    # humerus linear velocity
        humerus_pos = self.env.unwrapped._base_env.physics.named.data.xpos['MyoArm_v0.01/humerus']

        r = obj_pos - humerus_pos
        v_due_to_humerus = v_h + np.cross(w_h, r)
        v_obj_resid = v_obj_lin - v_due_to_humerus
        w_obj_resid = v_obj_ang - w_h
        twist = np.concatenate((w_obj_resid, v_obj_resid))

        return w_h, twist

    def observation(self, obs):

        _, obj_twist = self.object_relative_twist()

        shoulder_qvels = self.env.unwrapped._base_env.physics.data.qvel[self.joint_ids]

        touching_table = self.obs_touching_table(self.env.unwrapped._base_env.physics.data)

        new_obs = np.concatenate((obs,
                                  shoulder_qvels,
                                  obj_twist,
                                  touching_table), 
                                  axis=0).astype(np.float32)
        
        return new_obs

class PGDMObsWrapperShoulder3DoFObj(gym.ObservationWrapper):
    def __init__(self, env, domain):
        super().__init__(env)

        self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
        self.num_controlled_variables = 9

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                                shape=(self.num_pi_and_Q_observations + self.num_controlled_variables,),
                                                dtype=self.env.observation_space.dtype)

        # indices of observations that will be passed as input to the policy and the Q-function networks
        self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

        # indices of the controlled variables
        self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

        self.model = self.env.unwrapped._base_env.physics.model

        self.object_body_id = self.env.unwrapped._base_env.physics.model.name2id(domain + '/object', 'body')

        joint_names = [
        # 'MyoArm_v0.01/sternoclavicular_r2'
        # 'MyoArm_v0.01/sternoclavicular_r3'
        # 'MyoArm_v0.01/unrotscap_r3'
        # 'MyoArm_v0.01/unrotscap_r2'
        # 'MyoArm_v0.01/acromioclavicular_r2'
        # 'MyoArm_v0.01/acromioclavicular_r3'
        # 'MyoArm_v0.01/acromioclavicular_r1'
        # 'MyoArm_v0.01/unrothum_r1'
        # 'MyoArm_v0.01/unrothum_r3'
        # 'MyoArm_v0.01/unrothum_r2'
        'MyoArm_v0.01/elv_angle',
        'MyoArm_v0.01/shoulder_elv',
        # 'MyoArm_v0.01/shoulder1_r2'
        'MyoArm_v0.01/shoulder_rot']

        self.joint_ids = [mujoco.mj_name2id(self.model.ptr, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names]

    def object_relative_twist(self):

        obj_vel = self.env.unwrapped._base_env.physics.data.cvel[self.object_body_id]
        v_obj_ang = obj_vel[:3]  # angular velocity
        v_obj_lin = obj_vel[3:]  # linear velocity
        obj_pos = self.env.unwrapped._base_env.physics.data.xpos[self.object_body_id]

        humerus_vel = self.env.unwrapped._base_env.physics.named.data.cvel['MyoArm_v0.01/humerus'] # rot:lin velocity
        w_h = humerus_vel[:3]    # humerus angular velocity
        v_h = humerus_vel[3:]    # humerus linear velocity
        humerus_pos = self.env.unwrapped._base_env.physics.named.data.xpos['MyoArm_v0.01/humerus']

        r = obj_pos - humerus_pos
        v_due_to_humerus = v_h + np.cross(w_h, r)
        v_obj_resid = v_obj_lin - v_due_to_humerus
        w_obj_resid = v_obj_ang - w_h
        twist = np.concatenate((w_obj_resid, v_obj_resid))

        return w_h, twist

    def observation(self, obs):

        _, obj_twist = self.object_relative_twist()

        shoulder_qvels = self.env.unwrapped._base_env.physics.data.qvel[self.joint_ids]

        new_obs = np.concatenate((obs,
                                  shoulder_qvels,
                                  obj_twist), 
                                  axis=0).astype(np.float32)
        
        return new_obs

class PGDMObsWrapperQvel(gym.ObservationWrapper):
    def __init__(self, env, domain):
        super().__init__(env)

        self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
        self.num_controlled_variables = 27

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                                shape=(self.num_pi_and_Q_observations + self.num_controlled_variables,),
                                                dtype=self.env.observation_space.dtype)

        # indices of observations that will be passed as input to the policy and the Q-function networks
        self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

        # indices of the controlled variables
        self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

        self.model = self.env.unwrapped._base_env.physics.model

        joint_names = [
        # 'MyoArm_v0.01/sternoclavicular_r2'
        # 'MyoArm_v0.01/sternoclavicular_r3'
        # 'MyoArm_v0.01/unrotscap_r3'
        # 'MyoArm_v0.01/unrotscap_r2'
        # 'MyoArm_v0.01/acromioclavicular_r2'
        # 'MyoArm_v0.01/acromioclavicular_r3'
        # 'MyoArm_v0.01/acromioclavicular_r1'
        # 'MyoArm_v0.01/unrothum_r1'
        # 'MyoArm_v0.01/unrothum_r3'
        # 'MyoArm_v0.01/unrothum_r2'
        'MyoArm_v0.01/elv_angle',
        'MyoArm_v0.01/shoulder_elv',
        # 'MyoArm_v0.01/shoulder1_r2'
        'MyoArm_v0.01/shoulder_rot',
        'MyoArm_v0.01/elbow_flexion',
        'MyoArm_v0.01/pro_sup',
        'MyoArm_v0.01/deviation',
        'MyoArm_v0.01/flexion',
        'MyoArm_v0.01/cmc_abduction',
        'MyoArm_v0.01/cmc_flexion',
        'MyoArm_v0.01/mp_flexion',
        'MyoArm_v0.01/ip_flexion',
        'MyoArm_v0.01/mcp2_flexion',
        'MyoArm_v0.01/mcp2_abduction',
        'MyoArm_v0.01/pm2_flexion',
        'MyoArm_v0.01/md2_flexion',
        'MyoArm_v0.01/mcp3_flexion',
        'MyoArm_v0.01/mcp3_abduction',
        'MyoArm_v0.01/pm3_flexion',
        'MyoArm_v0.01/md3_flexion',
        'MyoArm_v0.01/mcp4_flexion',
        'MyoArm_v0.01/mcp4_abduction',
        'MyoArm_v0.01/pm4_flexion',
        'MyoArm_v0.01/md4_flexion',
        'MyoArm_v0.01/mcp5_flexion',
        'MyoArm_v0.01/mcp5_abduction',
        'MyoArm_v0.01/pm5_flexion',
        'MyoArm_v0.01/md5_flexion',
        # cup/OBJTx
        # cup/OBJTy
        # cup/OBJTz
        # cup/OBJRx
        # cup/OBJRy
        # cup/OBJRz
        ]

        # Get the integer IDs for the joint names
        self.joint_ids = [mujoco.mj_name2id(self.model.ptr, mujoco.mjtObj.mjOBJ_JOINT, name) for name in joint_names]

    def observation(self, obs):

        qvel_values = self.env.unwrapped._base_env.physics.data.qvel[self.joint_ids]

        new_obs = np.concatenate((obs,
                                  qvel_values), 
                                  axis=0).astype(np.float32)
        
        return new_obs

class PGDMObsWrapperObjIsotropy(gym.ObservationWrapper):
    def __init__(self, env, domain):
        super().__init__(env)

        self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
        self.num_controlled_variables = 7

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                                shape=(self.num_pi_and_Q_observations + self.num_controlled_variables,),
                                                dtype=self.env.observation_space.dtype)

        # indices of observations that will be passed as input to the policy and the Q-function networks
        self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

        # indices of the controlled variables
        self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

        self.model = self.env.unwrapped._base_env.physics.model

        self.object_body_id = self.env.unwrapped._base_env.physics.model.name2id(domain + '/object', 'body')

        hand_body_names = [
                    # 'MyoArm_v0.01/                                                                                                                                                                                        
                    # 'MyoArm_v0.01/full_body                                                                                                                                                                               
                    # 'MyoArm_v0.01/thorax                                                                                                                                                                                  
                    # 'MyoArm_v0.01//unnamed_body_2                                                                                                                                                                         
                    # 'MyoArm_v0.01/clavicle                                                                                                                                                                                
                    # 'MyoArm_v0.01/clavphant                                                                                                                                                                               
                    # 'MyoArm_v0.01/scapula
                    # 'MyoArm_v0.01/scapphant
                    # 'MyoArm_v0.01/humphant
                    # 'MyoArm_v0.01/humphant1
                    # 'MyoArm_v0.01/humerus
                    # 'MyoArm_v0.01/ulna
                    # 'MyoArm_v0.01/radius
                    'MyoArm_v0.01/lunate',
                    'MyoArm_v0.01/wrist_point',
                    'MyoArm_v0.01/scaphoid',
                    'MyoArm_v0.01/pisiform',
                    'MyoArm_v0.01/triquetrum',
                    'MyoArm_v0.01/capitate',
                    'MyoArm_v0.01/trapezium',
                    'MyoArm_v0.01/firstmc',
                    'MyoArm_v0.01/thknuckle_point',
                    'MyoArm_v0.01/proximal_thumb',
                    'MyoArm_v0.01/thmiddle_point',
                    'MyoArm_v0.01/distal_thumb',
                    'MyoArm_v0.01/thdistal_point',
                    'MyoArm_v0.01/trapezoid',
                    'MyoArm_v0.01/hamate',
                    'MyoArm_v0.01/secondmc',
                    'MyoArm_v0.01/proxph2',
                    'MyoArm_v0.01/ffknuckle_point',
                    'MyoArm_v0.01/midph2',
                    'MyoArm_v0.01/ffmiddle_point',
                    'MyoArm_v0.01/distph2',
                    'MyoArm_v0.01/ffdistal_point',
                    'MyoArm_v0.01/thirdmc',
                    'MyoArm_v0.01/proxph3',
                    'MyoArm_v0.01/mfknuckle_point',
                    'MyoArm_v0.01/midph3',
                    'MyoArm_v0.01/mfmiddle_point',
                    'MyoArm_v0.01/distph3',
                    'MyoArm_v0.01/mfdistal_point',
                    'MyoArm_v0.01/fourthmc',
                    'MyoArm_v0.01/proxph4',
                    'MyoArm_v0.01/rfknuckle_point',
                    'MyoArm_v0.01/midph4',
                    'MyoArm_v0.01/rfmiddle_point',
                    'MyoArm_v0.01/distph4',
                    'MyoArm_v0.01/rfdistal_point',
                    'MyoArm_v0.01/fifthmc',
                    'MyoArm_v0.01/proxph5',
                    'MyoArm_v0.01/lfknuckle_point',
                    'MyoArm_v0.01/midph5',
                    'MyoArm_v0.01/lfmiddle_point',
                    'MyoArm_v0.01/distph5',
                    'MyoArm_v0.01/lfdistal_point']

        object_geom_name_to_id = {}
        myo_geom_name_to_id = {}
        object_name = domain + "/"
        for i in range(self.model.ngeom):
            geom_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_GEOM, i)
            body_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[i])
            if object_name in body_name:
                object_geom_name_to_id[geom_name] = i
            elif body_name in hand_body_names:
                pass
            else:
                myo_geom_name_to_id[geom_name] = i

        self.myo_geom_ids = set(myo_geom_name_to_id.values())
        self.object_geom_ids = set(object_geom_name_to_id.values())

    def compute_grasp_metric(self, num_directions=8, max_finger_force=1.0):
        wrench_generators_for_G = []  # These will form the columns of G for SVD
        wrench_points_for_GWS = []    # These will be the vertices of the GWS for epsilon metric

        # Add the origin to the GWS vertices (the object can resist zero wrench with zero effort)
        wrench_points_for_GWS.append(np.zeros(6))

        for contact in self.env.unwrapped._base_env.physics.data.contact:
            geom1 = contact.geom1
            geom2 = contact.geom2

            is_myo_on_object = (geom1 in self.myo_geom_ids and geom2 in self.object_geom_ids)
            is_object_on_myo = (geom1 in self.object_geom_ids and geom2 in self.myo_geom_ids)

            if not (is_myo_on_object or is_object_on_myo):
                continue

            # Determine the contact normal and position
            normal = contact.frame[0:3]
            if is_object_on_myo: # Ensure normal points from object into hand
                normal = -normal
            
            pos = contact.pos.copy()
            
            # Calculate vector from object CoM to contact point
            r = pos - self.env.unwrapped._base_env.physics.data.xpos[self.object_body_id]

            # Get tangent vectors directly from contact.frame's second and third columns
            # These are already orthogonal to the normal and to each other
            tangent_vec1 = contact.frame[3:6]
            tangent_vec2 = contact.frame[6:9]

            # --- Discretize friction cone and generate basis wrenches ---
            # Add the pure normal force as a basis wrench
            force_normal = normal
            wrench_normal = np.concatenate([force_normal, np.cross(r, force_normal)])
            wrench_generators_for_G.append(wrench_normal)
            wrench_points_for_GWS.append(max_finger_force * wrench_normal)

            # Access geom frictions directly from the model
            # model.geom_friction is an (n_geom, 3) array
            friction_geom1 = self.env.unwrapped._base_env.physics.model.geom_friction[geom1, 0] # Sliding friction (first component)
            friction_geom2 = self.env.unwrapped._base_env.physics.model.geom_friction[geom2, 0]

            # Use the minimum of the two geoms' sliding friction coefficients as the effective friction.
            # This is a common heuristic for grasp quality metrics, implying the grasp is limited by the weaker friction.
            friction_coeff = min(friction_geom1, friction_geom2)

            # Add forces along the edges of the friction cone
            for i in range(num_directions):
                angle = i * (2 * np.pi / num_directions)
                
                tangential_component = np.cos(angle) * tangent_vec1 + np.sin(angle) * tangent_vec2
                force_dir = normal + friction_coeff * tangential_component
                
                force_dir_normalized = force_dir / np.linalg.norm(force_dir)
                
                wrench = np.concatenate([force_dir_normalized, np.cross(r, force_dir_normalized)])
                
                wrench_generators_for_G.append(wrench)
                wrench_points_for_GWS.append(max_finger_force * wrench)

        if len(wrench_generators_for_G) < 6:
            # return 0.0, 0.0, 0.0
            return np.array([0.0])

        G = np.array(wrench_generators_for_G).T
        _, S, _ = np.linalg.svd(G, full_matrices=False)
        
        min_singular_value = S.min() if len(S) > 0 else 0.0
        max_singular_value = S.max() if len(S) > 0 else 0.0
        grasp_isotropy_inv_cond_num = min_singular_value / max_singular_value if max_singular_value > 0 else 0.0

        return np.array([grasp_isotropy_inv_cond_num]) # grasp_isotropy_inv_cond_num, epsilon_metric, min_singular_value
    
    def object_relative_twist(self):

        obj_vel = self.env.unwrapped._base_env.physics.data.cvel[self.object_body_id]
        v_obj_ang = obj_vel[:3]  # angular velocity
        v_obj_lin = obj_vel[3:]  # linear velocity
        obj_pos = self.env.unwrapped._base_env.physics.data.xpos[self.object_body_id]

        humerus_vel = self.env.unwrapped._base_env.physics.named.data.cvel['MyoArm_v0.01/humerus'] # rot:lin velocity
        w_h = humerus_vel[:3]    # humerus angular velocity
        v_h = humerus_vel[3:]    # humerus linear velocity
        humerus_pos = self.env.unwrapped._base_env.physics.named.data.xpos['MyoArm_v0.01/humerus']

        r = obj_pos - humerus_pos
        v_due_to_humerus = v_h + np.cross(w_h, r)
        v_obj_resid = v_obj_lin - v_due_to_humerus
        w_obj_resid = v_obj_ang - w_h
        twist = np.concatenate((w_obj_resid, v_obj_resid))

        return w_h, twist

    def observation(self, obs):


        grasp_metric = self.compute_grasp_metric()

        new_obs = np.concatenate((obs,
                                  self.env.unwrapped._base_env.physics.data.cvel[self.object_body_id], 
                                  grasp_metric), 
                                  axis=0).astype(np.float32)
        
        return new_obs

class PGDMObsWrapperHumerusObjIsotropy(gym.ObservationWrapper):
    def __init__(self, env, domain):
        super().__init__(env)

        self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
        self.num_controlled_variables = 10

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                                shape=(self.num_pi_and_Q_observations + self.num_controlled_variables,),
                                                dtype=self.env.observation_space.dtype)

        # indices of observations that will be passed as input to the policy and the Q-function networks
        self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

        # indices of the controlled variables
        self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

        self.model = self.env.unwrapped._base_env.physics.model

        self.object_body_id = self.env.unwrapped._base_env.physics.model.name2id(domain + '/object', 'body')

        hand_body_names = [
                    # 'MyoArm_v0.01/                                                                                                                                                                                        
                    # 'MyoArm_v0.01/full_body                                                                                                                                                                               
                    # 'MyoArm_v0.01/thorax                                                                                                                                                                                  
                    # 'MyoArm_v0.01//unnamed_body_2                                                                                                                                                                         
                    # 'MyoArm_v0.01/clavicle                                                                                                                                                                                
                    # 'MyoArm_v0.01/clavphant                                                                                                                                                                               
                    # 'MyoArm_v0.01/scapula
                    # 'MyoArm_v0.01/scapphant
                    # 'MyoArm_v0.01/humphant
                    # 'MyoArm_v0.01/humphant1
                    # 'MyoArm_v0.01/humerus
                    # 'MyoArm_v0.01/ulna
                    # 'MyoArm_v0.01/radius
                    'MyoArm_v0.01/lunate',
                    'MyoArm_v0.01/wrist_point',
                    'MyoArm_v0.01/scaphoid',
                    'MyoArm_v0.01/pisiform',
                    'MyoArm_v0.01/triquetrum',
                    'MyoArm_v0.01/capitate',
                    'MyoArm_v0.01/trapezium',
                    'MyoArm_v0.01/firstmc',
                    'MyoArm_v0.01/thknuckle_point',
                    'MyoArm_v0.01/proximal_thumb',
                    'MyoArm_v0.01/thmiddle_point',
                    'MyoArm_v0.01/distal_thumb',
                    'MyoArm_v0.01/thdistal_point',
                    'MyoArm_v0.01/trapezoid',
                    'MyoArm_v0.01/hamate',
                    'MyoArm_v0.01/secondmc',
                    'MyoArm_v0.01/proxph2',
                    'MyoArm_v0.01/ffknuckle_point',
                    'MyoArm_v0.01/midph2',
                    'MyoArm_v0.01/ffmiddle_point',
                    'MyoArm_v0.01/distph2',
                    'MyoArm_v0.01/ffdistal_point',
                    'MyoArm_v0.01/thirdmc',
                    'MyoArm_v0.01/proxph3',
                    'MyoArm_v0.01/mfknuckle_point',
                    'MyoArm_v0.01/midph3',
                    'MyoArm_v0.01/mfmiddle_point',
                    'MyoArm_v0.01/distph3',
                    'MyoArm_v0.01/mfdistal_point',
                    'MyoArm_v0.01/fourthmc',
                    'MyoArm_v0.01/proxph4',
                    'MyoArm_v0.01/rfknuckle_point',
                    'MyoArm_v0.01/midph4',
                    'MyoArm_v0.01/rfmiddle_point',
                    'MyoArm_v0.01/distph4',
                    'MyoArm_v0.01/rfdistal_point',
                    'MyoArm_v0.01/fifthmc',
                    'MyoArm_v0.01/proxph5',
                    'MyoArm_v0.01/lfknuckle_point',
                    'MyoArm_v0.01/midph5',
                    'MyoArm_v0.01/lfmiddle_point',
                    'MyoArm_v0.01/distph5',
                    'MyoArm_v0.01/lfdistal_point']

        object_geom_name_to_id = {}
        myo_geom_name_to_id = {}
        object_name = domain + "/"
        for i in range(self.model.ngeom):
            geom_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_GEOM, i)
            body_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[i])
            if object_name in body_name:
                object_geom_name_to_id[geom_name] = i
            elif body_name in hand_body_names:
                pass
            else:
                myo_geom_name_to_id[geom_name] = i

        self.myo_geom_ids = set(myo_geom_name_to_id.values())
        self.object_geom_ids = set(object_geom_name_to_id.values())

    def compute_grasp_metric(self, num_directions=8, max_finger_force=1.0):
        wrench_generators_for_G = []  # These will form the columns of G for SVD
        wrench_points_for_GWS = []    # These will be the vertices of the GWS for epsilon metric

        # Add the origin to the GWS vertices (the object can resist zero wrench with zero effort)
        wrench_points_for_GWS.append(np.zeros(6))

        for contact in self.env.unwrapped._base_env.physics.data.contact:
            geom1 = contact.geom1
            geom2 = contact.geom2

            is_myo_on_object = (geom1 in self.myo_geom_ids and geom2 in self.object_geom_ids)
            is_object_on_myo = (geom1 in self.object_geom_ids and geom2 in self.myo_geom_ids)

            if not (is_myo_on_object or is_object_on_myo):
                continue

            # Determine the contact normal and position
            normal = contact.frame[0:3]
            if is_object_on_myo: # Ensure normal points from object into hand
                normal = -normal
            
            pos = contact.pos.copy()
            
            # Calculate vector from object CoM to contact point
            r = pos - self.env.unwrapped._base_env.physics.data.xpos[self.object_body_id]

            # Get tangent vectors directly from contact.frame's second and third columns
            # These are already orthogonal to the normal and to each other
            tangent_vec1 = contact.frame[3:6]
            tangent_vec2 = contact.frame[6:9]

            # --- Discretize friction cone and generate basis wrenches ---
            # Add the pure normal force as a basis wrench
            force_normal = normal
            wrench_normal = np.concatenate([force_normal, np.cross(r, force_normal)])
            wrench_generators_for_G.append(wrench_normal)
            wrench_points_for_GWS.append(max_finger_force * wrench_normal)

            # Access geom frictions directly from the model
            # model.geom_friction is an (n_geom, 3) array
            friction_geom1 = self.env.unwrapped._base_env.physics.model.geom_friction[geom1, 0] # Sliding friction (first component)
            friction_geom2 = self.env.unwrapped._base_env.physics.model.geom_friction[geom2, 0]

            # Use the minimum of the two geoms' sliding friction coefficients as the effective friction.
            # This is a common heuristic for grasp quality metrics, implying the grasp is limited by the weaker friction.
            friction_coeff = min(friction_geom1, friction_geom2)

            # Add forces along the edges of the friction cone
            for i in range(num_directions):
                angle = i * (2 * np.pi / num_directions)
                
                tangential_component = np.cos(angle) * tangent_vec1 + np.sin(angle) * tangent_vec2
                force_dir = normal + friction_coeff * tangential_component
                
                force_dir_normalized = force_dir / np.linalg.norm(force_dir)
                
                wrench = np.concatenate([force_dir_normalized, np.cross(r, force_dir_normalized)])
                
                wrench_generators_for_G.append(wrench)
                wrench_points_for_GWS.append(max_finger_force * wrench)

        if len(wrench_generators_for_G) < 6:
            # return 0.0, 0.0, 0.0
            return np.array([0.0])

        G = np.array(wrench_generators_for_G).T
        _, S, _ = np.linalg.svd(G, full_matrices=False)
        
        min_singular_value = S.min() if len(S) > 0 else 0.0
        max_singular_value = S.max() if len(S) > 0 else 0.0
        grasp_isotropy_inv_cond_num = min_singular_value / max_singular_value if max_singular_value > 0 else 0.0

        return np.array([grasp_isotropy_inv_cond_num]) # grasp_isotropy_inv_cond_num, epsilon_metric, min_singular_value
    
    def object_relative_twist(self):

        obj_vel = self.env.unwrapped._base_env.physics.data.cvel[self.object_body_id]
        v_obj_ang = obj_vel[:3]  # angular velocity
        v_obj_lin = obj_vel[3:]  # linear velocity
        obj_pos = self.env.unwrapped._base_env.physics.data.xpos[self.object_body_id]

        humerus_vel = self.env.unwrapped._base_env.physics.named.data.cvel['MyoArm_v0.01/humerus'] # rot:lin velocity
        w_h = humerus_vel[:3]    # humerus angular velocity
        v_h = humerus_vel[3:]    # humerus linear velocity
        humerus_pos = self.env.unwrapped._base_env.physics.named.data.xpos['MyoArm_v0.01/humerus']

        r = obj_pos - humerus_pos
        v_due_to_humerus = v_h + np.cross(w_h, r)
        v_obj_resid = v_obj_lin - v_due_to_humerus
        w_obj_resid = v_obj_ang - w_h
        twist = np.concatenate((w_obj_resid, v_obj_resid))

        return w_h, twist

    def observation(self, obs):

        humerus_ang_vel, obj_twist = self.object_relative_twist()

        grasp_metric = self.compute_grasp_metric()

        new_obs = np.concatenate((obs,
                                  humerus_ang_vel,
                                  grasp_metric,
                                  obj_twist), 
                                  axis=0).astype(np.float32)
        
        return new_obs

class PGDMObsWrapperObjCvelArm(gym.ObservationWrapper):
    def __init__(self, env, domain):
        super().__init__(env)

        self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
        self.num_controlled_variables = 11

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                                shape=(self.num_pi_and_Q_observations + self.num_controlled_variables,),
                                                dtype=self.env.observation_space.dtype)

        # indices of observations that will be passed as input to the policy and the Q-function networks
        self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

        # indices of the controlled variables
        self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

        self.model = self.env.unwrapped._base_env.physics.model

        self.object_body_id = self.env.unwrapped._base_env.physics.model.name2id(domain + '/object', 'body')

    def observation(self, obs):

        humerus_ang_vel = self.env.unwrapped._base_env.physics.named.data.cvel['MyoArm_v0.01/humerus'][:3] # rot:lin velocity
        elbow_flexion_qvel = self.env.unwrapped._base_env.physics.named.data.qvel['MyoArm_v0.01/elbow_flexion']
        pro_sup_qvel = self.env.unwrapped._base_env.physics.named.data.qvel['MyoArm_v0.01/pro_sup']
        object_cvel = self.env.unwrapped._base_env.physics.data.cvel[self.object_body_id]

        new_obs = np.concatenate((obs,
                                  humerus_ang_vel,
                                  elbow_flexion_qvel,
                                  pro_sup_qvel,
                                  object_cvel), 
                                  axis=0).astype(np.float32)
        
        return new_obs
    
# class PGDMObsWrapperArmWristTips(gym.ObservationWrapper):
#     def __init__(self, env, domain):
#         super().__init__(env)

#         self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
#         self.num_controlled_variables = 7

#         self.observation_space = gym.spaces.Box(low=-10., high=10.,
#                                                 shape=(self.num_pi_and_Q_observations + self.num_controlled_variables,),
#                                                 dtype=self.env.observation_space.dtype)

#         # indices of observations that will be passed as input to the policy and the Q-function networks
#         self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

#         # indices of the controlled variables
#         self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

#         self.model = self.env.unwrapped._base_env.physics.model

#     def observation(self, obs):

#         # humerus_ang_vel = self.env.unwrapped._base_env.physics.named.data.cvel['MyoArm_v0.01/humerus'][:3] # rot:lin velocity

#         elv_angle = self.env.unwrapped._base_env.physics.named.data.qvel['MyoArm_v0.01/elv_angle']
#         shoulder_elv = self.env.unwrapped._base_env.physics.named.data.qvel['MyoArm_v0.01/shoulder_elv']
#         shoulder_rot = self.env.unwrapped._base_env.physics.named.data.qvel['MyoArm_v0.01/shoulder_rot']

#         elbow_flexion_qvel = self.env.unwrapped._base_env.physics.named.data.qvel['MyoArm_v0.01/elbow_flexion']
#         pro_sup_qvel = self.env.unwrapped._base_env.physics.named.data.qvel['MyoArm_v0.01/pro_sup']
#         deviation_qvel = self.env.unwrapped._base_env.physics.named.data.qvel['MyoArm_v0.01/deviation']
#         flexion_qvel = self.env.unwrapped._base_env.physics.named.data.qvel['MyoArm_v0.01/flexion']

#         new_obs = np.concatenate((obs,
#                                 #   humerus_ang_vel,
#                                   elv_angle,
#                                   shoulder_elv,
#                                   shoulder_rot,
#                                   elbow_flexion_qvel,
#                                   pro_sup_qvel,
#                                   flexion_qvel,
#                                   deviation_qvel), 
#                                   axis=0).astype(np.float32)
        
#         return new_obs

class PGDMObsWrapperArmWristTips(gym.ObservationWrapper):
    def __init__(self, env, domain):
        super().__init__(env)

        self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
        self.num_controlled_variables = 22

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                                shape=(self.num_pi_and_Q_observations + self.num_controlled_variables,),
                                                dtype=self.env.observation_space.dtype)

        # indices of observations that will be passed as input to the policy and the Q-function networks
        self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

        # indices of the controlled variables
        self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

        self.model = self.env.unwrapped._base_env.physics.model

        self.thbid = self.env.unwrapped._base_env.physics.model.name2id('MyoArm_v0.01/distal_thumb', 'body')
        self.ifbid = self.env.unwrapped._base_env.physics.model.name2id('MyoArm_v0.01/distph2', 'body')
        self.mfbid = self.env.unwrapped._base_env.physics.model.name2id('MyoArm_v0.01/distph3', 'body')
        self.rfbid = self.env.unwrapped._base_env.physics.model.name2id('MyoArm_v0.01/distph4', 'body')
        self.lfbid = self.env.unwrapped._base_env.physics.model.name2id('MyoArm_v0.01/distph5', 'body')

        for i in range(self.model.nsite):
            name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_SITE, i)
            if name == "MyoArm_v0.01/S_grasp":
                self.palm_sid = i

    def observation(self, obs):

        # humerus_ang_vel = self.env.unwrapped._base_env.physics.named.data.cvel['MyoArm_v0.01/humerus'][:3] # rot:lin velocity

        elv_angle = self.env.unwrapped._base_env.physics.named.data.qvel['MyoArm_v0.01/elv_angle']
        shoulder_elv = self.env.unwrapped._base_env.physics.named.data.qvel['MyoArm_v0.01/shoulder_elv']
        shoulder_rot = self.env.unwrapped._base_env.physics.named.data.qvel['MyoArm_v0.01/shoulder_rot']

        elbow_flexion_qvel = self.env.unwrapped._base_env.physics.named.data.qvel['MyoArm_v0.01/elbow_flexion']
        pro_sup_qvel = self.env.unwrapped._base_env.physics.named.data.qvel['MyoArm_v0.01/pro_sup']
        deviation_qvel = self.env.unwrapped._base_env.physics.named.data.qvel['MyoArm_v0.01/deviation']
        flexion_qvel = self.env.unwrapped._base_env.physics.named.data.qvel['MyoArm_v0.01/flexion']

        palm_pos = self.env.unwrapped._base_env.physics.data.site_xpos[self.palm_sid]
        palm_rot = np.reshape(self.env.unwrapped._base_env.physics.data.site_xmat[self.palm_sid], (3, 3))

        # tip0 = palm_rot.T @ (self.env.unwrapped._base_env.physics.data.site_xpos[self.tip_sites['th']]-palm_pos)
        # tip1 = palm_rot.T @ (self.env.unwrapped._base_env.physics.data.site_xpos[self.tip_sites['if']]-palm_pos)
        # tip2 = palm_rot.T @ (self.env.unwrapped._base_env.physics.data.site_xpos[self.tip_sites['mf']]-palm_pos)
        # tip3 = palm_rot.T @ (self.env.unwrapped._base_env.physics.data.site_xpos[self.tip_sites['rf']]-palm_pos)
        # tip4 = palm_rot.T @ (self.env.unwrapped._base_env.physics.data.site_xpos[self.tip_sites['lf']]-palm_pos)

        tip0 = palm_rot.T @ (self.env.unwrapped._base_env.physics.data.cvel[self.thbid][3:]-palm_pos)
        tip1 = palm_rot.T @ (self.env.unwrapped._base_env.physics.data.cvel[self.ifbid][3:]-palm_pos)
        tip2 = palm_rot.T @ (self.env.unwrapped._base_env.physics.data.cvel[self.mfbid][3:]-palm_pos)
        tip3 = palm_rot.T @ (self.env.unwrapped._base_env.physics.data.cvel[self.rfbid][3:]-palm_pos)
        tip4 = palm_rot.T @ (self.env.unwrapped._base_env.physics.data.cvel[self.lfbid][3:]-palm_pos)

        digit_tips = np.concatenate((tip0,
                                     tip1,
                                     tip2,
                                     tip3,
                                     tip4), axis=0)

        new_obs = np.concatenate((obs,
                                #   humerus_ang_vel,
                                  elv_angle,
                                  shoulder_elv,
                                  shoulder_rot,
                                  elbow_flexion_qvel,
                                  pro_sup_qvel,
                                  flexion_qvel,
                                  deviation_qvel,
                                  digit_tips), 
                                  axis=0).astype(np.float32)
        
        return new_obs

class PGDMObsWrapperObjCvel(gym.ObservationWrapper):
    def __init__(self, env, domain):
        super().__init__(env)

        self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
        self.num_controlled_variables = 6

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                                shape=(self.num_pi_and_Q_observations + self.num_controlled_variables,),
                                                dtype=self.env.observation_space.dtype)

        # indices of observations that will be passed as input to the policy and the Q-function networks
        self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

        # indices of the controlled variables
        self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

        self.model = self.env.unwrapped._base_env.physics.model

        self.object_body_id = self.env.unwrapped._base_env.physics.model.name2id(domain + '/object', 'body')

    def observation(self, obs):

        new_obs = np.concatenate((obs,
                                  self.env.unwrapped._base_env.physics.data.cvel[self.object_body_id]), 
                                  axis=0).astype(np.float32)
        
        return new_obs

class PGDMObsWrapperObjQvel(gym.ObservationWrapper):
    def __init__(self, env, domain):
        super().__init__(env)

        self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
        self.num_controlled_variables = 6

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                                shape=(self.num_pi_and_Q_observations + self.num_controlled_variables,),
                                                dtype=self.env.observation_space.dtype)

        # indices of observations that will be passed as input to the policy and the Q-function networks
        self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

        # indices of the controlled variables
        self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

        self.model = self.env.unwrapped._base_env.physics.model

    def observation(self, obs):

        new_obs = np.concatenate((obs,
                                  self.env.unwrapped._base_env.physics.data.qvel[-6:]), 
                                  axis=0).astype(np.float32)
        
        return new_obs
    
class PGDMObsWrapperObjQvelSumForce(gym.ObservationWrapper):
    def __init__(self, env, domain):
        super().__init__(env)

        self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
        self.num_controlled_variables = 7

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                                shape=(self.num_pi_and_Q_observations + self.num_controlled_variables,),
                                                dtype=self.env.observation_space.dtype)

        # indices of observations that will be passed as input to the policy and the Q-function networks
        self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

        # indices of the controlled variables
        self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

        self.model = self.env.unwrapped._base_env.physics.model

    def observation(self, obs):

        sum_force = self.env.unwrapped._base_env.physics.data.sensordata.sum(keepdims=True)

        new_obs = np.concatenate((obs,
                                  self.env.unwrapped._base_env.physics.data.qvel[-6:],
                                  sum_force), 
                                  axis=0).astype(np.float32)
        
        return new_obs

class PGDMObsWrapperObjQvelForce(gym.ObservationWrapper):
    def __init__(self, env, domain):
        super().__init__(env)

        self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
        self.num_controlled_variables = 6 + 1

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                                shape=(self.num_pi_and_Q_observations + self.num_controlled_variables,),
                                                dtype=self.env.observation_space.dtype)

        # indices of observations that will be passed as input to the policy and the Q-function networks
        self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

        # indices of the controlled variables
        self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

        self.model = self.env.unwrapped._base_env.physics.model

        object_geom_name_to_id = {}
        adroit_geom_name_to_id = {}
        object_name = domain + "/"
        for i in range(self.model.ngeom):
            name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_GEOM, i)
            if "adroit/C_th" in name or "adroit/C_ff" in name or "adroit/C_mf" in name or "adroit/C_rf" in name or "adroit/C_lf" in name:
                adroit_geom_name_to_id[name] = i
            elif object_name in name:
                object_geom_name_to_id[name] = i

        self.adroit_geom_ids = set(adroit_geom_name_to_id.values())
        self.object_geom_ids = set(object_geom_name_to_id.values())

    def normal_force(self):

        total_normal_force = 0.
        for i_con, con in enumerate(self.env.unwrapped._base_env.physics.data.contact):
            if con.geom1 in self.adroit_geom_ids and con.geom2 in self.object_geom_ids or \
                con.geom2 in self.adroit_geom_ids and con.geom1 in self.object_geom_ids:
                total_normal_force += self.single_contact_normal_force(i_con)
        return np.array(total_normal_force)
        
    def single_contact_normal_force(self, i_con):

        self.env.unwrapped._base_env.physics.forward()

        # https://roboti.us/book/programming.html
        contact_force = np.zeros((6,1))
        mujoco.mj_contactForce(self.model.ptr, self.env.unwrapped._base_env.physics.data.ptr, i_con, contact_force)
        normal_force = abs(contact_force[0,0])

        return normal_force
        
    def observation(self, obs):

        total_normal_force = self.normal_force()

        # controlled variable elements are scaled so that they have the same order of magnitude
        new_obs = np.concatenate((obs,
                                    self.env.unwrapped._base_env.physics.data.qvel[-6:-3]*10.,
                                    self.env.unwrapped._base_env.physics.data.qvel[-3:],
                                    total_normal_force[None]/10.), 
                                    axis=0).astype(np.float32)
        
        return new_obs

class PGDMObsWrapperObjQvelForceTable(gym.ObservationWrapper):
    def __init__(self, env, domain):
        super().__init__(env)

        self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
        self.num_controlled_variables = 6 + 1
        self.num_added_observations = 1

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                                shape=(self.num_pi_and_Q_observations
                                                       + self.num_controlled_variables
                                                       + self.num_added_observations,),
                                                dtype=self.env.observation_space.dtype)

        # indices of observations that will be passed as input to the policy and the Q-function networks
        self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

        # indices of the controlled variables
        self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

        self.model = self.env.unwrapped._base_env.physics.model

        object_geom_name_to_id = {}
        adroit_geom_name_to_id = {}
        object_name = domain + "/"
        for i in range(self.model.ngeom):
            name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_GEOM, i)
            if "adroit/C_th" in name or "adroit/C_ff" in name or "adroit/C_mf" in name or "adroit/C_rf" in name or "adroit/C_lf" in name:
                adroit_geom_name_to_id[name] = i
            elif object_name in name:
                object_geom_name_to_id[name] = i

        self.adroit_geom_ids = set(adroit_geom_name_to_id.values())
        self.object_geom_ids = set(object_geom_name_to_id.values())

        table_body_name_to_id = {}
        for i in range(self.model.nbody):
            name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_BODY, i)
            if "table" in name:
                table_body_name_to_id[name] = i

        self.table_body_ids = set(table_body_name_to_id.values())

    def object_touching_table(self):

        for i_con, con in enumerate(self.env.unwrapped._base_env.physics.data.contact):
            if self.model.ptr.geom(con.geom1).bodyid[0] in self.table_body_ids and con.geom2 in self.object_geom_ids or \
                self.model.ptr.geom(con.geom2).bodyid[0] in self.table_body_ids and con.geom1 in self.object_geom_ids:
                return np.ones(1)
        return np.zeros(1)

    def normal_force(self):

        total_normal_force = 0.
        for i_con, con in enumerate(self.env.unwrapped._base_env.physics.data.contact):
            if con.geom1 in self.adroit_geom_ids and con.geom2 in self.object_geom_ids or \
                con.geom2 in self.adroit_geom_ids and con.geom1 in self.object_geom_ids:
                total_normal_force += self.single_contact_normal_force(i_con)
        return np.array(total_normal_force)
        
    def single_contact_normal_force(self, i_con):

        self.env.unwrapped._base_env.physics.forward()

        # https://roboti.us/book/programming.html
        contact_force = np.zeros((6,1))
        mujoco.mj_contactForce(self.model.ptr, self.env.unwrapped._base_env.physics.data.ptr, i_con, contact_force)
        normal_force = abs(contact_force[0,0])

        return normal_force
        
    def observation(self, obs):

        total_normal_force = self.normal_force()

        object_touching_table = self.object_touching_table()

        # controlled variable elements are scaled so that they have the same order of magnitude
        new_obs = np.concatenate((obs,
                                    self.env.unwrapped._base_env.physics.data.qvel[-6:-3]*10.,
                                    self.env.unwrapped._base_env.physics.data.qvel[-3:],
                                    total_normal_force[None]/10.,
                                    object_touching_table), 
                                    axis=0).astype(np.float32)
        
        return new_obs

class MyoDMObsWrapperWristOppose(gym.ObservationWrapper):
    def __init__(self, env, domain):
        super().__init__(env)

        self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
        self.num_controlled_variables = 7

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                                shape=(self.num_pi_and_Q_observations + self.num_controlled_variables,),
                                                dtype=self.env.observation_space.dtype)

        # indices of observations that will be passed as input to the policy and the Q-function networks
        self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

        # indices of the controlled variables
        self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

        self.model = self.env.unwrapped._base_env.physics.model

        joint_names = ["FSWH/pro_sup", "FSWH/flexion", "FSWH/deviation"]
        self.qpos_indices = {}
        for name in joint_names:
            joint_id = mujoco.mj_name2id(self.model.ptr, mujoco.mjtObj.mjOBJ_JOINT, name)
            self.qpos_indices[name] = self.model.jnt_qposadr[joint_id]

        self.tip_sites = {}
        for i in range(self.model.nsite):
            name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_SITE, i)
            if name == "FSWH/THtip":
                self.tip_sites['th'] = i
            elif name == "FSWH/IFtip":
                self.tip_sites['if'] = i
            elif name == "FSWH/MFtip":
                self.tip_sites['mf'] = i
            elif name == "FSWH/RFtip":
                self.tip_sites['rf'] = i
            elif name == "FSWH/LFtip":
                self.tip_sites['lf'] = i

    def observation(self, obs):

        qpos0 = self.env.unwrapped._base_env.physics.data.qpos[self.qpos_indices["FSWH/pro_sup"]]
        qpos1 = self.env.unwrapped._base_env.physics.data.qpos[self.qpos_indices["FSWH/flexion"]]
        qpos2 = self.env.unwrapped._base_env.physics.data.qpos[self.qpos_indices["FSWH/deviation"]]

        wrist_angles = np.concatenate((qpos0[None],
                                       qpos1[None],
                                       qpos2[None]), axis=0)

        tip0 = self.env.unwrapped._base_env.physics.data.site_xpos[self.tip_sites['th']]
        tip1 = self.env.unwrapped._base_env.physics.data.site_xpos[self.tip_sites['if']]
        tip2 = self.env.unwrapped._base_env.physics.data.site_xpos[self.tip_sites['mf']]
        tip3 = self.env.unwrapped._base_env.physics.data.site_xpos[self.tip_sites['rf']]
        tip4 = self.env.unwrapped._base_env.physics.data.site_xpos[self.tip_sites['lf']]

        new_obs = np.concatenate((obs,
                                  np.linalg.norm(tip0 - tip1, axis=-1)[None],
                                  np.linalg.norm(tip0 - tip2, axis=-1)[None],
                                  np.linalg.norm(tip0 - tip3, axis=-1)[None],
                                  np.linalg.norm(tip0 - tip4, axis=-1)[None],
                                  wrist_angles), 
                                  axis=0).astype(np.float32)
        
        return new_obs

class MyoDMObsWrapperWristFingertips(gym.ObservationWrapper):
    def __init__(self, env, domain):
        super().__init__(env)

        self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
        self.num_controlled_variables = 18

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                                shape=(self.num_pi_and_Q_observations + self.num_controlled_variables,),
                                                dtype=self.env.observation_space.dtype)

        # indices of observations that will be passed as input to the policy and the Q-function networks
        self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

        # indices of the controlled variables
        self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

        self.model = self.env.unwrapped._base_env.physics.model

        joint_names = ["FSWH/pro_sup", "FSWH/flexion", "FSWH/deviation"]
        self.qpos_indices = {}
        for name in joint_names:
            joint_id = mujoco.mj_name2id(self.model.ptr, mujoco.mjtObj.mjOBJ_JOINT, name)
            self.qpos_indices[name] = self.model.jnt_qposadr[joint_id]

        self.tip_sites = {}
        for i in range(self.model.nsite):
            name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_SITE, i)
            if name == "FSWH/S_grasp2":
                self.palm_sid = i
            elif name == "FSWH/THtip":
                self.tip_sites['th'] = i
            elif name == "FSWH/IFtip":
                self.tip_sites['if'] = i
            elif name == "FSWH/MFtip":
                self.tip_sites['mf'] = i
            elif name == "FSWH/RFtip":
                self.tip_sites['rf'] = i
            elif name == "FSWH/LFtip":
                self.tip_sites['lf'] = i

    def observation(self, obs):

        qpos0 = self.env.unwrapped._base_env.physics.data.qpos[self.qpos_indices["FSWH/pro_sup"]]
        qpos1 = self.env.unwrapped._base_env.physics.data.qpos[self.qpos_indices["FSWH/flexion"]]
        qpos2 = self.env.unwrapped._base_env.physics.data.qpos[self.qpos_indices["FSWH/deviation"]]

        wrist_angles = np.concatenate((qpos0[None],
                                       qpos1[None],
                                       qpos2[None]), axis=0)

        palm_pos = self.env.unwrapped._base_env.physics.data.site_xpos[self.palm_sid]
        palm_rot = np.reshape(self.env.unwrapped._base_env.physics.data.site_xmat[self.palm_sid], (3, 3))

        tip0 = palm_rot.T @ (self.env.unwrapped._base_env.physics.data.site_xpos[self.tip_sites['th']]-palm_pos)
        tip1 = palm_rot.T @ (self.env.unwrapped._base_env.physics.data.site_xpos[self.tip_sites['if']]-palm_pos)
        tip2 = palm_rot.T @ (self.env.unwrapped._base_env.physics.data.site_xpos[self.tip_sites['mf']]-palm_pos)
        tip3 = palm_rot.T @ (self.env.unwrapped._base_env.physics.data.site_xpos[self.tip_sites['rf']]-palm_pos)
        tip4 = palm_rot.T @ (self.env.unwrapped._base_env.physics.data.site_xpos[self.tip_sites['lf']]-palm_pos)

        digit_tips = np.concatenate((tip0,
                                     tip1,
                                     tip2,
                                     tip3,
                                     tip4), axis=0)

        new_obs = np.concatenate((obs,
                                  wrist_angles,
                                  digit_tips), 
                                  axis=0).astype(np.float32)
        
        return new_obs
    
class PGDMObsWrapperPincer(gym.ObservationWrapper):
    def __init__(self, env, domain):
        super().__init__(env)

        self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
        self.num_controlled_variables = 2

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                                shape=(self.num_pi_and_Q_observations + self.num_controlled_variables,),
                                                dtype=self.env.observation_space.dtype)

        # indices of observations that will be passed as input to the policy and the Q-function networks
        self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

        # indices of the controlled variables
        self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

        self.model = self.env.unwrapped._base_env.physics.model

        self.tip_sites = {}
        for i in range(self.model.nsite):
            name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_SITE, i)
            if "adroit/S_grasp" in name:
                self.palm_sid = i
            elif "adroit/S_thtip" == name:
                self.tip_sites['th'] = i
            elif "adroit/S_fftip" == name:
                self.tip_sites['ff'] = i
            elif "adroit/S_mftip" == name:
                self.tip_sites['mf'] = i
            elif "adroit/S_rftip" == name:
                self.tip_sites['rf'] = i
            elif "adroit/S_lftip" == name:
                self.tip_sites['lf'] = i

    def mat2euler(self, mat):
        _FLOAT_EPS = np.finfo(np.float64).eps
        _EPS4 = _FLOAT_EPS * 4.0
        """ Convert Rotation Matrix to Euler Angles """
        mat = np.asarray(mat, dtype=np.float64)
        assert mat.shape[-2:] == (3, 3), "Invalid shape matrix {}".format(mat)

        cy = np.sqrt(mat[..., 2, 2] * mat[..., 2, 2] + mat[..., 1, 2] * mat[..., 1, 2])
        condition = cy > _EPS4
        euler = np.empty(mat.shape[:-1], dtype=np.float64)
        euler[..., 2] = np.where(condition,
                                -np.arctan2(mat[..., 0, 1], mat[..., 0, 0]),
                                -np.arctan2(-mat[..., 1, 0], mat[..., 1, 1]))
        euler[..., 1] = np.where(condition,
                                -np.arctan2(-mat[..., 0, 2], cy),
                                -np.arctan2(-mat[..., 0, 2], cy))
        euler[..., 0] = np.where(condition,
                                -np.arctan2(mat[..., 1, 2], mat[..., 2, 2]),
                                0.0)
        return euler

    def observation(self, obs):

        palm_pos = self.env.unwrapped._base_env.physics.data.site_xpos[self.palm_sid]

        tip0 = self.env.unwrapped._base_env.physics.data.site_xpos[self.tip_sites['th']]
        tip1 = self.env.unwrapped._base_env.physics.data.site_xpos[self.tip_sites['ff']]
        tip2 = self.env.unwrapped._base_env.physics.data.site_xpos[self.tip_sites['mf']]
        tip3 = self.env.unwrapped._base_env.physics.data.site_xpos[self.tip_sites['rf']]
        tip4 = self.env.unwrapped._base_env.physics.data.site_xpos[self.tip_sites['lf']]

        pincer_grip = np.linalg.norm(tip0 - tip1, axis=-1)
        stretch = np.mean([np.linalg.norm(tip2 - palm_pos, axis=-1),
                           np.linalg.norm(tip3 - palm_pos, axis=-1),
                           np.linalg.norm(tip4 - palm_pos, axis=-1)])

        # controlled variable elements are scaled so that they have the same order of magnitude
        new_obs = np.concatenate((obs,
                                  pincer_grip[None],
                                  stretch[None],
                                  ), 
                                  axis=0).astype(np.float32)
        
        return new_obs

class PGDMObsWrapperObjQvelGraspMinS(gym.ObservationWrapper):
    def __init__(self, env, domain):
        super().__init__(env)

        self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
        self.num_controlled_variables = 7

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                                shape=(self.num_pi_and_Q_observations + self.num_controlled_variables,),
                                                dtype=self.env.observation_space.dtype)

        # indices of observations that will be passed as input to the policy and the Q-function networks
        self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

        # indices of the controlled variables
        self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

        self.model = self.env.unwrapped._base_env.physics.model

        self.object_body_id = self.env.unwrapped._base_env.physics.model.name2id(domain + '/object', 'body')

        # # model = env.unwrapped.get_attr("env")[0]._base_env.physics.model
        # # for i in range(model.ngeom): print(mujoco.mj_id2name(model.ptr, mujoco.mjtObj.mjOBJ_BODY, model.geom_bodyid[i])) if model.geom_contype[i] > 0 or model.geom_conaffinity[i] > 0 else None                                                                                                                                                                                                                                                                                                                                                 
        # table
        # FSWH/ulna
        # FSWH/radius
        # FSWH/radius
        # FSWH/firstmc
        # FSWH/proximal_thumb
        # FSWH/distal_thumb
        # FSWH/distal_thumb
        # FSWH/secondmc
        # FSWH/proxph2
        # FSWH/midph2
        # FSWH/distph2
        # FSWH/distph2
        # FSWH/thirdmc
        # FSWH/proxph3
        # FSWH/midph3
        # FSWH/distph3
        # FSWH/distph3
        # FSWH/fourthmc
        # FSWH/proxph4
        # FSWH/midph4
        # FSWH/distph4
        # FSWH/distph4
        # FSWH/fifthmc
        # FSWH/proxph5
        # FSWH/midph5
        # FSWH/distph5
        # FSWH/distph5
        # hammer/object
        # hammer/object

        object_geom_name_to_id = {}
        myo_geom_name_to_id = {}
        object_name = domain + "/"
        for i in range(self.model.ngeom):
            geom_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_GEOM, i)
            body_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[i])
            if object_name in body_name:
                object_geom_name_to_id[geom_name] = i
            elif "table" in body_name or "FSWH/ulna" in body_name or "FSWH/radius" in body_name:
                pass
            else:
                myo_geom_name_to_id[geom_name] = i

        self.myo_geom_ids = set(myo_geom_name_to_id.values())
        self.object_geom_ids = set(object_geom_name_to_id.values())

    def compute_grasp_metric(self, num_directions=8, max_finger_force=1.0):
        """
        Computes grasp quality metrics based on the grasp matrix and Grasp Wrench Space.
        Fully addresses previous concerns, including proper friction cone representation
        and a correct calculation of the epsilon-metric using linear programming.

        Args:
            self: The object instance (e.g., your environment/robot handler).
            num_directions (int): Number of directions to discretize the friction cone.
                                More directions give a better approximation but are slower.
            max_finger_force (float): Maximum force that each finger can apply at a contact point.

        Returns:
            tuple: (grasp_isotropy_inv_cond_num, epsilon_metric, min_singular_value)
                - grasp_isotropy_inv_cond_num: Inverse condition number (0 to 1, higher is better).
                - epsilon_metric: Radius of the largest inscribed ball in the Grasp Wrench Space (GWS).
                                    A direct measure of grasp robustness against external wrenches.
                - min_singular_value: Smallest singular value of the grasp matrix G.
        """
        wrench_generators_for_G = []  # These will form the columns of G for SVD
        wrench_points_for_GWS = []    # These will be the vertices of the GWS for epsilon metric

        # Add the origin to the GWS vertices (the object can resist zero wrench with zero effort)
        wrench_points_for_GWS.append(np.zeros(6))

        for contact in self.env.unwrapped._base_env.physics.data.contact:
            geom1 = contact.geom1
            geom2 = contact.geom2

            is_myo_on_object = (geom1 in self.myo_geom_ids and geom2 in self.object_geom_ids)
            is_object_on_myo = (geom1 in self.object_geom_ids and geom2 in self.myo_geom_ids)

            if not (is_myo_on_object or is_object_on_myo):
                continue

            # Determine the contact normal and position
            normal = contact.frame[0:3]
            if is_object_on_myo: # Ensure normal points from object into hand
                normal = -normal
            
            pos = contact.pos.copy()
            
            # Calculate vector from object CoM to contact point
            r = pos - self.env.unwrapped._base_env.physics.data.xpos[self.object_body_id]

            # Get tangent vectors directly from contact.frame's second and third columns
            # These are already orthogonal to the normal and to each other
            tangent_vec1 = contact.frame[3:6]
            tangent_vec2 = contact.frame[6:9]

            # --- Discretize friction cone and generate basis wrenches ---
            # Add the pure normal force as a basis wrench
            force_normal = normal
            wrench_normal = np.concatenate([force_normal, np.cross(r, force_normal)])
            wrench_generators_for_G.append(wrench_normal)
            wrench_points_for_GWS.append(max_finger_force * wrench_normal)

            # Access geom frictions directly from the model
            # model.geom_friction is an (n_geom, 3) array
            friction_geom1 = self.env.unwrapped._base_env.physics.model.geom_friction[geom1, 0] # Sliding friction (first component)
            friction_geom2 = self.env.unwrapped._base_env.physics.model.geom_friction[geom2, 0]

            # Use the minimum of the two geoms' sliding friction coefficients as the effective friction.
            # This is a common heuristic for grasp quality metrics, implying the grasp is limited by the weaker friction.
            friction_coeff = min(friction_geom1, friction_geom2)

            # Add forces along the edges of the friction cone
            for i in range(num_directions):
                angle = i * (2 * np.pi / num_directions)
                
                tangential_component = np.cos(angle) * tangent_vec1 + np.sin(angle) * tangent_vec2
                force_dir = normal + friction_coeff * tangential_component
                
                force_dir_normalized = force_dir / np.linalg.norm(force_dir)
                
                wrench = np.concatenate([force_dir_normalized, np.cross(r, force_dir_normalized)])
                
                wrench_generators_for_G.append(wrench)
                wrench_points_for_GWS.append(max_finger_force * wrench)

        if len(wrench_generators_for_G) < 6:
            # return 0.0, 0.0, 0.0
            return np.array([0.0])

        G = np.array(wrench_generators_for_G).T
        _, S, _ = np.linalg.svd(G, full_matrices=False)
        
        min_singular_value = S.min() if len(S) > 0 else 0.0
        max_singular_value = S.max() if len(S) > 0 else 0.0
        # grasp_isotropy_inv_cond_num = min_singular_value / max_singular_value if max_singular_value > 0 else 0.0

        # try:
            # print("Consider making max_finger_force contact-specific if your hand has different force capabilities at different contact points."); exit()
        #     hull = ConvexHull(np.array(wrench_points_for_GWS))
            
        #     c = -np.array([1.0])
        #     A_ub = []
        #     b_ub = []

        #     for eq in hull.equations:
        #         A_i = eq[:6]
        #         b_i = -eq[6]

        #         if b_i < 0:
        #             continue

        #         norm_A_i = np.linalg.norm(A_i)
        #         if norm_A_i < 1e-9:
        #             continue

        #         A_ub.append([-1.0])
        #         b_ub.append(b_i / norm_A_i)

        #     if not A_ub:
        #         epsilon_metric = 0.0
        #     else:
        #         bounds = [(0, None)]
        #         res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')

        #         if res.success:
        #             epsilon_metric = res.x[0]
        #         else:
        #             epsilon_metric = 0.0
        #             print(f"Warning: Failed to calculate epsilon metric. Reason: {res.message}")

        # except Exception as e:
        #     epsilon_metric = 0.0
        #     print(f"Error calculating ConvexHull or epsilon metric: {e}")

        return np.array([min_singular_value]) # grasp_isotropy_inv_cond_num, epsilon_metric, min_singular_value

        # def compute_grasp_metric(self):
        #     contact_wrenches = []
        #     for contact in self.env.unwrapped._base_env.physics.data.contact:
        #         geom1 = contact.geom1
        #         geom2 = contact.geom2
        #         if geom1 in self.object_geom_ids and geom2 in self.myo_geom_ids:
        #             normal = contact.frame[:3]
        #         if geom1 in self.myo_geom_ids and geom2 in self.object_geom_ids:
        #             normal = -contact.frame[:3]
        #         else:
        #             continue
        #         pos = contact.pos.copy()
        #         force_mag = contact.solref[0]
        #         force = force_mag * normal
        #         r = pos - self.env.unwrapped._base_env.physics.data.xpos[self.object_body_id]
        #         torque = np.cross(r, force)
        #         wrench = np.concatenate([force, torque])
        #         contact_wrenches.append(wrench)
        #     if len(contact_wrenches) == 0:
        #         return 0.0, 0.0, 0.0
            
        #     G = np.stack(contact_wrenches, axis=1)
        #     _, S, _ = np.linalg.svd(G)
        #     grasp_isotropy = S.min() / S.max() if S.max() > 0 else 0.0
        #     # gws_volume = np.prod(S)
        #     # min_singular_value = S.min()
        #     return grasp_isotropy, gws_volume, min_singular_value

    def observation(self, obs):

        grasp_metric = self.compute_grasp_metric()

        new_obs = np.concatenate((obs,
                                  grasp_metric,
                                  self.env.unwrapped._base_env.physics.data.qvel[-6:]), 
                                  axis=0).astype(np.float32)
        
        return new_obs

class PGDMObsWrapperObjCvelGraspMinS(gym.ObservationWrapper):
    def __init__(self, env, domain):
        super().__init__(env)

        self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
        self.num_controlled_variables = 7

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                                shape=(self.num_pi_and_Q_observations + self.num_controlled_variables,),
                                                dtype=self.env.observation_space.dtype)

        # indices of observations that will be passed as input to the policy and the Q-function networks
        self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

        # indices of the controlled variables
        self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

        self.model = self.env.unwrapped._base_env.physics.model

        self.object_body_id = self.env.unwrapped._base_env.physics.model.name2id(domain + '/object', 'body')

        object_geom_name_to_id = {}
        myo_geom_name_to_id = {}
        object_name = domain + "/"
        for i in range(self.model.ngeom):
            geom_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_GEOM, i)
            body_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[i])
            if object_name in body_name:
                object_geom_name_to_id[geom_name] = i
            elif "table" in body_name or "FSWH/ulna" in body_name or "FSWH/radius" in body_name:
                pass
            else:
                myo_geom_name_to_id[geom_name] = i

        self.myo_geom_ids = set(myo_geom_name_to_id.values())
        self.object_geom_ids = set(object_geom_name_to_id.values())

    def compute_grasp_metric(self, num_directions=8, max_finger_force=1.0):
        """
        Computes grasp quality metrics based on the grasp matrix and Grasp Wrench Space.
        Fully addresses previous concerns, including proper friction cone representation
        and a correct calculation of the epsilon-metric using linear programming.

        Args:
            self: The object instance (e.g., your environment/robot handler).
            num_directions (int): Number of directions to discretize the friction cone.
                                More directions give a better approximation but are slower.
            max_finger_force (float): Maximum force that each finger can apply at a contact point.

        Returns:
            tuple: (grasp_isotropy_inv_cond_num, epsilon_metric, min_singular_value)
                - grasp_isotropy_inv_cond_num: Inverse condition number (0 to 1, higher is better).
                - epsilon_metric: Radius of the largest inscribed ball in the Grasp Wrench Space (GWS).
                                    A direct measure of grasp robustness against external wrenches.
                - min_singular_value: Smallest singular value of the grasp matrix G.
        """
        wrench_generators_for_G = []  # These will form the columns of G for SVD
        wrench_points_for_GWS = []    # These will be the vertices of the GWS for epsilon metric

        # Add the origin to the GWS vertices (the object can resist zero wrench with zero effort)
        wrench_points_for_GWS.append(np.zeros(6))

        for contact in self.env.unwrapped._base_env.physics.data.contact:
            geom1 = contact.geom1
            geom2 = contact.geom2

            is_myo_on_object = (geom1 in self.myo_geom_ids and geom2 in self.object_geom_ids)
            is_object_on_myo = (geom1 in self.object_geom_ids and geom2 in self.myo_geom_ids)

            if not (is_myo_on_object or is_object_on_myo):
                continue

            # Determine the contact normal and position
            normal = contact.frame[0:3]
            if is_object_on_myo: # Ensure normal points from object into hand
                normal = -normal
            
            pos = contact.pos.copy()
            
            # Calculate vector from object CoM to contact point
            r = pos - self.env.unwrapped._base_env.physics.data.xpos[self.object_body_id]

            # Get tangent vectors directly from contact.frame's second and third columns
            # These are already orthogonal to the normal and to each other
            tangent_vec1 = contact.frame[3:6]
            tangent_vec2 = contact.frame[6:9]

            # --- Discretize friction cone and generate basis wrenches ---
            # Add the pure normal force as a basis wrench
            force_normal = normal
            wrench_normal = np.concatenate([force_normal, np.cross(r, force_normal)])
            wrench_generators_for_G.append(wrench_normal)
            wrench_points_for_GWS.append(max_finger_force * wrench_normal)

            # Access geom frictions directly from the model
            # model.geom_friction is an (n_geom, 3) array
            friction_geom1 = self.env.unwrapped._base_env.physics.model.geom_friction[geom1, 0] # Sliding friction (first component)
            friction_geom2 = self.env.unwrapped._base_env.physics.model.geom_friction[geom2, 0]

            # Use the minimum of the two geoms' sliding friction coefficients as the effective friction.
            # This is a common heuristic for grasp quality metrics, implying the grasp is limited by the weaker friction.
            friction_coeff = min(friction_geom1, friction_geom2)

            # Add forces along the edges of the friction cone
            for i in range(num_directions):
                angle = i * (2 * np.pi / num_directions)
                
                tangential_component = np.cos(angle) * tangent_vec1 + np.sin(angle) * tangent_vec2
                force_dir = normal + friction_coeff * tangential_component
                
                force_dir_normalized = force_dir / np.linalg.norm(force_dir)
                
                wrench = np.concatenate([force_dir_normalized, np.cross(r, force_dir_normalized)])
                
                wrench_generators_for_G.append(wrench)
                wrench_points_for_GWS.append(max_finger_force * wrench)

        if len(wrench_generators_for_G) < 6:
            # return 0.0, 0.0, 0.0
            return np.array([0.0])

        G = np.array(wrench_generators_for_G).T
        _, S, _ = np.linalg.svd(G, full_matrices=False)
        
        min_singular_value = S.min() if len(S) > 0 else 0.0
        max_singular_value = S.max() if len(S) > 0 else 0.0
        # grasp_isotropy_inv_cond_num = min_singular_value / max_singular_value if max_singular_value > 0 else 0.0

        return np.array([min_singular_value]) # grasp_isotropy_inv_cond_num, epsilon_metric, min_singular_value

    def observation(self, obs):

        grasp_metric = self.compute_grasp_metric()

        new_obs = np.concatenate((obs,
                                  grasp_metric,
                                  self.env.unwrapped._base_env.physics.data.cvel[self.object_body_id]), 
                                  axis=0).astype(np.float32)
        
        return new_obs

class PGDMObsWrapperObjQvelGraspIsotropy(gym.ObservationWrapper):
    def __init__(self, env, domain):
        super().__init__(env)

        self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
        self.num_controlled_variables = 7

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                                shape=(self.num_pi_and_Q_observations + self.num_controlled_variables,),
                                                dtype=self.env.observation_space.dtype)

        # indices of observations that will be passed as input to the policy and the Q-function networks
        self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

        # indices of the controlled variables
        self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

        self.model = self.env.unwrapped._base_env.physics.model

        self.object_body_id = self.env.unwrapped._base_env.physics.model.name2id(domain + '/object', 'body')

        object_geom_name_to_id = {}
        myo_geom_name_to_id = {}
        object_name = domain + "/"
        for i in range(self.model.ngeom):
            geom_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_GEOM, i)
            body_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[i])
            if object_name in body_name:
                object_geom_name_to_id[geom_name] = i
            elif "table" in body_name or "FSWH/ulna" in body_name or "FSWH/radius" in body_name:
                pass
            else:
                myo_geom_name_to_id[geom_name] = i

        self.myo_geom_ids = set(myo_geom_name_to_id.values())
        self.object_geom_ids = set(object_geom_name_to_id.values())

    def compute_grasp_metric(self, num_directions=8, max_finger_force=1.0):
        """
        Computes grasp quality metrics based on the grasp matrix and Grasp Wrench Space.
        Fully addresses previous concerns, including proper friction cone representation
        and a correct calculation of the epsilon-metric using linear programming.

        Args:
            self: The object instance (e.g., your environment/robot handler).
            num_directions (int): Number of directions to discretize the friction cone.
                                More directions give a better approximation but are slower.
            max_finger_force (float): Maximum force that each finger can apply at a contact point.

        Returns:
            tuple: (grasp_isotropy_inv_cond_num, epsilon_metric, min_singular_value)
                - grasp_isotropy_inv_cond_num: Inverse condition number (0 to 1, higher is better).
                - epsilon_metric: Radius of the largest inscribed ball in the Grasp Wrench Space (GWS).
                                    A direct measure of grasp robustness against external wrenches.
                - min_singular_value: Smallest singular value of the grasp matrix G.
        """
        wrench_generators_for_G = []  # These will form the columns of G for SVD
        wrench_points_for_GWS = []    # These will be the vertices of the GWS for epsilon metric

        # Add the origin to the GWS vertices (the object can resist zero wrench with zero effort)
        wrench_points_for_GWS.append(np.zeros(6))

        for contact in self.env.unwrapped._base_env.physics.data.contact:
            geom1 = contact.geom1
            geom2 = contact.geom2

            is_myo_on_object = (geom1 in self.myo_geom_ids and geom2 in self.object_geom_ids)
            is_object_on_myo = (geom1 in self.object_geom_ids and geom2 in self.myo_geom_ids)

            if not (is_myo_on_object or is_object_on_myo):
                continue

            # Determine the contact normal and position
            normal = contact.frame[0:3]
            if is_object_on_myo: # Ensure normal points from object into hand
                normal = -normal
            
            pos = contact.pos.copy()
            
            # Calculate vector from object CoM to contact point
            r = pos - self.env.unwrapped._base_env.physics.data.xpos[self.object_body_id]

            # Get tangent vectors directly from contact.frame's second and third columns
            # These are already orthogonal to the normal and to each other
            tangent_vec1 = contact.frame[3:6]
            tangent_vec2 = contact.frame[6:9]

            # --- Discretize friction cone and generate basis wrenches ---
            # Add the pure normal force as a basis wrench
            force_normal = normal
            wrench_normal = np.concatenate([force_normal, np.cross(r, force_normal)])
            wrench_generators_for_G.append(wrench_normal)
            wrench_points_for_GWS.append(max_finger_force * wrench_normal)

            # Access geom frictions directly from the model
            # model.geom_friction is an (n_geom, 3) array
            friction_geom1 = self.env.unwrapped._base_env.physics.model.geom_friction[geom1, 0] # Sliding friction (first component)
            friction_geom2 = self.env.unwrapped._base_env.physics.model.geom_friction[geom2, 0]

            # Use the minimum of the two geoms' sliding friction coefficients as the effective friction.
            # This is a common heuristic for grasp quality metrics, implying the grasp is limited by the weaker friction.
            friction_coeff = min(friction_geom1, friction_geom2)

            # Add forces along the edges of the friction cone
            for i in range(num_directions):
                angle = i * (2 * np.pi / num_directions)
                
                tangential_component = np.cos(angle) * tangent_vec1 + np.sin(angle) * tangent_vec2
                force_dir = normal + friction_coeff * tangential_component
                
                force_dir_normalized = force_dir / np.linalg.norm(force_dir)
                
                wrench = np.concatenate([force_dir_normalized, np.cross(r, force_dir_normalized)])
                
                wrench_generators_for_G.append(wrench)
                wrench_points_for_GWS.append(max_finger_force * wrench)

        if len(wrench_generators_for_G) < 6:
            # return 0.0, 0.0, 0.0
            return np.array([0.0])

        G = np.array(wrench_generators_for_G).T
        _, S, _ = np.linalg.svd(G, full_matrices=False)
        
        min_singular_value = S.min() if len(S) > 0 else 0.0
        max_singular_value = S.max() if len(S) > 0 else 0.0
        grasp_isotropy_inv_cond_num = min_singular_value / max_singular_value if max_singular_value > 0 else 0.0

        return np.array([grasp_isotropy_inv_cond_num]) # grasp_isotropy_inv_cond_num, epsilon_metric, min_singular_value

    def observation(self, obs):

        grasp_metric = self.compute_grasp_metric()

        new_obs = np.concatenate((obs,
                                  grasp_metric,
                                  self.env.unwrapped._base_env.physics.data.qvel[-6:]), 
                                  axis=0).astype(np.float32)
        
        return new_obs

class PGDMObsWrapperObjQvelGraspVolume(gym.ObservationWrapper):
    def __init__(self, env, domain):
        super().__init__(env)

        self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
        self.num_controlled_variables = 7

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                                shape=(self.num_pi_and_Q_observations + self.num_controlled_variables,),
                                                dtype=self.env.observation_space.dtype)

        # indices of observations that will be passed as input to the policy and the Q-function networks
        self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

        # indices of the controlled variables
        self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

        self.model = self.env.unwrapped._base_env.physics.model

        self.object_body_id = self.env.unwrapped._base_env.physics.model.name2id(domain + '/object', 'body')

        object_geom_name_to_id = {}
        myo_geom_name_to_id = {}
        object_name = domain + "/"
        for i in range(self.model.ngeom):
            geom_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_GEOM, i)
            body_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[i])
            if object_name in body_name:
                object_geom_name_to_id[geom_name] = i
            elif "table" in body_name or "FSWH/ulna" in body_name or "FSWH/radius" in body_name:
                pass
            else:
                myo_geom_name_to_id[geom_name] = i

        self.myo_geom_ids = set(myo_geom_name_to_id.values())
        self.object_geom_ids = set(object_geom_name_to_id.values())

    def compute_grasp_metric(self, num_directions=8, max_finger_force=1.0):
        """
        Computes grasp quality metrics based on the grasp matrix and Grasp Wrench Space.
        Fully addresses previous concerns, including proper friction cone representation
        and a correct calculation of the epsilon-metric using linear programming.

        Args:
            self: The object instance (e.g., your environment/robot handler).
            num_directions (int): Number of directions to discretize the friction cone.
                                More directions give a better approximation but are slower.
            max_finger_force (float): Maximum force that each finger can apply at a contact point.

        Returns:
            tuple: (grasp_isotropy_inv_cond_num, epsilon_metric, min_singular_value)
                - grasp_isotropy_inv_cond_num: Inverse condition number (0 to 1, higher is better).
                - epsilon_metric: Radius of the largest inscribed ball in the Grasp Wrench Space (GWS).
                                    A direct measure of grasp robustness against external wrenches.
                - min_singular_value: Smallest singular value of the grasp matrix G.
        """
        wrench_generators_for_G = []  # These will form the columns of G for SVD
        wrench_points_for_GWS = []    # These will be the vertices of the GWS for epsilon metric

        # Add the origin to the GWS vertices (the object can resist zero wrench with zero effort)
        wrench_points_for_GWS.append(np.zeros(6))

        for contact in self.env.unwrapped._base_env.physics.data.contact:
            geom1 = contact.geom1
            geom2 = contact.geom2

            is_myo_on_object = (geom1 in self.myo_geom_ids and geom2 in self.object_geom_ids)
            is_object_on_myo = (geom1 in self.object_geom_ids and geom2 in self.myo_geom_ids)

            if not (is_myo_on_object or is_object_on_myo):
                continue

            # Determine the contact normal and position
            normal = contact.frame[0:3]
            if is_object_on_myo: # Ensure normal points from object into hand
                normal = -normal
            
            pos = contact.pos.copy()
            
            # Calculate vector from object CoM to contact point
            r = pos - self.env.unwrapped._base_env.physics.data.xpos[self.object_body_id]

            # Get tangent vectors directly from contact.frame's second and third columns
            # These are already orthogonal to the normal and to each other
            tangent_vec1 = contact.frame[3:6]
            tangent_vec2 = contact.frame[6:9]

            # --- Discretize friction cone and generate basis wrenches ---
            # Add the pure normal force as a basis wrench
            force_normal = normal
            wrench_normal = np.concatenate([force_normal, np.cross(r, force_normal)])
            wrench_generators_for_G.append(wrench_normal)
            wrench_points_for_GWS.append(max_finger_force * wrench_normal)

            # Access geom frictions directly from the model
            # model.geom_friction is an (n_geom, 3) array
            friction_geom1 = self.env.unwrapped._base_env.physics.model.geom_friction[geom1, 0] # Sliding friction (first component)
            friction_geom2 = self.env.unwrapped._base_env.physics.model.geom_friction[geom2, 0]

            # Use the minimum of the two geoms' sliding friction coefficients as the effective friction.
            # This is a common heuristic for grasp quality metrics, implying the grasp is limited by the weaker friction.
            friction_coeff = min(friction_geom1, friction_geom2)

            # Add forces along the edges of the friction cone
            for i in range(num_directions):
                angle = i * (2 * np.pi / num_directions)
                
                tangential_component = np.cos(angle) * tangent_vec1 + np.sin(angle) * tangent_vec2
                force_dir = normal + friction_coeff * tangential_component
                
                force_dir_normalized = force_dir / np.linalg.norm(force_dir)
                
                wrench = np.concatenate([force_dir_normalized, np.cross(r, force_dir_normalized)])
                
                wrench_generators_for_G.append(wrench)
                wrench_points_for_GWS.append(max_finger_force * wrench)

        if len(wrench_generators_for_G) < 6:
            # return 0.0, 0.0, 0.0
            return np.array([0.0])

        G = np.array(wrench_generators_for_G).T
        _, S, _ = np.linalg.svd(G, full_matrices=False)
        
        ellipsoid_volume = np.prod(S) if len(S) == G.shape[0] else 0.0

        return np.array([ellipsoid_volume]) # grasp_isotropy_inv_cond_num, epsilon_metric, min_singular_value

    def observation(self, obs):

        grasp_metric = self.compute_grasp_metric()

        new_obs = np.concatenate((obs,
                                  grasp_metric,
                                  self.env.unwrapped._base_env.physics.data.qvel[-6:]), 
                                  axis=0).astype(np.float32)
        
        return new_obs

class PGDMObsWrapperObjCvelGraspVolume(gym.ObservationWrapper):
    def __init__(self, env, domain):
        super().__init__(env)

        self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
        self.num_controlled_variables = 7

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                                shape=(self.num_pi_and_Q_observations + self.num_controlled_variables,),
                                                dtype=self.env.observation_space.dtype)

        # indices of observations that will be passed as input to the policy and the Q-function networks
        self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

        # indices of the controlled variables
        self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

        self.model = self.env.unwrapped._base_env.physics.model

        self.object_body_id = self.env.unwrapped._base_env.physics.model.name2id(domain + '/object', 'body')

        object_geom_name_to_id = {}
        myo_geom_name_to_id = {}
        object_name = domain + "/"
        for i in range(self.model.ngeom):
            geom_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_GEOM, i)
            body_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[i])
            if object_name in body_name:
                object_geom_name_to_id[geom_name] = i
            elif "table" in body_name or "FSWH/ulna" in body_name or "FSWH/radius" in body_name:
                pass
            else:
                myo_geom_name_to_id[geom_name] = i

        self.myo_geom_ids = set(myo_geom_name_to_id.values())
        self.object_geom_ids = set(object_geom_name_to_id.values())

    def compute_grasp_metric(self, num_directions=8, max_finger_force=1.0):
        """
        Computes grasp quality metrics based on the grasp matrix and Grasp Wrench Space.
        Fully addresses previous concerns, including proper friction cone representation
        and a correct calculation of the epsilon-metric using linear programming.

        Args:
            self: The object instance (e.g., your environment/robot handler).
            num_directions (int): Number of directions to discretize the friction cone.
                                More directions give a better approximation but are slower.
            max_finger_force (float): Maximum force that each finger can apply at a contact point.

        Returns:
            tuple: (grasp_isotropy_inv_cond_num, epsilon_metric, min_singular_value)
                - grasp_isotropy_inv_cond_num: Inverse condition number (0 to 1, higher is better).
                - epsilon_metric: Radius of the largest inscribed ball in the Grasp Wrench Space (GWS).
                                    A direct measure of grasp robustness against external wrenches.
                - min_singular_value: Smallest singular value of the grasp matrix G.
        """
        wrench_generators_for_G = []  # These will form the columns of G for SVD
        wrench_points_for_GWS = []    # These will be the vertices of the GWS for epsilon metric

        # Add the origin to the GWS vertices (the object can resist zero wrench with zero effort)
        wrench_points_for_GWS.append(np.zeros(6))

        for contact in self.env.unwrapped._base_env.physics.data.contact:
            geom1 = contact.geom1
            geom2 = contact.geom2

            is_myo_on_object = (geom1 in self.myo_geom_ids and geom2 in self.object_geom_ids)
            is_object_on_myo = (geom1 in self.object_geom_ids and geom2 in self.myo_geom_ids)

            if not (is_myo_on_object or is_object_on_myo):
                continue

            # Determine the contact normal and position
            normal = contact.frame[0:3]
            if is_object_on_myo: # Ensure normal points from object into hand
                normal = -normal
            
            pos = contact.pos.copy()
            
            # Calculate vector from object CoM to contact point
            r = pos - self.env.unwrapped._base_env.physics.data.xpos[self.object_body_id]

            # Get tangent vectors directly from contact.frame's second and third columns
            # These are already orthogonal to the normal and to each other
            tangent_vec1 = contact.frame[3:6]
            tangent_vec2 = contact.frame[6:9]

            # --- Discretize friction cone and generate basis wrenches ---
            # Add the pure normal force as a basis wrench
            force_normal = normal
            wrench_normal = np.concatenate([force_normal, np.cross(r, force_normal)])
            wrench_generators_for_G.append(wrench_normal)
            wrench_points_for_GWS.append(max_finger_force * wrench_normal)

            # Access geom frictions directly from the model
            # model.geom_friction is an (n_geom, 3) array
            friction_geom1 = self.env.unwrapped._base_env.physics.model.geom_friction[geom1, 0] # Sliding friction (first component)
            friction_geom2 = self.env.unwrapped._base_env.physics.model.geom_friction[geom2, 0]

            # Use the minimum of the two geoms' sliding friction coefficients as the effective friction.
            # This is a common heuristic for grasp quality metrics, implying the grasp is limited by the weaker friction.
            friction_coeff = min(friction_geom1, friction_geom2)

            # Add forces along the edges of the friction cone
            for i in range(num_directions):
                angle = i * (2 * np.pi / num_directions)
                
                tangential_component = np.cos(angle) * tangent_vec1 + np.sin(angle) * tangent_vec2
                force_dir = normal + friction_coeff * tangential_component
                
                force_dir_normalized = force_dir / np.linalg.norm(force_dir)
                
                wrench = np.concatenate([force_dir_normalized, np.cross(r, force_dir_normalized)])
                
                wrench_generators_for_G.append(wrench)
                wrench_points_for_GWS.append(max_finger_force * wrench)

        if len(wrench_generators_for_G) < 6:
            # return 0.0, 0.0, 0.0
            return np.array([0.0])

        G = np.array(wrench_generators_for_G).T
        _, S, _ = np.linalg.svd(G, full_matrices=False)
        
        ellipsoid_volume = np.prod(S) if len(S) == G.shape[0] else 0.0

        return np.array([ellipsoid_volume]) # grasp_isotropy_inv_cond_num, epsilon_metric, min_singular_value
    
    def observation(self, obs):

        grasp_metric = self.compute_grasp_metric()

        new_obs = np.concatenate((obs,
                                  grasp_metric,
                                  self.env.unwrapped._base_env.physics.data.cvel[self.object_body_id]), 
                                  axis=0).astype(np.float32)
        
        return new_obs

class PGDMObsWrapperObjQvelGraspSVs(gym.ObservationWrapper):
    def __init__(self, env, domain):
        super().__init__(env)

        self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
        self.num_controlled_variables = 12

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                                shape=(self.num_pi_and_Q_observations + self.num_controlled_variables,),
                                                dtype=self.env.observation_space.dtype)

        # indices of observations that will be passed as input to the policy and the Q-function networks
        self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

        # indices of the controlled variables
        self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

        self.model = self.env.unwrapped._base_env.physics.model

        self.object_body_id = self.env.unwrapped._base_env.physics.model.name2id(domain + '/object', 'body')

        object_geom_name_to_id = {}
        myo_geom_name_to_id = {}
        object_name = domain + "/"
        for i in range(self.model.ngeom):
            geom_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_GEOM, i)
            body_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[i])
            if object_name in body_name:
                object_geom_name_to_id[geom_name] = i
            elif "table" in body_name or "FSWH/ulna" in body_name or "FSWH/radius" in body_name:
                pass
            else:
                myo_geom_name_to_id[geom_name] = i

        self.myo_geom_ids = set(myo_geom_name_to_id.values())
        self.object_geom_ids = set(object_geom_name_to_id.values())

    def compute_grasp_metric(self, num_directions=8, max_finger_force=1.0):
        """
        Computes grasp quality metrics based on the grasp matrix and Grasp Wrench Space.
        Fully addresses previous concerns, including proper friction cone representation
        and a correct calculation of the epsilon-metric using linear programming.

        Args:
            self: The object instance (e.g., your environment/robot handler).
            num_directions (int): Number of directions to discretize the friction cone.
                                More directions give a better approximation but are slower.
            max_finger_force (float): Maximum force that each finger can apply at a contact point.

        Returns:
            tuple: (grasp_isotropy_inv_cond_num, epsilon_metric, min_singular_value)
                - grasp_isotropy_inv_cond_num: Inverse condition number (0 to 1, higher is better).
                - epsilon_metric: Radius of the largest inscribed ball in the Grasp Wrench Space (GWS).
                                    A direct measure of grasp robustness against external wrenches.
                - min_singular_value: Smallest singular value of the grasp matrix G.
        """
        wrench_generators_for_G = []  # These will form the columns of G for SVD
        wrench_points_for_GWS = []    # These will be the vertices of the GWS for epsilon metric

        # Add the origin to the GWS vertices (the object can resist zero wrench with zero effort)
        wrench_points_for_GWS.append(np.zeros(6))

        for contact in self.env.unwrapped._base_env.physics.data.contact:
            geom1 = contact.geom1
            geom2 = contact.geom2

            is_myo_on_object = (geom1 in self.myo_geom_ids and geom2 in self.object_geom_ids)
            is_object_on_myo = (geom1 in self.object_geom_ids and geom2 in self.myo_geom_ids)

            if not (is_myo_on_object or is_object_on_myo):
                continue

            # Determine the contact normal and position
            normal = contact.frame[0:3]
            if is_object_on_myo: # Ensure normal points from object into hand
                normal = -normal
            
            pos = contact.pos.copy()
            
            # Calculate vector from object CoM to contact point
            r = pos - self.env.unwrapped._base_env.physics.data.xpos[self.object_body_id]

            # Get tangent vectors directly from contact.frame's second and third columns
            # These are already orthogonal to the normal and to each other
            tangent_vec1 = contact.frame[3:6]
            tangent_vec2 = contact.frame[6:9]

            # --- Discretize friction cone and generate basis wrenches ---
            # Add the pure normal force as a basis wrench
            force_normal = normal
            wrench_normal = np.concatenate([force_normal, np.cross(r, force_normal)])
            wrench_generators_for_G.append(wrench_normal)
            wrench_points_for_GWS.append(max_finger_force * wrench_normal)

            # Access geom frictions directly from the model
            # model.geom_friction is an (n_geom, 3) array
            friction_geom1 = self.env.unwrapped._base_env.physics.model.geom_friction[geom1, 0] # Sliding friction (first component)
            friction_geom2 = self.env.unwrapped._base_env.physics.model.geom_friction[geom2, 0]

            # Use the minimum of the two geoms' sliding friction coefficients as the effective friction.
            # This is a common heuristic for grasp quality metrics, implying the grasp is limited by the weaker friction.
            friction_coeff = min(friction_geom1, friction_geom2)

            # Add forces along the edges of the friction cone
            for i in range(num_directions):
                angle = i * (2 * np.pi / num_directions)
                
                tangential_component = np.cos(angle) * tangent_vec1 + np.sin(angle) * tangent_vec2
                force_dir = normal + friction_coeff * tangential_component
                
                force_dir_normalized = force_dir / np.linalg.norm(force_dir)
                
                wrench = np.concatenate([force_dir_normalized, np.cross(r, force_dir_normalized)])
                
                wrench_generators_for_G.append(wrench)
                wrench_points_for_GWS.append(max_finger_force * wrench)

        G = np.array(wrench_generators_for_G).T

        if G is None or G.size == 0:
            return np.zeros(6)
        else:
            _, S, _ = np.linalg.svd(G, full_matrices=False)

            # Always return 6 values
            padded_S = np.zeros(6)
            padded_S[:len(S)] = S

            return padded_S
    
    def observation(self, obs):

        grasp_singular_values = self.compute_grasp_metric()

        new_obs = np.concatenate((obs,
                                  self.env.unwrapped._base_env.physics.data.qvel[-6:], 
                                  grasp_singular_values),
                                  axis=0).astype(np.float32)
        
        return new_obs

class PGDMObsWrapperObjGraspSVsQvel(gym.ObservationWrapper):
    def __init__(self, env, domain):
        super().__init__(env)

        self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
        self.num_controlled_variables = 12

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                                shape=(self.num_pi_and_Q_observations + self.num_controlled_variables,),
                                                dtype=self.env.observation_space.dtype)

        # indices of observations that will be passed as input to the policy and the Q-function networks
        self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

        # indices of the controlled variables
        self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

        self.model = self.env.unwrapped._base_env.physics.model

        self.object_body_id = self.env.unwrapped._base_env.physics.model.name2id(domain + '/object', 'body')

        object_geom_name_to_id = {}
        myo_geom_name_to_id = {}
        object_name = domain + "/"
        for i in range(self.model.ngeom):
            geom_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_GEOM, i)
            body_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[i])
            if object_name in body_name:
                object_geom_name_to_id[geom_name] = i
            elif "table" in body_name or "FSWH/ulna" in body_name or "FSWH/radius" in body_name:
                pass
            else:
                myo_geom_name_to_id[geom_name] = i

        self.myo_geom_ids = set(myo_geom_name_to_id.values())
        self.object_geom_ids = set(object_geom_name_to_id.values())

    def compute_grasp_metric(self, num_directions=8, max_finger_force=1.0):
        """
        Computes grasp quality metrics based on the grasp matrix and Grasp Wrench Space.
        Fully addresses previous concerns, including proper friction cone representation
        and a correct calculation of the epsilon-metric using linear programming.

        Args:
            self: The object instance (e.g., your environment/robot handler).
            num_directions (int): Number of directions to discretize the friction cone.
                                More directions give a better approximation but are slower.
            max_finger_force (float): Maximum force that each finger can apply at a contact point.

        Returns:
            tuple: (grasp_isotropy_inv_cond_num, epsilon_metric, min_singular_value)
                - grasp_isotropy_inv_cond_num: Inverse condition number (0 to 1, higher is better).
                - epsilon_metric: Radius of the largest inscribed ball in the Grasp Wrench Space (GWS).
                                    A direct measure of grasp robustness against external wrenches.
                - min_singular_value: Smallest singular value of the grasp matrix G.
        """
        wrench_generators_for_G = []  # These will form the columns of G for SVD
        wrench_points_for_GWS = []    # These will be the vertices of the GWS for epsilon metric

        # Add the origin to the GWS vertices (the object can resist zero wrench with zero effort)
        wrench_points_for_GWS.append(np.zeros(6))

        for contact in self.env.unwrapped._base_env.physics.data.contact:
            geom1 = contact.geom1
            geom2 = contact.geom2

            is_myo_on_object = (geom1 in self.myo_geom_ids and geom2 in self.object_geom_ids)
            is_object_on_myo = (geom1 in self.object_geom_ids and geom2 in self.myo_geom_ids)

            if not (is_myo_on_object or is_object_on_myo):
                continue

            # Determine the contact normal and position
            normal = contact.frame[0:3]
            if is_object_on_myo: # Ensure normal points from object into hand
                normal = -normal
            
            pos = contact.pos.copy()
            
            # Calculate vector from object CoM to contact point
            r = pos - self.env.unwrapped._base_env.physics.data.xpos[self.object_body_id]

            # Get tangent vectors directly from contact.frame's second and third columns
            # These are already orthogonal to the normal and to each other
            tangent_vec1 = contact.frame[3:6]
            tangent_vec2 = contact.frame[6:9]

            # --- Discretize friction cone and generate basis wrenches ---
            # Add the pure normal force as a basis wrench
            force_normal = normal
            wrench_normal = np.concatenate([force_normal, np.cross(r, force_normal)])
            wrench_generators_for_G.append(wrench_normal)
            wrench_points_for_GWS.append(max_finger_force * wrench_normal)

            # Access geom frictions directly from the model
            # model.geom_friction is an (n_geom, 3) array
            friction_geom1 = self.env.unwrapped._base_env.physics.model.geom_friction[geom1, 0] # Sliding friction (first component)
            friction_geom2 = self.env.unwrapped._base_env.physics.model.geom_friction[geom2, 0]

            # Use the minimum of the two geoms' sliding friction coefficients as the effective friction.
            # This is a common heuristic for grasp quality metrics, implying the grasp is limited by the weaker friction.
            friction_coeff = min(friction_geom1, friction_geom2)

            # Add forces along the edges of the friction cone
            for i in range(num_directions):
                angle = i * (2 * np.pi / num_directions)
                
                tangential_component = np.cos(angle) * tangent_vec1 + np.sin(angle) * tangent_vec2
                force_dir = normal + friction_coeff * tangential_component
                
                force_dir_normalized = force_dir / np.linalg.norm(force_dir)
                
                wrench = np.concatenate([force_dir_normalized, np.cross(r, force_dir_normalized)])
                
                wrench_generators_for_G.append(wrench)
                wrench_points_for_GWS.append(max_finger_force * wrench)

        G = np.array(wrench_generators_for_G).T

        if G is None or G.size == 0:
            return np.zeros(6)
        else:
            _, S, _ = np.linalg.svd(G, full_matrices=False)

            # Always return 6 values
            padded_S = np.zeros(6)
            padded_S[:len(S)] = S

            return padded_S
    
    def observation(self, obs):

        grasp_singular_values = self.compute_grasp_metric()

        new_obs = np.concatenate((obs,
                                  grasp_singular_values,
                                  self.env.unwrapped._base_env.physics.data.qvel[-6:]), 
                                  axis=0).astype(np.float32)
        
        return new_obs

class PGDMObsWrapperObjGraspSVsCvel(gym.ObservationWrapper):
    def __init__(self, env, domain):
        super().__init__(env)

        self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
        self.num_controlled_variables = 12

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                                shape=(self.num_pi_and_Q_observations + self.num_controlled_variables,),
                                                dtype=self.env.observation_space.dtype)

        # indices of observations that will be passed as input to the policy and the Q-function networks
        self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

        # indices of the controlled variables
        self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

        self.model = self.env.unwrapped._base_env.physics.model

        self.object_body_id = self.env.unwrapped._base_env.physics.model.name2id(domain + '/object', 'body')

        object_geom_name_to_id = {}
        myo_geom_name_to_id = {}
        object_name = domain + "/"
        for i in range(self.model.ngeom):
            geom_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_GEOM, i)
            body_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[i])
            if object_name in body_name:
                object_geom_name_to_id[geom_name] = i
            elif "table" in body_name or "FSWH/ulna" in body_name or "FSWH/radius" in body_name:
                pass
            else:
                myo_geom_name_to_id[geom_name] = i

        self.myo_geom_ids = set(myo_geom_name_to_id.values())
        self.object_geom_ids = set(object_geom_name_to_id.values())

    def compute_grasp_metric(self, num_directions=8, max_finger_force=1.0):
        """
        Computes grasp quality metrics based on the grasp matrix and Grasp Wrench Space.
        Fully addresses previous concerns, including proper friction cone representation
        and a correct calculation of the epsilon-metric using linear programming.

        Args:
            self: The object instance (e.g., your environment/robot handler).
            num_directions (int): Number of directions to discretize the friction cone.
                                More directions give a better approximation but are slower.
            max_finger_force (float): Maximum force that each finger can apply at a contact point.

        Returns:
            tuple: (grasp_isotropy_inv_cond_num, epsilon_metric, min_singular_value)
                - grasp_isotropy_inv_cond_num: Inverse condition number (0 to 1, higher is better).
                - epsilon_metric: Radius of the largest inscribed ball in the Grasp Wrench Space (GWS).
                                    A direct measure of grasp robustness against external wrenches.
                - min_singular_value: Smallest singular value of the grasp matrix G.
        """
        wrench_generators_for_G = []  # These will form the columns of G for SVD
        wrench_points_for_GWS = []    # These will be the vertices of the GWS for epsilon metric

        # Add the origin to the GWS vertices (the object can resist zero wrench with zero effort)
        wrench_points_for_GWS.append(np.zeros(6))

        for contact in self.env.unwrapped._base_env.physics.data.contact:
            geom1 = contact.geom1
            geom2 = contact.geom2

            is_myo_on_object = (geom1 in self.myo_geom_ids and geom2 in self.object_geom_ids)
            is_object_on_myo = (geom1 in self.object_geom_ids and geom2 in self.myo_geom_ids)

            if not (is_myo_on_object or is_object_on_myo):
                continue

            # Determine the contact normal and position
            normal = contact.frame[0:3]
            if is_object_on_myo: # Ensure normal points from object into hand
                normal = -normal
            
            pos = contact.pos.copy()
            
            # Calculate vector from object CoM to contact point
            r = pos - self.env.unwrapped._base_env.physics.data.xpos[self.object_body_id]

            # Get tangent vectors directly from contact.frame's second and third columns
            # These are already orthogonal to the normal and to each other
            tangent_vec1 = contact.frame[3:6]
            tangent_vec2 = contact.frame[6:9]

            # --- Discretize friction cone and generate basis wrenches ---
            # Add the pure normal force as a basis wrench
            force_normal = normal
            wrench_normal = np.concatenate([force_normal, np.cross(r, force_normal)])
            wrench_generators_for_G.append(wrench_normal)
            wrench_points_for_GWS.append(max_finger_force * wrench_normal)

            # Access geom frictions directly from the model
            # model.geom_friction is an (n_geom, 3) array
            friction_geom1 = self.env.unwrapped._base_env.physics.model.geom_friction[geom1, 0] # Sliding friction (first component)
            friction_geom2 = self.env.unwrapped._base_env.physics.model.geom_friction[geom2, 0]

            # Use the minimum of the two geoms' sliding friction coefficients as the effective friction.
            # This is a common heuristic for grasp quality metrics, implying the grasp is limited by the weaker friction.
            friction_coeff = min(friction_geom1, friction_geom2)

            # Add forces along the edges of the friction cone
            for i in range(num_directions):
                angle = i * (2 * np.pi / num_directions)
                
                tangential_component = np.cos(angle) * tangent_vec1 + np.sin(angle) * tangent_vec2
                force_dir = normal + friction_coeff * tangential_component
                
                force_dir_normalized = force_dir / np.linalg.norm(force_dir)
                
                wrench = np.concatenate([force_dir_normalized, np.cross(r, force_dir_normalized)])
                
                wrench_generators_for_G.append(wrench)
                wrench_points_for_GWS.append(max_finger_force * wrench)

        G = np.array(wrench_generators_for_G).T

        if G is None or G.size == 0:
            return np.zeros(6)
        else:
            _, S, _ = np.linalg.svd(G, full_matrices=False)

            # Always return 6 values
            padded_S = np.zeros(6)
            padded_S[:len(S)] = S

            return padded_S
    
    def observation(self, obs):

        grasp_singular_values = self.compute_grasp_metric()

        new_obs = np.concatenate((obs,
                                  grasp_singular_values,
                                  self.env.unwrapped._base_env.physics.data.cvel[self.object_body_id]), 
                                  axis=0).astype(np.float32)
        
        return new_obs

class PGDMObsWrapperObjQvelSlippage(gym.ObservationWrapper):
    def __init__(self, env, domain):
        super().__init__(env)

        self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
        self.num_controlled_variables = 7

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                                shape=(self.num_pi_and_Q_observations + self.num_controlled_variables,),
                                                dtype=self.env.observation_space.dtype)

        # indices of observations that will be passed as input to the policy and the Q-function networks
        self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

        # indices of the controlled variables
        self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

        self.model = self.env.unwrapped._base_env.physics.model

        self.object_body_id = self.env.unwrapped._base_env.physics.model.name2id(domain + '/object', 'body')

        object_geom_name_to_id = {}
        myo_geom_name_to_id = {}
        object_name = domain + "/"
        for i in range(self.model.ngeom):
            geom_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_GEOM, i)
            body_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[i])
            if object_name in body_name:
                object_geom_name_to_id[geom_name] = i
            elif "table" in body_name or "FSWH/ulna" in body_name or "FSWH/radius" in body_name:
                pass
            else:
                myo_geom_name_to_id[geom_name] = i

        self.myo_geom_ids = set(myo_geom_name_to_id.values())
        self.object_geom_ids = set(object_geom_name_to_id.values())

    def get_slipping_margins(self):
        margins = 0.
        self.env.unwrapped._base_env.physics.forward()
        for i_con, contact in enumerate(self.env.unwrapped._base_env.physics.data.contact):
            geom1 = contact.geom1
            geom2 = contact.geom2

            is_myo_on_object = (geom1 in self.myo_geom_ids and geom2 in self.object_geom_ids)
            is_object_on_myo = (geom1 in self.object_geom_ids and geom2 in self.myo_geom_ids)

            if not (is_myo_on_object or is_object_on_myo):
                continue

            # https://roboti.us/book/programming.html
            contact_force = np.zeros((6,1))
            mujoco.mj_contactForce(self.model.ptr, self.env.unwrapped._base_env.physics.data.ptr, i_con, contact_force)

            # Extract components in the contact frame
            normal_force_vector = contact_force[0,0] # The x-component is the normal force
            tangential_force_vector = contact_force[1:3,0] # The y and z components are the tangential forces

            # Calculate magnitudes
            normal_force_magnitude = abs(normal_force_vector) # Use absolute value as normal force can be positive or negative depending on the direction of geom[0] to geom[1]
            tangential_force_magnitude = np.linalg.norm(tangential_force_vector)

            # Access geom frictions directly from the model
            # model.geom_friction is an (n_geom, 3) array
            friction_geom1 = self.env.unwrapped._base_env.physics.model.geom_friction[geom1, 0] # Sliding friction (first component)
            friction_geom2 = self.env.unwrapped._base_env.physics.model.geom_friction[geom2, 0]

            # Use the minimum of the two geoms' sliding friction coefficients as the effective friction.
            # This is a common heuristic for grasp quality metrics, implying the grasp is limited by the weaker friction.
            friction_coeff = min(friction_geom1, friction_geom2)

            margin = friction_coeff * normal_force_magnitude - tangential_force_magnitude

            margins += margin
        
        return np.array([margins])

    def observation(self, obs):

        slipping_margins = self.get_slipping_margins()

        new_obs = np.concatenate((obs,
                                  self.env.unwrapped._base_env.physics.data.qvel[-6:], 
                                  slipping_margins),
                                  axis=0).astype(np.float32)
        
        return new_obs

class PGDMObsWrapperObjCvelSlippage(gym.ObservationWrapper):
    def __init__(self, env, domain):
        super().__init__(env)

        self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
        self.num_controlled_variables = 7

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                                shape=(self.num_pi_and_Q_observations + self.num_controlled_variables,),
                                                dtype=self.env.observation_space.dtype)

        # indices of observations that will be passed as input to the policy and the Q-function networks
        self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

        # indices of the controlled variables
        self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

        self.model = self.env.unwrapped._base_env.physics.model

        self.object_body_id = self.env.unwrapped._base_env.physics.model.name2id(domain + '/object', 'body')

        object_geom_name_to_id = {}
        myo_geom_name_to_id = {}
        object_name = domain + "/"
        for i in range(self.model.ngeom):
            geom_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_GEOM, i)
            body_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[i])
            if object_name in body_name:
                object_geom_name_to_id[geom_name] = i
            elif "table" in body_name or "FSWH/ulna" in body_name or "FSWH/radius" in body_name:
                pass
            else:
                myo_geom_name_to_id[geom_name] = i

        self.myo_geom_ids = set(myo_geom_name_to_id.values())
        self.object_geom_ids = set(object_geom_name_to_id.values())

    def get_slipping_margins(self):
        margins = 0.
        self.env.unwrapped._base_env.physics.forward()
        for i_con, contact in enumerate(self.env.unwrapped._base_env.physics.data.contact):
            geom1 = contact.geom1
            geom2 = contact.geom2

            is_myo_on_object = (geom1 in self.myo_geom_ids and geom2 in self.object_geom_ids)
            is_object_on_myo = (geom1 in self.object_geom_ids and geom2 in self.myo_geom_ids)

            if not (is_myo_on_object or is_object_on_myo):
                continue

            # https://roboti.us/book/programming.html
            contact_force = np.zeros((6,1))
            mujoco.mj_contactForce(self.model.ptr, self.env.unwrapped._base_env.physics.data.ptr, i_con, contact_force)

            # Extract components in the contact frame
            normal_force_vector = contact_force[0,0] # The x-component is the normal force
            tangential_force_vector = contact_force[1:3,0] # The y and z components are the tangential forces

            # Calculate magnitudes
            normal_force_magnitude = abs(normal_force_vector) # Use absolute value as normal force can be positive or negative depending on the direction of geom[0] to geom[1]
            tangential_force_magnitude = np.linalg.norm(tangential_force_vector)

            # Access geom frictions directly from the model
            # model.geom_friction is an (n_geom, 3) array
            friction_geom1 = self.env.unwrapped._base_env.physics.model.geom_friction[geom1, 0] # Sliding friction (first component)
            friction_geom2 = self.env.unwrapped._base_env.physics.model.geom_friction[geom2, 0]

            # Use the minimum of the two geoms' sliding friction coefficients as the effective friction.
            # This is a common heuristic for grasp quality metrics, implying the grasp is limited by the weaker friction.
            friction_coeff = min(friction_geom1, friction_geom2)

            margin = friction_coeff * normal_force_magnitude - tangential_force_magnitude

            margins += margin
        
        return np.array([margins])
    
    def observation(self, obs):

        slipping_margins = self.get_slipping_margins()

        new_obs = np.concatenate((obs,
                                  self.env.unwrapped._base_env.physics.data.cvel[self.object_body_id], 
                                  slipping_margins),
                                  axis=0).astype(np.float32)
        
        return new_obs

class PGDMObsWrapperObjCvelGraspSVs(gym.ObservationWrapper):
    def __init__(self, env, domain):
        super().__init__(env)

        self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
        self.num_controlled_variables = 12

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                                shape=(self.num_pi_and_Q_observations + self.num_controlled_variables,),
                                                dtype=self.env.observation_space.dtype)

        # indices of observations that will be passed as input to the policy and the Q-function networks
        self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

        # indices of the controlled variables
        self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

        self.model = self.env.unwrapped._base_env.physics.model

        self.object_body_id = self.env.unwrapped._base_env.physics.model.name2id(domain + '/object', 'body')

        object_geom_name_to_id = {}
        myo_geom_name_to_id = {}
        object_name = domain + "/"
        for i in range(self.model.ngeom):
            geom_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_GEOM, i)
            body_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[i])
            if object_name in body_name:
                object_geom_name_to_id[geom_name] = i
            elif "table" in body_name or "FSWH/ulna" in body_name or "FSWH/radius" in body_name:
                pass
            else:
                myo_geom_name_to_id[geom_name] = i

        self.myo_geom_ids = set(myo_geom_name_to_id.values())
        self.object_geom_ids = set(object_geom_name_to_id.values())

    def compute_grasp_metric(self, num_directions=8, max_finger_force=1.0):
        """
        Computes grasp quality metrics based on the grasp matrix and Grasp Wrench Space.
        Fully addresses previous concerns, including proper friction cone representation
        and a correct calculation of the epsilon-metric using linear programming.

        Args:
            self: The object instance (e.g., your environment/robot handler).
            num_directions (int): Number of directions to discretize the friction cone.
                                More directions give a better approximation but are slower.
            max_finger_force (float): Maximum force that each finger can apply at a contact point.

        Returns:
            tuple: (grasp_isotropy_inv_cond_num, epsilon_metric, min_singular_value)
                - grasp_isotropy_inv_cond_num: Inverse condition number (0 to 1, higher is better).
                - epsilon_metric: Radius of the largest inscribed ball in the Grasp Wrench Space (GWS).
                                    A direct measure of grasp robustness against external wrenches.
                - min_singular_value: Smallest singular value of the grasp matrix G.
        """
        wrench_generators_for_G = []  # These will form the columns of G for SVD
        wrench_points_for_GWS = []    # These will be the vertices of the GWS for epsilon metric

        # Add the origin to the GWS vertices (the object can resist zero wrench with zero effort)
        wrench_points_for_GWS.append(np.zeros(6))

        for contact in self.env.unwrapped._base_env.physics.data.contact:
            geom1 = contact.geom1
            geom2 = contact.geom2

            is_myo_on_object = (geom1 in self.myo_geom_ids and geom2 in self.object_geom_ids)
            is_object_on_myo = (geom1 in self.object_geom_ids and geom2 in self.myo_geom_ids)

            if not (is_myo_on_object or is_object_on_myo):
                continue

            # Determine the contact normal and position
            normal = contact.frame[0:3]
            if is_object_on_myo: # Ensure normal points from object into hand
                normal = -normal
            
            pos = contact.pos.copy()
            
            # Calculate vector from object CoM to contact point
            r = pos - self.env.unwrapped._base_env.physics.data.xpos[self.object_body_id]

            # Get tangent vectors directly from contact.frame's second and third columns
            # These are already orthogonal to the normal and to each other
            tangent_vec1 = contact.frame[3:6]
            tangent_vec2 = contact.frame[6:9]

            # --- Discretize friction cone and generate basis wrenches ---
            # Add the pure normal force as a basis wrench
            force_normal = normal
            wrench_normal = np.concatenate([force_normal, np.cross(r, force_normal)])
            wrench_generators_for_G.append(wrench_normal)
            wrench_points_for_GWS.append(max_finger_force * wrench_normal)

            # Access geom frictions directly from the model
            # model.geom_friction is an (n_geom, 3) array
            friction_geom1 = self.env.unwrapped._base_env.physics.model.geom_friction[geom1, 0] # Sliding friction (first component)
            friction_geom2 = self.env.unwrapped._base_env.physics.model.geom_friction[geom2, 0]

            # Use the minimum of the two geoms' sliding friction coefficients as the effective friction.
            # This is a common heuristic for grasp quality metrics, implying the grasp is limited by the weaker friction.
            friction_coeff = min(friction_geom1, friction_geom2)

            # Add forces along the edges of the friction cone
            for i in range(num_directions):
                angle = i * (2 * np.pi / num_directions)
                
                tangential_component = np.cos(angle) * tangent_vec1 + np.sin(angle) * tangent_vec2
                force_dir = normal + friction_coeff * tangential_component
                
                force_dir_normalized = force_dir / np.linalg.norm(force_dir)
                
                wrench = np.concatenate([force_dir_normalized, np.cross(r, force_dir_normalized)])
                
                wrench_generators_for_G.append(wrench)
                wrench_points_for_GWS.append(max_finger_force * wrench)

        G = np.array(wrench_generators_for_G).T

        if G is None or G.size == 0:
            return np.zeros(6)
        else:
            _, S, _ = np.linalg.svd(G, full_matrices=False)

            # Always return 6 values
            padded_S = np.zeros(6)
            padded_S[:len(S)] = S

            return padded_S
    
    def observation(self, obs):

        grasp_singular_values = self.compute_grasp_metric()

        new_obs = np.concatenate((obs,
                                  self.env.unwrapped._base_env.physics.data.cvel[self.object_body_id], 
                                  grasp_singular_values),
                                  axis=0).astype(np.float32)
        
        return new_obs

class PGDMObsWrapperObjCvelGraspIsotropy(gym.ObservationWrapper):
    def __init__(self, env, domain):
        super().__init__(env)

        self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
        self.num_controlled_variables = 7

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                                shape=(self.num_pi_and_Q_observations + self.num_controlled_variables,),
                                                dtype=self.env.observation_space.dtype)

        # indices of observations that will be passed as input to the policy and the Q-function networks
        self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

        # indices of the controlled variables
        self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

        self.model = self.env.unwrapped._base_env.physics.model

        self.object_body_id = self.env.unwrapped._base_env.physics.model.name2id(domain + '/object', 'body')

        object_geom_name_to_id = {}
        myo_geom_name_to_id = {}
        object_name = domain + "/"
        for i in range(self.model.ngeom):
            geom_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_GEOM, i)
            body_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_BODY, self.model.geom_bodyid[i])
            if object_name in body_name:
                object_geom_name_to_id[geom_name] = i
            elif "table" in body_name or "FSWH/ulna" in body_name or "FSWH/radius" in body_name:
                pass
            else:
                myo_geom_name_to_id[geom_name] = i

        self.myo_geom_ids = set(myo_geom_name_to_id.values())
        self.object_geom_ids = set(object_geom_name_to_id.values())

    def compute_grasp_metric(self, num_directions=8, max_finger_force=1.0):
        """
        Computes grasp quality metrics based on the grasp matrix and Grasp Wrench Space.
        Fully addresses previous concerns, including proper friction cone representation
        and a correct calculation of the epsilon-metric using linear programming.

        Args:
            self: The object instance (e.g., your environment/robot handler).
            num_directions (int): Number of directions to discretize the friction cone.
                                More directions give a better approximation but are slower.
            max_finger_force (float): Maximum force that each finger can apply at a contact point.

        Returns:
            tuple: (grasp_isotropy_inv_cond_num, epsilon_metric, min_singular_value)
                - grasp_isotropy_inv_cond_num: Inverse condition number (0 to 1, higher is better).
                - epsilon_metric: Radius of the largest inscribed ball in the Grasp Wrench Space (GWS).
                                    A direct measure of grasp robustness against external wrenches.
                - min_singular_value: Smallest singular value of the grasp matrix G.
        """
        wrench_generators_for_G = []  # These will form the columns of G for SVD
        wrench_points_for_GWS = []    # These will be the vertices of the GWS for epsilon metric

        # Add the origin to the GWS vertices (the object can resist zero wrench with zero effort)
        wrench_points_for_GWS.append(np.zeros(6))

        for contact in self.env.unwrapped._base_env.physics.data.contact:
            geom1 = contact.geom1
            geom2 = contact.geom2

            is_myo_on_object = (geom1 in self.myo_geom_ids and geom2 in self.object_geom_ids)
            is_object_on_myo = (geom1 in self.object_geom_ids and geom2 in self.myo_geom_ids)

            if not (is_myo_on_object or is_object_on_myo):
                continue

            # Determine the contact normal and position
            normal = contact.frame[0:3]
            if is_object_on_myo: # Ensure normal points from object into hand
                normal = -normal
            
            pos = contact.pos.copy()
            
            # Calculate vector from object CoM to contact point
            r = pos - self.env.unwrapped._base_env.physics.data.xpos[self.object_body_id]

            # Get tangent vectors directly from contact.frame's second and third columns
            # These are already orthogonal to the normal and to each other
            tangent_vec1 = contact.frame[3:6]
            tangent_vec2 = contact.frame[6:9]

            # --- Discretize friction cone and generate basis wrenches ---
            # Add the pure normal force as a basis wrench
            force_normal = normal
            wrench_normal = np.concatenate([force_normal, np.cross(r, force_normal)])
            wrench_generators_for_G.append(wrench_normal)
            wrench_points_for_GWS.append(max_finger_force * wrench_normal)

            # Access geom frictions directly from the model
            # model.geom_friction is an (n_geom, 3) array
            friction_geom1 = self.env.unwrapped._base_env.physics.model.geom_friction[geom1, 0] # Sliding friction (first component)
            friction_geom2 = self.env.unwrapped._base_env.physics.model.geom_friction[geom2, 0]

            # Use the minimum of the two geoms' sliding friction coefficients as the effective friction.
            # This is a common heuristic for grasp quality metrics, implying the grasp is limited by the weaker friction.
            friction_coeff = min(friction_geom1, friction_geom2)

            # Add forces along the edges of the friction cone
            for i in range(num_directions):
                angle = i * (2 * np.pi / num_directions)
                
                tangential_component = np.cos(angle) * tangent_vec1 + np.sin(angle) * tangent_vec2
                force_dir = normal + friction_coeff * tangential_component
                
                force_dir_normalized = force_dir / np.linalg.norm(force_dir)
                
                wrench = np.concatenate([force_dir_normalized, np.cross(r, force_dir_normalized)])
                
                wrench_generators_for_G.append(wrench)
                wrench_points_for_GWS.append(max_finger_force * wrench)

        if len(wrench_generators_for_G) < 6:
            # return 0.0, 0.0, 0.0
            return np.array([0.0])

        G = np.array(wrench_generators_for_G).T
        _, S, _ = np.linalg.svd(G, full_matrices=False)
        
        min_singular_value = S.min() if len(S) > 0 else 0.0
        max_singular_value = S.max() if len(S) > 0 else 0.0
        grasp_isotropy_inv_cond_num = min_singular_value / max_singular_value if max_singular_value > 0 else 0.0

        # try:
            # print("Consider making max_finger_force contact-specific if your hand has different force capabilities at different contact points."); exit()
        #     hull = ConvexHull(np.array(wrench_points_for_GWS))
            
        #     c = -np.array([1.0])
        #     A_ub = []
        #     b_ub = []

        #     for eq in hull.equations:
        #         A_i = eq[:6]
        #         b_i = -eq[6]

        #         if b_i < 0:
        #             continue

        #         norm_A_i = np.linalg.norm(A_i)
        #         if norm_A_i < 1e-9:
        #             continue

        #         A_ub.append([-1.0])
        #         b_ub.append(b_i / norm_A_i)

        #     if not A_ub:
        #         epsilon_metric = 0.0
        #     else:
        #         bounds = [(0, None)]
        #         res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method='highs')

        #         if res.success:
        #             epsilon_metric = res.x[0]
        #         else:
        #             epsilon_metric = 0.0
        #             print(f"Warning: Failed to calculate epsilon metric. Reason: {res.message}")

        # except Exception as e:
        #     epsilon_metric = 0.0
        #     print(f"Error calculating ConvexHull or epsilon metric: {e}")

        return np.array([grasp_isotropy_inv_cond_num]) # grasp_isotropy_inv_cond_num, epsilon_metric, min_singular_value

        # def compute_grasp_metric(self):
        #     contact_wrenches = []
        #     for contact in self.env.unwrapped._base_env.physics.data.contact:
        #         geom1 = contact.geom1
        #         geom2 = contact.geom2
        #         if geom1 in self.object_geom_ids and geom2 in self.myo_geom_ids:
        #             normal = contact.frame[:3]
        #         if geom1 in self.myo_geom_ids and geom2 in self.object_geom_ids:
        #             normal = -contact.frame[:3]
        #         else:
        #             continue
        #         pos = contact.pos.copy()
        #         force_mag = contact.solref[0]
        #         force = force_mag * normal
        #         r = pos - self.env.unwrapped._base_env.physics.data.xpos[self.object_body_id]
        #         torque = np.cross(r, force)
        #         wrench = np.concatenate([force, torque])
        #         contact_wrenches.append(wrench)
        #     if len(contact_wrenches) == 0:
        #         return 0.0, 0.0, 0.0
            
        #     G = np.stack(contact_wrenches, axis=1)
        #     _, S, _ = np.linalg.svd(G)
        #     grasp_isotropy = S.min() / S.max() if S.max() > 0 else 0.0
        #     # gws_volume = np.prod(S)
        #     # min_singular_value = S.min()
        #     return grasp_isotropy, gws_volume, min_singular_value

    def observation(self, obs):

        grasp_metric = self.compute_grasp_metric()

        new_obs = np.concatenate((obs,
                                  grasp_metric,
                                  self.env.unwrapped._base_env.physics.data.cvel[self.object_body_id]), 
                                  axis=0).astype(np.float32)
        
        return new_obs

class PGDMObsWrapperObjCvelForce(gym.ObservationWrapper):
    def __init__(self, env, domain):
        super().__init__(env)

        self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
        self.num_controlled_variables = 6 + 1

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                                shape=(self.num_pi_and_Q_observations + self.num_controlled_variables,),
                                                dtype=self.env.observation_space.dtype)

        # indices of observations that will be passed as input to the policy and the Q-function networks
        self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

        # indices of the controlled variables
        self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

        self.model = self.env.unwrapped._base_env.physics.model

        object_geom_name_to_id = {}
        adroit_geom_name_to_id = {}
        object_name = domain + "/"
        for i in range(self.model.ngeom):
            name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_GEOM, i)
            if "adroit/C_th" in name or "adroit/C_ff" in name or "adroit/C_mf" in name or "adroit/C_rf" in name or "adroit/C_lf" in name:
                adroit_geom_name_to_id[name] = i
            elif object_name in name:
                object_geom_name_to_id[name] = i

        self.adroit_geom_ids = set(adroit_geom_name_to_id.values())
        self.object_geom_ids = set(object_geom_name_to_id.values())

        self.object_body_id = self.env.unwrapped._base_env.physics.model.name2id(domain + '/object', 'body')

    def normal_force(self):

        total_normal_force = 0.
        for i_con, con in enumerate(self.env.unwrapped._base_env.physics.data.contact):
            if con.geom1 in self.adroit_geom_ids and con.geom2 in self.object_geom_ids or \
                con.geom2 in self.adroit_geom_ids and con.geom1 in self.object_geom_ids:
                total_normal_force += self.single_contact_normal_force(i_con)
        return np.array(total_normal_force)
        
    def single_contact_normal_force(self, i_con):

        self.env.unwrapped._base_env.physics.forward()

        # https://roboti.us/book/programming.html
        contact_force = np.zeros((6,1))
        mujoco.mj_contactForce(self.model.ptr, self.env.unwrapped._base_env.physics.data.ptr, i_con, contact_force)
        normal_force = abs(contact_force[0,0])

        return normal_force
        
    def observation(self, obs):

        total_normal_force = self.normal_force()

        # controlled variable elements are scaled so that they have the same order of magnitude
        new_obs = np.concatenate((obs,
                                    # self.env.unwrapped._base_env.physics.data.cvel[-6:-3]*10.,
                                    # self.env.unwrapped._base_env.physics.data.cvel[-3:],
                                    self.env.unwrapped._base_env.physics.data.cvel[self.object_body_id],
                                    total_normal_force[None]/10.), 
                                    axis=0).astype(np.float32)
        
        return new_obs

class PGDMObsWrapperObjCvelForceTable(gym.ObservationWrapper):
    def __init__(self, env, domain):
        super().__init__(env)

        self.num_pi_and_Q_observations = self.env.observation_space.shape[0]
        self.num_controlled_variables = 6 + 1
        self.num_added_observations = 1

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                                shape=(self.num_pi_and_Q_observations
                                                       + self.num_controlled_variables
                                                       + self.num_added_observations,),
                                                dtype=self.env.observation_space.dtype)

        # indices of observations that will be passed as input to the policy and the Q-function networks
        self.pi_and_Q_observations = list(range(self.num_pi_and_Q_observations))

        # indices of the controlled variables
        self.controlled_variables = [self.num_pi_and_Q_observations + i for i in range(self.num_controlled_variables)]

        self.model = self.env.unwrapped._base_env.physics.model

        object_geom_name_to_id = {}
        adroit_geom_name_to_id = {}
        object_name = domain + "/"
        for i in range(self.model.ngeom):
            name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_GEOM, i)
            if "adroit/C_th" in name or "adroit/C_ff" in name or "adroit/C_mf" in name or "adroit/C_rf" in name or "adroit/C_lf" in name:
                adroit_geom_name_to_id[name] = i
            elif object_name in name:
                object_geom_name_to_id[name] = i

        self.adroit_geom_ids = set(adroit_geom_name_to_id.values())
        self.object_geom_ids = set(object_geom_name_to_id.values())

        self.object_body_id = self.env.unwrapped._base_env.physics.model.name2id(domain + '/object', 'body')

        table_body_name_to_id = {}
        for i in range(self.model.nbody):
            name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_BODY, i)
            if "table" in name:
                table_body_name_to_id[name] = i

        self.table_body_ids = set(table_body_name_to_id.values())

    def object_touching_table(self):

        for i_con, con in enumerate(self.env.unwrapped._base_env.physics.data.contact):
            if self.model.ptr.geom(con.geom1).bodyid[0] in self.table_body_ids and con.geom2 in self.object_geom_ids or \
                self.model.ptr.geom(con.geom2).bodyid[0] in self.table_body_ids and con.geom1 in self.object_geom_ids:
                return np.ones(1)
        return np.zeros(1)

    def normal_force(self):

        total_normal_force = 0.
        for i_con, con in enumerate(self.env.unwrapped._base_env.physics.data.contact):
            if con.geom1 in self.adroit_geom_ids and con.geom2 in self.object_geom_ids or \
                con.geom2 in self.adroit_geom_ids and con.geom1 in self.object_geom_ids:
                total_normal_force += self.single_contact_normal_force(i_con)
        return np.array(total_normal_force)
        
    def single_contact_normal_force(self, i_con):

        self.env.unwrapped._base_env.physics.forward()

        # https://roboti.us/book/programming.html
        contact_force = np.zeros((6,1))
        mujoco.mj_contactForce(self.model.ptr, self.env.unwrapped._base_env.physics.data.ptr, i_con, contact_force)
        normal_force = abs(contact_force[0,0])

        return normal_force
        
    def observation(self, obs):

        total_normal_force = self.normal_force()

        object_touching_table = self.object_touching_table()

        # controlled variable elements are scaled so that they have the same order of magnitude
        new_obs = np.concatenate((obs,
                                    # self.env.unwrapped._base_env.physics.data.cvel[-6:-3]*10.,
                                    # self.env.unwrapped._base_env.physics.data.cvel[-3:],
                                    self.env.unwrapped._base_env.physics.data.cvel[self.object_body_id],
                                    total_normal_force[None]/10.,
                                    object_touching_table), 
                                    axis=0).astype(np.float32)
        
        return new_obs
    
class MyoDMPreLiftWrapper(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env)  

        self.table_geom_ids = []
        for geom_id in range(env.unwrapped._base_env.physics.model.ngeom):  # ngeom is the total number of geoms
            # if env.unwrapped.sim.model.geom_bodyid[geom_id] == simpleGraniteTable_id:
                # body_geoms.append(geom_id)  # Store the geom index for the body
            if env.unwrapped._base_env.physics.model.geom_bodyid[geom_id] ==  env.unwrapped._base_env.physics.model.body("table").id:
                self.table_geom_ids.append(geom_id) 

        model = env.unwrapped._base_env.physics.model
        for i in range(model.nbody):
            if "/object" in model.id2name(i, 'body'):
                self.object_body_id = i 
                break
        # env.unwrapped._base_env.physics.model.body("hammer/object").id # self.cfg.env.object[self.cfg.env.env_id]
        # table_geom_id = env.unwrapped._base_env.physics.model.body("table").id

        self.init_qpos = self._get_pre_lift_off_time()

    def _object_touching_table(self):
        
        for con in self.env.unwrapped._base_env.physics.data.contact:
            if self.env.unwrapped._base_env.physics.model.geom(con.geom1).bodyid[0] == self.object_body_id:
                # if env.unwrapped.sim.model.geom(con.geom2).bodyid == table_body_id:
                if con.geom2 == self.table_geom_ids[0]:
                    return 1.
            elif self.env.unwrapped._base_env.physics.model.geom(con.geom2).bodyid[0] == self.object_body_id:
                # if env.unwrapped.sim.model.geom(con.geom1).bodyid == table_body_id:
                if con.geom1 == self.table_geom_ids[0]:
                    return 1.
        return 0.

    def reset(self, **kwargs):
        reset_outputs = self.env.reset(**kwargs)

        self.env.unwrapped._base_env.physics.data.qpos = self.init_qpos
        self.env.unwrapped._base_env.physics.forward()
        
        return reset_outputs
    
    def _get_pre_lift_off_time(self):

        # env.unwrapped._base_env.physics.data.qpos[:] = new_qpos
        # env.unwrapped._base_env.physics.forward()
        # env.unwrapped._base_env.task.reference_motion.human_joint_coords
        # env.unwrapped._base_env.task.reference_motion.time
        # env.unwrapped._base_env.task.reference_motion.t

        _ = self.env.reset()
        init_qpos = self.env.unwrapped._base_env.physics.data.qpos.copy()
        for t in range(50):
            self.env.unwrapped._base_env.physics.data.qpos = self.env.unwrapped._base_env.task.reference_motion.qpos.copy()
            self.env.unwrapped._base_env.physics.forward()
            if self._object_touching_table():
                init_qpos = self.env.unwrapped._base_env.physics.data.qpos.copy()
            else:
                break
            self.env.unwrapped._base_env.task.reference_motion.step()
        return init_qpos
            
    def step(self, action):

        step_output = self.env.step(action)

        return step_output

from mimic.motion_util import rotation_distance
def norm2(x):
    return np.sum(np.square(x))
class MyoDMNoTouchPenaltyWrapper(gym.Wrapper):
    def __init__(self, env, object_name, no_touch_penalty, penalty_inflection):
        super().__init__(env)  

        self.penalty_weight = no_touch_penalty
        self.penalty_inflection = penalty_inflection

        self.object_name = object_name

        # # get body names
        # envv = env.get_attr('env')[0]                                                                                                                                                                                                                                                                                                                                                                    
        # model = envv.unwrapped._base_env.physics.model.ptr                                                                                                                                             
        # for i in range(model.nbody): print(model.body(i).name)   
        hand_body_names = [
                            # 'MyoArm_v0.01/                                                                                                                                                                                        
                            # 'MyoArm_v0.01/full_body                                                                                                                                                                               
                            # 'MyoArm_v0.01/thorax                                                                                                                                                                                  
                            # 'MyoArm_v0.01//unnamed_body_2                                                                                                                                                                         
                            # 'MyoArm_v0.01/clavicle                                                                                                                                                                                
                            # 'MyoArm_v0.01/clavphant                                                                                                                                                                               
                            # 'MyoArm_v0.01/scapula
                            # 'MyoArm_v0.01/scapphant
                            # 'MyoArm_v0.01/humphant
                            # 'MyoArm_v0.01/humphant1
                            # 'MyoArm_v0.01/humerus
                            # 'MyoArm_v0.01/ulna
                            # 'MyoArm_v0.01/radius
                            'MyoArm_v0.01/lunate',
                            'MyoArm_v0.01/wrist_point',
                            'MyoArm_v0.01/scaphoid',
                            'MyoArm_v0.01/pisiform',
                            'MyoArm_v0.01/triquetrum',
                            'MyoArm_v0.01/capitate',
                            'MyoArm_v0.01/trapezium',
                            'MyoArm_v0.01/firstmc',
                            'MyoArm_v0.01/thknuckle_point',
                            'MyoArm_v0.01/proximal_thumb',
                            'MyoArm_v0.01/thmiddle_point',
                            'MyoArm_v0.01/distal_thumb',
                            'MyoArm_v0.01/thdistal_point',
                            'MyoArm_v0.01/trapezoid',
                            'MyoArm_v0.01/hamate',
                            'MyoArm_v0.01/secondmc',
                            'MyoArm_v0.01/proxph2',
                            'MyoArm_v0.01/ffknuckle_point',
                            'MyoArm_v0.01/midph2',
                            'MyoArm_v0.01/ffmiddle_point',
                            'MyoArm_v0.01/distph2',
                            'MyoArm_v0.01/ffdistal_point',
                            'MyoArm_v0.01/thirdmc',
                            'MyoArm_v0.01/proxph3',
                            'MyoArm_v0.01/mfknuckle_point',
                            'MyoArm_v0.01/midph3',
                            'MyoArm_v0.01/mfmiddle_point',
                            'MyoArm_v0.01/distph3',
                            'MyoArm_v0.01/mfdistal_point',
                            'MyoArm_v0.01/fourthmc',
                            'MyoArm_v0.01/proxph4',
                            'MyoArm_v0.01/rfknuckle_point',
                            'MyoArm_v0.01/midph4',
                            'MyoArm_v0.01/rfmiddle_point',
                            'MyoArm_v0.01/distph4',
                            'MyoArm_v0.01/rfdistal_point',
                            'MyoArm_v0.01/fifthmc',
                            'MyoArm_v0.01/proxph5',
                            'MyoArm_v0.01/lfknuckle_point',
                            'MyoArm_v0.01/midph5',
                            'MyoArm_v0.01/lfmiddle_point',
                            'MyoArm_v0.01/distph5',
                            'MyoArm_v0.01/lfdistal_point']
        
        # hand_body_names = [
        #             'MyoArm_v0.01/distal_thumb',
        #             'MyoArm_v0.01/distph2',
        #             'MyoArm_v0.01/distph3',
        #             'MyoArm_v0.01/distph4',
        #             'MyoArm_v0.01/distph5',
        #             ]

        self.model = env.unwrapped._base_env.physics.model
        
        self.hand_geoms = []
        self.object_geoms = []
        self.no_force_geoms = []
        for geom_id in range(self.model.ngeom):
            solref = self.model.geom_solref[geom_id]  # (2,)
            solimp = self.model.geom_solimp[geom_id]  # shape (5,)
            if np.allclose(solref, [0, 0]) and np.allclose(solimp, [0, 0, 0, 0, 0]):
                self.no_force_geoms.append(geom_id)
            body_id = self.model.geom_bodyid[geom_id]
            body_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_BODY, body_id)
            if body_name is None:
                continue  # skip unnamed bodies
            if body_name in hand_body_names:
                self.hand_geoms.append(geom_id)
            elif object_name.lower() in body_name.lower():
                self.object_geoms.append(geom_id)

        self.counter = 0
        self.env = env
        self._object_name = self.env.unwrapped._base_env.task.reference_motion.object_name
        
    def _contact_obs(self):

        for i_con, contact in enumerate(self.env.unwrapped._base_env.physics.data.contact):
            g1, g2 = contact.geom1, contact.geom2

            if (g1 in self.no_force_geoms) or (g2 in self.no_force_geoms):
                continue

            if (g1 in self.hand_geoms and g2 in self.object_geoms) or (g2 in self.hand_geoms and g1 in self.object_geoms):
                return 1.
                # contact_force = np.zeros((6,1))
                # mujoco.mj_contactForce(self.model.ptr, self.env.unwrapped._base_env.physics.data.ptr, i_con, contact_force)
                # if np.linalg.norm(contact_force) > 0:
                #     return 1.
            
        return 0.

    def _terminate(self):

        for _, contact in enumerate(self.env.unwrapped._base_env.physics.data.contact):
            g1, g2 = contact.geom1, contact.geom2

            if g1 in self.hand_geoms and g2 in self.object_geoms:
                return False
            elif g2 in self.hand_geoms and g1 in self.object_geoms:
                return False
            
        return True

    def reset(self, **kwargs):
        reset_outputs = self.env.reset(**kwargs)        
        self.counter = 0
        return reset_outputs
                
    def step(self, action):

        o, r, done, info = self.env.step(action)

        time_step = self.env.unwrapped._base_env.task.reference_motion.t

        # if self._contact_obs():
        #     self.counter = 0.
        # else:
        #     self.counter += 1.
        # if self.counter > 9:
        #     # r -= 1.0  # penalize for not touching the object
        #     # done = self._terminate()
        #     print("RESETTING: hand not touching object for 10 steps")

        # # terminate if hand not touching object
        # if done == False and time_step > 20:
        #     r -= 1.0  # penalize for not touching the object
        #     done = self._terminate()
        #     print("RESETTING and -1 reward: hand not touching object")

        # condition reward on touching object
        # r *= self._contact_obs()

        # breakpoint()

        # r += self.penalty_weight * np.exp(-50 * info['hand_obj_dist'])

        # if self._contact_obs() == 1.:

            # r += self.penalty_weight

        if self._contact_obs() == 0.:

            r = 0.

        else:

            r = info['scaled_obj_reward'] + info['lift_reward'] * 1. + info['pen_act'] * 0.

        # if self._contact_obs() == 0.:

            # r -= info['scaled_obj_reward']

            # lift_bonus_mag=2.5
            # obj_err_scale=50
            # # get targets from reference object
            # tgt_obj_com = self.env.unwrapped._base_env.task.reference_motion.object_pos
            # tgt_obj_rot = self.env.unwrapped._base_env.task.reference_motion.object_rot

            # # get real values from physics object
            # obj_com = self.env.unwrapped._base_env.physics.named.data.xipos[self._object_name].copy()
            # obj_rot = self.env.unwrapped._base_env.physics.named.data.xquat[self._object_name].copy()

            # # calculate both object "matching" reward and lift bonus
            # obj_com_err = np.sqrt(norm2(tgt_obj_com - obj_com))
            # obj_rot_err = rotation_distance(obj_rot, tgt_obj_rot) / np.pi
            # obj_reward = np.exp(-obj_err_scale * (obj_com_err + 0.1 * obj_rot_err))
            # lift_bonus = (tgt_obj_com[2] >= self._lift_z) and (obj_com[2] >= self.env.unwrapped._base_env._lift_z)
            # reward = obj_reward + lift_bonus_mag * float(lift_bonus)

            # r -= reward

            # act_mag = np.linalg.norm(self.env.unwrapped._base_env.physics.data.act.copy(), axis=-1)
            # obj_com = self.env.unwrapped._base_env.physics.named.data.xipos[self._object_name].copy()
            # hand_obj_dist = np.linalg.norm(obj_com - self.env.unwrapped._base_env.physhand_obj_distics.named.data.xipos['FSWH/scaphoid'].copy())

            # r = info['lift_reward'] + info['pen_act']
            # if info['hand_obj_dist'] > 0.1:
            #     r += - 10

            # scaleActNorm = 0.1
            # r = pen_hand_obj_fat + float(- scaleActNorm * act_mag)

            # r = info['lift_reward'] + info['pen_hand_obj_fat'] + info['pen_act']
            # if info['obj_com_err'] > 0.2:
                # r += - 10

                # penalty for not touching the object
            # r -= self.penalty_weight * (1-self._contact_obs())

            # info['scaled_obj_reward'] *= self.penalty_weight
            # time_frac = time_step / self.env.unwrapped._base_env.task.reference_motion.length
            # info['scaled_obj_reward'] *= np.exp(-self.penalty_weight * time_frac)
            # info['scaled_obj_reward'] *= np.exp(-(time_step)/self.penalty_weight)
            # info['scaled_obj_reward'] *= 0.
            
            # r = info['pen_hand_obj_fat'] + info['pen_act'] # + info['lift_reward'] + info['scaled_obj_reward'] 

            # r = info['pen_hand_obj_fat'] + info['pen_act'] # + info['scaled_obj_reward']  + info['lift_reward']

            # r -= time_frac * self.penalty_weight # 1-np.exp(-1*0.1)
            # r -= time_step * self.penalty_weight # 1-np.exp(-1*0.1)
            # r -= np.exp(time_step * self.penalty_weight) - 1 # 1-np.exp(-1*0.1)
            # r -= (time_step / self.penalty_weight) ** 2
            # r -= self.penalty_weight * 1/(1 + np.exp(-(time_step-self.penalty_inflection)/1))
            # r -= self.penalty_weight * 1/(1 + np.exp(-(time_step-15)/1))
            # r -= self.penalty_weight * 1/(1 + np.exp(-(time_step-20)/10))
            # 10 * 1/(1 + np.exp(-(x-10)/1))

            # r = info['lift_reward'] + info['pen_hand_obj_fat'] + info['pen_act']

            # r -= self.penalty_weight

        # if done and time_step < 10:
            # done = False

        # tgt_obj_com = self.env.unwrapped._base_env.task.reference_motion.object_pos
        # obj_com = self.env.unwrapped._base_env.physics.named.data.xipos[self._object_name].copy()
        # obj_com_err = np.sqrt(norm2(tgt_obj_com - obj_com))
        # self.time_step += 1
        # breakpoint()
        # if done and (self.env.unwrapped._base_env.task.reference_motion.length > time_step) and obj_com_err < 0.25:
        #     breakpoint()v

        # if done:
        #     # tgt_obj_com = self.env.unwrapped._base_env.task.reference_motion.object_pos
        #     # obj_com = self.env.unwrapped._base_env.physics.named.data.xipos[self._object_name].copy()
        #     # obj_com_err = np.sqrt(norm2(tgt_obj_com - obj_com))

        #     print("RESETTING, com error and time step:", info['obj_com_err'], time_step)

        #     # if obj_com_err < 0.25: 
        #         # info['obj_com_err']
        #         # breakpoint()

        #     if time_step < self.env.unwrapped._base_env.task.reference_motion.length-1 and info['obj_com_err'] < 0.25:
        #         breakpoint()

        return o, r, done, info

# class myoDMContactObs(gym.ObservationWrapper):
class myoDMContactObs(gym.Wrapper):
    def __init__(self, env, object_name):
        super().__init__(env)

        # Precompute index mapping for (hand_geom, object_geom) -> index in contact vector
        # for i in range(model.nbody): print(mujoco.mj_id2name(model.ptr, mujoco.mjtObj.mjOBJ_BODY, i))
        hand_body_names = [
            # 'MyoArm_v0.01/humerus
            # 'MyoArm_v0.01/ulna
            # 'MyoArm_v0.01/radius
            'MyoArm_v0.01/firstmc',
            'MyoArm_v0.01/proximal_thumb',
            'MyoArm_v0.01/distal_thumb',
            'MyoArm_v0.01/secondmc',
            'MyoArm_v0.01/proxph2',
            'MyoArm_v0.01/midph2',
            'MyoArm_v0.01/distph2',
            'MyoArm_v0.01/thirdmc',
            'MyoArm_v0.01/proxph3',
            'MyoArm_v0.01/midph3',
            'MyoArm_v0.01/distph3',
            'MyoArm_v0.01/fourthmc',
            'MyoArm_v0.01/proxph4',
            'MyoArm_v0.01/midph4',
            'MyoArm_v0.01/distph4',
            'MyoArm_v0.01/fifthmc',
            'MyoArm_v0.01/proxph5',
            'MyoArm_v0.01/midph5',
            'MyoArm_v0.01/distph5']

        self.model = env.unwrapped._base_env.physics.model
        
        self.hand_geoms = []
        self.object_geoms = []
        for geom_id in range(self.model.ngeom):
            body_id = self.model.geom_bodyid[geom_id]
            body_name = mujoco.mj_id2name(self.model.ptr, mujoco.mjtObj.mjOBJ_BODY, body_id)
            contype = self.model.geom_contype[geom_id]
            conaffinity = self.model.geom_conaffinity[geom_id]
            if body_name is None:
                continue  # skip unnamed bodies
            if contype != 0 or conaffinity != 0:
                if body_name in hand_body_names:
                    self.hand_geoms.append(geom_id)
                elif object_name.lower() in body_name.lower():
                    self.object_geoms.append(geom_id)
        self.contact_pairs = [(h, o) for h in self.hand_geoms for o in self.object_geoms]
        self.pair_to_index = { (h, o): i for i, (h, o) in enumerate(self.contact_pairs) }

        self.num_contact_obs = len(self.contact_pairs)

        self.observation_space = gym.spaces.Box(low=-10., high=10.,
                                        shape=(self.env.observation_space.shape[0] + self.num_contact_obs,),
                                        dtype=self.env.observation_space.dtype)

    def _contact_obs(self):

        contact_vector = np.zeros(len(self.contact_pairs))
        for i_con, contact in enumerate(self.env.unwrapped._base_env.physics.data.contact):
            if contact.dim == 0:
                continue
            g1, g2 = contact.geom1, contact.geom2
            if g1 in self.hand_geoms and g2 in self.object_geoms:
                hand_id, obj_id = g1, g2
            elif g2 in self.hand_geoms and g1 in self.object_geoms:
                hand_id, obj_id = g2, g1
            else:
                continue

            contact_force = np.zeros((6, 1))
            mujoco.mj_contactForce(self.model.ptr, self.env.unwrapped._base_env.physics.data.ptr, i_con, contact_force)

            if not np.isfinite(contact_force[0, 0]):
                continue
            normal_force = abs(contact_force[0, 0])

            key = (hand_id, obj_id)
            if key not in self.pair_to_index:
                continue
            idx = self.pair_to_index[key]
            contact_vector[idx] = np.clip(normal_force, 0, 10_000.0)

        if not np.all(np.isfinite(contact_vector)):
            print("⚠️ NaNs in contact_vector:", contact_vector)
            contact_vector = np.nan_to_num(contact_vector, nan=0.0, posinf=1e6, neginf=-1e6)

        return contact_vector

    def step(self, action):
        o, r, done, info = self.env.step(action)

        contact_vector = self._contact_obs()
        new_obs = np.concatenate((o,
                                  contact_vector), axis=0)

        norm_normal_force = np.linalg.norm(contact_vector)

        info['object_hand_contact'] = (norm_normal_force > 0.)

        if norm_normal_force == 0.:

            r = info['pen_act'] * 0.

        else:

            r = info['scaled_obj_reward'] + info['lift_reward'] * 0. + info['pen_act'] * 0.
        
        return new_obs, r, done, info

    def reset(self, **kwargs):
        o = self.env.reset(**kwargs)
        contact_vector = self._contact_obs()
        new_obs = np.concatenate((o,
                                  contact_vector), axis=0)
        return new_obs

# class MyoDMRewardWrapper(gym.Wrapper):
#     def __init__(self, env, cfg):
#         super().__init__(env)   

#     def reset(self, **kwargs):
#         obs, reset_info = self.env.reset(**kwargs)

#         return obs, reset_info

#     def step(self, action):

#         obs, _, terminated, truncated, info = self.env.step(action)

class GraspReward(gym.Wrapper):
    def __init__(self, env):
        super().__init__(env=env)
    
    def step(self, action):
        o, r, done, info = self.env.step(action)
        r += o[-7] * 2.5
        return o, r, done, info

    def reset(self, **kwargs):
        o = self.env.reset(**kwargs)
        return o
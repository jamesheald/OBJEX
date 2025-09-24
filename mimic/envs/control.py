import numpy as np
import copy, collections
from dm_env import specs
from dm_control.rl import control


def _denormalize_action(physics, action):
    ac_min, ac_max = physics.model.actuator_ctrlrange.T
    ac_mid = 0.5 * (ac_max + ac_min)
    ac_range = 0.5 * (ac_max - ac_min)
    return np.clip(action, -1, 1) * ac_range + ac_mid


def _normalize_action(physics, action):
    ac_min, ac_max = physics.model.actuator_ctrlrange.T
    ac_mid = 0.5 * (ac_max + ac_min)
    ac_range = 0.5 * (ac_max - ac_min)
    return np.clip((action - ac_mid) / ac_range, -1, 1)


class Environment(control.Environment):
    def get_state(self):
        return dict(physics=self.physics.get_state(),
                    task=self.task.get_state())

    def set_state(self, state):
        self.physics.set_state(state['physics'])
        self.task.set_state(state['task'])

    @property
    def flat_obs(self):
        return self._flat_observation


class Task(control.Task):
    def __init__(self, reward_fns, cancel_bias_forces, reward_weights=None, random=None):
        # initialize
        if not isinstance(random, np.random.RandomState):
            random = np.random.RandomState(random)
        self._random = random
        self._info = {}

        # store reward functions and weighting terms
        self._step_count = 0
        self._reward_fns = copy.deepcopy(reward_fns)
        reward_wgts = [1.0 for _ in self._reward_fns] if reward_weights is None \
                     else reward_weights
        self._reward_wgts = copy.deepcopy(reward_wgts)
        self._cancel_bias_forces = cancel_bias_forces

    @property
    def random(self):
        """Task-specific `numpy.random.RandomState` instance."""
        return self._random

    def action_spec(self, physics):
        """Returns a `BoundedArraySpec` matching the `physics` actuators."""
        return specs.BoundedArray((physics.model.nu,), np.float32, -1, 1)

    def initialize_episode(self, physics):
        """ Sets the state of the environment at the start of each episode.
            Called by `control.Environment` at the start of each episode *within*
            `physics.reset_context()` (see the documentation for `base.Physics`)

        Args:
            physics: An instance of `mujoco.Physics`.
        """
        # initialize info dict and rewards
        self._info = {}
        self.initialize_rewards(physics)

    def initialize_rewards(self, physics):
        """ Initializes reward function objects with necessarily data/objects in task

        Args:
            physics: An instance of `mujoco.Physics`
        """
        for reward_fn in self._reward_fns:
            reward_fn.initialize_rewards(self, physics)

    def before_step(self, action, physics):
        """Sets the control signal for the actuators to values in `action`."""
        self._step_count += 1
        # TODO; FIX normalization and denormalization
        # action = _denormalize_action(physics, action)
        physics.set_control(action, self._cancel_bias_forces)

    def after_step(self, physics):
        """Called immediately after environment step: no-op by default"""

    def get_observation(self, physics):
        """Returns a default observation of current physics state."""
        obs = collections.OrderedDict()
        obs['position'] = physics.data.qpos.astype(np.float32).copy()
        obs['velocity'] = physics.data.qvel.astype(np.float32).copy()
        motor_joints = physics.data.qpos[:physics.model.nu]

        #obs['zero_ac'] = _normalize_action(physics, motor_joints)
        # TODO: Find a better normalization

        obs['zero_ac'] = np.zeros((45,))
        return obs

    @property
    def step_info(self):
        """Compatability function to pipe extra step information for gym compat """
        return self._info

    @property
    def step_count(self):
        return self._step_count

    def get_reward(self, physics):
        reward = 0
        for reward_fn, lambda_r in zip(self._reward_fns, self._reward_wgts):
            r_i, info_i = reward_fn(physics)
            reward += lambda_r * r_i
            self._info.update(info_i)
        return reward

    def get_termination(self, physics):
        for reward_fn in self._reward_fns:
            if reward_fn.check_termination(physics):
                return 0.0
        return None


class SingleObjectTask(Task):
    def __init__(self, object_name, reward_fns, cancel_bias_forces, reward_weights=None, random=None):
        self._object_name = object_name
        super().__init__(reward_fns, cancel_bias_forces, reward_weights=reward_weights, random=random)

    def get_observation(self, physics):
        obs = super().get_observation(physics)
        base_pos = obs['position']
        base_vel = obs['velocity']
        
        act = physics.data.act
        sensordata = physics.data.sensordata

        # hand_poses = physics.body_poses
        # hand_com = hand_poses.pos.reshape((-1, 3))
        # hand_rot = hand_poses.rot.reshape((-1, 4))
        # hand_lv = hand_poses.linear_vel.reshape((-1, 3))
        # hand_av = hand_poses.angular_vel.reshape((-1, 3))
        # hand_vel = np.concatenate((hand_lv, hand_av), 1)

        # object_name = self.object_name
        # obj_com = physics.named.data.xipos[object_name].copy()
        # obj_rot = physics.named.data.xquat[object_name].copy()
        # obj_vel = physics.data.object_velocity(object_name, 'body')
        # obj_vel = obj_vel.reshape((1, 6))

        # full_com = np.concatenate((hand_com, obj_com.reshape((1,3))), 0)
        # full_rot = np.concatenate((hand_rot, obj_rot.reshape((1,4))), 0)
        # full_vel = np.concatenate((hand_vel, obj_vel), 0)

        # obs['position'] = np.concatenate((base_pos, full_com.reshape(-1),
        #                                   full_rot.reshape(-1))).astype(np.float32)
        # obs['velocity'] = np.concatenate((base_vel,
        #                                   full_vel.reshape(-1))).astype(np.float32)
        obs['state'] = np.concatenate((obs['position'], obs['velocity'], act, sensordata))
        return obs

    @property
    def object_name(self):
        return self._object_name

class ReferenceMotionTask(SingleObjectTask):
    def __init__(self, reference_motion, reward_fns, env_name, cancel_bias_forces, 
                       reward_weights=None, random=None):
        self.reference_motion = reference_motion
        self.env_name = env_name
        object_name = reference_motion.object_name
        super().__init__(object_name, reward_fns, cancel_bias_forces, reward_weights, random)

    def initialize_episode(self, physics):
        start_state = self.reference_motion.reset()

        with physics.reset_context():
            if physics.data.qpos.size == 35:
                physics.data.qpos[:] = start_state['position']
            elif physics.data.qpos.size == 44:
                # myosuite model new pos  <body name="full_body" pos="-0.197 -0.325  0.4" euler="0 0 3.14"> cup-drink1
                # physics.data.qpos[:38] = np.array([-0.20255393,  0.08579247, -0.08579247,  0.20255393, -0.04101299,
                #                                     0.33145189,  0.14898595, -0.14898595, -0.33145189,  0.04101299,
                #                                     0.01665195,  0.83699973, -0.01665195,  0.74135502,  1.18330774,
                #                                 -0.88574764,  0.43207924, -0.07897681, -0.09464901,  0.7       ,
                #                                 -0.29750704, -0.10450806,  0.10512291,  0.261799  ,  0.32820945,
                #                                     0.03772378,  0.46816387,  0.08803737,  0.01249984,  0.00559985,
                #                                     0.31585303,  0.17144537,  0.24514605,  0.01106899,  0.21358217,
                #                                     0.10816694,  0.35586778,  0.02976026])[:38]
                if self.env_name == 'cup-drink1-arm':
                    physics.data.qpos[:38] = np.array([-1.69477406e-01,  7.17827856e-02, -7.17827856e-02,  1.69477406e-01,
                                                        -3.43156731e-02,  2.77326664e-01,  1.24656935e-01, -1.24656935e-01,
                                                        -2.77326664e-01,  3.43156731e-02,  5.38548247e-01,  7.00319860e-01,
                                                        -5.38548247e-01,  1.01602935e+00,  1.09263433e+00, -8.35088650e-01,
                                                            3.02214734e-01, -3.22164497e-01, -1.67832383e-01,  6.92369267e-01,
                                                        -3.56232581e-01, -1.26098387e-01,  7.36758014e-02,  2.40979774e-01,
                                                            3.14933352e-01,  3.06290960e-02,  4.17994831e-01,  7.13081573e-02,
                                                            9.42106677e-04,  1.68250295e-03,  2.72787146e-01,  1.54347342e-01,
                                                            2.20194889e-01,  2.46073719e-04,  1.69815240e-01,  8.62306023e-02,
                                                            3.25701898e-01,  1.36421017e-02,  1.06596127e-03,  4.81268441e-05,
                                                        -1.48945320e-01,  1.87504792e-03,  8.21130074e-04, -2.24932138e+00])[:38]
                if self.env_name == 'waterbottle-shake1-arm':
                    physics.data.qpos[:38] = np.array([-1.63481889e-01,  6.92433620e-02, -6.92433620e-02,  1.63481889e-01,
                                                        -3.31017048e-02,  2.67515818e-01,  1.20247009e-01, -1.20247009e-01,
                                                        -2.67515818e-01,  3.31017048e-02,  4.31732422e-01,  6.75544995e-01,
                                                        -4.31732422e-01,  1.06681468e+00,  1.27244150e+00, -4.38467494e-01,
                                                            4.25071796e-01, -7.85398000e-01, -1.47077168e-02,  3.19586862e-01,
                                                        -6.70624207e-01, -1.07259860e-01,  8.72944688e-02, -1.13826111e-01,
                                                            3.88515746e-01,  6.64243814e-02,  7.82023145e-20, -1.38919791e-01,
                                                            6.49362459e-01,  4.83797856e-02,  2.33232322e-19, -1.12797669e-01,
                                                            5.59339327e-01,  0.00000000e+00,  0.00000000e+00, -2.09947661e-01,
                                                            0.00000000e+00,  1.56323371e+00])[:38]
                if self.env_name == 'wineglass-drink2-arm': # standard
                    physics.data.qpos[:38] = np.array([-0.15540886,  0.065824  , -0.065824  ,  0.15540886, -0.03146708,
                                                        0.2543054 ,  0.11430899, -0.11430899, -0.2543054 ,  0.03146708,
                                                        0.49146028,  0.64218536, -0.49146028,  1.04705109,  1.27491323,
                                                    -1.09345856,  0.22129587, -0.59914359, -0.16439061,  0.34352707,
                                                    -0.3222746 , -0.08102494,  0.30546974,  0.261799  ,  0.9790438 ,
                                                        0.05791765,  0.24276332,  0.01950367,  1.00624075,  0.05080631,
                                                        0.78524925, -0.18494765,  0.81734869,  0.03343495,  1.36304417,
                                                    -0.25994753,  0.00393935,  0.01599853])[:38]
                # if self.env_name == 'wineglass-drink2-arm': # prelift
                #     physics.data.qpos[:38] = np.array([-1.48198159e-01,  6.27698816e-02, -6.27698816e-02,  1.48198159e-01,
                #                                     -3.00070653e-02,  2.42506079e-01,  1.09005258e-01, -1.09005258e-01,
                #                                     -2.42506079e-01,  3.00070653e-02,  6.57276258e-01,  6.12389088e-01,
                #                                     -6.57276258e-01,  1.02857810e+00,  1.11682188e+00, -1.17871795e+00,
                #                                         1.55750099e-01, -4.00962047e-01, -1.07057150e-01,  2.36432517e-01,
                #                                     -3.11897155e-01, -7.35707011e-02,  4.49292315e-01,  2.22070291e-01,
                #                                         1.04933013e+00,  8.09946516e-02,  3.70547329e-01, -5.13807965e-03,
                #                                         1.02180496e+00,  5.22304436e-02,  8.01428815e-01, -1.59954130e-01,
                #                                         8.25514732e-01,  3.80785999e-02,  1.31552743e+00, -2.61799000e-01,
                #                                         1.23559962e-18,  1.43167172e-02])[:38]
                if self.env_name == 'hammer-use1-arm': # standard
                    physics.data.qpos[:38] = np.array([-0.17240641,  0.07302338, -0.07302338,  0.17240641, -0.03490874,
                                                        0.28211959,  0.12681133, -0.12681133, -0.28211959,  0.03490874,
                                                        0.62567047,  0.7124232 , -0.62567047,  0.96263504,  1.07579022,
                                                    -0.23554132, -0.174533  , -0.4387116 , -0.12708549,  0.26812814,
                                                    -0.28028213, -0.06576265,  0.83717408,  0.03284126,  0.14361804,
                                                        0.04615234,  0.60612798, -0.17604804,  0.84621595,  0.00670173,
                                                        0.34975212, -0.14203398,  1.19824647,  0.84380631,  0.05955959,
                                                    -0.22154627,  1.13728361,  0.11205159])[:38]
                # if self.env_name == 'hammer-use1-arm': # prelift
                #     physics.data.qpos[:38] = np.array([-0.15856242,  0.0671597 , -0.0671597 ,  0.15856242, -0.03210561,
                #                                             0.25946577,  0.11662855, -0.11662855, -0.25946577,  0.03210561,
                #                                             0.61233419,  0.65521659, -0.61233419,  0.90120454,  1.03505962,
                #                                         -0.38509467, -0.09370245, -0.34576795, -0.0310804 ,  0.15844907,
                #                                         -0.24690439, -0.04848338,  0.79617882,  0.04819481,  0.12403259,
                #                                             0.03871406,  0.65915511, -0.15477208,  0.85792551,  0.0044072 ,
                #                                             0.3454546 , -0.16968494,  1.17748018,  0.83068835,  0.13690559,
                #                                         -0.261799  ,  1.14536883,  0.10756644])[:38]
                if self.env_name == 'alarmclock-see1-arm':
                    physics.data.qpos[:38] = np.array([-2.15050424e-01,  9.10854068e-02, -9.10854068e-02,  2.15050424e-01,
                                                        -4.35432677e-02,  3.51900694e-01,  1.58177585e-01, -1.58177585e-01,
                                                        -3.51900694e-01,  4.35432677e-02,  5.89087121e-01,  8.88638115e-01,
                                                        -5.89087121e-01,  9.74878720e-01,  1.13041539e+00, -1.24083153e-01,
                                                            8.59219909e-02, -1.81353548e-01,  6.67803506e-03,  6.40059234e-01,
                                                        -2.01096074e-01, -8.87931008e-02,  6.10906536e-01,  2.27981734e-01,
                                                            3.08353486e-01,  4.99003648e-02,  7.67753807e-01, -6.67537107e-02,
                                                            1.05733412e-01,  1.63175409e-01,  4.14770842e-01,  8.83044803e-03,
                                                            4.21404661e-01,  9.42327166e-21,  3.82311138e-01, -2.43566271e-01,
                                                            4.16741224e-01,  4.42305037e-02])[:38]
                if self.env_name == 'mug-drink3-arm':
                    physics.data.qpos[:38] = np.array([-1.47222955e-01,  6.23568302e-02, -6.23568302e-02,  1.47222955e-01,
                                                        -2.98096066e-02,  2.40910290e-01,  1.08287959e-01, -1.08287959e-01,
                                                        -2.40910290e-01,  2.98096066e-02,  4.98420526e-01,  6.08359319e-01,
                                                        -4.98420526e-01,  8.95621702e-01,  1.06803131e+00, -1.02666670e+00,
                                                            5.22677438e-02, -3.28984272e-01, -3.50079066e-01,  5.19069381e-02,
                                                            4.35074654e-01, -3.65971992e-01,  7.97819903e-01,  2.41452614e-01,
                                                            4.29237993e-01,  1.05294341e-01,  9.50945619e-01,  1.29602514e-01,
                                                            2.69541672e-01,  5.20089409e-05,  8.80607216e-01,  5.85310686e-02,
                                                            1.96917663e-01,  5.89835645e-01,  1.02662680e+00, -8.12415479e-02,
                                                            5.52301690e-20,  1.56634779e+00])[:38]
                if self.env_name == 'cup-pour1-arm':
                    physics.data.qpos[:38] = np.array([-1.41842827e-01,  6.00780568e-02, -6.00780568e-02,  1.41842827e-01,
                                                        -2.87202418e-02,  2.32106444e-01,  1.04330674e-01, -1.04330674e-01,
                                                        -2.32106444e-01,  2.87202418e-02,  5.70678116e-01,  5.86127383e-01,
                                                        -5.70678116e-01,  1.01992078e+00,  1.07046059e+00, -7.77469382e-01,
                                                            3.97564819e-01, -4.78515329e-01, -1.75877281e-01,  5.06517088e-01,
                                                        -3.60679527e-01, -1.33492688e-01,  4.78177740e-02,  2.39786299e-01,
                                                            8.36868453e-03,  2.08604462e-02,  1.48903400e-19,  1.70847086e-01,
                                                            2.07777236e-01,  2.41174332e-03,  1.13749462e-18,  2.56989191e-01,
                                                            3.33553164e-01,  5.34340686e-03,  5.46723018e-19,  1.37971759e-01,
                                                            4.35218920e-01,  6.39526799e-01])[:38]
                if self.env_name == 'scissors-use1-arm':
                    physics.data.qpos[:38] = np.array([-2.01227092e-01,  8.52304830e-02, -8.52304830e-02,  2.01227092e-01,
                                                    -4.07443285e-02,  3.29280695e-01,  1.48010009e-01, -1.48010009e-01,
                                                    -3.29280695e-01,  4.07443285e-02,  6.45286322e-01,  8.31516907e-01,
                                                    -6.45286322e-01,  9.90349389e-01,  1.13293179e+00,  5.71454997e-01,
                                                    -7.21456301e-02, -2.69425601e-01, -6.58383555e-02,  4.34756746e-01,
                                                    -2.94537900e-01, -5.67970071e-02,  9.86283754e-01,  4.47450539e-03,
                                                        4.36251976e-01,  5.72740598e-02,  1.26546523e+00, -2.14456815e-01,
                                                        3.06981529e-01,  1.52935463e-02,  7.81719737e-01, -1.48194933e-01,
                                                        5.37976256e-01,  3.91034742e-02,  7.03344859e-01, -2.00301609e-01,
                                                        4.69046055e-05,  3.94428618e-02])[:38]
                if self.env_name == 'train-play1-arm':
                    physics.data.qpos[:38] = np.array([-2.47239677e-01,  1.04719285e-01, -1.04719285e-01,  2.47239677e-01,
                                                        -5.00609264e-02,  4.04574017e-01,  1.81853977e-01, -1.81853977e-01,
                                                        -4.04574017e-01,  5.00609264e-02,  4.45100355e-01,  1.02165156e+00,
                                                        -4.45100355e-01,  7.21415577e-01,  4.55353896e-01,  2.44333044e-02,
                                                            4.36332000e-01, -1.48711430e-01, -1.65175131e-02,  5.97249922e-01,
                                                        -2.44814451e-01, -8.08144076e-02,  6.43329096e-01,  1.43043469e-01,
                                                            4.17387823e-01,  4.51722785e-02,  4.63335160e-01, -9.04444902e-02,
                                                            7.21720021e-01,  2.06957417e-02,  7.05959840e-01, -1.69538915e-01,
                                                            4.15045204e-01,  2.52475766e-02,  1.00335093e+00, -2.61799000e-01,
                                                            9.14772547e-20,  8.24985564e-03])[:38]
                if self.env_name == 'airplane-fly1-arm':
                    physics.data.qpos[:38] = np.array([-0.30237185,  0.12807072, -0.12807072,  0.30237185, -0.06122405,
                                                            0.4947903 ,  0.22240574, -0.22240574, -0.4947903 ,  0.06122405,
                                                        -0.14481898,  1.24947047,  0.14481898,  0.45505549,  0.88584789,
                                                        -0.17260921,  0.436332  ,  0.17026486, -0.14215044,  0.52279484,
                                                        -0.33785312, -0.05639095,  0.72317902,  0.25741221,  0.5465584 ,
                                                            0.07568569,  0.96113059, -0.07510003,  0.26054356,  0.09609923,
                                                            0.66286003,  0.06590985,  0.0942241 ,  0.05216622,  0.41915871,
                                                        -0.04951149,  0.09277148,  0.05252732])[:38]
                if self.env_name == 'banana-pass1-arm':
                    physics.data.qpos[:38] = np.array([-0.2364095 ,  0.10013212, -0.10013212,  0.2364095 , -0.04786804,
                                                        0.38685191,  0.17388798, -0.17388798, -0.38685191,  0.04786804,
                                                        0.34762528,  0.97689876, -0.34762528,  0.8169713 ,  0.75602266,
                                                    -0.29676838, -0.03785289, -0.40214253,  0.23151448,  0.63255297,
                                                    -0.37705033, -0.04162799,  0.79869335,  0.07427605,  0.56421321,
                                                        0.06044423,  1.09682227, -0.25200438,  0.32861444,  0.113551  ,
                                                        1.42207926, -0.261799  ,  0.        ,  0.07118182,  1.55717601,
                                                    -0.261799  ,  0.01631317,  0.00299762])[:38]    
                if self.env_name == 'airplane-pass1-arm':
                    physics.data.qpos[:38] = np.array([-0.11079761,  0.04692874, -0.04692874,  0.11079761, -0.02243423,
                                                        0.18130519,  0.08149577, -0.08149577, -0.18130519,  0.02243423,
                                                        1.64270685,  0.45784138, -1.64270685,  1.26442797,  0.89582337,
                                                    -0.33892604, -0.174533  , -0.36453327, -0.09704439,  0.21530705,
                                                    -0.30861852, -0.06879414,  0.96967955, -0.07431968,  0.26741344,
                                                        0.01159536,  1.09613699, -0.22930132,  0.49681667,  0.04350642,
                                                        0.49441394,  0.00642561,  1.47554292,  0.30066064,  0.64771612,
                                                    -0.1613818 ,  1.56061071,  0.07949295])[:38]    
                if self.env_name == 'stamp-stamp1-arm':
                    physics.data.qpos[:38] = np.array([-0.19777788,  0.08376956, -0.08376956,  0.19777788, -0.04004593,
                                                        0.32363653,  0.14547298, -0.14547298, -0.32363653,  0.04004593,
                                                        0.52177909,  0.81726395, -0.52177909,  1.07816191,  1.59935279,
                                                        0.66896331, -0.174533  , -0.08242691,  0.21838574,  0.05338115,
                                                    -0.42683876, -0.1158476 ,  0.32144583,  0.17963122,  0.25780087,
                                                        0.04359498,  0.01879582,  0.04221837,  0.81309833,  0.02420361,
                                                        0.00439948,  0.05965892,  0.66943633,  0.02402501,  0.01523046,
                                                    -0.25000953,  0.85484909,  0.06755088])[:38]    
                if self.env_name == 'wineglass-toast1-arm':
                    physics.data.qpos[:38] = np.array([-0.11265662,  0.04771613, -0.04771613,  0.11265662, -0.02281064,
                                                        0.18434719,  0.08286313, -0.08286313, -0.18434719,  0.02281064,
                                                        0.22062009,  0.4655232 , -0.22062009,  1.17977257,  1.4496312 ,
                                                    -1.08216671,  0.436332  , -0.40570817, -0.43746328,  0.23807399,
                                                    -0.31724429, -0.15647044,  0.69991124,  0.08881537,  0.54212252,
                                                        0.10211554,  0.60607151,  0.03407671,  0.56961784,  0.03408449,
                                                        0.47348583,  0.261799  ,  0.57969905,  0.03160375,  0.58060162,
                                                        0.07936061,  0.00271706,  0.05187853])[:38]  
                if self.env_name == 'spheremedium-lift-arm':
                    physics.data.qpos[:38] = np.array([-0.21988079,  0.09313133, -0.09313133,  0.21988079, -0.04452132,
                                                    0.35980493,  0.1617305 , -0.1617305 , -0.35980493,  0.04452132,
                                                    0.75531688,  0.90859831, -0.75531688,  1.02137773,  1.13030486,
                                                    0.52025974,  0.18033721, -0.05284415,  0.19484327,  0.6960045 ,
                                                -0.33719841, -0.04038632,  0.55578192,  0.25168903,  0.36149285,
                                                    0.03992559,  0.20803341, -0.05734437,  0.86428937,  0.02862543,
                                                    0.15803566, -0.17175788,  0.7488427 ,  0.0358253 ,  1.24591295,
                                                -0.261799  ,  0.00200268,  0.03841627])[:38]  
                # myosuite model prelift cup-drink1
                # physics.data.qpos[:38] = np.array([-1.60436858e-01,  6.79536278e-02, -6.79536278e-02,  1.60436858e-01,
                #                                     -3.24851489e-02,  2.62533040e-01,  1.18007276e-01, -1.18007276e-01,
                #                                     -2.62533040e-01,  3.24851489e-02,  6.37758821e-01,  6.62962222e-01,
                #                                     -6.37758821e-01,  1.04288759e+00,  1.04548839e+00, -8.38877041e-01,
                #                                         2.45924047e-01, -3.17251860e-01, -1.81778190e-01,  6.97886228e-01,
                #                                     -3.93718932e-01, -1.41187335e-01,  1.05140500e-01,  1.91704464e-01,
                #                                         3.35029211e-01,  3.69820294e-02,  4.78135336e-01,  5.30233725e-02,
                #                                         1.87551828e-02,  9.21272708e-03,  2.95728757e-01,  1.63797692e-01,
                #                                         2.30901565e-01,  4.75637276e-03,  1.40579571e-01,  1.43642487e-01,
                #                                         3.08369460e-01,  9.42200129e-03,  1.06596127e-03,  4.81268441e-05,
                #                                     -1.48945320e-01,  1.87504792e-03,  8.21130074e-04, -2.24932138e+00])[:38]

                physics.data.qpos[38:] = start_state['position'][-6:]
                # physics.data.qpos[39] += 10.
                # physics.data.qpos[40] += 10.
            physics.data.qvel[:] = 0
            # physics.data.ctrl[6:] = 0.02
            # physics.data.ctrl[6:] = 0.01
            physics.data.ctrl[:] = 0.01
        return super().initialize_episode(physics)

    def before_step(self, action, physics):
        super().before_step(action, physics)
        self.reference_motion.step()

    def get_termination(self, physics):
        if self.reference_motion.next_done:
            return 0.0
        return super().get_termination(physics)

    @property
    def substeps(self):
        return self.reference_motion.substeps

    def get_observation(self, physics):
        obs = super().get_observation(physics)
        obs['goal'] = self.reference_motion.goals.astype(np.float32)
        # obs['state'] = np.concatenate((obs['state'], obs['goal']))
        return obs

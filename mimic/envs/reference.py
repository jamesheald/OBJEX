### from https://github.com/SudeepDasari/mimic/blob/master/mimic/envs/reference.py
import copy
import numpy as np
from mimic.envs import data_abspath
from mimic.motion_util import Pose, PoseAndVelocity

OBJ_TRANSLATION = 'object_translation'
OBJ_ORIENTATION = 'object_orientation'
# OBJ_TRANSLATION = 'object_translation_dexman'
# OBJ_ORIENTATION = 'object_orientation_dexman'
# HAND_SHAPE_RED = 's_pg10'
HAND_SHAPE_RED = 's_pg1'
# HAND_SHAPE_RED = 's_pg'
# HAND_SHAPE_RED = 's_0'
# HAND_SHAPE_RED = 's_pg-5'


def _get_pos(reference_motion, step, mod_flag, physics):
    pos = reference_motion['s'][step].copy()
    if isinstance(mod_flag, str) and mod_flag[:8] == 'refined+':
        pos[:30] = reference_motion['refined_pregrasp'][:30]
        mod_flag = mod_flag[8:]
    elif isinstance(mod_flag, str) and mod_flag[:5] == 'mod_t':
        assert '+' in mod_flag, 'needs to be ended w/ +'
        end = mod_flag.find('+')
        new_step = max(0, step + int(mod_flag[5:end]))
        pos = reference_motion['s'][new_step].copy()
        mod_flag = mod_flag[end+1:]

    if not mod_flag:
        pass
    elif mod_flag == 'zero_state':
        pos[:30] = 0
    elif mod_flag == 'zero_hand':
        pos[6:30] = 0
    elif mod_flag == 'mean_hand':
        pos[6:30] = np.load(data_abspath('mean_hand.npy'))
    elif mod_flag[:5] == 'mod_z':
        pos[1] += float(mod_flag[5:])
    elif mod_flag[:5] == 'mod_d':
        dist = float(mod_flag[5:])
        vec = pos[:3] / (np.linalg.norm(pos[:3]) + 1e-7)
        pos[:3] += dist * vec
    elif mod_flag[:5] == 'noise':
        seed, dim = int(mod_flag[5:]), pos.shape[0]
        SIGMA = 0.06          # required noise for 1cm deviation
        STD = [0.1 * SIGMA] * 6 + [SIGMA] * 24 + [0] * (dim - 30)
        rng = np.random.RandomState(seed)
        sample = lambda: rng.normal(size=(dim,)) * STD + pos

        i = 0
        physics.data.qpos[:] = sample(); physics.forward()
        while physics.n_hand_contacts > 0 and i < 50:
            physics.data.qpos[:] = sample(); physics.forward()
            i += 1
        pos = physics.data.qpos[:].copy()
    else:
        raise NotImplementedError
    return pos


class HandReferenceMotion(object):
    def __init__(self, motion_file, rand_reset_prob=0, start_step=0, mod_flag=''):
        self._load_motion(motion_file)
        self._substeps = int(self._reference_motion['SUBSTEPS'])
        self._data_substeps = self._reference_motion.get('DATA_SUBSTEPS', self._substeps)
        self._rand_reset_prob = np.clip(rand_reset_prob, 0, 1)
        start_step = self._reference_motion[start_step] if isinstance(start_step, str) \
                     else start_step
        self._step, self._start_step = 0, int(start_step)
        self._mod_flag = mod_flag

    def _load_motion(self, motion_file):
        self._reference_motion =  {k:v for k, v in np.load(motion_file).items()}

    # def reset(self, physics, random=None):
    #     random = np.random if random is None else random
    #     self._step = self._start_step

    #     if random.uniform() < self._rand_reset_prob:
    #         self._step = random.choice(self._reference_motion['additional_resets'])
    #     pos = _get_pos(self._reference_motion, self._step, self._mod_flag, physics)
    #     vel = self._reference_motion['sdot'][self._step].copy()
    #     return {'position': pos, 'velocity': vel}

    def reset(self):
        self._step = 0
        return {'position': self._reference_motion[HAND_SHAPE_RED].copy()}

    def step(self):
        self._check_valid_step()
        self._step += self._data_substeps

    def revert(self):
        self._step -= self._data_substeps
        self._check_valid_step()


    def __len__(self):
        return self.length

    @property
    def goals(self):
        g = []
        for i in [1, 5, 10]:
            # TODO adjust with data substep?
            # TODO add flag to automatically swap hand data in these keys?
            i = min(self._step + i, self.length-1)

            for k in (OBJ_ORIENTATION, OBJ_TRANSLATION):
                g.append(self._reference_motion[k][i].flatten())
        return np.concatenate(g)

    @property
    def t(self):
        return self._step

    @property
    def data_substep(self):
        return self._data_substeps

    @property
    def time(self):
        return float(self._step) / self.length

    @property
    def qpos(self):
        self._check_valid_step()
        return self._reference_motion['s'][self._step].copy()

    @property
    def qvel(self):
        self._check_valid_step()
        return self._reference_motion['sdot'][self._step].copy()

    @property
    def eef_pos(self):
        self._check_valid_step()
        return self._reference_motion['eef_pos'][self._step].copy()

    @property
    def human_joint_coords(self):
        self._check_valid_step()
        return self._reference_motion['human_joint_coords'][self._step].copy()

    @property
    def eef_quat(self):
        self._check_valid_step()
        return self._reference_motion['eef_quat'][self._step].copy()

    @property
    def eef_linear_velocity(self):
        self._check_valid_step()
        return self._reference_motion['eef_velp'][self._step].copy()

    @property
    def eef_angular_velocity(self):
        self._check_valid_step()
        return self._reference_motion['eef_velr'][self._step].copy()

    @property
    def body_poses(self):
        pos = self.eef_pos
        rot = self.eef_quat
        lv = self.eef_linear_velocity
        av = self.eef_angular_velocity
        return PoseAndVelocity(pos, rot, lv, av)

    @property
    def substeps(self):
        return self._substeps

    @property
    def done(self):
        assert self._step is not None, "Motion must be reset before it can be done"
        return self._step >= self.length

    @property
    def next_done(self):
        assert self._step is not None, "Motion must be reset before it can be done"
        return self._step >= self.length - self._data_substeps

    @property
    def n_left(self):
        assert self._step is not None, "Motion must be reset before lengths calculated"
        n_left = (self.length - self._step) / float(self._data_substeps) - 1
        return int(max(n_left, 0))

    @property
    def n_steps(self):
        n_steps = self.length / float(self._data_substeps) - 1
        return int(max(n_steps, 0))

    @property
    def length(self):
        # if 'length' in self._reference_motion:
        #     return self._reference_motion['length']
        # return self._reference_motion['s'].shape[0]
        return self._reference_motion[OBJ_TRANSLATION].shape[0]

    @property
    def start_step(self):
        return self._start_step

    def _check_valid_step(self):
        assert not self.done, "Attempting access data and/or step 'done' motion"
        assert self._step >= self._start_step, "step must be at least start_step"

    def __getitem__(self, key):
        value =  copy.deepcopy(self._reference_motion[key])
        if not isinstance(value, np.ndarray):
            return value
        if len(value.shape) >= 2:
            return value[self._start_step::self._data_substeps]
        return value


class HandObjectReferenceMotion(HandReferenceMotion):
    def __init__(self, object_name, motion_file, rand_reset_prob=0, start_step=0, mod_flag=''):
        super().__init__(motion_file, rand_reset_prob, start_step, mod_flag)
        self._object_name = object_name

    def _load_motion(self, motion_file):
        super()._load_motion(motion_file)
        obj_t = self._reference_motion[OBJ_TRANSLATION]
        self._reference_motion['barely_lifted'] = int(np.argmax(obj_t[:,2] - obj_t[0,2] > 0.01))
        self._reference_motion['max_z'] = int(np.argmax(obj_t[:,2]))
        motion_start = np.argmax(np.linalg.norm(obj_t[1:] - obj_t[:-1], axis=1) > 1e-3)
        self._reference_motion['motion_start'] = int(motion_start)

    @property
    def motion_success(self):
        motion_len = self.length - self.motion_start
        return float(max(self._step - self.motion_start, 0)) / motion_len

    @property
    def motion_start(self):
        return self._reference_motion['motion_start']

    @property
    def grasp_palm_disp(self):
        ms = self._reference_motion['motion_start']
        wrist = self._reference_motion['human_joint_coords'][ms,0]
        obj = self._reference_motion[OBJ_TRANSLATION][ms]
        return wrist - obj

    @property
    def object_name(self):
        return self._object_name

    @property
    def object_pos(self):
        self._check_valid_step()
        return self._reference_motion[OBJ_TRANSLATION][self._step].copy()

    @property
    def floor_z(self):
        return float(self._reference_motion[OBJ_TRANSLATION][0,2])

    @property
    def object_rot(self):
        self._check_valid_step()
        return self._reference_motion[OBJ_ORIENTATION][self._step].copy()

    @property
    def object_pose(self):
        pos = self.object_pos[None]
        rot = self.object_rot[None]
        return Pose(pos, rot)


class ReferenceSaver(HandReferenceMotion):
    def __init__(self, substeps, extra_data=None, fname=None):
        self._reference_motion = dict(extra_data) if extra_data is not None else {}
        self._substeps = int(substeps)
        self._reference_motion['SUBSTEPS'] = self._substeps
        self._step = None
        self._fname = fname

    def add_extra_data(self, key, value):
        self._reference_motion[key] = value

    def reset(self, random=None):
        self._step = 0
        pos = self._reference_motion['s'][self._step]
        vel = self._reference_motion['sdot'][self._step]
        return {'position': pos, 'velocity': vel}

    @property
    def length(self):
        if 's' not in self._reference_motion:
            return 0
        return self._reference_motion['s'].shape[0]

    def save(self, fname=None):
        if fname is None:
            assert self._fname is not None, "Must specify default fname at construction!"
            fname = self._fname

        if fname[-4:] != '.npz':
            fname = fname + '.npz'
        np.savez_compressed(fname, **self._reference_motion)

    def append(self, qpos, qvel, eef_pos, eef_quat, eef_linear_vel, eef_angular_vel):
        keys = ['s', 'sdot', 'eef_pos', 'eef_quat', 'eef_velp', 'eef_velr']
        data = [qpos, qvel, eef_pos, eef_quat, eef_linear_vel, eef_angular_vel]

        for key, arr in zip(keys, data):
            prev_data = self._reference_motion.get(key, np.zeros([0] + list(arr.shape)))
            self._reference_motion[key] = np.concatenate((prev_data, arr[None]), 0)

    def append_from_physics(self, physics):
        qpos = physics.data.qpos.copy()
        qvel = physics.data.qvel.copy()
        bodies = physics.body_poses
        pos, rot, lv, av = bodies.pos, bodies.rot, bodies.linear_vel, bodies.angular_vel
        self.append(qpos, qvel, pos, rot, lv, av)


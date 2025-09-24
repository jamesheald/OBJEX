import abc
import copy
import numpy as np
from mimic.motion_util import root_to_point, rotation_distance
from scipy.special import expit
import mujoco

def get_reward(name):
    if name == 'handmimic':
        return HandMimic
    if name == 'objectmimic':
        return ObjectMimic
    if name == 'dummy':
        return Dummy
    raise ValueError("Reward {} not supported!".format(name))


def norm2(x):
    return np.sum(np.square(x))


class _ErrorTracker:
    def __init__(self, targets, thresh=0.01, start=0):
        self._targets = targets.copy()
        self._values = np.zeros_like(self._targets)
        self._thresh, self._i = thresh, 0
        self._start = start

    def append(self, v):
        if self._i >= len(self._values):
            return
        self._values[self._i:] = v[None]
        self._i += 1

    @property
    def N(self):
        return len(self._targets) - self._start

    @property
    def error(self):
        v, t = self._values[self._start:], self._targets[self._start:]
        return np.linalg.norm(v - t) / self.N

    @property
    def success(self):
        v, t = self._values[self._start:], self._targets[self._start:]
        deltas = np.sqrt(np.sum(np.square(v - t), axis=-1))
        if len(deltas.shape) > 1:
            deltas = np.mean(deltas.reshape((self.N, -1)), axis=1)
        return np.mean(deltas <= self._thresh)


class RewardFunction(abc.ABC):
    def __init__(self, **override_hparams):
        """
        Overrides default hparams with values passed into initializer
        """
        params = copy.deepcopy(self.DEFAULT_HPARAMS)
        for k, v in override_hparams.items():
            assert k in params, "Param {} does not exist in struct".format(k)
            params[k] = v

        for k, v in params.items():
            setattr(self, k, v)

    @abc.abstractproperty
    def DEFAULT_HPARAMS(self):
        """
        Returns default hyperparamters for reward function
        """

    def initialize_rewards(self, parent_task, physics):
        """
        Gets parent task and sets constants as required from it
        """
        self._parent_task = parent_task

    @abc.abstractmethod
    def get_reward(self, physics):
        """
        Calculates reward and success stats from phyiscs data
        Returns reward, info_dict
        """

    @abc.abstractmethod
    def check_termination(self, physics):
        """
        Checks if trajectory should terminate
        Returns terminate_flag
        """

    def __call__(self, physics):
        return self.get_reward(physics)


class Dummy(RewardFunction):
    @property
    def DEFAULT_HPARAMS(self):
        return dict()

    def get_reward(self, _):
        return 0.0, dict()

    def check_termination(self, _):
        return False


class ObjectMimic(RewardFunction):
    @property
    def DEFAULT_HPARAMS(self):
        return  {
                    'obj_err_scale': 50,
                    'obj_rot_err_scale': 0.1,
                    'object_reward_scale': 10,
                    'act_penalty_coef': 0.1,
                    'lift_bonus_thresh': 0.02,
                    'lift_bonus_mag': 2.5,
                    'obj_com_term': 0.25,
                    'n_envs': 1,
                    'obj_reward_ramp': 0,
                    'obj_reward_start': 0,
                    'conditional_reward': False
                }

    def initialize_rewards(self, parent_task, physics):
        self.scaleActNorm = 0.1
        self._step_count = parent_task.step_count
        self._reference_motion = parent_task.reference_motion
        self._lift_z = self._reference_motion.floor_z + self.lift_bonus_thresh
        self._object_name = self._reference_motion.object_name

        # register metric tracking data
        self._obj = _ErrorTracker(self._reference_motion['object_translation'][1:])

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
        
        self.hand_geoms = []
        self.object_geoms = []
        self.no_force_geoms = []
        for geom_id in range(physics.model.ngeom):
            solref = physics.model.geom_solref[geom_id]  # (2,)
            solimp = physics.model.geom_solimp[geom_id]  # shape (5,)
            if np.allclose(solref, [0, 0]) and np.allclose(solimp, [0, 0, 0, 0, 0]):
                self.no_force_geoms.append(geom_id)
            body_id = physics.model.geom_bodyid[geom_id]
            body_name = mujoco.mj_id2name(physics.model.ptr, mujoco.mjtObj.mjOBJ_BODY, body_id)
            if body_name is None:
                continue  # skip unnamed bodies
            if body_name in hand_body_names:
                self.hand_geoms.append(geom_id)
            elif self._object_name.lower() in body_name.lower():
                self.object_geoms.append(geom_id)

    def _contact_obs(self, physics):

        for i_con, contact in enumerate(physics.data.contact):
            g1, g2 = contact.geom1, contact.geom2

            if (g1 in self.no_force_geoms) or (g2 in self.no_force_geoms):
                continue

            if (g1 in self.hand_geoms and g2 in self.object_geoms) or (g2 in self.hand_geoms and g1 in self.object_geoms):
                return 1.

                # contact_force = np.zeros((6,1))
                # mujoco.mj_contactForce(physics.model.ptr, physics.data.ptr, i_con, contact_force)
                # if np.linalg.norm(contact_force) > 0:
                #     return 1.
            
        return 0.

    def get_reward(self, physics):
        # get targets from reference object
        tgt_obj_com = self._reference_motion.object_pos
        tgt_obj_rot = self._reference_motion.object_rot

        # get real values from physics object
        obj_com = physics.named.data.xipos[self._object_name].copy()
        obj_rot = physics.named.data.xquat[self._object_name].copy()
        self._obj.append(obj_com)

        # calculate both object "matching" reward and lift bonus
        obj_com_err = np.sqrt(norm2(tgt_obj_com - obj_com))
        obj_rot_err = rotation_distance(obj_rot, tgt_obj_rot) / np.pi
        obj_reward = np.exp(-self.obj_err_scale * (obj_com_err + self.obj_rot_err_scale * obj_rot_err))
        lift_bonus = (tgt_obj_com[2] >= self._lift_z) and (obj_com[2] >= self._lift_z)

        obj_scale = self._object_reward_scale()

        # act_mag = np.linalg.norm(physics.data.act[6:].copy(), axis=-1)
        act_mag = np.linalg.norm(physics.data.act.copy(), axis=-1)

        qacc_mag = np.linalg.norm(physics.data.qacc[:].copy(), axis=-1)

        # hand_obj_dist = np.linalg.norm(obj_com - physics.named.data.xipos['FSWH/scaphoid'].copy())
        hand_obj_dist = np.linalg.norm(obj_com - physics.named.data.xipos['MyoArm_v0.01/scaphoid'].copy())

        # obj_reward = np.exp(-self.obj_err_scale * np.sqrt(norm2(tgt_obj_com - physics.named.data.xipos['MyoArm_v0.01/scaphoid'].copy())))

        if hand_obj_dist > 0.4:
        # if hand_obj_dist > 0.2:
            pen_hand_obj_fat = - 10 #* hand_obj_dist
        else:
            pen_hand_obj_fat = 0

        # if self._obj.success > 0.9:
        #     self.scaleActNorm += 0.1
        #     # print("=======> Step Count: {} | scaleActNorm {} obj_success {}".format(self._step_count,self.scaleActNorm, self._obj.success))

        if self.conditional_reward:

            if self._contact_obs(physics) == 0.:
                reward = float(- self.act_penalty_coef * act_mag)
            else:
                reward = obj_scale * obj_reward + self.lift_bonus_mag * float(lift_bonus) + float(- self.act_penalty_coef * act_mag)

        else:

            reward = obj_scale * obj_reward + self.lift_bonus_mag * float(lift_bonus) + float(- self.act_penalty_coef * act_mag)

        # reward = obj_scale * obj_reward + self.lift_bonus_mag * float(lift_bonus)
        # reward = obj_scale * obj_reward + self.lift_bonus_mag * float(lift_bonus) + float(- self.act_penalty_coef * act_mag)

        # reward = obj_scale * obj_reward + self.lift_bonus_mag * float(lift_bonus) + pen_hand_obj_fat + float(- self.scaleActNorm * act_mag)

        # hand_reward = expit(-(hand_objdist - 0.1) / 1e-2) # 1 / (1 + np.exp((hand_obj_dist - 0.1) / 1e-2))
        # reward = obj_scale * obj_reward + obj_scale * hand_reward + self.lift_bonus_mag * float(lift_bonus)
        # reward += (2.5 * hand_reward - pen_hand_obj_fat)
        
        # reward = obj_scale * obj_reward

        # reward = obj_scale * (obj_com_err < 0.01)

        # reward = 10 * np.exp(-self.obj_err_scale * np.linalg.norm(tgt_obj_com - physics.named.data.xipos['MyoArm_v0.01/scaphoid'].copy()))

        # reward = 10 * np.exp(-np.linalg.norm(np.array([0., 0., 0.3]) - physics.named.data.xipos['MyoArm_v0.01/scaphoid'].copy()))
        
        # add constant to reward so non-negative
        # reward += 10 + float(self.scaleActNorm * np.sqrt(physics.data.act.size)) #+ float(-1e-4 * qacc_mag)

        # print("_reference_motion.floor_z + lift_bonus_thresh",self._reference_motion.floor_z,self.lift_bonus_thresh, tgt_obj_com[2], obj_com[2] )


        # populate info dict
        info = {
            'time_frac': self._reference_motion.time,
            'obj_err': self._obj.error,
            # 'obj_success': np.sqrt(norm2(tgt_obj_com - physics.named.data.xipos['MyoArm_v0.01/scaphoid'].copy())) < 0.01,
            'obj_success': self._obj.success,
            'step_obj_err': obj_com_err,
            'lift_reward': self.lift_bonus_mag * float(lift_bonus),
            'pen_hand_obj_fat': pen_hand_obj_fat,
            'pen_act': float(- self.scaleActNorm * act_mag),
            # 'obj_com_err': obj_com_err,
            'hand_obj_dist': hand_obj_dist,
            'scaled_obj_reward': obj_scale * obj_reward,
        }
        info['obj_err_scale'] = obj_scale / self.object_reward_scale \
                                if self.object_reward_scale else 0

        info['scaleActNorm'] = hand_obj_dist # self.scaleActNorm

        return reward, info

    def check_termination(self, physics):
        # terminate if object delta greater than threshold
        tgt_obj_com = self._reference_motion.object_pos
        obj_com = physics.named.data.xipos[self._object_name].copy()

        # tgt_obj_rot = self._reference_motion.object_rot
        # obj_rot = physics.named.data.xquat[self._object_name].copy()
        # obj_rot_err = rotation_distance(obj_rot, tgt_obj_rot) / np.pi * 180

        # hand = physics.named.data.xipos['MyoArm_v0.01/scaphoid'].copy()
        # if self._reference_motion.t < 10:
        #     return False
        # else:
        #     return norm2(obj_com - tgt_obj_com) >= self.obj_com_term ** 2
        return norm2(obj_com - tgt_obj_com) >= self.obj_com_term ** 2
        # return (norm2(obj_com - tgt_obj_com) >= self.obj_com_term ** 2) or (self._contact_obs(physics) == 0.)
        # return np.sqrt(norm2(tgt_obj_com - physics.named.data.xipos['MyoArm_v0.01/scaphoid'].copy())) >= self.obj_com_term
        # return (norm2(obj_com - tgt_obj_com) >= self.obj_com_term ** 2) or (self._contact_obs(physics) == 0.) or (obj_rot_err >= 30.)
        # return (norm2(obj_com - tgt_obj_com) >= self.obj_com_term ** 2) or ((self._contact_obs(physics) == 0.) and self._reference_motion.t >= 10)
        # return norm2(obj_com - hand) >= self.obj_com_term ** 2

    def _object_reward_scale(self):
        if self.obj_reward_ramp > 0:
            delta = self._step_count * self.n_envs - self.obj_reward_start
            delta /= float(self.obj_reward_ramp)
        else:
            delta = 1.0 if self._step_count >= self.obj_reward_start \
                    else 0.0
        return self.object_reward_scale * min(max(delta, 0), 1)


class HandMimic(RewardFunction):
    @property
    def DEFAULT_HPARAMS(self):
        return  {
                    'obj_err_scale': .50,
                    'object_reward_scale': 1,
                    'lift_bonus_thresh': 0.02,
                    'lift_bonus_mag': 0.5,
                    'qpos_reward_weight': 0.35,
                    'qvel_reward_weight': 0.05,
                    'eef_reward_weight': 0.2,
                    'rpos_reward_weight': 0.3,
                    'rvel_reward_weight': 0.1,
                    'qpos_skip': 6,
                    'qpos_err_scale': 5.0,
                    'qvel_err_scale': 0.1,
                    'height_scale': 5.0,
                    'eef_err_scale': 40.0,
                    'rpos_err_scale': 20.0,
                    'rvel_err_scale': 2.0,
                    'qpos_fail_thresh': 2.5,
                    'rpos_fail_thresh': 0.15,
                    'rrot_fail_thresh': np.pi / 12,
                }

    def initialize_rewards(self, parent_task, physics):
        self._reference_motion = parent_task.reference_motion

        self._object_name = self._reference_motion.object_name
        # register metric tracking data
        self._obj = _ErrorTracker(self._reference_motion['object_translation'][1:])
        self._lift_z = self._reference_motion.floor_z + self.lift_bonus_thresh


    def get_reward(self, physics):
        # get values from phyiscs object
        qpos = physics.data.qpos[self.qpos_skip:physics.model.nu]
        qvel = physics.data.qvel[self.qpos_skip:physics.model.nu]
        poses = physics.body_poses

        # get targets from reference object
        tgt_qpos = self._reference_motion.qpos[self.qpos_skip:physics.model.nu]
        tgt_qvel = self._reference_motion.qvel[self.qpos_skip:physics.model.nu]
        tgt_poses = self._reference_motion.body_poses

        # calculate error terms
        qpos_err = norm2(qpos - tgt_qpos)
        qvel_err = norm2(qvel - tgt_qvel)
        root_pos_err = norm2(poses.pos[0] - tgt_poses.pos[0])
        root_quat_err = rotation_distance(poses.rot[0], tgt_poses.rot[0]) ** 2
        root_lv_err = norm2(poses.linear_vel[0] - tgt_poses.linear_vel[0])
        root_ang_err = norm2(poses.angular_vel[0] - tgt_poses.angular_vel[0])
        ee_deltas = 0
        for i in range(1, len(poses)):
            rel_pos = root_to_point(poses.pos[0], poses.rot[0], poses.pos[i])
            target_rel_pos = root_to_point(tgt_poses.pos[0], tgt_poses.rot[0],
                                            tgt_poses.pos[i])
            delta = rel_pos - target_rel_pos
            ee_deltas += norm2([1, 1, np.sqrt(self.height_scale)] * delta)

        # calculate reward terms
        qpos_reward = np.exp(-self.qpos_err_scale * qpos_err)
        qvel_reward = np.exp(-self.qvel_err_scale * qvel_err)
        eef_reward = np.exp(-self.eef_err_scale * ee_deltas)
        root_pos_reward = np.exp(-self.rpos_err_scale * \
                                (root_pos_err + 0.5 * root_quat_err))
        root_vel_reward = np.exp(-self.rvel_err_scale * \
                                (root_lv_err + 0.1 * root_ang_err))

        # weight and sum individual reward terms
        reward  = self.qpos_reward_weight * qpos_reward
        reward += self.qvel_reward_weight * qvel_reward
        reward += self.eef_reward_weight * eef_reward
        reward += self.rpos_reward_weight * root_pos_reward
        reward += self.rvel_reward_weight * root_vel_reward

        # calculate object errors
        tgt_obj_com = self._reference_motion.object_pos
        obj_com = physics.named.data.xipos[self._object_name]
        obj_com_err = np.sqrt(norm2(tgt_obj_com - obj_com))
        obj_rot = physics.named.data.xquat[self._object_name].copy()
        tgt_obj_rot = self._reference_motion.object_rot
        obj_rot_err = rotation_distance(obj_rot, tgt_obj_rot) / np.pi
        lift_bonus = (tgt_obj_com[2] >= self._lift_z) and (obj_com[2] >= self._lift_z)

        # obj_err_scale = .50
        # obj_reward = np.exp(-self.obj_err_scale * (obj_com_err))

        obj_reward = np.exp(-self.obj_err_scale * (obj_com_err + 0.1 * obj_rot_err))

        reward += self.object_reward_scale  * obj_reward
        reward += self.lift_bonus_mag*lift_bonus

        self._obj.append(obj_com)
        # populate info dict
        info = {
            'qpos_reward': qpos_reward,
            'qvel_reward': qvel_reward,
            'root_pos_reward': root_pos_reward,
            'root_vel_reward': root_vel_reward,
            'qpos_l2': qpos_err,
            'qvel_l2': qvel_err,
            'root_pos_l2': root_pos_err,
            'root_quat_dist': np.sqrt(root_quat_err),
            'root_lv_l2': root_lv_err,
            'root_angular_l2': root_ang_err,
            'eef_deltas_l2': ee_deltas,
            'time_frac': self._reference_motion.time,
            'obj_err': self._obj.error,
            'obj_success': self._obj.success,
            'step_obj_err': obj_com_err,
            'obj_err_scale': obj_reward
        }
        return reward, info

    def check_termination(self, physics):
        # get values from phyiscs object
        qpos = physics.data.qpos[self.qpos_skip:physics.model.nu]
        poses = physics.body_poses

        # get targets from reference object
        tgt_qpos = self._reference_motion.qpos[self.qpos_skip:physics.model.nu]
        tgt_poses = self._reference_motion.body_poses

        # calculate constants
        qpos_term = norm2(qpos - tgt_qpos) >= self.qpos_fail_thresh ** 2
        r_pos_term = norm2(poses.pos[0] - tgt_poses.pos[0]) \
                                          >= self.rpos_fail_thresh ** 2
        r_rot_term = rotation_distance(poses.rot[0], tgt_poses.rot[0]) \
                                          >= self.rrot_fail_thresh
        return qpos_term or r_pos_term or r_rot_term


def _transform_hpose(p, c, R, inverse=False):
    p = p[:,:,None]
    c = c.reshape((1,3,1))
    if inverse:
        return np.matmul(R.T, p - c)[:,:,0]
    return (np.matmul(R, p) + c)[:,:,0]


class GRAFF(RewardFunction):
    @property
    def DEFAULT_HPARAMS(self):
        return  {
                    'base_err_scale': 40,
                    'ee_err_scale': 15,
                    'obj_err_scale': 50,
                    'reward_scales': [0.1, 0.3, 0.6],
                    'lift_bonus_thresh': 0.005,
                    'lift_bonus_mag': 1,
                    'wrist_obj_thresh': 0.025,
                    'wrist_obj_bonus': 0.0,
                    'base_term': 0.1,
                    'obj_com_term': 0.05,
                    'n_envs': 1,
                    'obj_reward_ramp': 0,
                    'obj_reward_start': 0
                }

    def initialize_rewards(self, parent_task, physics):
        self._step_count = parent_task.step_count
        self._reference_motion = parent_task.reference_motion
        self._lift_z = self._reference_motion.floor_z + self.lift_bonus_thresh
        self._object_name = self._reference_motion.object_name

        # get initial grasping poses
        human_grasp = self._reference_motion.human_joint_coords
        obj_com = physics.named.data.xipos[self._object_name]
        obj_rot = physics.named.data.xmat[self._object_name].reshape((3,3))
        self._init_pose = _transform_hpose(human_grasp, obj_com, obj_rot, inverse=True)

        # get wrist-obj dist for pregrasp frame
        grasp_dist = np.sqrt(norm2(self._reference_motion.grasp_palm_disp))
        self._wo_bonus_thresh = grasp_dist + self.wrist_obj_thresh

        # register metric tracking data
        calc_start = self._reference_motion.motion_start - self._reference_motion.start_step
        fing_ind = physics.fingertip_indices
        self._fing = _ErrorTracker(self._reference_motion['human_joint_coords'][1:,fing_ind],
                                   start=calc_start)
        self._obj = _ErrorTracker(self._reference_motion['object_translation'][1:],
                                  start=calc_start)

    def get_reward(self, physics):
        # get targets from reference object
        tgt_obj_com = self._reference_motion.object_pos
        tgt_obj_rot = self._reference_motion.object_rot

        # get hand target using physics data
        obj_com = physics.named.data.xipos[self._object_name]
        obj_rot = physics.named.data.xmat[self._object_name].reshape((3,3))
        tgt_poses = _transform_hpose(self._init_pose, obj_com, obj_rot)

        # get real values from physics object
        poses = physics.body_poses
        wrist, fing = poses.pos[0], poses.pos[physics.fingertip_indices]
        obj_com = physics.named.data.xipos[self._object_name].copy()
        obj_rot = physics.named.data.xquat[self._object_name].copy()
        self._obj.append(obj_com); self._fing.append(fing)

        # calculate qpos error and rewards on base joints
        base_error = np.sqrt(norm2(wrist - tgt_poses[0]))
        base_reward = np.exp(-self.base_err_scale * base_error)

        # calculate fingertip errors relative to base joint
        rel_pos = fing - wrist
        target_rel_pos = tgt_poses[physics.fingertip_indices] - tgt_poses[0]
        ee_error = np.linalg.norm(rel_pos - target_rel_pos, axis=1).sum()
        ee_reward = np.exp(-self.ee_err_scale * ee_error)

        # calculate object errors
        obj_com_err = np.sqrt(norm2(tgt_obj_com - obj_com))
        obj_rot_err = rotation_distance(obj_rot, tgt_obj_rot) / np.pi
        obj_reward = np.exp(-self.obj_err_scale * (obj_com_err + 0.1 * obj_rot_err))
        lift_bonus = (tgt_obj_com[2] >= self._lift_z) and (obj_com[2] >= self._lift_z)

        # calculate object to wrist bonus
        wrist_obj_dist = np.sqrt(norm2(obj_com - wrist))
        wrist_obj_bonus = wrist_obj_dist < self._wo_bonus_thresh

        scales = self._reward_scales()
        reward = scales * [base_reward, ee_reward, obj_reward]
        reward = np.sum(reward) + self.lift_bonus_mag * float(lift_bonus) + \
                                  self.wrist_obj_bonus * float(wrist_obj_bonus)

        # populate info dict
        info = {
            'time_frac': self._reference_motion.time,
            'motion_success': self._reference_motion.motion_success,
            'obj_err': self._obj.error,
            'obj_success': self._obj.success,
            'fing_err': self._fing.error,
            'fing_success': self._fing.success,
            'step_obj_err': obj_com_err
        }
        info['obj_err_scale'] = scales[2] / self.reward_scales[2] \
                                if self.reward_scales[2] else 1.0
        return reward, info

    def check_termination(self, physics):
        # get targets from reference object
        tgt_obj_com = self._reference_motion.object_pos
        tgt_base = self._reference_motion.human_joint_coords[0]

        # get values from phyiscs object
        obj_com = physics.named.data.xipos[self._object_name].copy()
        base = physics.body_poses.pos[0]

        # check if error is greater than threshold
        base_term = norm2(tgt_base - base) >= self.base_term ** 2
        obj_term = norm2(obj_com - tgt_obj_com) >= self.obj_com_term ** 2
        return base_term or obj_term

    def _reward_scales(self):
        b, f, o = self.reward_scales
        if self.obj_reward_ramp > 0:
            delta = self._step_count * self.n_envs - self.obj_reward_start
            delta /= float(self.obj_reward_ramp)
        else:
            delta = 1.0 if self._step_count >= self.obj_reward_start \
                    else 0.0
        o *= min(max(delta, 0), 1)
        return np.array([b, f, o])

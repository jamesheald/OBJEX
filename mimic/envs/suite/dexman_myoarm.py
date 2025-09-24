import numpy as np
from mimic.envs import mj_models, traj_abspath
from mimic.envs.reference import HandObjectReferenceMotion
from mimic.envs.rewards import ObjectMimic

from typing import Any, Dict, Optional, Union
import jax
import jax.numpy as jp
from ml_collections import config_dict
import mujoco
from mujoco import mjx
from mujoco_playground import State
from mujoco_playground._src import mjx_env # Several helper functions are only visible under _src
import numpy as np

from mimic.rl.models.BRAX_PPO.utils import get_controlled_variable_fn

class MjxMyoArmDMEnvV0(mjx_env.MjxEnv):
    def __init__(
            self,
            config: config_dict.ConfigDict,
            config_overrides: Optional[Dict[str, Union[str, int, list[Any]]]] = None,
    ) -> None:
        super().__init__(config, config_overrides)

        split_env_name = config.task_kwargs.env_name.split('-')

        self._arm = split_env_name[-1] == 'arm'

        self._maxinforl_exploration = config.maxinforl_exploration

        model_name = 'FSWH'

        obj_name = split_env_name[0]
        object_class = mj_models.get_object(obj_name)
        object_model = object_class()
        object_name = '{}/object'.format(object_model.mjcf_model.model)
        env = mj_models.TableEnv()
        env.attach(mj_models.MyoHand(limp=False))
        if not self._maxinforl_exploration:
            env.attach(object_model)

        # build task using reference motion data
        target_path = '_'.join(config.task_kwargs.env_name.split('-')[:2] + ['myo.npz'])
        data_path = traj_abspath(target_path)
        self._reference_motion = HandObjectReferenceMotion(object_name, data_path)
        
        self._start_state = jp.array(self._reference_motion.reset()['position'])

        self._object_pos = jp.array(self._reference_motion._reference_motion['object_translation'])
        self._object_rot = jp.array(self._reference_motion._reference_motion['object_orientation'])

        self._max_steps = self._reference_motion.length

        traj_times = []
        for t in range(self._max_steps):
            traj_times.append(self._reference_motion.time)
            self._reference_motion.step()
        self._traj_times = jp.array(traj_times)

        self._targets = jp.array(self._reference_motion._reference_motion['object_translation'])

        self._lift_z = self._reference_motion.floor_z + config.task_kwargs.reward_kwargs.lift_bonus_thresh

        self._reward_kwargs = config.task_kwargs.reward_kwargs

        self._thresh = 0.01

        cam = env.mjcf_model.find('camera', 'skew_side')
        light = env.mjcf_model.find('light', 'light1')
        if self._maxinforl_exploration:    
            cam.target = model_name + '/scaphoid'
            light.target = model_name + '/scaphoid'
        else:
            cam.target = object_name
            light.target = object_name

        for geom in env.mjcf_model.find_all('geom'):
            if geom.type is not None and geom.type in ('ellipsoid'): # cylinder
                geom.contype = 0
                geom.conaffinity = 0
                print(f"Disabled contacts for geom named \"{geom.name}\"")

        if self._maxinforl_exploration:            

            # set thorax xpos and shoulder xquat based on self._start_state before removing joints and actuators
            xml_string = env.mjcf_model.to_xml_string()
            asset_dict = env.mjcf_model.get_assets()
            self._mj_model = mujoco.MjModel.from_xml_string(xml_string, assets=asset_dict)
            self._mjx_model = mjx.put_model(self._mj_model, impl="warp")
            data = make_data(self.mj_model,
                         qpos=self._start_state,
                         qvel=jp.zeros((self.mjx_model.nv,)),
                         ctrl=jp.ones((self.mjx_model.nu,)) * 0.01,
                         impl="warp",
                         nconmax=512 * self._config.n_envs,
                         njmax=356)
            data = mjx.forward(self._mjx_model, data)
            self._thorax_id = mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_BODY, model_name + '/thorax')
            self._humerus_id = mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_BODY, model_name + '/humerus')
            parent_id = mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_BODY, model_name)  # parent body

            # 4. Extract world positions/quaternions
            thorax_xpos = data.xpos[self._thorax_id]
            thorax_xquat = data.xquat[self._thorax_id]
            humerus_xquat_world = data.xquat[self._humerus_id]
            parent_xpos = data.xpos[parent_id]

            # 6. Assign thorax position and humerus relative orientation
            thorax = env.mjcf_model.find('body', model_name + '/thorax')
            humerus = env.mjcf_model.find('body', model_name + '/humerus')

            # 5. Compute humerus local quaternion relative to thorax
            from scipy.spatial.transform import Rotation as R
            R_thorax = R.from_euler('xyz', thorax.euler)  

            # humerus world quaternion from forward simulation
            R_humerus_world = R.from_quat(humerus_xquat_world[np.array([1,2,3,0])])  # convert w-last for scipy

            # compute humerus local rotation
            R_humerus_local = R_thorax.inv() * R_humerus_world

            # convert to Euler (xyz) relative to parent
            humerus_local_euler = R_humerus_local.as_euler('xyz')

            joints = env.mjcf_model.find_all('joint')
            for joint in joints:
                if hasattr(joint, 'name'):
                    if joint.name in ['ARTx', 'ARTy', 'ARTz', 'ARRx', 'ARRy', 'ARRz']:
                        print(f'removing joint {joint.name}')
                        joint.remove()

            actuators = env.mjcf_model.find_all('actuator')
            for actuator in actuators:
                if hasattr(actuator, 'name'):
                    if actuator.name in ['A_ARTx', 'A_ARTy', 'A_ARTz', 'A_ARRx', 'A_ARRy', 'A_ARRz']:
                        print(f'removing actuator {actuator.name}')
                        actuator.remove()

            # assign back to MJCF humerus
            humerus.euler = humerus_local_euler
            thorax.pos = thorax_xpos + parent_xpos

            # move table out of the way of the hand to focus on hand dynamics
            table = env.mjcf_model.find('body', 'table')
            for geom in table.find_all('geom'):
                geom.pos[-1] += -0.5

        xml_string = env.mjcf_model.to_xml_string()
        asset_dict = env.mjcf_model.get_assets()
        
        if config.task_kwargs.reward_kwargs.conditional_reward:

            ############### add sensors for hand-object detection ###############

            # Use a simplified, fixed list of key hand geoms to detect hand touching object 
            key_hand_geom_names = [
                '1mcskin',
                'distal_thumb_skin',
                '2mcskin',
                'distal_2_skin',
                '3mcskin',
                'distal_3_skin',
                '4mcskin',
                'distal_4_skin',
                '5mcskin',
                'distal_5_skin',
            ]

            object_geoms = []
            key_hand_geoms = []
            for geom in env.mjcf_model.find_all('geom'):
                # Find the object geoms, filtering out visuals
                if geom.parent and geom.parent.name == 'object':
                    if '_visual' not in geom.name.lower():
                        object_geoms.append(geom)

                if geom.name in key_hand_geom_names:
                    key_hand_geoms.append(geom.name)

            print(f"Found {len(object_geoms)} object geoms for collision sensing.")
            print(f"Found {len(key_hand_geoms)} object geoms for collision sensing.")

            # Build the new sensor XML string for hand-object contact
            new_sensors_xml = ''
            for h_name in key_hand_geoms:
                for o_geom in object_geoms:
                    sensor_name = f"hand_object_contact_{h_name}_{o_geom.name}"
                    xml_snippet = f'    <contact name="{sensor_name}" geom1="{model_name}/{h_name}" geom2="{obj_name}/{o_geom.name}" reduce="mindist" num="1"/>\n'
                    new_sensors_xml += xml_snippet

            # Inject the new sensors into the original XML string
            if "<sensor>" in xml_string:
                final_xml_string = xml_string.replace("</sensor>", new_sensors_xml + "</sensor>")
            else:
                final_xml_string = xml_string.replace("</mujoco>", f"<sensor>\n{new_sensors_xml}</sensor>\n</mujoco>")
            
            self._mj_model = mujoco.MjModel.from_xml_string(final_xml_string, assets=asset_dict)

            self._hand_object_sensor_ids = jp.array([
                self._mj_model.sensor(f"hand_object_contact_{h_name}_{o_geom.name}").id
                for h_name in key_hand_geoms
                for o_geom in object_geoms
            ])

        else:

            self._mj_model = mujoco.MjModel.from_xml_string(xml_string, assets=asset_dict)

        if not self._maxinforl_exploration:    
            self._object_bid = self._mj_model.body(name=object_name).id

        self._scaphoid_bid = self._mj_model.body(name=model_name + '/scaphoid').id

        self._mj_model.opt.timestep = self.sim_dt
        self._mj_model.opt.iterations = config.iterations
        self._mj_model.opt.ls_iterations = config.ls_iterations

        self._actuator_ctrlrange = jp.array(self._mj_model.actuator_ctrlrange)
        if self._config.postprocessor != 'sigmoid':
            self._actuator_ctrlrange = self._actuator_ctrlrange.at[6:, 0].set(-1.)
            self._actuator_ctrlrange = self._actuator_ctrlrange.at[6:, 1].set(1.)
        else:
            self._actuator_ctrlrange = self._actuator_ctrlrange.at[6:, 0].set(0.)
            self._actuator_ctrlrange = self._actuator_ctrlrange.at[6:, 1].set(1.)

        self._n_substeps = self._reference_motion.substeps

        self._mjx_model = mjx.put_model(self._mj_model, impl="warp")
        
        self._controlled_variable_fn, self._num_controlled_variables = get_controlled_variable_fn(self, config.task_kwargs.controlled_variable)

        qpos_dim = self.mjx_model.nv
        qvel_dim = self.mjx_model.nv
        act_dim = self.mjx_model.nu
        sensor_dim = 0
        obs_dim = qpos_dim + qvel_dim + act_dim + sensor_dim
        self._cvs_idx = jp.arange(obs_dim, obs_dim + self._num_controlled_variables)

        if self._maxinforl_exploration:
            self._max_steps = 50

        self._num_muscles = int((self._mjx_model.actuator_dyntype == 4).sum())

        self._tip_sids = []
        for site in [model_name + site_suffix for site_suffix in ['/distal_thumb_touch_site',
                                    '/distph2_touch_site',
                                    '/distph3_touch_site',
                                    '/distph4_touch_site',
                                    '/distph5_touch_site']]:
            self._tip_sids.append(mujoco.mj_name2id(self._mj_model, mujoco.mjtObj.mjOBJ_SITE.value, site))
        self._tip_sids = jp.array(self._tip_sids)

    def generate_target_pose(self, rng: jp.ndarray) -> Dict[str, jp.ndarray]:
        targets = []
        for span in self._config.target_reach_range.values():
            targets.append(jax.random.uniform(
                rng, (span[0].size,),
                minval=span[0],
                maxval=span[1]
            ))
        return jp.stack(targets)

    def reset(self, rng: jp.ndarray) -> State:
        """Resets the environment to an initial state."""
        rng, rng1, rng2, rng3, rng4, rng5 = jax.random.split(rng, 6)


        if self._maxinforl_exploration:
            qpos = jp.zeros(self.mjx_model.nv)
            if self._config.task_kwargs.random_qpos:
                qpos = jax.random.uniform(rng1, (self.mjx_model.nq,),
                    minval=self.mjx_model.jnt_range[:,0],
                    maxval=self.mjx_model.jnt_range[:,1]
                )
            qvel = jp.zeros(self.mjx_model.nv)
            if self._config.task_kwargs.random_qvel:
                qvel = jax.random.normal(rng2, (self.mjx_model.nv)) * 2.
            if self._config.task_kwargs.random_act:
                act = jax.random.uniform(rng3, (self.mjx_model.nu), minval=0., maxval=1.)
            else:
                act = jp.zeros(self.mjx_model.nu)
            targets = self.generate_target_pose(rng4)
        else:
            qpos = self._start_state
            qvel = jp.zeros(self.mjx_model.nv)
            act = jp.zeros(self.mjx_model.nu)

        data = make_data(self.mj_model,
                         qpos=qpos,
                         qvel=qvel,
                         act=act,
                         ctrl=jp.ones((self.mjx_model.nu,)) * 0.0,
                         impl="warp",
                         nconmax=512 * self._config.n_envs,
                         njmax=356)

        # initialize trajectory for tracking object com and env step
        info = {}
        if not self._maxinforl_exploration:    
            info['obj_com_traj'] = jp.broadcast_to(data.xipos[self._object_bid].copy(), self._targets.shape)
        else:
            info['targets'] = targets
            info['rng'] = rng5
        info['my_step'] = jp.array(0, dtype=jp.int32)
        
        if self._maxinforl_exploration:    
            obs, _ = self._get_obs(data, info)
        else:
            obs = self._get_obs(data, info)

        reward, done, zero = jp.zeros(3)
        metrics = {
            'obj_com_err_step': zero,
            'obj_rot_err_step': zero,
            'obj_com_err': zero,
            'success': zero,
            'lift_bonus': zero,
            'act_mag': zero,
            'hand_obj_dist': zero
        }

        return State(data,
                     obs,
                     reward,
                     done,
                     metrics,
                     info)

    def step(self, state: State, action: jp.ndarray) -> State:
        """Runs one timestep of the environment's dynamics."""


        def denormalize_actions(actions):
            min_ctrls = self._actuator_ctrlrange[:, 0]
            max_ctrls = self._actuator_ctrlrange[:, 1]
            mid_ctrls = 0.5 * (max_ctrls + min_ctrls)
            range_ctrls = 0.5 * (max_ctrls - min_ctrls)
            clipped_actions = jp.clip(actions, -1.0, 1.0)
            denormalized_actions = clipped_actions * range_ctrls + mid_ctrls
            return denormalized_actions

        if not self._maxinforl_exploration:
            action = action.at[:6].set(denormalize_actions(action)[:6])

        if self._config.postprocessor != 'sigmoid':
            if self._maxinforl_exploration:          
                action = 1.0/(1.0+jp.exp(-5.0*(action-0.5)))
            else:
                action = action.at[6:].set(1.0/(1.0+jp.exp(-5.0*(action[6:]-0.5))))
        
        def simulation_step(state, _):
            if self._config.apply_qfrc:
                if self._maxinforl_exploration:   
                    state = state.replace(
                                        data=state.data.replace(
                                            qfrc_applied=state.data.qfrc_applied.at[:24].set(state.data.qfrc_bias[:24])
                                        )
                                    )      
                else:
                    state = state.replace(
                                            data=state.data.replace(
                                                qfrc_applied=state.data.qfrc_applied.at[:30].set(state.data.qfrc_bias[:30])
                                            )
                                        )
        
            data = mjx_env.step(self.mjx_model, state.data, action)
            state = state.replace(data=data)

            return state, None
    
        state, _ = jax.lax.scan(simulation_step, state, (), self._n_substeps)

        state = state.replace(info={**state.info, 'my_step': state.info['my_step'] + 1})

        data = state.data

        if self._maxinforl_exploration:
            obs, reach_err = self._get_obs(data, state.info)
            reach_dist = jp.linalg.norm(reach_err, axis=-1)
            reward = self._reward_kwargs.tip_reward_scale * jp.exp(-self._reward_kwargs.tip_err_scale * reach_dist)

            done = (state.info['my_step'] >= self._max_steps) * 1.0

            rng, rng1 = jax.random.split(state.info['rng'])
            targets = jp.where(done, self.generate_target_pose(rng1), state.info['targets'])

            state = state.replace(info={**state.info,
                                        'rng': rng,
                                        'my_step': jp.array(0, dtype=jp.int32),
                                        'targets': targets})
        else:
            obs = self._get_obs(data, state.info)
            reward, done, state = self._get_reward(state)

        return state.replace(
            data=data,
            obs=obs,
            reward=reward,
            done=done
        )

    def _get_obs(self, data: mjx.Data, info: Dict) -> jp.ndarray:
        if self._maxinforl_exploration:
            tip_pos = data.site_xpos[self._tip_sids] - data.xpos[self._scaphoid_bid][None,:]
            targets = info['targets'] - jp.array([-0.201, -0.451, 1.4298])[None,:]
            reach_err = (targets-tip_pos).ravel()
            dynamics_obs = jp.concatenate([data.qpos,
                                           data.qvel,
                                           data.act])
            cv = self._controlled_variable_fn(self, data)
            if self._reward_kwargs.tip_reward_scale > 0.:
                state = jp.concatenate([dynamics_obs,
                                        tip_pos.ravel(),
                                        reach_err])
            else:
                state = dynamics_obs
            obs = {"state": state,
                   "dynamics": dynamics_obs,
                   "cv": cv}
            return obs, reach_err
        else:
            dynamics_obs = jp.concatenate([data.qpos[6:-6],
                        data.qvel[6:-6],
                        data.act[:39]])
            t = jp.array([1, 4, 6, 8]) * self._traj_times[info['my_step']]
            time_embedding = jp.concatenate((jp.sin(t), jp.cos(t)))
            state_obs = jp.concatenate([data.qpos,
                        data.qvel,
                        data.act[:39],
                        data.sensordata[:19],
                        time_embedding])
            obs = {"dynamics": dynamics_obs,
                   "state":  state_obs}
            return obs
    
    def _get_reward(self, state: State) -> jp.ndarray:

        data = state.data

        def normalize_quaternion(q):
            """Normalizes a quaternion to have a magnitude of 1."""
            norm = jp.linalg.norm(q, axis=-1, keepdims=True)
            return q / jp.where(norm == 0, 1, norm)

        def quat_inv(q):
            """Computes the inverse of a quaternion (w, x, y, z)."""
            q_norm_squared = jp.sum(q**2)
            return jp.array([q[0], -q[1], -q[2], -q[3]]) / q_norm_squared

        def quat_mul(q1, q2):
            """Multiplies two quaternions (Hamilton product)."""
            w1, x1, y1, z1 = q1
            w2, x2, y2, z2 = q2
            w = w1*w2 - x1*x2 - y1*y2 - z1*z2
            x = w1*x2 + x1*w2 + y1*z2 - z1*y2
            y = w1*y2 - x1*z2 + y1*w2 + z1*x2
            z = w1*z2 + x1*y2 - y1*x2 + z1*w2
            return jp.array([w, x, y, z])

        def rotation_distance(q1, q2):
            """
            Calculates the angular difference between two quaternions (in radians).
            This version is robust to non-unit quaternions.
            """
            q1_normalized = normalize_quaternion(q1)
            q2_normalized = normalize_quaternion(q2)

            q1_inv = quat_inv(q1_normalized)
            delta = quat_mul(q2_normalized, q1_inv)
            w_delta = delta[0]
            
            # Use jp.clip to handle potential floating point errors
            clipped_w = jp.clip(w_delta, -1.0, 1.0)
            angle = 2.0 * jp.arccos(clipped_w)

            return jp.abs(angle)

        # get targets from reference object
        tgt_obj_com = self._object_pos[state.info['my_step']]
        tgt_obj_rot = self._object_rot[state.info['my_step']]

        # get real values from physics object
        obj_com = data.xipos[self._object_bid].copy()
        obj_rot = data.xquat[self._object_bid].copy()

        obj_com_err = jp.sqrt(jp.sum(jp.square(tgt_obj_com - obj_com)))
        obj_rot_err = rotation_distance(obj_rot, tgt_obj_rot) / jp.pi
        obj_reward = jp.exp(-self._reward_kwargs.obj_err_scale * (obj_com_err + self._reward_kwargs.obj_rot_err_scale * obj_rot_err))

        lift_bonus = jp.logical_and(tgt_obj_com[2] >= self._lift_z, obj_com[2] >= self._lift_z).astype(jp.float32)
        act_mag = jp.linalg.norm(data.act, axis=-1)
        hand_obj_dist = jp.linalg.norm(obj_com - data.xipos[self._scaphoid_bid])

        pen_hand_obj_dist = jp.where(hand_obj_dist > 0.4, -1., 0.)

        if self._reward_kwargs.conditional_reward:

            hand_is_touching_object = jp.any(data.sensordata[self._hand_object_sensor_ids] > 0.0)

            reward = jp.where(
                hand_is_touching_object,
                (obj_reward * self._reward_kwargs.object_reward_scale
                 + lift_bonus * self._reward_kwargs.lift_bonus_mag
                 - act_mag * self._reward_kwargs.act_penalty_coef
                 + pen_hand_obj_dist * self._reward_kwargs.hand_obj_dist_coef),
                - act_mag * self._reward_kwargs.act_penalty_coef + pen_hand_obj_dist * self._reward_kwargs.hand_obj_dist_coef
            )

        else:

            reward = (obj_reward * self._reward_kwargs.object_reward_scale
                      + lift_bonus * self._reward_kwargs.lift_bonus_mag
                      - act_mag * self._reward_kwargs.act_penalty_coef
                      + pen_hand_obj_dist * self._reward_kwargs.hand_obj_dist_coef)

        done = jp.where(
            jp.linalg.norm(obj_com - tgt_obj_com) >= self._reward_kwargs.obj_com_term,
            1.,
            0.
        )

        full_updates = jp.broadcast_to(obj_com[None, :], state.info['obj_com_traj'].shape)
        mask = jp.arange(state.info['obj_com_traj'].shape[0]) >= state.info['my_step']
        mask = mask[:, None]  # expand dims for broadcasting
        new_obj_com_traj = jp.where(mask, full_updates, state.info['obj_com_traj'])

        truncation = jp.where(state.info['my_step'] >= self._max_steps, 1. - done, jp.array(0.))

        state = state.replace(info={**state.info,
                                    # 'truncation': truncation,
                                    'obj_com_traj': new_obj_com_traj})

        ######## reset logic ######## 
        
        avg_obj_com_err = jp.where(jp.logical_or(done, truncation), jp.linalg.norm(new_obj_com_traj[1:,:] - self._targets[1:,:]) / (self._max_steps-1), 0.)
        success = jp.where(jp.logical_or(done, truncation), jp.mean(jp.sqrt(jp.sum((new_obj_com_traj[1:,:] - self._targets[1:,:]) ** 2, axis=-1)) <= self._thresh), 0.)
        
        # reset step counter if done or truncation
        my_step = jp.where(jp.logical_or(done, truncation), jp.array(0, dtype=jp.int32), state.info['my_step'])
        state = state.replace(info={**state.info, 'my_step': my_step})

        # no need to reset new_obj_com_traj as it gets overwritten anyway (current value fills all future steps)

        ######## reset logic ######## 

        state.metrics.update(
            obj_com_err_step=obj_com_err,
            obj_rot_err_step=obj_rot_err,
            obj_com_err=avg_obj_com_err,
            success=success,
            lift_bonus=lift_bonus,
            act_mag=act_mag,
            hand_obj_dist=hand_obj_dist
        )

        return reward, done, state

    # Accessors.
    @property
    def xml_path(self) -> str:
        return self._xml_path

    @property
    def action_size(self) -> int:
        return self._mjx_model.nu

    @property
    def mj_model(self) -> mujoco.MjModel:
        return self._mj_model

    @property
    def mjx_model(self) -> mjx.Model:
        return self._mjx_model


def make_data(
    model: mujoco.MjModel,
    qpos: Optional[jax.Array] = None,
    qvel: Optional[jax.Array] = None,
    ctrl: Optional[jax.Array] = None,
    act: Optional[jax.Array] = None,
    mocap_pos: Optional[jax.Array] = None,
    mocap_quat: Optional[jax.Array] = None,
    impl: Optional[str] = None,
    nconmax: Optional[int] = None,
    njmax: Optional[int] = None,
    device: Optional[jax.Device] = None,
) -> mjx.Data:
  """Initialize MJX Data."""
  data = mjx.make_data(
      model, impl=impl, nconmax=nconmax, njmax=njmax, device=device
  )
  if qpos is not None:
    data = data.replace(qpos=qpos)
  if qvel is not None:
    data = data.replace(qvel=qvel)
  if ctrl is not None:
    data = data.replace(ctrl=ctrl)
  if act is not None:
    data = data.replace(act=act)
  if mocap_pos is not None:
    data = data.replace(mocap_pos=mocap_pos.reshape(model.nmocap, -1))
  if mocap_quat is not None:
    data = data.replace(mocap_quat=mocap_quat.reshape(model.nmocap, -1))
  return data
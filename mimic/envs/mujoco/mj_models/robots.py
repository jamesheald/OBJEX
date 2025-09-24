from mimic.envs import asset_abspath
from mimic.envs.mujoco.adroit import BODIES
from dm_control import mjcf
from .base import MjModel

from mimic.envs.mujoco.myoHand import MODELNAME

class Adroit(MjModel):
    def __init__(self, limp=False, vis=False):
        base_model = mjcf.from_path(asset_abspath('robots/adroit/base.xml'))

        self._attach_mocap = bool(limp)
        self._vis = vis
        if not self._attach_mocap:
            # adds motors to actuated model
            actuators = mjcf.from_path(asset_abspath('robots/adroit/actuators.xml'))
            for a in actuators.actuator.all_children():
                a_data = {}
                if a.tag == 'general':
                    keys = ['name', 'joint', 'ctrllimited', 'ctrlrange',
                                            'biastype', 'gainprm', 'biasprm']
                elif a.tag == 'position':
                    keys = ['name', 'joint', 'ctrllimited', 'ctrlrange', 'kp']
                else:
                    raise NotImplementedError
                for key in keys:
                    val = getattr(a, key)
                    if val is not None:
                        a_data[key] = val
                base_model.actuator.add(a.tag, **a_data)
        # finished object initialization by passing final xml
        super().__init__(base_model)

    def _post_attach(self, env_mjfc):
        if self._attach_mocap:
            # adds mocaps to limp model
            with open(asset_abspath('robots/adroit/mocaps.txt'), 'r') as f:
                mocap_locations = [[float(x) for x in l.split(' ')] for l in f.read().split('\n')]
            assert len(mocap_locations) == len(BODIES), "Must specify mocap per body!"

            for i, p in enumerate(mocap_locations):
                # create body
                mocap_name = 'j{}_mocap'.format(i)
                mocap_body = env_mjfc.worldbody.add('body', mocap=True, name=mocap_name, pos=p)
                rgba = [0,0,1,1] if self._vis else [0,0,1,0]
                mocap_body.add('site', name='j{}'.format(i), size=(0.005,), rgba=rgba, pos=[0,0,0])

                # create equality constraint
                robot_body = 'adroit/{}'.format(BODIES[i])
                env_mjfc.equality.add('connect', body1=mocap_name, body2=robot_body, anchor=[0,0,0],
                                                   solimp=[0.9,0.95,0.001], solref=[0.02,1])

class MyoHand(MjModel):
    def __init__(self, limp=False, vis=False):
        base_model = mjcf.from_path(asset_abspath('robots/myo/myoHand_v0.1.6_base.xml'))

        self._attach_mocap = bool(limp)
        self._vis = vis
        if not self._attach_mocap:
            # adds motors to actuated model
            actuators = mjcf.from_path(asset_abspath('robots/myo/myoHand_v0.1.6_actuators.xml'))
            for a in actuators.actuator.all_children():
                a_data = {}
                if a.tag == 'general':
                    keys = ['name', 'joint', 'ctrllimited', 'ctrlrange',
                                            'biastype', 'gainprm', 'biasprm']
                elif a.tag == 'position':
                    keys = ['name', 'joint', 'ctrllimited', 'ctrlrange', 'kp']
                elif a.tag == 'muscle':
                    keys = ['name', 'force', 'ctrllimited', 'ctrlrange', 'tendon',
                    'lengthrange']
                else:
                    raise NotImplementedError
                for key in keys:
                    val = getattr(a, key)
                    if val is not None:
                        a_data[key] = val
                base_model.actuator.add(a.tag, **a_data)
        # finished object initialization by passing final xml

        super().__init__(base_model)

    def _post_attach(self, env_mjfc):
        if self._attach_mocap:
            # adds mocaps to limp model
            with open(asset_abspath('robots/myo/mocap_myo.txt'), 'r') as f:
                mocap_locations = [[float(x) for x in l.split(' ')] for l in f.read().split('\n') if l.strip()]
            assert len(mocap_locations) == len(BODIES), "Must specify mocap per body!"

            for i, p in enumerate(mocap_locations):
                # create body
                mocap_name = 'j{}_mocap'.format(i)
                mocap_body = env_mjfc.worldbody.add('body', mocap=True, name=mocap_name, pos=p)
                rgba = [0,0,1,1] if self._vis else [0,0,1,0]
                mocap_body.add('site', name='j{}'.format(i), size=(0.005,), rgba=rgba, pos=[0,0,0])

                # create equality constraint
                robot_body = MODELNAME+'/{}'.format(BODIES[i])
                env_mjfc.equality.add('connect', body1=mocap_name, body2=robot_body, anchor=[0,0,0],
                                                   solimp=[0.9,0.95,0.001], solref=[0.02,1])

class MyoArm(MjModel):
    def __init__(self, limp=False, vis=False):
        base_model = mjcf.from_path(asset_abspath('robots/myo/myoArm_v0.1_base.xml'))

        self._attach_mocap = bool(limp)
        self._vis = vis
        if not self._attach_mocap:
            # adds motors to actuated model
            actuators = mjcf.from_path(asset_abspath('robots/myo/myoArm_v0.1_actuators.xml'))
            for a in actuators.actuator.all_children():
                a_data = {}
                if a.tag == 'general':
                    keys = ['name', 'joint', 'ctrllimited', 'ctrlrange',
                                            'biastype', 'gainprm', 'biasprm']
                elif a.tag == 'position':
                    keys = ['name', 'joint', 'ctrllimited', 'ctrlrange', 'kp']
                elif a.tag == 'muscle':
                    keys = ['name', 'force', 'ctrllimited', 'ctrlrange', 'tendon',
                    'lengthrange']
                else:
                    raise NotImplementedError
                for key in keys:
                    val = getattr(a, key)
                    if val is not None:
                        a_data[key] = val
                base_model.actuator.add(a.tag, **a_data)
        # finished object initialization by passing final xml

        super().__init__(base_model)

class myosuite_myoarm(MjModel):
    def __init__(self, limp=False, vis=False):
        base_model = mjcf.from_path(asset_abspath('robots/myo/myoarm.xml'))
        # base_model = mjcf.from_path(asset_abspath('robots/myo/myoHandArm.xml'))

        self._attach_mocap = bool(limp)
        self._vis = vis
        if not self._attach_mocap:

            # adds motors to actuated model
            actuators = mjcf.from_path(asset_abspath('robots/myo/assets/myoarm_actuators.xml'))
            # actuators = mjcf.from_path(asset_abspath('robots/myo/myoHandArm_actuators.xml'))
            for a in actuators.actuator.all_children():
                a_data = {}
                if a.tag == 'general':
                    keys = ['name', 'tendon', 'joint', 'ctrllimited', 'ctrlrange',
                            'biastype', 'gainprm', 'biasprm', 'lengthrange', 'dyntype',
                            'dynprm', 'gaintype', 'actdim']
                elif a.tag == 'position':
                    keys = ['name', 'joint', 'ctrllimited', 'ctrlrange', 'kp']
                elif a.tag == 'muscle':
                    keys = ['name', 'force', 'ctrllimited', 'ctrlrange', 'tendon',
                    'lengthrange']
                else:
                    raise NotImplementedError
                for key in keys:
                    val = getattr(a, key)
                    if val is not None:
                        
                        # if key == 'force':
                        #     val = 0.0
                        # elif key == 'gainprm' or key == 'biasprm':
                        #     val = [0.0] * 10

                        a_data[key] = val
                base_model.actuator.add(a.tag, **a_data)

        # finished object initialization by passing final xml
        
        super().__init__(base_model)








# # Modified _copy_mjcf_element_recursive function
# def _copy_mjcf_element_recursive(src_element, dst_parent_collection):
#     """
#     Recursively copies an MJCF element and its children from a source
#     to a destination parent collection.
#     """
#     attribs = src_element.get_attributes()

#     new_dst_element = dst_parent_collection.add(src_element.tag, **attribs)

#     for child_src_element in src_element.all_children():
#         try:
#             dst_child_collection = getattr(new_dst_element, child_src_element.tag)
#             _copy_mjcf_element_recursive(child_src_element, dst_child_collection)
#         except AttributeError:
#             # Get names conditionally, as 'name' attribute is not always present
#             # for all mjcf.Element types.
#             src_elem_name = getattr(src_element, 'name', 'unnamed_parent')
#             new_dst_elem_name = getattr(new_dst_element, 'name', 'unnamed_new_parent')
#             child_src_elem_name = getattr(child_src_element, 'name', 'unnamed_child')

#             print(f"Warning: Destination element '{new_dst_element.tag}' (name: {new_dst_elem_name}) "
#                   f"does not have a collection for child tag '{child_src_element.tag}'. "
#                   f"Skipping child: {child_src_element.tag} (name: {child_src_elem_name}). "
#                   "This might indicate an issue with the source XML structure or dm_control version.")
#             continue
#     return new_dst_element

# class myosuite_myoarm(MjModel):
#     def __init__(self, limp=False, vis=False):
#         base_model = mjcf.from_path(asset_abspath('robots/myo/myoarm.xml'))

#         self._attach_mocap = bool(limp)
#         self._vis = vis

#         if not self._attach_mocap:
#             extras = mjcf.from_path(asset_abspath('robots/myo/assets/myoarm_actuators.xml'))

#             # Copy actuators using the recursive function
#             for actuator_elem in extras.actuator.all_children():
#                 # For actuators, the recursion won't go deep as they typically don't have children,
#                 # but using this function provides consistent logic.
#                 _copy_mjcf_element_recursive(actuator_elem, base_model.actuator)

#             # Copy tendons using the recursive function (this is where it's crucial for nested structures)
#             for tendon_elem in extras.tendon.all_children():
#                 _copy_mjcf_element_recursive(tendon_elem, base_model.tendon)

#             # Important: Also copy other top-level elements if `extras` contains them and they're needed.
#             # For example, if `extras` defines new <default> blocks or <equality> constraints:
#             # for default_elem in extras.default.all_children():
#             #     _copy_mjcf_element_recursive(default_elem, base_model.default)
#             # for eq_elem in extras.equality.all_children():
#             #     _copy_mjcf_element_recursive(eq_elem, base_model.equality)


#         self._mjcf_model = base_model # Store the final mjcf.RootElement
#         super().__init__(self._mjcf_model)
import yaml
import numpy as np
from dm_env import specs
from mimic.envs import mj_models, traj_abspath
from mimic.envs import asset_abspath
from dm_control.utils import containers
from mimic.envs.control import Environment, ReferenceMotionTask
from mimic.envs.reference import HandObjectReferenceMotion
from mimic.envs.rewards import ObjectMimic, HandMimic, GRAFF


class ObjMimicTask(ReferenceMotionTask):
    def __init__(self, object_name, data_path, reward_kwargs, append_time, env_name, cancel_bias_forces):
        reference_motion = HandObjectReferenceMotion(object_name, data_path)
        reward_fn = ObjectMimic(**reward_kwargs)
        ### TODO
        ### ADD HERE
        ### reward_fn = GRAFF(**reward_kwargs)
        self._append_time = append_time
        super().__init__(reference_motion, [reward_fn], env_name, cancel_bias_forces)

    def get_observation(self, physics):
        obs = super().get_observation(physics)
        # append time to observation if needed
        if self._append_time:
            t = self.reference_motion.time
            t = np.array([1, 4, 6, 8]) * t
            t = np.concatenate((np.sin(t), np.cos(t)))
            obs['state'] = np.concatenate((obs['state'], t))
        return obs

class HandMimicTask(ReferenceMotionTask):
    def __init__(self, object_name, data_path, reward_kwargs, append_time):
        reference_motion = HandObjectReferenceMotion(object_name, data_path)
        reward_fn = HandMimic(**reward_kwargs)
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


def _deman_task_factory(name, object_class, target_path, arm=False):
    def task(env_name, append_time=True, cancel_bias_forces=True, task_type={}, reward_kwargs={}, environment_kwargs={}):
        # load target data and construct environment
        object_model = object_class()
        object_name = '{}/object'.format(object_model.mjcf_model.model)
        env = mj_models.TableEnv()
        if arm:
            env.attach(mj_models.myosuite_myoarm())
            from mimic.envs.mujoco.myosuite_myoarm import Physics
        else:
            env.attach(mj_models.MyoHand(limp=False))
            from mimic.envs.mujoco.myoHand import Physics
        env.attach(object_model)

        # build task using reference motion data
        data_path = traj_abspath(target_path)
        object_name, data_path, reward_kwargs, append_time
        if task_type == 'deepmimic':
            task = HandMimicTask(object_name, data_path, reward_kwargs, append_time)
        else:
            task = ObjMimicTask(object_name, data_path, reward_kwargs, append_time, env_name, cancel_bias_forces)

        # build physics object (w/ object_name) and create environment
        cam = env.mjcf_model.find('camera', 'paper')
        cam.target=object_name
        # cam.target='MyoArm_v0.01/scaphoid'
        cam = env.mjcf_model.find('camera', 'skew_side')
        cam.target=object_name
        # cam.target='MyoArm_v0.01/scaphoid'
        light = env.mjcf_model.find('light', 'light1')
        light.target=object_name

        if env_name[-4:] == '-arm':

            # optionally shift shoulder position to ensure desired object trajectory is reachable
            # print([b.name for b in env.mjcf_model.find_all('body')])
            root_body = env.mjcf_model.find('body', 'MyoArm_v0.01/full_body')
            table_body = env.mjcf_model.find('body', 'table')
            # default shoulder position: [-0.05, -0.4, 0.4]
        
            if env_name == 'train-play1-arm':
                pos_shift = np.array([-.3, .0, .0])
            elif env_name == 'airplane-fly1-arm':
                pos_shift = np.array([-.4, .2, -.05])
            elif env_name == 'banana-pass1-arm':
                pos_shift = np.array([-.25, .0, .0])
            elif env_name == 'airplane-pass1-arm':
                pos_shift = np.array([.3, .05, .0])
            elif env_name == 'stamp-stamp1-arm':
                pos_shift = np.array([.05, .1, .0])
            elif env_name == 'wineglass-toast1-arm':
                pos_shift = np.array([.1, .15, .0])
            else:
                pos_shift = np.zeros(3)
            
            root_body.pos += pos_shift
            for geom in table_body.find_all('geom'):
                geom.pos += pos_shift * np.array([1., 1., .0])

        physics = Physics.from_mjcf_model(env.mjcf_model)

        if arm:
            import os
            output_dir = '/nfs/nhome/live/jheald/myo_mimic/my_mujoco_model'
            os.makedirs(output_dir, exist_ok=True)
            from dm_control.mjcf.export_with_assets import export_with_assets
            export_with_assets(env.mjcf_model, out_file_name="model.xml", out_dir=output_dir)
            # exit()

        # for geom in env.mjcf_model.find_all('geom'):
        #     if geom.type is not None and geom.type in ('ellipsoid'): # cylinder
        #         geom.contype = 0
        #         geom.conaffinity = 0
        #         print(f"Disabled contacts for geom named \"{geom.name}\"")

        # xml_string = env.mjcf_model.to_xml_string()
        # asset_dict = env.mjcf_model.get_assets()
        
        # import mujoco
        # mj_model = mujoco.MjModel.from_xml_string(xml_string, assets=asset_dict)
        # mj_data = mujoco.MjData(mj_model)
        # print("MuJoCo model successfully created with assets!")

        # mj_model.geom_margin = np.zeros(mj_model.geom_margin.shape)
        # print(f"All margins set to 0")

        # from mujoco import mjx
        # # mjx_model = mjx.put_model(mj_model)
        # # mjx_data = mujoco.mjx.put_data(mj_model, mj_data)
        # mjx_model = mjx.put_model(mj_model, impl='warp')
        # mjx_data = mjx.make_data(mj_model, impl='warp', nconmax=mj_model.nconmax, njmax=mj_model.njmax)
        # print("MJX model successfully created!")

        # import jax
        # import timeit

        # def benchmark_simulation(model, data, num_steps, num_repeats):
        #     """
        #     Benchmarks the simulation speed for a given number of time steps.

        #     Args:
        #         model (mjx.Model): The MJX model object.
        #         data (mjx.Data): The MJX data object.
        #         num_steps (int): The number of simulation steps to perform in each run.
        #         num_repeats (int): The number of times to repeat the simulation run.

        #     Returns:
        #         A tuple containing the average time per step in milliseconds and the
        #         standard deviation of the time per step.
        #     """

        #     # We use a JIT-compiled function for the simulation loop.
        #     # This significantly improves performance by compiling the function
        #     # to a single optimized XLA (Accelerated Linear Algebra) operation.
        #     @jax.jit
        #     def simulate_n_steps(model, data, num_steps):
        #         """Simulates the model for num_steps and returns the final data."""
        #         # The jax.lax.fori_loop is a JIT-compatible loop, which is more efficient
        #         # than a standard Python for loop inside a JIT'd function.
        #         def step_fn(i, data_carry):
        #             return mjx.step(model, data_carry)

        #         final_data = jax.lax.fori_loop(0, num_steps, step_fn, data)
        #         return final_data

        #     print(f"Benchmarking a simulation of {num_steps} steps, repeated {num_repeats} times...")

        #     # --- WARM-UP RUN ---
        #     # This crucial step performs the one-time JIT compilation and
        #     # "warms up" the function before we start the actual timing.
        #     print("Warming up JIT compilation...")
        #     jax.block_until_ready(simulate_n_steps(model, data, 1))

        #     # The timeit module runs the function and measures the execution time.
        #     timer = timeit.Timer(lambda: jax.block_until_ready(simulate_n_steps(model, data, num_steps)))

        #     try:
        #         # We run the test and collect the timing results.
        #         # The timeit.repeat() returns a list of execution times for each repeat.
        #         times = timer.repeat(number=1, repeat=num_repeats)

        #         # Convert times to milliseconds
        #         times_ms = np.array(times) * 1000

        #         # Calculate the average time per step
        #         average_time_per_step_ms = np.mean(times_ms) / num_steps
        #         std_dev_time_per_step_ms = np.std(times_ms) / num_steps

        #         print(f"\n--- Results ---")
        #         print(f"Total average time for {num_steps} steps: {np.mean(times_ms):.4f} ms")
        #         print(f"Average time per step: {average_time_per_step_ms:.4f} ms")
        #         print(f"Standard deviation per step: {std_dev_time_per_step_ms:.4f} ms")
                
        #         return average_time_per_step_ms, std_dev_time_per_step_ms

        #     except Exception as e:
        #         print(f"An error occurred during benchmarking: {e}")
        #         return None, None

        # import imageio

        # jit_step = jax.jit(mjx.step)

        # def render_offscreen_and_save_video(mj_model, mj_data, mjx_model, mjx_data, num_steps, video_path='output_video.mp4'):
        #     """
        #     Simulates the model and saves an offscreen rendering as a video.

        #     Args:
        #         mj_model (mujoco.MjModel): The standard MuJoCo model.
        #         mj_data (mujoco.MjData): The standard MuJoCo data.
        #         mjx_model (mjx.Model): The MJX model object.
        #         mjx_data (mjx.Data): The MJX data object.
        #         num_steps (int): The number of simulation steps to record.
        #         video_path (str): The path to save the video file.
        #     """
        #     if mj_model is None or mj_data is None:
        #         print("Cannot render video. A valid MuJoCo model is required.")
        #         return

        #     print(f"\nRendering offscreen and saving video to '{video_path}' for {num_steps} steps...")

        #     # Create an offscreen renderer with a specific window size
        #     renderer = mujoco.Renderer(mj_model, 640, 480)
        #     video_writer = imageio.get_writer(video_path, fps=60)

        #     # frames = []

        #     # We use a standard loop because we need to update the scene at each step,
        #     # which is a side-effect that is incompatible with JAX JIT compilation.
        #     for i in range(num_steps):
        #         print(i)
        #         # Step the simulation forward on the GPU
        #         mjx_data = jit_step(mjx_model, mjx_data)

        #         # Get the updated data from the GPU to the CPU for rendering.
        #         mj_data = mujoco.mjx.get_data(mj_model, mjx_data)

        #         # Update the renderer's scene and capture the image
        #         renderer.update_scene(mj_data, camera='skew_side')
        #         frame = renderer.render()
        #         video_writer.append_data(frame)
        #         # frames.append(frame)

        #     video_writer.close()
        #     print(f"Video saved successfully to '{video_path}'.")

        # # benchmark_simulation(mjx_model, mjx_data, num_steps=1000, num_repeats=5)

        # # render_offscreen_and_save_video(mj_model, mj_data, mjx_model, mjx_data, num_steps=100, video_path='/nfs/nhome/live/jheald/myo_mimic/output_video.mp4')
        
        return Environment(physics, task,
                           n_sub_steps=task.substeps,
                           **environment_kwargs)
    task.__name__ = name
    return task


DEXMAN_DOMAINS_MYO = {}
with open(asset_abspath('task_trajs.yaml'), 'r') as g:
    _DEXMAN_TRAJS = yaml.safe_load(g)['dexman_myo']

for target_fname in _DEXMAN_TRAJS:
    target = target_fname.split('/')[-1][:-4]
    obj_name = target.split('_')[0]

    task_name  = target.split('_')
    task_name.remove('myo')
    task_name = ''.join(task_name[1:])

    if obj_name not in DEXMAN_DOMAINS_MYO:
        DEXMAN_DOMAINS_MYO[obj_name] = containers.TaggedTasks()

    object_class = mj_models.get_object(obj_name)
    task = _deman_task_factory(task_name, object_class,
                               target_fname, arm=False)
    DEXMAN_DOMAINS_MYO[obj_name].add('mimic')(task)

    task = _deman_task_factory(task_name + '-arm', object_class,
                               target_fname, arm=True)
    DEXMAN_DOMAINS_MYO[obj_name].add('mimic')(task)

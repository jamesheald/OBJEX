import os, mimic


# logic for retrieving assets
def asset_abspath(resource_path):
    envs_path = os.path.dirname(__file__)
    asset_folder_path = os.path.join(envs_path, 'assets')
    return os.path.join(asset_folder_path, resource_path)


# logic for retreiving trajectories
def traj_abspath(resource_path):
    base_path = os.path.dirname(os.path.dirname(mimic.__file__))
    data_folder_path = os.path.join(base_path, 'trajectories_myo')
    return os.path.join(data_folder_path, resource_path)

# logic for retreiving data
def data_abspath(resource_path):
    base_path = os.path.dirname(os.path.dirname(mimic.__file__))
    data_folder_path = os.path.join(base_path, 'data')
    return os.path.join(data_folder_path, resource_path)


# mj_models relies on asset_abspath hence import at end
from mimic.envs.mujoco import mj_models

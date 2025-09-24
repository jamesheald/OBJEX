from mimic.envs import asset_abspath
from dm_control import mjcf
from .base import MjModel


class TableEnv(MjModel):
    def __init__(self):
        xml_path = asset_abspath('environments/table.xml')
        mjcf_model = mjcf.from_path(xml_path)
        super().__init__(mjcf_model)

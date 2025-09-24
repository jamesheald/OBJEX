import os
os.environ["MUJOCO_GL"] = "egl" # headless

import traceback
import hydra, os
from mimic.rl import trainers
from omegaconf import DictConfig

cfg_path = os.path.dirname(__file__)
cfg_path = os.path.join(cfg_path, 'experiments')
@hydra.main(config_path=cfg_path, config_name="config_pg.yaml")
def train(cfg: DictConfig):
    try:
        resume_model = cfg.resume_model
        if cfg.agent.name == 'PPO':
            trainers.ppo_trainer(cfg, resume_model)
        elif cfg.agent.name == 'SAC':
            trainers.sac_trainer(cfg, resume_model)
        elif cfg.agent.name == 'OBJEX_PPO':
            trainers.objex_ppo_trainer(cfg, resume_model)
        elif cfg.agent.name == 'OBJEX_SAC':
            trainers.objex_sac_trainer(cfg, resume_model)
        elif cfg.agent.name == 'MAXINFO_SAC' or cfg.agent.name == 'MAXINFO_PPO':
            trainers.objex_maxinfo_trainer(cfg, resume_model)
        else:
            raise NotImplementedError
    except:
        traceback.print_exc(file=open('exception.log', 'w'))
        with open('exception.log', 'r') as f:
            print(f.read())

if __name__ == '__main__':
        train()

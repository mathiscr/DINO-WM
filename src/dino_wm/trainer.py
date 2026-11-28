from argparse import Action

from src.dino_wm.models.action import ActionFF
from src.dino_wm.models.vit import VIT
from src.dino_wm.models.dinov2 import DinoV2Encoder
from src.dino_wm.models.predictor import Predictor


class Trainer:
    def __init__(self, config, vit_config, action_config, predictor_config, info):
        self.config = config
        self.info = info

        self.action_model = ActionFF(action_config)
        self.encoder = DinoV2Encoder("dinov2", "x_norm_patchtokens")
        self.vit = VIT(vit_config)
        self.predictor = Predictor(
            predictor_config, self.vit, self.action_model, self.encoder
        )

        self.grad_accum_steps = config.grad_accum_steps(info.ddp_world_size)
        if info.master_process:
            print(f"total desired batch size: {config.total_batch_size}")
            print(f"calculated accum grad steps: {self.grad_accum_steps}")




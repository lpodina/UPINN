import torch
import numpy as np

import hydra
from omegaconf import DictConfig, OmegaConf

if __name__=="__main__":

    @hydra.main(version_base=None, config_path="config", config_name="main")
    def my_app(cfg : DictConfig) -> None:
        print(OmegaConf.to_yaml(cfg))

    if __name__ == "__main__":
        print("hello world")

        # CUDA support
        if torch.cuda.is_available():
            device = torch.device('cuda')
        else:
            device = torch.device('cpu')

        print(f"Device is {device}")

        my_app()
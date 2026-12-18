# my_custom_trainer.py
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
import torch

class nnUNetTrainerCustom(nnUNetTrainer):

    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device('cuda')):   # ← absorbs any extra args
        super().__init__(plans, configuration, fold, dataset_json,
                         device = device)

        self.initial_lr = 1e-4
        self.num_iterations_per_epoch = 100
        self.num_val_iterations_per_epoch = 20
        self.num_epochs = 50
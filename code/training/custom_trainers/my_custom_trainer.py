import os
import torch
try:
    import wandb
except ImportError:
    wandb = None

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.lr_scheduler.polylr import PolyLRScheduler


class EarlyStopException(Exception):
    """Raised internally to break out of nnU-Net's training loop cleanly."""
    pass


class nnUNetTrainerWandbEarlyStop(nnUNetTrainer):
    """
    Base class: adds W&B logging + early stopping + optional encoder freezing.
    Don't train with this class directly -- use one of the generated
    subclasses at the bottom of this file (they set initial_lr / num_epochs /
    freeze_encoder for you).
    """

    # ---- overridden per-variant by the factory below ----
    initial_lr = 1e-4
    num_epochs = 100
    freeze_encoder = False

    # ---- early stopping config ----
    monitor_metric = "ema_fg_dice"   # key inside self.logger.my_fantastic_logging
    min_delta = 1e-4
    patience = None                  # auto-set in __init__ if left None
    warmup_epochs = 5                # don't allow early stop before this many epochs

    # ---- wandb config ----
    wandb_project = os.environ.get("WANDB_PROJECT", "nnunet-finetune")
    wandb_entity = os.environ.get("WANDB_ENTITY", None)

    def __init__(self, plans, configuration, fold, dataset_json,
                 device=torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        # pull the class-level values set by the factory into instance attrs
        self.num_epochs = self.__class__.num_epochs
        self.initial_lr = self.__class__.initial_lr
        self.freeze_encoder = self.__class__.freeze_encoder
        if self.patience is None:
            self.patience = max(5, self.num_epochs // 4)

        self._best_metric = -1e9
        self._epochs_without_improvement = 0
        self._wandb_run = None

    # ---------------- W&B setup ----------------
    def on_train_start(self):
        super().on_train_start()
        if wandb is not None and (not self.is_ddp) or self.local_rank == 0:
            self._wandb_run = wandb.init(
                project=self.wandb_project,
                entity=self.wandb_entity,
                name=f"{self.__class__.__name__}_fold{self.fold}",
                config={
                    "trainer": self.__class__.__name__,
                    "initial_lr": self.initial_lr,
                    "num_epochs": self.num_epochs,
                    "freeze_encoder": self.freeze_encoder,
                    "patience": self.patience,
                    "warmup_epochs": self.warmup_epochs,
                    "fold": self.fold,
                    "configuration": self.configuration_name,
                },
                reinit=True,
            )

    def on_train_end(self):
        super().on_train_end()
        if self._wandb_run is not None:
            self._wandb_run.finish()

    # ---------------- encoder freezing ----------------
    def initialize(self):
        super().initialize()
        if self.freeze_encoder:
            net = self.network.module if self.is_ddp else self.network
            if not hasattr(net, "encoder"):
                raise AttributeError(
                    f"{net.__class__.__name__} has no `.encoder` attribute -- "
                    "check the architecture and adjust the freezing logic."
                )
            for p in net.encoder.parameters():
                p.requires_grad = False
            self.print_to_log_file("Encoder frozen: requires_grad=False on all encoder params.")

    def on_train_epoch_start(self):
        super().on_train_epoch_start()
        # keep encoder BatchNorm running stats frozen too, not just the weights
        if self.freeze_encoder:
            net = self.network.module if self.is_ddp else self.network
            net.encoder.eval()

    def configure_optimizers(self):
        net = self.network.module if self.is_ddp else self.network
        trainable_params = filter(lambda p: p.requires_grad, net.parameters())
        optimizer = torch.optim.SGD(trainable_params, self.initial_lr, weight_decay=self.weight_decay,
                                     momentum=0.99, nesterov=True)
        lr_scheduler = PolyLRScheduler(optimizer, self.initial_lr, self.num_epochs)
        return optimizer, lr_scheduler

    # ---------------- per-epoch logging + early stopping ----------------
    def on_epoch_end(self):
        super().on_epoch_end()

        epoch = self.current_epoch

        train_loss = self.logger.get_value("train_losses", None)[-1]
        val_loss = self.logger.get_value("val_losses", None)[-1]

        metric_history = self.logger.get_value(self.monitor_metric, None)
        current = metric_history[-1] if len(metric_history) > 0 else None

        epoch_start = self.logger.get_value("epoch_start_timestamps", None)[-1]
        epoch_end = self.logger.get_value("epoch_end_timestamps", None)[-1]

        if (not self.is_ddp) or self.local_rank == 0:
            payload = {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "ema_fg_dice": current,
                "lr": self.optimizer.param_groups[0]["lr"],
                "epoch_time_s": epoch_end - epoch_start,
            }
            if self._wandb_run is not None:
                self._wandb_run.log(payload)

        # ---- early stopping check ----
        if current is None:
            return  # metric not populated yet, skip

        if current > self._best_metric + self.min_delta:
            self._best_metric = current
            self._epochs_without_improvement = 0
        else:
            self._epochs_without_improvement += 1

        if epoch + 1 >= self.warmup_epochs and self._epochs_without_improvement >= self.patience:
            self.print_to_log_file(
                f"Early stopping at epoch {epoch}: no improvement in "
                f"'{self.monitor_metric}' for {self.patience} epochs "
                f"(best={self._best_metric:.5f})."
            )
            raise EarlyStopException()

    def run_training(self):
        try:
            super().run_training()
        except EarlyStopException:
            # the normal on_train_end() never fires since we broke the loop early
            self.on_train_end()


# ============================================================
# Factory: generate one trainer class per (lr, epochs, freeze) combination
# ============================================================

_LRS = {
    "1em5": 1e-5,
    "5em5": 5e-5,
    "1em4": 1e-4,
}
_EPOCHS = [25, 50, 100]
_FREEZE = {
    "Frozen": True,
    "Unfrozen": False,
}

for _lr_tag, _lr_val in _LRS.items():
    for _ep in _EPOCHS:
        for _freeze_tag, _freeze_val in _FREEZE.items():
            _cls_name = f"nnUNetTrainer_lr{_lr_tag}_ep{_ep}_{_freeze_tag}"
            _new_cls = type(
                _cls_name,
                (nnUNetTrainerWandbEarlyStop,),
                {
                    "initial_lr": _lr_val,
                    "num_epochs": _ep,
                    "freeze_encoder": _freeze_val,
                },
            )
            globals()[_cls_name] = _new_cls

# ============================================================
# Override early-stopping params for the chosen final trainer
# ============================================================
nnUNetTrainer_lr5em5_ep100_Unfrozen.min_delta = 1e-3
nnUNetTrainer_lr5em5_ep100_Unfrozen.patience = 12
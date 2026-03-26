import lightning as L
from lightning.pytorch.utilities import grad_norm
import torch
import nmr.models as models
import nmr.training.loss_fxns as loss_fxns
import pl_bolts
from loguru import logger as log


class LightningModel(L.LightningModule):
    def __init__(self, model_args: dict, training_args: dict):
        super().__init__()
        self.model_args = model_args
        self.training_args = training_args
        self.build_model_base()
        if self.model_args["load_model"] is not None:
            self.load_model_from_checkpoint(self.model_args["load_model"])
        # Freeze any components if necessary
        self.model.freeze()
        # Log every parameter that still is trainable, i.e. requires_grad = True
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                log.info(f"Parameter {name} is trainable.")
        self.loss_fn = self.build_loss_fn()
        self.save_hyperparameters()

    def build_model_base(self):
        model_base = getattr(models, self.model_args["model_type"])
        model_config = self.model_args["model_args"]
        self.model = model_base(**model_config)

    def build_loss_fn(self):
        loss_fn_base = getattr(loss_fxns, self.training_args["loss_fn"])
        if self.training_args["loss_fn_args"] is not None:
            loss_fn = loss_fn_base(**self.training_args["loss_fn_args"])
        else:
            loss_fn = loss_fn_base()
        return loss_fn

    def load_model_from_checkpoint(self, filename):
        log.info(f"Loading model from ckpt file {filename}")
        ckpt = torch.load(filename)["state_dict"]
        # Remove the 'model.' prefix from state dict keys
        ckpt = {".".join(k.split(".")[1:]): v for k, v in ckpt.items()}
        try:
            self.model.load_state_dict(ckpt)
            log.info("Model loaded successfully")
        except Exception as e:
            log.error(e)
            log.warning("Keys do not match, so loading partial weights where possible")
            model_state = self.model.state_dict()
            pretrained_dictionary = {}
            for k, v in ckpt.items():
                if k in model_state:
                    if model_state[k].shape == v.shape:
                        pretrained_dictionary[k] = v
                    else:
                        log.warning(
                            f"Could not load {k}: expected {model_state[k].shape} but got {v.shape}"
                        )
                else:
                    log.warning(
                        f"Could not load {k} because it is not in the model state dictionary"
                    )
            log.info("The following keys are ignored in the model:")
            for k in model_state:
                if k not in pretrained_dictionary:
                    log.info(k)
            self.model.load_state_dict(pretrained_dictionary, strict=False)

    def configure_optimizers(self):
        u_optimizer = getattr(
            torch.optim, self.hparams.training_args.lightning_model_args.optimizer
        )
        u_optimizer = u_optimizer(
            self.model.parameters(),
            **self.hparams.training_args.lightning_model_args.optimizer_args,
        )
        if self.hparams.training_args.lightning_model_args.lr_scheduler is None:
            to_return = {"optimizer": u_optimizer}
        else:
            assert hasattr(
                self.hparams.training_args.lightning_model_args, "lr_scheduler_args"
            ), "Must provide lr_scheduler_args if using a scheduler"
            if (
                self.hparams.training_args.lightning_model_args.lr_scheduler
                == "LinearWarmupCosineAnnealingLR"
            ):
                u_scheduler = getattr(
                    pl_bolts.optimizers.lr_scheduler,
                    self.hparams.training_args.lightning_model_args.lr_scheduler,
                )
            else:
                u_scheduler = getattr(
                    torch.optim.lr_scheduler,
                    self.hparams.training_args.lightning_model_args.lr_scheduler,
                )
            u_scheduler = u_scheduler(
                u_optimizer,
                **self.hparams.training_args.lightning_model_args.lr_scheduler_args,
            )
            lr_scheduler_config = {
                "scheduler": u_scheduler,
                "interval": self.hparams.training_args.lightning_model_args.interval,
                "monitor": self.hparams.training_args.lightning_model_args.lr_schedule_monitor,
            }
            to_return = {"optimizer": u_optimizer, "lr_scheduler": lr_scheduler_config}
        return to_return

    def _shared_eval(self, batch, batch_idx, prefix):
        x, y = batch
        # print(x[0].shape, y[0].shape)
        loss = self.model.get_loss(x, y, self.loss_fn)
        metrics = {f"{prefix}/loss": loss}
        self.log_dict(metrics, on_step=True, on_epoch=True, sync_dist=True)
        return loss

    def training_step(self, batch, batch_idx):
        return self._shared_eval(batch, batch_idx, "train")

    def validation_step(self, batch, batch_idx):
        with torch.enable_grad():
            return self._shared_eval(batch, batch_idx, "validation")

    def test_step(self, batch, batch_idx):
        with torch.enable_grad():
            return self._shared_eval(batch, batch_idx, "test")

    def on_before_optimizer_step(self, optimizer):
        # Track gradient norms here
        norms = grad_norm(self.model, norm_type=2)
        self.log_dict(norms)

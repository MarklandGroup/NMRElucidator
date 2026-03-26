import torch
from torch.utils.data import DataLoader
from nmr.data import create_dataset
from nmr.data import dataset_base as collates
import os
import hydra
from nmr.scripts.top_level_utils import (
    seed_worker,
    dtype_convert,
    split_data_subsets,
    specific_update,
)
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint, LearningRateMonitor
from lightning.pytorch.loggers import TensorBoardLogger
from nmr.models.lightning_module import LightningModel
from omegaconf import OmegaConf
from lightning.pytorch.strategies import FSDPStrategy
from loguru import logger as log


@hydra.main(version_base="1.3", config_path="cfgs", config_name="training")
def main(cfg) -> None:
    log.info("Parsing arguments...")
    global_args = cfg["global_args"]
    dataset_args = cfg["data"]
    model_args = cfg["model"]
    training_args = cfg["training"]

    L.seed_everything(**global_args["seed_args"])

    dtype, device = (
        dtype_convert(global_args["dtype"]),
        None,
    )  # Device handled by ptl trainer

    # FH: Toggle between this mode and a different mode which combines validation from
    # dataset 2 and training from dataset 1, useful only for early stopping. Control this
    # through the training_mode_toggle argument, for now add it in via hydra override syntax to
    # avoid breaking existing code. Default is standard. This affects how the dataloaders
    # are set up.
    training_mode_toggle = training_args.get("training_mode_toggle", "standard")

    assert training_mode_toggle in ["standard", "cross_dataset_val"], (
        "Invalid training mode toggle specified"
    )

    if training_mode_toggle == "standard":
        dataset, updated_dataset_args = create_dataset(dataset_args, dtype, device)

        if isinstance(dataset, list):
            if len(dataset) > 1:
                # TODO: Supporting multiple datasets will likely require a lightning datamodule
                #   approach, but that is not implemented yet
                raise ValueError("Multiple datasets not supported yet")
            dataset = dataset[0]

        size_dict = dataset.get_sizes()
        token_dict = dataset.get_ctrl_tokens()
        max_len_dict = dataset.get_max_seq_len()
        total_dict = {**size_dict, **token_dict, **max_len_dict}
        # Fix target pad token as ignore index
        tgt_pad_token = total_dict["tgt_pad_token"]
        total_dict["ignore_index"] = (
            tgt_pad_token if tgt_pad_token is not None else -100
        )
        total_dict["seed"] = global_args["seed_args"]["seed"]

        log.info("Setting up dataloaders...")
        if len(training_args["splits"]) > 1:
            raise ValueError("Multiple splits not supported yet")
        splits = training_args["splits"][0]
        train_set, val_set, test_set = split_data_subsets(
            dataset,
            splits,
            training_args["train_size"],
            training_args["val_size"],
            training_args["test_size"],
        )

        # Get a collate function, if specified, for the dataloader
        collate_fn = dataset_args["collate_fn"]
        if collate_fn is not None:
            collate_fn = getattr(collates, collate_fn)
        else:
            collate_fn = None

        g = torch.Generator()
        g.manual_seed(0)

        train_loader = DataLoader(
            train_set,
            worker_init_fn=seed_worker,
            collate_fn=collate_fn,
            generator=g,
            shuffle=True,
            **training_args["dloader_args"],
        )
        val_loader = DataLoader(
            val_set,
            worker_init_fn=seed_worker,
            collate_fn=collate_fn,
            generator=g,
            shuffle=False,
            **training_args["dloader_args"],
        )
        # test_loader = DataLoader(test_set, worker_init_fn=seed_worker, collate_fn=collate_fn,
        #                          generator=g, shuffle=False, **training_args['dloader_args'])

    elif training_mode_toggle == "cross_dataset_val":
        dataset, updated_dataset_args = create_dataset(dataset_args, dtype, device)

        assert isinstance(dataset, list)
        assert len(dataset) == 2, (
            "Cross-dataset validation requires exactly two datasets"
        )
        master_train_set, master_val_set = dataset
        size_dict = master_train_set.get_sizes()
        token_dict = master_train_set.get_ctrl_tokens()
        max_len_dict = master_train_set.get_max_seq_len()
        total_dict = {**size_dict, **token_dict, **max_len_dict}
        # Fix target pad token as ignore index
        tgt_pad_token = total_dict["tgt_pad_token"]
        total_dict["ignore_index"] = (
            tgt_pad_token if tgt_pad_token is not None else -100
        )
        total_dict["seed"] = global_args["seed_args"]["seed"]
        log.info("Setting up dataloaders...")
        assert len(training_args["splits"]) == 2, (
            "Splitting file required for each dataset!"
        )

        train_splits = training_args["splits"][0]
        val_splits = training_args["splits"][1]
        true_train_set, _, _ = split_data_subsets(
            master_train_set,
            train_splits,
            training_args["train_size"],
            training_args["val_size"],
            training_args["test_size"],
        )

        _, true_val_set, _ = split_data_subsets(
            master_val_set,
            val_splits,
            training_args["train_size"],
            training_args["val_size"],
            training_args["test_size"],
        )

        # Get a collate function, if specified, for the dataloader
        collate_fn = dataset_args["collate_fn"]
        if collate_fn is not None:
            collate_fn = getattr(collates, collate_fn)
        else:
            collate_fn = None

        g = torch.Generator()
        g.manual_seed(0)

        train_loader = DataLoader(
            true_train_set,
            worker_init_fn=seed_worker,
            collate_fn=collate_fn,
            generator=g,
            shuffle=True,
            **training_args["dloader_args"],
        )
        val_loader = DataLoader(
            true_val_set,
            worker_init_fn=seed_worker,
            collate_fn=collate_fn,
            generator=g,
            shuffle=False,
            **training_args["dloader_args"],
        )
        # test_loader = DataLoader(test_set, worker_init_fn=seed_worker, collate_fn=collate_fn,
        #                          generator=g, shuffle=False, **training_args['dloader_args'])

    # Update model args
    model_args = specific_update(model_args, total_dict)
    # Update training args
    training_args = specific_update(training_args, total_dict)

    # Save top k checkpoints based on metric
    top_n_checkpoint_callback = ModelCheckpoint(
        **training_args["lightning_model_args"]["top_n_checkpoint_args"]
    )
    # Save the model every epoch as a restart
    restart_checkpoint_callback = ModelCheckpoint(
        **training_args["lightning_model_args"]["restart_checkpoint_args"]
    )
    # By saving the best model based on the monitoring metric, we take the guesswork out of
    #   selecting the best model during inference + evaluation time
    best_checkpoint_callback = ModelCheckpoint(
        **training_args["lightning_model_args"]["best_checkpoint_args"]
    )
    # Monitor the learning rate, especially when using a scheduler
    lr_monitor = LearningRateMonitor(
        **training_args["lightning_model_args"]["lr_monitor_args"]
    )

    # Allow specification of which callbacks to include at this point
    #   e.g. if we want to include lr_monitor, we can add it to the list
    selected_callbacks = training_args["lightning_model_args"]["callbacks_to_include"]
    assert all(
        [
            cb
            in [
                "lr_monitor",
                "top_n_checkpoint",
                "restart_checkpoint",
                "best_checkpoint",
            ]
            for cb in selected_callbacks
        ]
    ), "Invalid callback name specified"
    assert not (
        ("best_checkpoint" in selected_callbacks)
        and ("top_n_checkpoint" in selected_callbacks)
    ), "Cannot have top-n checkpoint callback alongside best checkpoint callback"
    retained_callbacks = []
    # Check that sequence of callbacks included are valid, i.e. cannot have top-10 checkpoint callback alongside
    #   best checkpoint callback
    for cb_name in training_args["lightning_model_args"]["callbacks_to_include"]:
        if cb_name == "lr_monitor":
            retained_callbacks.append(lr_monitor)
        elif cb_name == "top_n_checkpoint":
            retained_callbacks.append(top_n_checkpoint_callback)
        elif cb_name == "restart_checkpoint":
            retained_callbacks.append(restart_checkpoint_callback)
        elif cb_name == "best_checkpoint":
            retained_callbacks.append(best_checkpoint_callback)

    logger = TensorBoardLogger(save_dir="./")
    lightning_model = LightningModel(model_args=model_args, training_args=training_args)

    if global_args["ngpus"] != 0:
        if training_args["trainer_args"]["strategy"] == "fsdp":
            training_args["trainer_args"]["strategy"] = FSDPStrategy(
                sharding_strategy="FULL_SHARD"
            )
        trainer = L.Trainer(
            logger=logger, callbacks=retained_callbacks, **training_args["trainer_args"]
        )
    else:
        trainer = L.Trainer(
            logger=logger, callbacks=retained_callbacks, **training_args["trainer_args"]
        )

    if trainer.global_rank == 0:
        train_folder_name = trainer.logger.log_dir
        os.makedirs(train_folder_name, exist_ok=True)
        tot_config = {
            "global_args": global_args,
            "data": updated_dataset_args,
            "model": model_args,
            "training": training_args,
        }
        OmegaConf.save(tot_config, f"{train_folder_name}/config.yaml")
        if training_mode_toggle == "standard":
            dataset.save_smiles_alphabet(train_folder_name)
        elif training_mode_toggle == "cross_dataset_val":
            dataset[0].save_smiles_alphabet(train_folder_name)

    trainer.fit(
        lightning_model,
        train_loader,
        val_loader,
        ckpt_path=training_args["restart_ckpt"]
        if training_args["restart_ckpt"] is not None
        else None,
    )

    # No testing! Breaks things, e.g. see https://github.com/pytorch/pytorch/issues/100069
    # trainer.test(lightning_model, test_loader)

#!/bin/bash
#SBATCH -q LocalQ*
#SBATCH -N 1
#SBATCH --gpus-per-node=1
#SBATCH -c 32
#SBATCH -t 2400:00:00
#SBATCH -J regular_r2s8192


source ~/NMRElucidator/.venv/bin/activate
cd $SLURM_SUBMIT_DIR
PREFIX="/path/to/dataset" #REPLACE_ME

# Example of file for training and inference of regular multitask model. Fields marked with
# REPLACE_ME are to be replaced with the appropriate file paths.

nmr_train_lightning "global_args.ngpus=1"\
                        "data=substructure_to_structure"\
REPLACE_ME              "data.spectra_file=['${PREFIX}/spectra.h5']"\
REPLACE_ME              "data.label_file=['/path/to/fingerprints.h5']"\
REPLACE_ME              "data.smiles_file=['${PREFIX}/smiles.npy']"\
                        "data.collate_fn=null"\
                        "model=transformer"\
                        "training=substructure_to_structure"\
REPLACE_ME              "training.splits=['${PREFIX}/split_indices.p']"\
                        "training.dloader_args.batch_size=256"\
                        "training.lightning_model_args.optimizer_args.lr=0.00008"\
                        "training.lightning_model_args.optimizer_args.weight_decay=1e-5"\
                        "training.restart_ckpt=null"\
                        "training.loss_fn=WrappedCrossEntropyLoss"\
                        "training.trainer_args.max_epochs=500"\
                        "training.trainer_args.devices=1"\

mkdir -p inference_results
nmr_infer "global_args.ngpus=1" \
              "global_args.savedir=inference_results"\
              "data=substructure_to_structure"\
REPLACE_ME    "data.spectra_file=['${PREFIX}/spectra.h5']"\
REPLACE_ME    "data.label_file=['/path/to/fingerprints.h5']"\
REPLACE_ME    "data.smiles_file=['${PREFIX}/smiles.npy']"\
              "data.collate_fn=null"\
              "model=transformer"\
              "inference=substructure_to_structure"\
REPLACE_ME    "inference.model_selection=lightning_logs/version_0/checkpoints/best_checkpoint.ckpt"\
REPLACE_ME    "inference.splits=['${PREFIX}/split_indices.p']"\
              "inference.dloader_args.batch_size=2048"\
REPLACE_ME    "inference.run_inference_args.pred_gen_opts.alphabet=lightning_logs/version_0/alphabet.npy"\
              "++local_rank=0"\
              "++n_procs=1"\

nmr_analyze "global_args.ngpus=1" \
                "global_args.savedir=inference_results"\
                "analysis=structure" \
REPLACE_ME      "analysis.f_addn_args.substructures=/path/to/substructures.pkl"\

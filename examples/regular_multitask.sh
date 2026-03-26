#!/bin/bash
#SBATCH -q LocalQ*
#SBATCH -N 1
#SBATCH --gpus-per-node=1
#SBATCH -c 32
#SBATCH -t 2400:00:00
#SBATCH -J r2s8192

source ~/NMRElucidator/.venv/bin/activate
cd $SLURM_SUBMIT_DIR

# Example of file for training and inference of regular multitask model. Fields marked with
# REPLACE_ME are to be replaced with the appropriate file paths.

nmr_train_lightning "global_args.ngpus=1"\
                        "data=spectrum_to_structure"\
REPLACE_ME              "data.spectra_file=['/path/to/spectra.h5']"\
REPLACE_ME              "data.label_file=['/path/to/substructures.h5']"\
REPLACE_ME              "data.smiles_file=['/path/to/smiles.npy']"\
REPLACE_ME              "data.dataset_args.alphabet='/path/to/alphabet.npy'" \
                        "model=multitask_model"\
REPLACE_ME              "model.model_args.structure_model_ckpt=/path/to/pretrained_structure_model.pt"\
                        "training=spectrum_to_structure"\
REPLACE_ME              "training.splits=['/path/to/split_indices.p']"\
                        "training.restart_ckpt=null"\
                        "training.loss_fn=WrappedMultitaskLoss"\
                        "training.trainer_args.max_epochs=1200"\
                        "training.trainer_args.devices=1"\

mkdir -p structure_inference_results
nmr_infer "global_args.ngpus=1" \
              "global_args.savedir=structure_inference_results"\
              "data=spectrum_to_structure" \
REPLACE_ME    "data.spectra_file=['/path/to/spectra.h5']"\
REPLACE_ME    "data.label_file=['/path/to/substructures.h5']"\
REPLACE_ME    "data.smiles_file=['/path/to/smiles.npy']"\
REPLACE_ME    "data.dataset_args.alphabet='/path/to/alphabet.npy'" \
              "model=multitask_model"\
REPLACE_ME    "model.model_args.structure_model_ckpt=/path/to/pretrained_structure_model.pt"\
              "inference=spectrum_to_structure"\
REPLACE_ME    "inference.model_selection=lightning_logs/version_0/checkpoints/best_checkpoint.ckpt"\
REPLACE_ME    "inference.splits=['/path/to/split_indices.p']"\
              "inference.dloader_args.batch_size=2048"\
REPLACE_ME    "inference.run_inference_args.pred_gen_opts.alphabet=lightning_logs/version_0/alphabet.npy"\
              "++local_rank=0"\
              "++n_procs=1"\

#Run analysis for structures
nmr_analyze "global_args.savedir=structure_inference_results" \
                "analysis=structure" \
REPLACE_ME      "analysis.f_addn_args.substructures=/path/to/substructures.pkl"\


mkdir -p substruct_inference_results
nmr_infer "global_args.ngpus=1" \
              "global_args.savedir=substruct_inference_results"\
              "data=spectrum_to_structure" \
REPLACE_ME    "data.spectra_file=['/path/to/spectra.h5']"\
REPLACE_ME    "data.label_file=['/path/to/substructures.h5']"\
REPLACE_ME    "data.smiles_file=['/path/to/smiles.npy']"\
REPLACE_ME    "data.dataset_args.alphabet='/path/to/alphabet.npy'" \
              "model=multitask_model"\
REPLACE_ME    "model.model_args.structure_model_ckpt=/path/to/pretrained_structure_model.pt"\
              "inference=spectrum_to_substructure"\
REPLACE_ME    "inference.model_selection=lightning_logs/version_0/checkpoints/best_checkpoint.ckpt"\
REPLACE_ME    "inference.splits=['/path/to/split_indices.p']"\
              "inference.dloader_args.batch_size=2048"\
              "++local_rank=0"\
              "++n_procs=1"\

#Run analysis for substructures
nmr_analyze "global_args.savedir=substruct_inference_results" \
                "analysis=substructure" \
                "++analysis.f_addn_args.apply_sigmoid_preds=true" \

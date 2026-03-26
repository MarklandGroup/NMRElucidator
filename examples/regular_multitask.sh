#!/bin/bash
#SBATCH -q LocalQ*
#SBATCH -N 1
#SBATCH --gpus-per-node=1
#SBATCH -c 32
#SBATCH -t 2400:00:00
#SBATCH -J r2s8192

source ~/NMR2StructDev/.venv/bin/activate
cd $SLURM_SUBMIT_DIR

# Example of file for training and inference of regular multitask model. Fields marked with 
# REPLACE_ME are to be replaced with the appropriate file paths.

DEV_nmr_train_lightning "global_args.ngpus=1"\
                        "data=spectrum_to_structure"\
REPLACE_ME              "data.spectra_file=['/data2/scratch/frankhu/NMRExps/MNOVA_recomputed_spectra_batched/recomputed_data/no_stereochem_version_V2/recomp_147k_spectra_cnmr_80.h5']"\
REPLACE_ME              "data.label_file=['/data2/scratch/frankhu/NMRExps/MNOVA_recomputed_spectra_batched/recomputed_data/no_stereochem_version_V2/no_stereochem_147k_substructures.h5']"\
REPLACE_ME              "data.smiles_file=['/data2/scratch/frankhu/NMRExps/MNOVA_recomputed_spectra_batched/recomputed_data/no_stereochem_version_V2/no_stereochem_147k_smiles.npy']"\
REPLACE_ME              "data.dataset_args.alphabet='/data2/scratch/frankhu/NMRExps/040525DecoupledTransformerTest/regular_r2s8192/lightning_logs/version_0/alphabet.npy'" \
                        "model=multitask_model"\
REPLACE_ME              "model.model_args.structure_model_ckpt=/data2/scratch/frankhu/NMRExps/040525DecoupledTransformerTest/regular_r2s8192/lightning_logs/version_0/checkpoints/best_checkpoint_prepped.pt"\
                        "training=spectrum_to_structure"\
REPLACE_ME              "training.splits=['/data2/scratch/frankhu/NMRExps/MNOVA_recomputed_spectra_batched/recomputed_data/no_stereochem_version_V2/no_stereochem_147k_split_indices.p']"\
                        "training.restart_ckpt=null"\
                        "training.loss_fn=WrappedMultitaskLoss"\
                        "training.trainer_args.max_epochs=1200"\
                        "training.trainer_args.devices=1"\

mkdir -p structure_inference_results
DEV_nmr_infer "global_args.ngpus=1" \
              "global_args.savedir=structure_inference_results"\
              "data=spectrum_to_structure" \
REPLACE_ME    "data.spectra_file=['/data2/scratch/frankhu/NMRExps/MNOVA_recomputed_spectra_batched/recomputed_data/no_stereochem_version_V2/recomp_147k_spectra_cnmr_80.h5']"\
REPLACE_ME    "data.label_file=['/data2/scratch/frankhu/NMRExps/MNOVA_recomputed_spectra_batched/recomputed_data/no_stereochem_version_V2/no_stereochem_147k_substructures.h5']"\
REPLACE_ME    "data.smiles_file=['/data2/scratch/frankhu/NMRExps/MNOVA_recomputed_spectra_batched/recomputed_data/no_stereochem_version_V2/no_stereochem_147k_smiles.npy']"\
REPLACE_ME    "data.dataset_args.alphabet='/data2/scratch/frankhu/NMRExps/040525DecoupledTransformerTest/regular_r2s8192/lightning_logs/version_0/alphabet.npy'" \
              "model=multitask_model"\
REPLACE_ME    "model.model_args.structure_model_ckpt=/data2/scratch/frankhu/NMRExps/040525DecoupledTransformerTest/regular_r2s8192/lightning_logs/version_0/checkpoints/best_checkpoint_prepped.pt"\
              "inference=spectrum_to_structure"\
REPLACE_ME    "inference.model_selection=lightning_logs/version_0/checkpoints/best_checkpoint.ckpt"\
REPLACE_ME    "inference.splits=['/data2/scratch/frankhu/NMRExps/MNOVA_recomputed_spectra_batched/recomputed_data/no_stereochem_version_V2/no_stereochem_147k_split_indices.p']"\
              "inference.dloader_args.batch_size=2048"\
REPLACE_ME    "inference.run_inference_args.pred_gen_opts.alphabet=lightning_logs/version_0/alphabet.npy"\
              "++local_rank=0"\
              "++n_procs=1"\

#Run analysis for structures
DEV_nmr_analyze "global_args.savedir=structure_inference_results" \
                "analysis=structure" \
REPLACE_ME      "analysis.f_addn_args.substructures=/home/frankhu/NMRNewExps/h5data/substructures_957.pkl"\


mkdir -p substruct_inference_results
DEV_nmr_infer "global_args.ngpus=1" \
              "global_args.savedir=substruct_inference_results"\
              "data=spectrum_to_structure" \
REPLACE_ME    "data.spectra_file=['/data2/scratch/frankhu/NMRExps/MNOVA_recomputed_spectra_batched/recomputed_data/no_stereochem_version_V2/recomp_147k_spectra_cnmr_80.h5']"\
REPLACE_ME    "data.label_file=['/data2/scratch/frankhu/NMRExps/MNOVA_recomputed_spectra_batched/recomputed_data/no_stereochem_version_V2/no_stereochem_147k_substructures.h5']"\
REPLACE_ME    "data.smiles_file=['/data2/scratch/frankhu/NMRExps/MNOVA_recomputed_spectra_batched/recomputed_data/no_stereochem_version_V2/no_stereochem_147k_smiles.npy']"\
REPLACE_ME    "data.dataset_args.alphabet='/data2/scratch/frankhu/NMRExps/040525DecoupledTransformerTest/regular_r2s8192/lightning_logs/version_0/alphabet.npy'" \
              "model=multitask_model"\
REPLACE_ME    "model.model_args.structure_model_ckpt=/data2/scratch/frankhu/NMRExps/040525DecoupledTransformerTest/regular_r2s8192/lightning_logs/version_0/checkpoints/best_checkpoint_prepped.pt"\
              "inference=spectrum_to_substructure"\
REPLACE_ME    "inference.model_selection=lightning_logs/version_0/checkpoints/best_checkpoint.ckpt"\
REPLACE_ME    "inference.splits=['/data2/scratch/frankhu/NMRExps/MNOVA_recomputed_spectra_batched/recomputed_data/no_stereochem_version_V2/no_stereochem_147k_split_indices.p']"\
              "inference.dloader_args.batch_size=2048"\
              "++local_rank=0"\
              "++n_procs=1"\ 

#Run analysis for substructures
DEV_nmr_analyze "global_args.savedir=substruct_inference_results" \
                "analysis=substructure" \
                "++analysis.f_addn_args.apply_sigmoid_preds=true" \


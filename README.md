# Pushing the limits of one-dimensional NMR spectroscopy for automated structure elucidation using artificial intelligence

Official implementation of:

**Pushing the limits of one-dimensional NMR spectroscopy for automated structure elucidation using artificial intelligence**

Frank Hu, Jonathan M. Tubb, Dimitris Argyropoulos, Sergey Golotvin, Mikhail Elyashberg, Grant M. Rotskoff, Matthew W. Kanan, and Thomas E. Markland

**Abstract:** One-dimensional NMR spectroscopy is one of the most widely used techniques for the characterization of organic compounds and natural products. For molecules with up to 36 non-hydrogen atoms, the number of possible structures has been estimated to range from 10<sup>20</sup> − 10<sup>60</sup>. The task of determining the structure (formula and connectivity) of a molecule of this size using only its one-dimensional <sup>1</sup>H and/or <sup>13</sup>C NMR spectrum, i.e. de novo structure generation, thus appears completely intractable. Here we show how it is possible to achieve this task for systems with up to 40 non-hydrogen atoms across the full elemental coverage typically encountered in organic chemistry (C, N, O, H, P, S, Si, B, and the halogens) using a deep learning framework, thus covering a vast portion of the drug-like chemical space. Leveraging insights from natural language processing, we show that our transformer-based architecture predicts the correct molecule with 60.4% accuracy within the first 15 predictions using only the 1H and 13C NMR spectra, thus overcoming the combinatorial growth of the chemical space while also being extensible to experimental data via fine-tuning.

JCIM version: https://pubs.acs.org/doi/full/10.1021/acs.jcim.6c00905

Arxiv version: https://arxiv.org/abs/2512.18531

# Building the environment with uv
Make sure you have [uv](https://docs.astral.sh/uv/getting-started/installation/) installed. Once you have that done, do the following steps:
```
>>> git clone git@github.com:FranklinHu1/NMR2StructDev.git
>>> cd NMRElucidator
>>> uv venv --python 3.11.7
>>> source .venv/bin/activate
>>> uv pip install lightning
>>> uv pip install lightning-bolts
>>> uv pip install torch==2.4.0 #Fix the versioning here
>>> uv pip install torchvision==0.19.0
>>> uv pip install loguru
>>> uv pip install einops
>>> uv pip install pandas
>>> uv pip install pre-commit
>>> pre-commit install
>>> uv add --dev ruff
```

**Note:** `lightning-bolts` requires `pkg_resources` from `setuptools`. On Python 3.11 with newer `setuptools` (≥71), this may be missing. If you encounter `ModuleNotFoundError: No module named 'pkg_resources'`, fix it with:
```
>>> uv pip install "setuptools<71"
```

# Training a 1H + 13C NMR Model

## Data Preparation

Training requires precomputed HDF5 shards for inputs and targets. Organize your experiment directory as follows:

```
experiment_dir/
├── data/
│   ├── all_inputs/      # precomputed input HDF5 shards (one per data shard)
│   └── all_targets/     # precomputed target HDF5 shards (one per data shard)
├── metadata/
│   ├── canonicalized_no_stereo_merged_smiles_alpahbet.npy   # SMILES alphabet (201 tokens)
│   └── ACD_2M_repartitioning_on_smaller_147k_dataset_new_splits.pkl  # train/val/test splits
└── init_ckpt/
    └── best_checkpoint_converted.ckpt   # pretrained checkpoint to initialize from (Lightning format)
```

The init checkpoint must be in Lightning format (state dict with `model.` prefix). To convert a raw PyTorch checkpoint:
```python
import torch
ckpt = torch.load("model.pt", map_location="cpu")
new_state_dict = {"state_dict": {f"model.{k}": v for k, v in ckpt["model_state_dict"].items()}}
torch.save(new_state_dict, "best_checkpoint_converted.ckpt")
```

## Training Script

Below is a complete example for training the multitask 1H + 13C model with continuous 13C embedding (d_model=1024, 8 encoder/decoder layers):

```bash
#!/bin/bash
source ~/NMRElucidator/.venv/bin/activate
cd /path/to/experiment_dir

export CUDA_VISIBLE_DEVICES=0  # set to your GPU index

# Continuous 13C NMR embedding settings
MODEL_CNMR_EMBEDDING_METHOD=continuous
NUM_C_FEATURES=40        # max number of carbon shifts
MAX_C_SHIFT=350          # max observable shift (ppm)
MIN_C_SHIFT=-250         # min observable shift (ppm)

nmr_train_lightning \
    "global_args.ngpus=1" \
    "data=precomputed" \
    "data.input_data=data/all_inputs" \
    "data.target_data=data/all_targets" \
    "data.data_mode=sharded" \
    "data.collate_fn=sharded_dataset_collate_fn" \
    "data.collate_data=True" \
    "model=multitask_model" \
    "model.model_args.src_embed_options.d_model=1024" \
    "model.model_args.src_embed_options.n_cnmr_features=${NUM_C_FEATURES}" \
    "++model.model_args.src_embed_options.cnmr_embedding_method=${MODEL_CNMR_EMBEDDING_METHOD}" \
    "++model.model_args.src_embed_options.cnmr_max_shift=${MAX_C_SHIFT}" \
    "++model.model_args.src_embed_options.cnmr_min_shift=${MIN_C_SHIFT}" \
    "model.model_args.substructure_model_args.d_model=1024" \
    "model.model_args.substructure_model_args.dim_feedforward=2048" \
    "model.model_args.substructure_model_args.d_out=2826" \
    "model.model_args.substructure_model_args.output_head_opts.d_model=1024" \
    "model.model_args.substructure_model_args.output_head_opts.d_out=2826" \
    "model.model_args.substructure_model_args.pooler_opts.d_model=1024" \
    "model.model_args.structure_model_args.d_model=1024" \
    "model.model_args.structure_model_args.dim_feedforward=2048" \
    "++model.model_args.structure_model_args.num_encoder_layers=8" \
    "++model.model_args.structure_model_args.num_decoder_layers=8" \
    "model.model_args.structure_model_args.target_size=204" \
    "model.model_args.structure_model_args.tgt_pad_token=201" \
    "model.model_args.structure_model_ckpt=init_ckpt/best_checkpoint_converted.ckpt" \
    "training=spectrum_to_structure" \
    "training.splits=['metadata/ACD_2M_repartitioning_on_smaller_147k_dataset_new_splits.pkl']" \
    "training.lightning_model_args.optimizer=AdamW" \
    "training.restart_ckpt=null" \
    "training.loss_fn=WrappedMultitaskLoss" \
    "training.trainer_args.max_steps=100000" \
    "training.trainer_args.max_epochs=10000" \
    "++training.trainer_args.val_check_interval=1000" \
    "training.trainer_args.devices=1" \
    "training.trainer_args.precision=32-true" \
    "++training.trainer_args.gradient_clip_val=1.0" \
    "++training.trainer_args.gradient_clip_algorithm=norm" \
    "training.dloader_args.batch_size=128" \
    "++training.dloader_args.num_workers=16"
```

Key arguments:
- `data.data_mode=sharded`: required when `all_inputs/` and `all_targets/` contain multiple HDF5 shards
- `data.collate_fn=sharded_dataset_collate_fn`: required collate function for sharded datasets
- `model.model_args.structure_model_args.target_size=204`: SMILES alphabet has 201 tokens (0–200) + pad(201), start(202), stop(203)
- `model.model_args.structure_model_args.tgt_pad_token=201`: padding token index
- `model.model_args.substructure_model_args.d_out=2826`: number of substructure classes

Checkpoints are saved to `lightning_logs/version_N/checkpoints/` as `best_checkpoint.ckpt` and `RESTART_checkpoint.ckpt`.

To resume training from a checkpoint, set:
```
"training.restart_ckpt=lightning_logs/version_N/checkpoints/RESTART_checkpoint.ckpt"
```

# Running Inference

## Inference Script

```bash
#!/bin/bash
source ~/NMRElucidator/.venv/bin/activate
cd /path/to/experiment_dir

export CUDA_VISIBLE_DEVICES=0  # set to your GPU index

# Must match the settings used during training
MODEL_CNMR_EMBEDDING_METHOD=continuous
NUM_C_FEATURES=40
MAX_C_SHIFT=350
MIN_C_SHIFT=-250

mkdir -p inference_results

nmr_infer \
    "global_args.ngpus=1" \
    "global_args.savedir=inference_results" \
    "data=precomputed" \
    "data.input_data=data/all_inputs" \
    "data.target_data=data/all_targets" \
    "data.data_mode=sharded" \
    "data.collate_fn=sharded_dataset_collate_fn" \
    "data.collate_data=True" \
    "model=multitask_model" \
    "model.model_args.src_embed_options.d_model=1024" \
    "model.model_args.src_embed_options.n_cnmr_features=${NUM_C_FEATURES}" \
    "++model.model_args.src_embed_options.cnmr_embedding_method=${MODEL_CNMR_EMBEDDING_METHOD}" \
    "++model.model_args.src_embed_options.cnmr_max_shift=${MAX_C_SHIFT}" \
    "++model.model_args.src_embed_options.cnmr_min_shift=${MIN_C_SHIFT}" \
    "model.model_args.substructure_model_args.d_model=1024" \
    "model.model_args.substructure_model_args.dim_feedforward=2048" \
    "model.model_args.substructure_model_args.d_out=2826" \
    "model.model_args.substructure_model_args.output_head_opts.d_model=1024" \
    "model.model_args.substructure_model_args.output_head_opts.d_out=2826" \
    "model.model_args.substructure_model_args.pooler_opts.d_model=1024" \
    "model.model_args.structure_model_args.d_model=1024" \
    "model.model_args.structure_model_args.dim_feedforward=2048" \
    "++model.model_args.structure_model_args.num_encoder_layers=8" \
    "++model.model_args.structure_model_args.num_decoder_layers=8" \
    "model.model_args.structure_model_args.target_size=204" \
    "model.model_args.structure_model_args.tgt_pad_token=201" \
    "model.model_args.structure_model_ckpt=null" \
    "inference=spectrum_to_structure" \
    "inference.model_selection=path/to/best_checkpoint.ckpt" \
    "inference.splits=['metadata/ACD_2M_repartitioning_on_smaller_147k_dataset_new_splits.pkl']" \
    "inference.dloader_args.batch_size=256" \
    "++inference.run_inference_args.pred_gen_opts.alphabet=metadata/canonicalized_no_stereo_merged_smiles_alpahbet.npy" \
    "++local_rank=0" \
    "++n_procs=1"
```

Key arguments:
- `model.model_args.structure_model_ckpt=null`: must be set to `null` for inference (the full model is loaded from the Lightning checkpoint; no sub-model init checkpoint is needed)
- `inference.model_selection`: path to the Lightning checkpoint (`.ckpt` file)
- `++local_rank=0` and `++n_procs=N`: subdivide the dataset into N chunks and infer only chunk `local_rank`. Use this to parallelize inference across multiple processes/nodes, e.g. `n_procs=20` for 20 parallel jobs
- `inference.dloader_args.batch_size`: reduce if GPU runs out of memory (256 works for a ~80 GB GPU)

Inference outputs are saved to `inference_results/` as HDF5 files named `predictions_dataset_{split}_{rank}.h5`. Each file contains:
- `test/predictions`: shape `(N, K)` — top-K SMILES predictions per molecule (object array)
- `test/scores`: shape `(N, K)` — log-likelihood scores for each prediction
- `test/targets`: shape `(N,)` — ground truth SMILES strings

## Analyzing Inference Results

After inference, run `nmr_analyze` to compute accuracy metrics and structure quality:

```bash
cd /path/to/experiment_dir
source ~/NMRElucidator/.venv/bin/activate

nmr_analyze \
    "global_args.savedir=inference_results" \
    "analysis=structure" \
    "analysis.f_addn_args.substructures=metadata/substructure_3K_strings.pkl"
```

This reads all `predictions_dataset_0_[0-9]+.h5` files in `savedir` and produces `processed_predictions.h5` with per-molecule metrics. The analysis script also computes overall top-K accuracy across all molecules.

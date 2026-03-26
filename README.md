# Pushing the limits of one-dimensional NMR spectroscopy for automated structure elucidation using artificial intelligence

Official implementation of:

**Pushing the limits of one-dimensional NMR spectroscopy for automated structure elucidation using artificial intelligence**

Frank Hu, Jonathan M. Tubb, Dimitris Argyropoulos, Sergey Golotvin, Mikhail Elyashberg, Grant M. Rotskoff, Matthew W. Kanan, and Thomas E. Markland

**Abstract:** One-dimensional NMR spectroscopy is one of the most widely used techniques for the characterization of organic compounds and natural products. For molecules with up to 36 non-hydrogen atoms, the number of possible structures has been estimated to range from 10<sup>20</sup> − 10<sup>60</sup>. The task of determining the structure (formula and connectivity) of a molecule of this size using only its one-dimensional <sup>1</sup>H and/or <sup>13</sup>C NMR spectrum, i.e. de novo structure generation, thus appears completely intractable. Here we show how it is possible to achieve this task for systems with up to 40 non-hydrogen atoms across the full elemental coverage typically encountered in organic chemistry (C, N, O, H, P, S, Si, B, and the halogens) using a deep learning framework, thus covering a vast portion of the drug-like chemical space. Leveraging insights from natural language processing, we show that our transformer-based architecture predicts the correct molecule with 60.4% accuracy within the first 15 predictions using only the 1H and 13C NMR spectra, thus overcoming the combinatorial growth of the chemical space while also being extensible to experimental data via fine-tuning.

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
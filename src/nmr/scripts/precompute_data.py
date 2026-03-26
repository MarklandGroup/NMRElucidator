# Module and entry point for precomputing datasets for use in training NMR elucidation models
import hydra
import nmr.data.tokenizer as tokenmodule
import nmr.data.input_generators as input_generators
import nmr.data.target_generators as target_generators
from nmr.data.dataset_base import HDF5Wrapper
from functools import reduce
from tqdm import tqdm
from typing import Callable
import numpy as np
from multiprocessing import Pool
import warnings
import h5py
import pickle
from rdkit import Chem
from loguru import logger as log
from omegaconf import OmegaConf


def determine_alphabet(smiles: list[str], tokenizer) -> list[str]:
    """Determines all unique tokens represented in a set of strings

    Args:
        smiles: list[str]
            List of SMILES strings to determine the alphabet over
        tokenizer: BasicSmilesTokenizer
            Tokenizer object used to find unique tokens from the strings

    Returns:
        alphabet: list[str]
            List of all unique tokens as determined from the given SMILES strings
    """
    token_sets = [set(tokenizer.tokenize(smi)) for smi in tqdm(smiles)]
    final_set = list(reduce(lambda x, y: x.union(y), token_sets))
    alphabet = sorted(final_set)
    return alphabet


def nonetype_correction(token_dict: dict) -> dict:
    for k, v in token_dict.items():
        if v is None:
            token_dict[k] = "null"
    return token_dict


def run_process_parallel(
    f: Callable,
    f_addn_args: dict[str],
    num_processes: int,
    valid_entries: list[bool],
    *data_args: tuple[np.ndarray],
) -> list:
    """Runs function f in parallel with num_processes processes

    Args:
        f: Callable
            Function to be run in parallel
        f_addn_args: dict[str]
            Additional keyword arguments required by f
        valid_entries: list[bool]
            List of booleans indicating which entries will be used in the computation.
            Arguments in the True positions should all have the same length, arguments in
            the false positions will be replaced with placeholder values.
        num_processes: int
            Number of processes to run in parallel
        data_args: tuple[np.ndarray]
            Arguments to be passed to f, should be a tuple of arrays.

    Returns:
        result: list
            List of results from running f in parallel over each chunk in data_args

    Notes:
        For data_args, if there is more than one array, then the arrays should have the
        same first dimension size and index correspondence between elements.
        For multiple arrays, it is assumed they are passed in the order that the
        elements would be passed to function f, i.e.

        ([x1, x2, x3, ...], [y1, y2, y3, ...], [z1, z2, z3, ...]) -> f(x1, y1, z1), f(x2, y2, z2), ...
    """
    assert len(data_args) > 0
    assert len(valid_entries) == len(data_args)

    # Length-check all arrays
    true_lengths = [len(x) for x, valid in zip(data_args, valid_entries) if valid]
    assert len(set(true_lengths)) == 1, (
        "All valid data arrays must have the same length"
    )
    log.info(f"True length of data arrays is {true_lengths[0]}")
    log.info("Correcting data arrays for parallel processing...")
    data_args = [
        x
        if valid
        else np.zeros(
            (true_lengths[0]),
        )
        for x, valid in zip(data_args, valid_entries)
    ]

    pool = Pool(processes=num_processes)
    if len(data_args) > 1:
        data_input = zip(*data_args)
        result = pool.starmap_async(f, data_input)
    else:
        result = pool.map_async(f, data_args[0])

    pool.close()
    pool.join()
    return result.get()


@hydra.main(version_base="1.3", config_path="cfgs", config_name="precompute")
def main(cfg) -> None:
    log.info("Parsing arguments...")
    precompute_args = cfg["precomputation"]

    # Some argument checking
    smiles_path = precompute_args["smiles_path"]
    spectra_path = precompute_args["spectra_path"]
    labels_path = precompute_args["substructure_labels_path"]
    assert smiles_path is not None, "SMILES path must be provided"
    assert (spectra_path is not None) or (labels_path is not None), (
        "Either spectra or labels path must be provided"
    )
    if ("alphabet" not in precompute_args) or (precompute_args["alphabet"] is None):
        warnings.warn(
            "No alphabet provided, will determine alphabet from SMILES strings"
        )
        warnings.warn(
            "Note that for sharded datasets, it is ideal to provide the alphabet"
        )
        alphabet = None
    else:
        log.info("Loading alphabet...")
        alphabet = np.load(precompute_args["alphabet"], allow_pickle=True)
        alphabet = [str(x) for x in alphabet]

    # Get the tokenizer
    try:
        tokenizer = getattr(tokenmodule, precompute_args["tokenizer"])()
    except Exception:
        raise ValueError(f"Tokenizer {precompute_args['tokenizer']} not found")

    # Loading smiles and (optionally) canonicalize them, also need to determine the alphabet
    log.info("Loading SMILES strings...")
    if smiles_path.endswith(".npy"):
        smiles = np.load(smiles_path, allow_pickle=True)
        smiles = [smi.decode("utf-8") for smi in smiles]
    elif smiles_path.endswith(".h5"):
        smiles = h5py.File(smiles_path, "r")["smiles"]
        smiles = [smi.decode("utf-8") for smi in smiles]
    elif smiles_path.endswith(".pkl") or smiles_path.endswith(".p"):
        with open(smiles_path, "rb") as f:
            smiles = pickle.load(f)
    else:
        raise ValueError("Unsupported SMILES file format")

    if precompute_args["canonicalize"]:
        log.info("Canonicalizing SMILES strings...")
        smiles = [Chem.CanonSmiles(smi) for smi in tqdm(smiles)]

    if alphabet is None:
        log.info("Determining alphabet...")
        alphabet = determine_alphabet(smiles, tokenizer)

    # Load spectra and labels
    # Need to have placeholder values to ensure data is split correctly for multiprocessing
    if spectra_path is not None:
        spectra_h5 = h5py.File(spectra_path, "r")
        spectra = HDF5Wrapper(spectra_h5["spectra"])
    else:
        spectra = np.zeros((len(smiles)))
    if labels_path is not None:
        labels_h5 = h5py.File(labels_path, "r")
        labels = HDF5Wrapper(labels_h5["substructure_labels"])
    else:
        labels = np.zeros((len(smiles)))

    input_generator = getattr(input_generators, precompute_args["input_generator"])(
        spectra,
        labels,
        smiles,
        tokenizer,
        alphabet,
        precompute_args["eps"],
        **precompute_args["input_generator_addn_args"],
    )
    target_generator = getattr(target_generators, precompute_args["target_generator"])(
        spectra,
        labels,
        smiles,
        tokenizer,
        alphabet,
        precompute_args["eps"],
        **precompute_args["target_generator_addn_args"],
    )

    # Precompute the data
    log.info("Precomputing data...")
    num_processes = precompute_args["num_processes"]
    log.info("Starting parallel runs...")
    processed_inputs = run_process_parallel(
        input_generator.transform,
        {},
        num_processes,
        precompute_args["input_generator_valid_entries"],
        spectra,
        smiles,
        labels,
    )
    processed_targets = run_process_parallel(
        target_generator.transform,
        {},
        num_processes,
        precompute_args["target_generator_valid_entries"],
        spectra,
        smiles,
        labels,
    )

    if isinstance(processed_inputs[0], tuple):
        input_num_val = len(processed_inputs[0])
        input_dict = {
            str(k): np.array([x[k] for x in processed_inputs])
            for k in range(input_num_val)
        }
    else:
        input_dict = {"0": np.array(processed_inputs)}
    if isinstance(processed_targets[0], tuple):
        target_num_val = len(processed_targets[0])
        target_dict = {
            str(k): np.array([x[k] for x in processed_targets])
            for k in range(target_num_val)
        }
    else:
        target_dict = {"0": np.array(processed_targets)}

    # Get the metadata components
    input_tokens = input_generator.get_ctrl_tokens()
    target_tokens = target_generator.get_ctrl_tokens()
    src_stop_token, src_start_token, src_pad_token = input_tokens
    tgt_stop_token, tgt_start_token, tgt_pad_token = target_tokens
    src_token_dict = {
        "src_stop_token": src_stop_token,
        "src_start_token": src_start_token,
        "src_pad_token": src_pad_token,
    }
    tgt_token_dict = {
        "tgt_stop_token": tgt_stop_token,
        "tgt_start_token": tgt_start_token,
        "tgt_pad_token": tgt_pad_token,
    }
    # Maps None to string "null" to avoid issues with h5py
    src_token_dict = nonetype_correction(src_token_dict)
    tgt_token_dict = nonetype_correction(tgt_token_dict)
    source_size = input_generator.get_size()
    target_size = target_generator.get_size()
    max_src_len = input_generator.get_max_seq_len()
    max_tgt_len = target_generator.get_max_seq_len()

    # Save the precomputed data
    log.info("Saving precomputed data...")
    with h5py.File(precompute_args["input_filename"], "w") as f:
        data_grp = f.create_group("data")
        for k, v in input_dict.items():
            data_grp.create_dataset(k, data=v)
        f.create_dataset("smiles", data=smiles)
        metadata_grp = f.create_group("metadata")
        for k, v in src_token_dict.items():
            metadata_grp.create_dataset(k, data=v)
        metadata_grp.create_dataset("source_size", data=source_size)
        metadata_grp.create_dataset("max_src_len", data=max_src_len)
        metadata_grp.create_dataset("alphabet", data=alphabet)

    with h5py.File(precompute_args["target_filename"], "w") as f:
        data_grp = f.create_group("data")
        for k, v in target_dict.items():
            data_grp.create_dataset(k, data=v)
        metadata_grp = f.create_group("metadata")
        for k, v in tgt_token_dict.items():
            metadata_grp.create_dataset(k, data=v)
        metadata_grp.create_dataset("target_size", data=target_size)
        metadata_grp.create_dataset("max_tgt_len", data=max_tgt_len)
        metadata_grp.create_dataset("alphabet", data=alphabet)

    # Also save the full precomputation config to the same directory as the
    # precomputed data for future reference
    savedir = precompute_args["input_filename"].rsplit("/", 1)
    if len(savedir) > 1:
        savedir = savedir[0]
    else:
        savedir = "."
    OmegaConf.save(precompute_args, f"{savedir}/precompute_config.yaml")

    log.info("Precomputation complete")

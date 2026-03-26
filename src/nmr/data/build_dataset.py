from nmr.data.dataset_base import NMRDataset, PrecomputedDataset
from typing import List
import torch
from nmr.utils.data_utils import get_hdf5_fn


def create_dataset(
    dataset_args: dict, dtype: torch.dtype, device: torch.device
) -> List[NMRDataset]:
    """
    Create potentially multiple datasets based on the arguments passed. Here, dataset_args
    should be a dictionary that contains the following keys:

    spectra_file: List of paths to HDF5 files with spectra
    label_file: List of paths to HDF5 files with substructure labels
    smiles_file: List of npy files with the SMILES strings

    input_generator: Function for computing the model input
    input_generator_addn_args: Additional arguments for the input generator
    target_generator: Function for computing the model target
    target_generator_addn_args: Additional arguments for the target generator
    alphabet: Path to the alphabet file
    eps: Epsilon value for thresholding spectra

    There should be a 1-to-1 correspondence between the elements in the list. Also, all
    data is expected to use (for now) the same input processing, target processing, and all
    smiles should be representable using the same alphabet.
    """
    if dataset_args["dataset_type"] == "NMRDataset":
        assert "spectra_file" in dataset_args
        assert "label_file" in dataset_args
        assert "smiles_file" in dataset_args

        assert (
            len(dataset_args["spectra_file"])
            == len(dataset_args["label_file"])
            == len(dataset_args["smiles_file"])
        )
        num_datasets = len(dataset_args["spectra_file"])
        datasets = []
        for i in range(num_datasets):
            current_spectra = dataset_args["spectra_file"][i]
            current_smiles = dataset_args["smiles_file"][i]
            current_labels = dataset_args["label_file"][i]
            datasets.append(
                NMRDataset(
                    dtype=dtype,
                    device=device,
                    spectra_file=current_spectra,
                    smiles_file=current_smiles,
                    label_file=current_labels,
                    **dataset_args["dataset_args"],
                )
            )
    elif dataset_args["dataset_type"] == "PrecomputedDataset":
        input_data_path = dataset_args["input_data"]
        target_data_path = dataset_args["target_data"]
        input_getter_fn = get_hdf5_fn(input_data_path)
        target_getter_fn = get_hdf5_fn(target_data_path)
        if "mapping_indices" in dataset_args:
            mapping_index_getter_fn = get_hdf5_fn(dataset_args["mapping_indices"])
        else:
            mapping_index_getter_fn = None
        datasets = [
            PrecomputedDataset(
                input_getter_fn,
                target_getter_fn,
                mapping_index_getter_fn,
                data_in_memory=dataset_args["data_in_memory"],
                data_mode=dataset_args["data_mode"],
                longer_set=dataset_args["longer_set"]
                if "longer_set" in dataset_args
                else None,
                check_keys_to_ignore=dataset_args["check_keys_to_ignore"],
                collate_data=dataset_args["collate_data"],
                device=device,
                dtype=dtype,
            )
        ]

    elif dataset_args["dataset_type"] == "MultiPrecomputedDataset":
        # FH: Only adding this in to make it compatible with the original training script
        # that did not use pytorch lightning to handle multiple datasets
        assert "input_data" in dataset_args
        assert "target_data" in dataset_args
        assert len(dataset_args["input_data"]) == len(dataset_args["target_data"])
        num_datasets = len(dataset_args["input_data"])
        datasets = []
        for i in range(num_datasets):
            curr_input_path = dataset_args["input_data"][i]
            curr_target_path = dataset_args["target_data"][i]
            curr_input_geter_fn = get_hdf5_fn(curr_input_path)
            curr_target_geter_fn = get_hdf5_fn(curr_target_path)
            # FH: Note that support for mapping indices is not added here, this is intended for
            # cases where you have to train on one precomputed dataset and monitor performance on
            # another, not for multi-stage prompting
            datasets.append(
                PrecomputedDataset(
                    curr_input_geter_fn,
                    curr_target_geter_fn,
                    None,  # No mapping index getter
                    data_in_memory=dataset_args["data_in_memory"],
                    data_mode=dataset_args["data_mode"],
                    longer_set=dataset_args["longer_set"]
                    if "longer_set" in dataset_args
                    else None,
                    check_keys_to_ignore=dataset_args["check_keys_to_ignore"],
                    collate_data=dataset_args["collate_data"],
                    device=device,
                    dtype=dtype,
                )
            )

    return datasets, dataset_args

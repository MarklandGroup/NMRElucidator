from torch.utils.data import Dataset
import numpy as np
import h5py
from typing import Callable, Any
from collections.abc import Iterable, Mapping
from nmr.data.tokenizer import BasicSmilesTokenizer
from functools import reduce
from rdkit import Chem as chem
import nmr.data.input_generators as input_generators
import nmr.data.target_generators as target_generators
import torch
from tqdm import tqdm
import warnings
from torch.nn.utils.rnn import pad_sequence
from loguru import logger as log


class HDF5Wrapper:
    """
    Wrapper with getter methods for open h5py pointers for abstracted access

    The h5py File that is passed in should already be referencing the correct
    dataset OR group. This class then detects if the passed ptr is a group or
    dataset and uses the correct access pattern for getting the data based on an
    index.

    For a dataset file structure:
        ptr -> dataset (array like)

    For a group file structure:
        ptr -> '0' -> (k0...kM), (dataset0...datasetM)
            -> '1' -> (k0...kM), (dataset0...datasetM)
            -> '2' -> (k0...kM), (dataset0...datasetM)
            ...
            -> 'N' -> (k0...kM), (dataset0...datasetM)
    where each subkey, labeled by a string of the index, contains a set of additional
    keys that map to datasets. Because the ordering of the sub keys for each key
    is not guaranteed and collation is required, the dataset must specify a
    is not guaranteed and collation is required, the key ordering is not specified
    and a input generator takes care of the collation.
    """

    def __init__(self, h5_ptr: h5py.Dataset | h5py.Group):
        self.h5_ptr = h5_ptr
        if isinstance(self.h5_ptr, h5py.Dataset):
            self.access_pattern = "dataset"
        elif isinstance(self.h5_ptr, h5py.Group):
            self.access_pattern = "group"
        else:
            raise ValueError("h5_ptr must be a h5py Dataset or Group object")

    # Make it subscriptable
    def __getitem__(self, idx: int) -> np.ndarray | dict[str, np.ndarray]:
        if self.access_pattern == "dataset":
            return self.h5_ptr[idx]
        elif self.access_pattern == "group":
            sub_grp = self.h5_ptr[str(idx)]
            return {key: sub_grp[key] for key in sub_grp.keys()}

    # Give it length attribute
    def __len__(self):
        if self.access_pattern == "dataset":
            return len(self.h5_ptr)
        elif self.access_pattern == "group":
            return len(self.h5_ptr.keys())

    # Give it a shape attribute
    @property
    def shape(self) -> tuple[int]:
        if self.access_pattern == "dataset":
            return self.h5_ptr.shape
        elif self.access_pattern == "group":
            warnings.warn(
                "Shape is not defined for a group, returning shape of first dataset"
            )
            return self.h5_ptr["0"].shape


def type_cast_to_tensor(
    input_data: np.ndarray | Iterable[np.ndarray] | Mapping[str, np.ndarray],
    dtype: torch.dtype,
) -> torch.Tensor | tuple[torch.Tensor] | dict[str, torch.Tensor]:
    """Casts an input to a torch tensor or list of torch tensors of the correct data type

    Args:
        input_data: np.ndarray | Iterable[np.ndarray]
            The input data to be cast into the correct format
        dtype: torch.dtype
            The data type to cast the input to

    Returns:
        torch.Tensor | list[torch.Tensor]
            The input data cast to the correct data type

    Notes:
        All mappings are iterables but not all iterables are mappings. Thus, we check for
        the more restrictive case first and then check for the more general case.

        The np.ndarray is the most restrictive case and we promote numpy arrays to torch tensors
        directly.
    """
    if isinstance(input_data, np.ndarray):
        return torch.from_numpy(input_data).to(dtype)
    elif isinstance(input_data, Mapping):
        return {
            key: torch.from_numpy(value).to(dtype) for key, value in input_data.items()
        }
    elif isinstance(input_data, Iterable):
        return tuple([torch.from_numpy(elem).to(dtype) for elem in input_data])
    else:
        raise ValueError(
            "Input data must be a numpy array, iterable of numpy arrays, or a mapping of numpy arrays"
        )


class NMRDataset(Dataset):
    """Sketch of potential dataset class"""

    def __init__(
        self,
        spectra_file: str,
        smiles_file: str,
        label_file: str,
        input_generator: str,
        input_generator_addn_args: dict,
        target_generator: str,
        target_generator_addn_args: dict,
        alphabet: str,
        eps: float = 0.005,
        front_load_data_processing: bool = False,
        dtype: torch.dtype = torch.float,
        device: torch.device = None,
    ):
        """
        Args:
            spectra_file: Path to the HDF5 file with spectra
            smiles_file: Path to the HDF5 file with smiles
            label_file: Path to the HDF5 file with substructure labels
            input_generator: Function name that generates the model input
            target_generator: Function name that generates the model target
            alphabet: Path to the alphabet file
            eps: Epsilon value for thresholding spectra
            front_load_data_processing: Flag that indicates whether all data is processed
                at the start (and __getitem__ just returns the processed data) or whether
                items are processed one at a time through __getitem__. The former is faster
                but requires more memory.
        """
        # Very general approach for handling data, but some of the three data sources should
        #   be present in general.
        # Spectra
        if spectra_file is not None:
            self.spectra_h5 = h5py.File(spectra_file, "r")
            self.spectra = HDF5Wrapper(self.spectra_h5["spectra"])
        else:
            self.spectra = None
        # Substructures
        if label_file is not None:
            self.label_h5 = h5py.File(label_file, "r")
            self.labels = HDF5Wrapper(self.label_h5["substructure_labels"])
        else:
            self.labels = None
        # Smiles
        assert smiles_file is not None
        self.smiles = np.load(smiles_file, allow_pickle=True)

        # Canonicalize up front
        self.smiles = [chem.CanonSmiles(smi.decode("utf-8")) for smi in self.smiles]
        self.tokenizer = BasicSmilesTokenizer()
        self.eps = eps
        self.front_load_data_processing = front_load_data_processing

        self.device = device
        self.dtype = dtype

        if alphabet is not None:
            self.alphabet = np.load(alphabet, allow_pickle=True)
        else:
            self.alphabet = self._determine_smiles_alphabet(self.smiles)

        # Initialize the input and target generators with a quick "look ahead" to
        #   determine global information, i.e. max lengths and padding
        self.input_generator = getattr(input_generators, input_generator)(
            self.spectra,
            self.labels,
            self.smiles,
            self.tokenizer,
            self.alphabet,
            self.eps,
            **input_generator_addn_args,
        )
        self.target_generator = getattr(target_generators, target_generator)(
            self.spectra,
            self.labels,
            self.smiles,
            self.tokenizer,
            self.alphabet,
            self.eps,
            **target_generator_addn_args,
        )

        if self.front_load_data_processing:
            log.info("Preprocessing all data at once...")
            self.preprocessed_model_inputs = []
            self.preprocessed_model_targets = []
            for i in tqdm(range(len(self))):
                # Empty array to represent null
                spectra_data = (
                    self.spectra[i] if self.spectra is not None else np.array([])
                )
                label_data = self.labels[i] if self.labels is not None else np.array([])
                smiles_data = self.smiles[i]

                model_input = self.input_generator.transform(
                    spectra_data, smiles_data, label_data
                )
                model_target = self.target_generator.transform(
                    spectra_data, smiles_data, label_data
                )
                model_input = type_cast_to_tensor(model_input, self.dtype)
                model_target = type_cast_to_tensor(model_target, self.dtype)

                self.preprocessed_model_inputs.append(model_input)
                self.preprocessed_model_targets.append(model_target)

    def __len__(self):
        return len(self.smiles)

    def _determine_smiles_alphabet(self, smiles: list[str]):
        """Generates the alphabet from the set of smiles strings
        Args:
            smiles: list of smiles strings
        """
        token_sets = [set(self.tokenizer.tokenize(smi)) for smi in smiles]
        final_set = list(reduce(lambda x, y: x.union(y), token_sets))
        alphabet = sorted(final_set)
        return alphabet

    def save_smiles_alphabet(self, save_dir: str) -> None:
        """Quickly saves the alphabet as a npy file"""
        with open(f"{save_dir}/alphabet.npy", "wb") as f:
            np.save(f, self.alphabet)

    def __getitem__(self, idx):
        if self.front_load_data_processing:
            model_input = self.preprocessed_model_inputs[idx].to(self.device)
            model_target = tuple(
                [elem.to(self.device) for elem in self.preprocessed_model_targets[idx]]
            )
            return (model_input, self.smiles[idx]), model_target
        else:
            spectra_data = self.spectra[idx]
            smiles_data = self.smiles[idx]
            label_data = self.labels[idx]
            # Note: model_input is a Tensor, model_target is a tuple of Tensors!
            model_input = self.input_generator.transform(
                spectra_data, smiles_data, label_data
            )
            model_target = self.target_generator.transform(
                spectra_data, smiles_data, label_data
            )
            model_input = type_cast_to_tensor(model_input, self.dtype)
            model_target = type_cast_to_tensor(model_target, self.dtype)
            return (model_input, smiles_data), model_target

    def get_sizes(self) -> dict[int, int]:
        """Returns the padding tokens for the input and target"""
        input_size = self.input_generator.get_size()
        target_size = self.target_generator.get_size()
        return {"source_size": input_size, "target_size": target_size}

    def get_ctrl_tokens(self) -> dict[str, int]:
        """Returns the stop, start, and pad tokens for the input and target as dicts"""
        input_tokens = self.input_generator.get_ctrl_tokens()
        target_tokens = self.target_generator.get_ctrl_tokens()
        src_stop_token, src_start_token, src_pad_token = input_tokens
        tgt_stop_token, tgt_start_token, tgt_pad_token = target_tokens
        token_dict = {
            "src_stop_token": src_stop_token,
            "src_start_token": src_start_token,
            "src_pad_token": src_pad_token,
            "tgt_stop_token": tgt_stop_token,
            "tgt_start_token": tgt_start_token,
            "tgt_pad_token": tgt_pad_token,
        }
        return token_dict

    def get_max_seq_len(self) -> dict[str, int]:
        """Returns the max sequence length for the input and target as dicts"""
        input_len = self.input_generator.get_max_seq_len()
        target_len = self.target_generator.get_max_seq_len()
        return {"max_src_len": input_len, "max_tgt_len": target_len}


def pad_tupled_tensors_general(
    tupled_tensors: list[tuple[torch.Tensor]], pad_value: int
) -> list[Any]:
    zipped_tens = list(zip(*tupled_tensors))
    padded_tens = [
        pad_sequence(tens, batch_first=True, padding_value=pad_value)
        for tens in zipped_tens
    ]
    return padded_tens


def pad_tupled_tensors_double_elem_only(
    tupled_tensors: list[tuple[torch.Tensor]], pad_value: int
) -> list[Any]:
    # This assumes that each sub-tuple of tensors contains at most 2 elements,
    # where each element is at most a 2-dimensional tensor
    zipped_tens = list(zip(*tupled_tensors))
    first_tensors = zipped_tens[0]
    second_tensors = zipped_tens[1]

    if first_tensors[0].ndim == 2:
        first_transposed = [x.T for x in first_tensors]
        padded_first = pad_sequence(
            first_transposed, batch_first=True, padding_value=pad_value
        ).permute(0, 2, 1)
    else:
        padded_first = pad_sequence(
            first_tensors, batch_first=True, padding_value=pad_value
        )

    if second_tensors[0].ndim == 2:
        second_transposed = [x.T for x in second_tensors]
        padded_second = pad_sequence(
            second_transposed, batch_first=True, padding_value=pad_value
        ).permute(0, 2, 1)
    else:
        padded_second = pad_sequence(
            second_tensors, batch_first=True, padding_value=pad_value
        )

    return [padded_first, padded_second]


def sharded_dataset_collate_fn(data: tuple[torch.Tensor]) -> tuple[torch.Tensor]:
    # Upon reaching this point, data is a list of elements where each element is the result of one
    #   call to __getitem__
    model_inputs, smiles, model_targets, data_mode, src_pad_token, tgt_pad_token = zip(
        *data
    )
    data_mode = data_mode[0]
    assert data_mode in ["sharded", "sharded_mapped"], (
        "Data mode must be sharded or sharded_mapped"
    )
    src_pad_token = src_pad_token[0]
    tgt_pad_token = tgt_pad_token[0]

    # If padding token is None, safe to assume all tensors are of the same size and can be
    # directly stacked
    if src_pad_token is not None:
        # Pad the model inputs and targets
        if (isinstance(model_inputs[0], tuple)) or (isinstance(model_inputs[0], list)):
            if len(model_inputs[0]) == 2:
                model_inputs = pad_tupled_tensors_double_elem_only(
                    model_inputs, src_pad_token
                )
            else:
                model_inputs = pad_tupled_tensors_general(model_inputs, src_pad_token)
        elif isinstance(model_inputs[0], torch.Tensor):
            model_inputs = pad_sequence(
                model_inputs, batch_first=True, padding_value=src_pad_token
            )
    else:
        model_inputs = torch.stack(model_inputs)

    if tgt_pad_token is not None:
        if (isinstance(model_targets[0], tuple)) or (
            isinstance(model_targets[0], list)
        ):
            if len(model_targets[0]) == 2:
                model_targets = pad_tupled_tensors_double_elem_only(
                    model_targets, tgt_pad_token
                )
            else:
                model_targets = pad_tupled_tensors_general(model_targets, tgt_pad_token)
        elif isinstance(model_targets[0], torch.Tensor):
            model_targets = pad_sequence(
                model_targets, batch_first=True, padding_value=tgt_pad_token
            )
    else:
        model_targets = torch.stack(model_targets)

    return (model_inputs, tuple(smiles)), model_targets


class PrecomputedDataset(Dataset):
    # FH
    # TODO:
    #   1. Remove calls to type_cast_to_tensor, can cast directly to tensor in the __getitem__ method (X)
    #   2. Pre-pad dataset to remove need for collate_fn

    """This dataset is capable of retreiving precomputed data from hdf5 files.
    It supports either single hdf5 files or a list of hdf5 files.

    get_input_data() returns an hdf5 or list of hdf5s that contain the input data, with
    the following keys:
        data: The processed input data. To account for the return of multiple values, there are numbered subkeys
            in data. For example, if a generator returns three values, then the data key will have three subkeys
            '0', '1', and '2' where the values are the processed data. Length should be conserved across all subkeys.
            This also means the '0' subkey is always present.
        metadata: A group that contains metadata about the input data
        smiles: A group that contains the smiles strings for the input data

    get_target_data() returns an hdf5 or list of hdf5s that contain the target data with
    the same set up as in get_input_data()

    This formatting is carefully enforced by the data generators in the precompute step
    """

    def __init__(
        self,
        get_input_data: Callable,
        get_target_data: Callable,
        get_mapping_indices: Callable = None,
        data_in_memory: bool = False,
        data_mode: str = "single",
        longer_set: str = None,
        check_keys_to_ignore: list[str] = ["max_src_len", "max_tgt_len"],
        collate_data: bool = False,
        device: torch.device = None,
        dtype: torch.dtype = torch.float,
    ):
        self.data_in_memory = data_in_memory
        self.get_input_data = get_input_data
        self.get_target_data = get_target_data
        self.get_mapping_indices = get_mapping_indices
        self.data_mode = data_mode
        self.longer_set = longer_set
        self.collate_data = collate_data
        self.dtype = dtype
        self.device = device

        inp_hdf5 = self.get_input_data()
        tgt_hdf5 = self.get_target_data()
        assert inp_hdf5 is not None, "input data is always required!"

        if self.data_mode == "single":
            log.info("Interpreting a single dataset")
            self.total_length = len(inp_hdf5["data"]["0"])
            self.inp_data_subkeys = sorted(
                list(map(lambda x: int(x), list(inp_hdf5["data"].keys())))
            )
            self.tgt_data_subkeys = sorted(
                list(map(lambda x: int(x), list(tgt_hdf5["data"].keys())))
            )
            self.alphabet = inp_hdf5["metadata"]["alphabet"][()]

        elif self.data_mode == "sharded":
            log.info("Interpreting a set of datasets hdf5 shards")
            assert isinstance(inp_hdf5, list), (
                "Sharded data requires a list of HDF5 files"
            )
            assert isinstance(tgt_hdf5, list), (
                "Sharded data requires a list of HDF5 files"
            )
            # Perform metadata check here for input and target
            self._metadata_check(inp_hdf5, check_keys_to_ignore)
            self._metadata_check(tgt_hdf5, check_keys_to_ignore)
            self.all_lengths = [len(h5["data"]["0"]) for h5 in inp_hdf5]
            self.index = [
                (i, j) for i, x in enumerate(self.all_lengths) for j in range(x)
            ]
            self.total_length = len(self.index)
            self.len_cum_sum = torch.cumsum(torch.tensor(self.all_lengths), 0)
            self.inp_data_subkeys = sorted(
                list(map(lambda x: int(x), list(inp_hdf5[0]["data"].keys())))
            )
            self.tgt_data_subkeys = sorted(
                list(map(lambda x: int(x), list(tgt_hdf5[0]["data"].keys())))
            )
            self.alphabet = inp_hdf5[0]["metadata"]["alphabet"][()]
            log.info(f"Total number of shards: {len(inp_hdf5)}")
            log.info(f"Total number of samples: {self.total_length}")
            log.info(f"Cumulative summation of lengths: {self.len_cum_sum}")

        elif self.data_mode == "sharded_mapped":
            log.info(
                "Interpreting a set of dataset hdf5 shards, but mismatched between input and target"
            )
            assert isinstance(inp_hdf5, list), (
                "Sharded data requires a list of HDF5 files"
            )
            assert isinstance(tgt_hdf5, list), (
                "Sharded data requires a list of HDF5 files"
            )
            # Perform metadata check here for input and target
            self._metadata_check(inp_hdf5, check_keys_to_ignore)
            self._metadata_check(tgt_hdf5, check_keys_to_ignore)
            assert self.get_mapping_indices is not None, (
                "Mapping indices function is required for sharded_mapped data mode"
            )
            mapping_inds = self.get_mapping_indices()
            assert isinstance(mapping_inds, list), (
                "Mapping indices function must return a list"
            )
            if self.longer_set == "src":
                self.all_lengths = [len(h5["data"]["0"]) for h5 in inp_hdf5]
            elif self.longer_set == "tgt":
                self.all_lengths = [len(h5["data"]["0"]) for h5 in tgt_hdf5]
            self.index = [
                (i, j) for i, x in enumerate(self.all_lengths) for j in range(x)
            ]
            total_mapping_length = sum([len(x["map_inds"]) for x in mapping_inds])
            assert total_mapping_length == len(self.index), (
                "Total mapping length must match the length of the index"
            )
            self.total_length = len(self.index)
            self.len_cum_sum = torch.cumsum(torch.tensor(self.all_lengths), 0)
            self.inp_data_subkeys = sorted(
                list(map(lambda x: int(x), list(inp_hdf5[0]["data"].keys())))
            )
            self.tgt_data_subkeys = sorted(
                list(map(lambda x: int(x), list(tgt_hdf5[0]["data"].keys())))
            )
            self.alphabet = inp_hdf5[0]["metadata"]["alphabet"][()]
            log.info(f"Total number of shards: {len(inp_hdf5)}")
            log.info(
                f"Total number of samples based on {self.longer_set}: {self.total_length}"
            )
            log.info(
                f"Cumulative summation of lengths based on {self.longer_set}: {self.len_cum_sum}"
            )
        else:
            raise ValueError("Data mode must be either 'single' or 'sharded'")

        # Need to cast back to string for h5py access
        self.inp_data_subkeys = [str(x) for x in self.inp_data_subkeys]
        self.tgt_data_subkeys = [str(x) for x in self.tgt_data_subkeys]
        # Decode the alphabet for consistent saving
        self.alphabet = [x.decode("utf-8") for x in self.alphabet]
        self.sizes = self.extract_sizes(inp_hdf5, tgt_hdf5)
        self.tokens = self.extract_ctrl_tokens(inp_hdf5, tgt_hdf5)
        self.max_seq_len = self.extract_max_seq_len(inp_hdf5, tgt_hdf5)

        del inp_hdf5
        del tgt_hdf5
        self.data_opened = False
        self.open_data_files(self.data_in_memory)

    def __len__(self):
        return self.total_length

    def _unpack_metadata(
        self, metadata_obj: h5py.Group, keys_to_ignore: list[str]
    ) -> dict:
        """Unpacks the metadata from the h5py group object"""
        metadata = {}
        for key in metadata_obj.keys():
            if key not in keys_to_ignore:
                metadata[key] = metadata_obj[key][()]
        return metadata

    def _metadata_equiv(self, metadata_1: dict, metadata_2: dict) -> bool:
        """Checks if two metadata dictionaries are equivalent"""
        assert metadata_1.keys() == metadata_2.keys(), "Keys do not match"
        for k in metadata_1:
            if isinstance(metadata_1[k], np.ndarray):
                assert np.all(metadata_1[k] == metadata_2[k]), (
                    f"Values for key {k} do not match"
                )
            else:
                assert metadata_1[k] == metadata_2[k], (
                    f"Values for key {k} do not match"
                )
        return True

    def _metadata_check(
        self, t_hdf5: list[h5py.File], keys_to_ignore: list[str]
    ) -> None:
        """Checks the metadata of the sharded datasets"""
        ref_metadata = None
        for i, h5 in enumerate(t_hdf5):
            if i == 0:
                ref_metadata = self._unpack_metadata(h5["metadata"], keys_to_ignore)
            else:
                metadata = self._unpack_metadata(h5["metadata"], keys_to_ignore)
                assert self._metadata_equiv(ref_metadata, metadata), (
                    "Metadata mismatch between shards, aborting"
                )
        log.info("Metadata check passed")

    def _type_correction(self, token_dict: dict[str, int]) -> dict[str, int]:
        """Changes string 'null' to explicit None type, needed for h5py compatibility"""
        for key in token_dict:
            if isinstance(token_dict[key], bytes):
                token_dict[key] = None
            else:
                token_dict[key] = int(token_dict[key])
        return token_dict

    def open_data_files(self, data_in_memory: bool) -> None:
        if self.data_mode in ["sharded", "sharded_mapped"]:
            assert not data_in_memory, "Sharded data should not be loaded into memory"

        self.input_data = self.get_input_data()
        self.target_data = self.get_target_data()
        self.mapping_indices = (
            self.get_mapping_indices() if self.data_mode == "sharded_mapped" else None
        )
        assert self.input_data is not None, "input data is always required!"
        assert self.target_data is not None, "target data is always required!"
        self.data_opened = True

        self.src_pad_token = self.get_ctrl_tokens()["src_pad_token"]
        self.tgt_pad_token = self.get_ctrl_tokens()["tgt_pad_token"]
        if data_in_memory:
            # Preprocess the inputs into tensors for fast loading during training
            #   (only possible for single datasets, not sharded)
            assert self.data_mode == "single", (
                "Data in memory only supported for single datasets"
            )
            all_inputs = []
            all_targets = []
            all_smiles = []
            # Read into memory
            # input_dict = {
            #     k : self.input_data['data'][k][()] for k in self.inp_data_subkeys
            # }
            # target_dict = {
            #     k : self.target_data['data'][k][()] for k in self.tgt_data_subkeys
            # }
            smiles = self.input_data["smiles"][()]
            for idx in tqdm(range(self.total_length)):
                model_input = (
                    [
                        torch.from_numpy(self.input_data["data"][k][idx]).to(self.dtype)
                        for k in self.inp_data_subkeys
                    ]
                    if len(self.inp_data_subkeys) > 1
                    else torch.from_numpy(self.input_data["data"]["0"][idx]).to(
                        self.dtype
                    )
                )

                model_target = (
                    [
                        torch.from_numpy(self.target_data["data"][k][idx]).to(
                            self.dtype
                        )
                        for k in self.tgt_data_subkeys
                    ]
                    if len(self.tgt_data_subkeys) > 1
                    else torch.from_numpy(self.target_data["data"]["0"][idx]).to(
                        self.dtype
                    )
                )

                smiles_data = smiles[idx].decode("utf-8")

                all_inputs.append(model_input)
                all_targets.append(model_target)
                all_smiles.append(smiles_data)
            self.processed_inputs = all_inputs
            self.processed_targets = all_targets
            self.processed_smiles = all_smiles

    def __getitem__(self, idx: int) -> tuple[torch.Tensor]:
        if not self.data_opened:
            self.open_data_files(self.data_in_memory)

        if self.data_mode == "single":
            if self.data_in_memory:
                model_input = self.processed_inputs[idx]
                model_target = self.processed_targets[idx]
                smiles_data = self.processed_smiles[idx]
                return (model_input, smiles_data), model_target
            else:
                model_input = (
                    [
                        torch.from_numpy(self.input_data["data"][k][idx]).to(self.dtype)
                        for k in self.inp_data_subkeys
                    ]
                    if len(self.inp_data_subkeys) > 1
                    else torch.from_numpy(self.input_data["data"]["0"][idx]).to(
                        self.dtype
                    )
                )

                model_target = (
                    [
                        torch.from_numpy(self.target_data["data"][k][idx]).to(
                            self.dtype
                        )
                        for k in self.tgt_data_subkeys
                    ]
                    if len(self.tgt_data_subkeys) > 1
                    else torch.from_numpy(self.target_data["data"]["0"][idx]).to(
                        self.dtype
                    )
                )

                smiles_data = self.input_data["smiles"][idx].decode("utf-8")

                return (model_input, smiles_data), model_target

        elif self.data_mode == "sharded":
            # diff = idx - self.len_cum_sum
            # current_shard_idx = torch.where(diff < 0)[0][0]
            # if current_shard_idx > 0:
            #     idx = idx - self.len_cum_sum[current_shard_idx - 1]
            i, j = self.index[idx]
            current_input_shard = self.input_data[i]
            current_target_shard = self.target_data[i]

            model_input = (
                [
                    torch.tensor(current_input_shard["data"][k][j], dtype=self.dtype)
                    for k in self.inp_data_subkeys
                ]
                if len(self.inp_data_subkeys) > 1
                else torch.tensor(current_input_shard["data"]["0"][j], dtype=self.dtype)
            )

            model_target = (
                [
                    torch.tensor(current_target_shard["data"][k][j], dtype=self.dtype)
                    for k in self.tgt_data_subkeys
                ]
                if len(self.tgt_data_subkeys) > 1
                else torch.tensor(
                    current_target_shard["data"]["0"][j], dtype=self.dtype
                )
            )

            # Getting rid of list comprehension (doesn't help, so previous construction is fine)
            # model_input = torch.tensor(current_input_shard['data']['0'][j]).to(self.dtype)
            # model_target = [
            #     torch.tensor(current_target_shard['data']['0'][j]).to(self.dtype),
            #     torch.tensor(current_target_shard['data']['1'][j]).to(self.dtype)
            # ]

            # Optimizing data loading (THAT'S THE ISSUE)
            # TODO: Experiment with:
            #   1. Loading the array into memory with [()] syntax (Doesn't seem to help)
            #   2. Experimenting with chunk size for access pattern (Need to do some implementation on precompute side)
            #          Only need to test this on one shard though, just need to re-do padding but be sure to save
            #          chunk access pattern
            #   3. Precompute smaller hdf5 shards (Need to test this, but only need to recompute one shard)
            # model_input = np.ones(487)
            # model_input = torch.from_numpy(model_input).to(self.dtype)
            # model_target = np.ones(2212)
            # model_target = [
            #     torch.from_numpy(model_target).to(self.dtype),
            #     torch.from_numpy(model_target).to(self.dtype)
            # ]

            smiles_data = current_input_shard["smiles"][j].decode("utf-8")

            if self.collate_data:
                return (
                    model_input,
                    smiles_data,
                    model_target,
                    self.data_mode,
                    self.src_pad_token,
                    self.tgt_pad_token,
                )
            else:
                return (model_input, smiles_data), model_target

        elif self.data_mode == "sharded_mapped":
            i, j = self.index[idx]
            current_input_shard = self.input_data[i]
            current_target_shard = self.target_data[i]
            mapping_idx = self.mapping_indices[i]["map_inds"][j]

            if self.longer_set == "src":
                src_idx, tgt_idx = j, mapping_idx
            elif self.longer_set == "tgt":
                src_idx, tgt_idx = mapping_idx, j

            model_input = (
                [
                    torch.tensor(
                        current_input_shard["data"][k][src_idx], dtype=self.dtype
                    )
                    for k in self.inp_data_subkeys
                ]
                if len(self.inp_data_subkeys) > 1
                else torch.tensor(
                    current_input_shard["data"]["0"][src_idx], dtype=self.dtype
                )
            )

            model_target = (
                [
                    torch.tensor(
                        current_target_shard["data"][k][tgt_idx], dtype=self.dtype
                    )
                    for k in self.tgt_data_subkeys
                ]
                if len(self.tgt_data_subkeys) > 1
                else torch.tensor(
                    current_target_shard["data"]["0"][tgt_idx], dtype=self.dtype
                )
            )
            # Assumed SMILES data is always consistent with the longest set
            smiles_data = current_input_shard["smiles"][j].decode("utf-8")

            if self.collate_data:
                return (
                    model_input,
                    smiles_data,
                    model_target,
                    self.data_mode,
                    self.src_pad_token,
                    self.tgt_pad_token,
                )
            else:
                return (model_input, smiles_data), model_target

    def extract_sizes(self, input_data, target_data) -> dict[int, int]:
        if self.data_mode == "single":
            return {
                "source_size": int(input_data["metadata"]["source_size"][()]),
                "target_size": int(target_data["metadata"]["target_size"][()]),
            }
        elif self.data_mode in ["sharded", "sharded_mapped"]:
            return {
                "source_size": int(input_data[0]["metadata"]["source_size"][()]),
                "target_size": int(target_data[0]["metadata"]["target_size"][()]),
            }

    def get_sizes(self) -> dict[int, int]:
        return self.sizes

    def extract_ctrl_tokens(self, input_data, target_data) -> dict[str, int]:
        if self.data_mode == "single":
            token_dict = {
                "src_stop_token": input_data["metadata"]["src_stop_token"][()],
                "src_start_token": input_data["metadata"]["src_start_token"][()],
                "src_pad_token": input_data["metadata"]["src_pad_token"][()],
                "tgt_stop_token": target_data["metadata"]["tgt_stop_token"][()],
                "tgt_start_token": target_data["metadata"]["tgt_start_token"][()],
                "tgt_pad_token": target_data["metadata"]["tgt_pad_token"][()],
            }
        elif self.data_mode in ["sharded", "sharded_mapped"]:
            token_dict = {
                "src_stop_token": input_data[0]["metadata"]["src_stop_token"][()],
                "src_start_token": input_data[0]["metadata"]["src_start_token"][()],
                "src_pad_token": input_data[0]["metadata"]["src_pad_token"][()],
                "tgt_stop_token": target_data[0]["metadata"]["tgt_stop_token"][()],
                "tgt_start_token": target_data[0]["metadata"]["tgt_start_token"][()],
                "tgt_pad_token": target_data[0]["metadata"]["tgt_pad_token"][()],
            }
        # For Nonetypes, they are stored as the string 'null' which gets translated into bytes
        #   upon reading from h5py with the [()] syntax. This detects them and correctly maps
        #   them to None
        return self._type_correction(token_dict)

    def get_ctrl_tokens(self) -> dict[str, int]:
        return self.tokens

    def extract_max_seq_len(self, input_data, target_data) -> dict[str, int]:
        # FH: Note that this value is not used later on so no risk in returning just the max length
        #   of the first shard in the case of sharded datasets
        if self.data_mode == "single":
            return {
                "max_src_len": int(input_data["metadata"]["max_src_len"][()]),
                "max_tgt_len": int(target_data["metadata"]["max_tgt_len"][()]),
            }
        elif self.data_mode in ["sharded", "sharded_mapped"]:
            return {
                "max_src_len": int(input_data[0]["metadata"]["max_src_len"][()]),
                "max_tgt_len": int(target_data[0]["metadata"]["max_tgt_len"][()]),
            }

    def get_max_seq_len(self) -> dict[str, int]:
        return self.max_seq_len

    def save_smiles_alphabet(self, save_dir: str) -> None:
        """Quickly saves the alphabet as a npy file"""
        with open(f"{save_dir}/alphabet.npy", "wb") as f:
            np.save(f, self.alphabet)



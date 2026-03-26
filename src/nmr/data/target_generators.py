import numpy as np
from .tokenizer import BasicSmilesTokenizer
from typing import Tuple


def look_ahead_smiles(smiles: list[str], tokenizer: BasicSmilesTokenizer) -> int:
    """Determines the maximum length of the smiles strings in numbers of tokens"""
    max_len = 0
    for i in range(len(smiles)):
        tokens = tokenizer.tokenize(smiles[i])
        max_len = max(max_len, len(tokens))
    # To account for additional stop token
    return max_len + 1


def look_ahead_substructs(labels: np.ndarray) -> int:
    """Determines the maximum sequence length for padding"""
    max_len = 0
    for i in range(len(labels)):
        max_len = max(max_len, np.count_nonzero(labels[i]))
    return max_len + 1


# Abstract base class for input generators, to be inherited by others
class TargetGeneratorBase:
    # Getters have concrete implementations, but constructor and transform are not implemented
    def __init__(
        self,
        spectra: np.ndarray,
        labels: np.ndarray,
        smiles: np.ndarray,
        tokenizer: BasicSmilesTokenizer,
        alphabet: np.ndarray,
        eps: float,
    ):
        pass

    def transform(
        self, spectra: np.ndarray, smiles: str, substructures: np.ndarray
    ) -> np.ndarray:
        pass

    def get_size(self) -> int:
        return self.alphabet_size

    def get_ctrl_tokens(self) -> tuple[int, int, int]:
        return (self.stop_token, self.start_token, self.pad_token)

    def get_max_seq_len(self) -> int:
        return self.max_len


class SMILESRepresentationTokenized(TargetGeneratorBase):
    """Processes SMILES strings into tokenized arrays with padding"""

    def __init__(
        self,
        spectra: np.ndarray,
        labels: np.ndarray,
        smiles: np.ndarray,
        tokenizer: BasicSmilesTokenizer,
        alphabet: np.ndarray,
        eps: float,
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
        """
        self.pad_token = len(alphabet)
        self.start_token = len(alphabet) + 1
        self.stop_token = len(alphabet) + 2
        self.tokenizer = tokenizer
        self.max_len = look_ahead_smiles(smiles, self.tokenizer)
        self.index_map = {char: i for i, char in enumerate(alphabet)}
        self.alphabet_size = len(alphabet) + 3

    def transform(
        self, spectra: np.ndarray, smiles: str, substructures: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Transforms the input smiles string into tokenized array with padding"""
        tokenized_smiles = self.tokenizer.tokenize(smiles)
        full_seq = [self.index_map[char] for char in tokenized_smiles] + [
            self.stop_token
        ]
        shifted_seq = [self.start_token] + full_seq[:-1]
        assert len(shifted_seq) == len(full_seq)
        shifted_seq = np.pad(
            shifted_seq,
            (0, self.max_len - len(shifted_seq)),
            "constant",
            constant_values=(self.pad_token,),
        )
        full_seq = np.pad(
            full_seq,
            (0, self.max_len - len(full_seq)),
            "constant",
            constant_values=(self.pad_token,),
        )
        return shifted_seq, full_seq


class SubstructureRepresentationBinary(TargetGeneratorBase):
    """Processes binary substructure representation, augmented with start and stop tokens"""

    def __init__(
        self,
        spectra: np.ndarray,
        labels: np.ndarray,
        smiles: np.ndarray,
        tokenizer: BasicSmilesTokenizer,
        alphabet: np.ndarray,
        eps: float,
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
        """
        self.pad_token = None
        self.start_token = 3
        self.stop_token = 2
        self.max_len = 957 + 1  # 957 substructures plus an additional token
        self.alphabet_size = 4

    def transform(
        self, spectra: np.ndarray, smiles: str, substructures: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Transforms the input binary substructure array into tuple of arrays with stop and start tokens"""
        full_seq = np.concatenate((substructures, [self.stop_token]))
        shifted_seq = np.concatenate(([self.start_token], full_seq[:-1]))
        assert shifted_seq.shape == full_seq.shape
        return shifted_seq, full_seq


class SubstructureRepresentationUnprocessed(TargetGeneratorBase):
    def __init__(
        self,
        spectra: np.ndarray,
        labels: np.ndarray,
        smiles: np.ndarray,
        tokenizer: BasicSmilesTokenizer,
        alphabet: np.ndarray,
        eps: float,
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
        """
        self.pad_token = None
        self.start_token = None
        self.stop_token = None
        self.alphabet_size = 957
        self.max_len = 957

    def transform(
        self, spectra: np.ndarray, smiles: str, substructures: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Transforms the input binary substructure array into tuple of arrays with stop and start tokens"""
        return (substructures,)


class SubstructureRepresentationOneIndexed(TargetGeneratorBase):
    """Processes binary substructures into 1-indexed arrays with padding and ctrl tokens"""

    def __init__(
        self,
        spectra: np.ndarray,
        labels: np.ndarray,
        smiles: np.ndarray,
        tokenizer: BasicSmilesTokenizer,
        alphabet: np.ndarray,
        eps: float,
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
        """
        self.pad_token = 0
        self.stop_token = labels.shape[1] + 1
        self.start_token = self.stop_token + 1
        self.max_len = look_ahead_substructs(labels)
        self.alphabet_size = labels.shape[1] + 3

    def transform(
        self, spectra: np.ndarray, smiles: str, substructures: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Transforms the input binary substructure array into shifted and padded 1-indexed array"""
        full_seq = np.concatenate((substructures, [1]))
        indices = np.arange(len(full_seq)) + 1
        indices = indices * full_seq
        full_seq = indices[indices != 0]
        shifted_seq = np.concatenate(([self.start_token], full_seq[:-1]))
        assert shifted_seq.shape == full_seq.shape
        shifted_seq = np.pad(
            shifted_seq,
            (0, self.max_len - len(shifted_seq)),
            "constant",
            constant_values=(self.pad_token,),
        )
        full_seq = np.pad(
            full_seq,
            (0, self.max_len - len(full_seq)),
            "constant",
            constant_values=(self.pad_token,),
        )
        return shifted_seq, full_seq


class SMILESRepresentationTokenizedWithSubstructs(TargetGeneratorBase):
    """Processes SMILES strings into tokenized arrays with padding, return substructures too"""

    def __init__(
        self,
        spectra: np.ndarray,
        labels: np.ndarray,
        smiles: np.ndarray,
        tokenizer: BasicSmilesTokenizer,
        alphabet: np.ndarray,
        eps: float,
        start_token: str
        | int = None,  # Optionally use this as the start token instead of the default one
        stop_token: str
        | int = None,  # Optionally use this as the stop token instead of the default one
        pad_token: str
        | int = None,  # Optionally use this as the pad token instead of the default one
        shift_mode: str = "regular",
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
            start_token: Optional start token to use instead of the default one. This is only useful
                in the case of prompting where the start token should not be automatically determined
                The start_token can be either a string or an integer; if it is a string, it should be
                part of the alphabet explicitly.

        Note:
            if start/stop/pad token is provided either as a string or an integer, it must be part of the span of the
            alphabet; the only scenario in which the alphabet size adjust is incremented is if no information is provided
            about the token, in which case the token is assigned to be len(alphabet) + some offset.
        """
        assert shift_mode in ["regular", "prompted"]
        self.shift_mode = shift_mode
        self.index_map = {char: i for i, char in enumerate(alphabet)}

        # Keeps track of "virtual" tokens in the alphabet
        alphabet_size_adjust = 0

        if pad_token is not None:
            if isinstance(pad_token, str):
                if pad_token not in self.index_map:
                    raise ValueError(
                        "Provided pad_token string is not part of the alphabet"
                    )
                self.pad_token = self.index_map[pad_token]
            else:
                if pad_token > len(alphabet) - 1:
                    raise ValueError(
                        "Provided pad_token index is out of bounds of the alphabet"
                    )
                self.pad_token = pad_token
        else:
            self.pad_token = len(alphabet)
            alphabet_size_adjust += 1

        if start_token is not None:
            if isinstance(start_token, str):
                if start_token not in self.index_map:
                    raise ValueError(
                        "Provided start_token string is not part of the alphabet"
                    )
                self.start_token = self.index_map[start_token]
            else:
                if start_token > len(alphabet) - 1:
                    raise ValueError(
                        "Provided start_token index is out of bounds of the alphabet"
                    )
                self.start_token = start_token
        else:
            self.start_token = len(alphabet) + 1
            alphabet_size_adjust += 1

        if stop_token is not None:
            if isinstance(stop_token, str):
                if stop_token not in self.index_map:
                    raise ValueError(
                        "Provided stop_token string is not part of the alphabet"
                    )
                self.stop_token = self.index_map[stop_token]
            else:
                if stop_token > len(alphabet) - 1:
                    raise ValueError(
                        "Provided stop_token index is out of bounds of the alphabet"
                    )
                self.stop_token = stop_token
        else:
            self.stop_token = len(alphabet) + 2
            alphabet_size_adjust += 1

        self.tokenizer = tokenizer
        self.max_len = look_ahead_smiles(smiles, self.tokenizer)
        self.alphabet_size = len(alphabet) + alphabet_size_adjust

    def transform(
        self, spectra: np.ndarray, smiles: str, substructures: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Transforms the input smiles string into tokenized array with padding"""
        tokenized_smiles = self.tokenizer.tokenize(smiles)
        if self.shift_mode == "regular":
            # Regular case where you have start token and stop token at the beginning and end
            full_seq = [self.index_map[char] for char in tokenized_smiles] + [
                self.stop_token
            ]
            shifted_seq = [self.start_token] + full_seq[:-1]
        elif self.shift_mode == "prompted":
            # Case where you can have the start token embedded as part of the sequence
            # with prompts before
            full_seq = [self.index_map[char] for char in tokenized_smiles] + [
                self.stop_token
            ]
            shifted_seq = full_seq[:-1]
            full_seq = full_seq[1:]
        assert len(shifted_seq) == len(full_seq)
        shifted_seq = np.pad(
            shifted_seq,
            (0, self.max_len - len(shifted_seq)),
            "constant",
            constant_values=(self.pad_token,),
        )
        full_seq = np.pad(
            full_seq,
            (0, self.max_len - len(full_seq)),
            "constant",
            constant_values=(self.pad_token,),
        )
        return (np.vstack((shifted_seq, full_seq)), substructures)

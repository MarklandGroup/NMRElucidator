import torch
import torch.nn as nn
from torch import Tensor
from typing import Optional
import torch.nn.functional as F
from einops import repeat
from loguru import logger as log


DTYPE_MAP = {
    "float32": torch.float32,
    "float": torch.float32,
    "float64": torch.float64,
    "double": torch.float64,
    "float16": torch.float16,
    "half": torch.float16,
    "int8": torch.int8,
    "int16": torch.int16,
    "short": torch.int16,
    "int32": torch.int32,
    "int": torch.int32,
    "int64": torch.int64,
    "long": torch.int64,
    "uint8": torch.uint8,
    "bool": torch.bool,
}


class SubsWeightedBCELoss(nn.Module):
    def __init__(self, weights: Optional[Tensor] = None):
        super().__init__()
        self.weights = weights

    def forward(self, y_pred: Tensor, y_true: Tensor) -> Tensor:
        """
        Computes the weighted BCE Loss with a different 0/1 class weight per substructure.

        y_pred: (batch_size, num_substructures), the predicted probabilities for each substructure
        y_true: (batch_size, num_substructures), the true substructures present in each molecule
        weights: (batch_size, num_substructures, 2), the weights for each substructure. Each row i represents the
            0 and 1 weight for substructure i. If weights are not given, then the loss is unweighted.
        reduction: The method for reducing the loss. Defaults to 'mean', but can be 'mean' or 'sum'.
        """
        criterion = nn.BCELoss(reduction="none")
        unweighted_loss = criterion(y_pred, y_true)
        # Compute the weight for each substructure now
        if self.weights is not None:
            w = y_true * self.weights[:, :, 1] + (1 - y_true) * self.weights[:, :, 0]
            weighted_loss = w * unweighted_loss
        else:
            weighted_loss = 1 * unweighted_loss
        # Averaged across substructures
        rowwise_meaned = torch.mean(weighted_loss, dim=0)
        assert rowwise_meaned.shape == (957,)
        # Sum for total loss
        tot_loss = torch.sum(rowwise_meaned)
        return tot_loss


class WrappedCrossEntropyLoss(nn.Module):
    def __init__(
        self,
        weight: Optional[Tensor] = None,
        size_average: Optional[bool] = None,
        ignore_index: Optional[int] = -100,
        reduce: Optional[bool] = None,
        reduction: Optional[str] = "mean",
        label_smoothing: Optional[float] = 0.0,
        target_type: Optional[str] = "long",
    ):
        """Wrapper for cross entropy loss that automatically permutes the output of a transformer model"""
        super().__init__()
        assert target_type in DTYPE_MAP, f"Invalid target type {target_type}"
        self.target_type = DTYPE_MAP[target_type]
        self.loss = nn.CrossEntropyLoss(
            weight=weight,
            size_average=size_average,
            ignore_index=ignore_index,
            reduce=reduce,
            reduction=reduction,
            label_smoothing=label_smoothing,
        )

    def forward(
        self,
        pred: Tensor,
        x: tuple[Tensor, tuple[str]],
        y: tuple[Tensor],
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        """
        pred: Predicted tensor from transformer of the shape (batch_size, seq_len, vocab_size)
        x: The input to the transformer for making the prediction
        y: Contains the true labels for the prediction, (shifted_y, full_y)
        device: The deviced to case the target to during the prediction
        dtype: The dtype to cast the target to during the prediction (not used here)
        """
        assert len(pred.shape) == 3, f"Expected 3D tensor, got {len(pred.shape)}"
        assert len(y) == 2, f"Expected a tuple of tensors, got {len(y)}"
        pred = pred.permute(0, 2, 1)
        _, full_y = y
        full_y = full_y.to(dtype=self.target_type)
        return self.loss(pred, full_y)


class WrappedBCELoss(nn.Module):
    def __init__(
        self,
        variant: str = "BCEWithLogitsLoss",
        weight: Optional[Tensor] = None,
        size_average: Optional[bool] = None,
        reduce: Optional[bool] = None,
        reduction: Optional[str] = "mean",
        pos_weight: Optional[Tensor] = None,
    ):
        """Wrapper for BCELoss with ability to toggle b/w logit variants"""
        super().__init__()
        assert variant in ["BCEWithLogitsLoss", "BCELoss"], f"Invalid variant {variant}"
        if variant == "BCEWithLogitsLoss":
            self.loss = nn.BCEWithLogitsLoss(
                weight=weight,
                size_average=size_average,
                reduce=reduce,
                reduction=reduction,
                pos_weight=pos_weight,
            )
        elif variant == "BCELoss":
            self.loss = nn.BCELoss(
                weight=weight,
                size_average=size_average,
                reduce=reduce,
                reduction=reduction,
            )

    def forward(
        self,
        pred: Tensor,
        x: tuple[Tensor, tuple[str]],
        y: tuple[Tensor],
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        """
        pred: Predicted tensor from model of any shape
        x: The input to the model for making the prediction
        y: Contains the true labels for the prediction, (shifted_y, full_y)
        device: The deviced to case the target to during the prediction
        dtype: The dtype to cast the target to during the prediction (not used here)
        """
        assert len(y) == 1, f"Expected a tuple of a single tensor, got {len(y)}"
        (y_target,) = y
        if device is not None:
            y_target = y_target.to(device)
        if dtype is not None:
            y_target = y_target.to(dtype=dtype)
        return self.loss(pred, y_target)


class WrappedMultitaskLoss(nn.Module):
    """Variant of the multitask loss with a more open interface and expanded functionality, intended to work with
    the new abstracted versions of the get_loss() methods within networks.
    """

    def __init__(
        self,
        substructure_weight: float,
        structure_weight: float,
        structure_loss: str = "WrappedCrossEntropyLoss",
        structure_loss_args: dict = {},
        substructure_loss: str = "WrappedBCELoss",
        substructure_loss_args: dict = {},
        pre_spec_mode: Optional[str] = None,
    ):
        super().__init__()
        self.SUBSTRUCTURE_weight = substructure_weight
        self.STRUCT_weight = structure_weight
        assert structure_loss in [
            "WrappedCrossEntropyLoss",
            "MaskedCrossEntropyLoss",
        ], f"Invalid structure loss {structure_loss}"
        if structure_loss == "WrappedCrossEntropyLoss":
            self.structure_loss = WrappedCrossEntropyLoss(**structure_loss_args)
        elif structure_loss == "MaskedCrossEntropyLoss":
            self.structure_loss = MaskedCrossEntropyLoss(**structure_loss_args)
        assert substructure_loss in ["WrappedBCELoss"], (
            f"Invalid substructure loss {substructure_loss}"
        )
        self.substructure_loss = WrappedBCELoss(**substructure_loss_args)
        if pre_spec_mode is not None:
            self.forward = lambda *args: self._forward(pre_spec_mode, *args)
        else:
            self.forward = self._forward

    def _unpack_to_list(self, x: Tensor, dim: int) -> list[Tensor]:
        """
        Given a tensor of elements, unpacks the tensor into a tuple of tensors. For exasmple,
        a tensor of shape (N, 2, E) -> ((N, E), (N, E))
        """
        return [torch.select(x, dim, i) for i in range(x.shape[dim])]

    def _forward(
        self,
        mode: str,
        pred: Tensor | tuple[Tensor, Tensor],
        x: tuple[Tensor, tuple[str]],
        y: tuple[Tensor],
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        """
        mode: The mode of the loss, either 'substructure' or 'structure'
        y_pred: The predicted tensor from the model
        x: The input to the model for making the prediction
        y: Contains the true labels for the prediction, (shifted_y, full_y)
        device: The deviced to case the target to during the prediction
        dtype: The dtype to cast the target to during the prediction (not used here)
        """
        if mode == "substructure":
            return self.SUBSTRUCTURE_weight * self.substructure_loss(
                pred, x, y, device, dtype
            )
        elif mode == "structure":
            return self.STRUCT_weight * self.structure_loss(pred, x, y, device, dtype)
        elif mode == "combined":
            assert len(pred) == 2, f"Expected a tuple of two tensors, got {len(pred)}"
            # Assumes that the first tensor is the structure prediction and the second is the substructure prediction
            # Assumes that the prediction is (structure_pred, substructure_pred)
            #   and the target is (structure_target, substructure_target)
            struct_pred = pred[0]
            substruct_pred = pred[1]
            struct_target, substruct_target = y
            struct_target = self._unpack_to_list(struct_target, 1)
            structure_loss = self.STRUCT_weight * self.structure_loss(
                struct_pred, x, struct_target, device, dtype
            )
            substructure_loss = self.SUBSTRUCTURE_weight * self.substructure_loss(
                substruct_pred, x, (substruct_target,), device, dtype
            )
            return structure_loss + substructure_loss


CrossEntropyLoss = nn.CrossEntropyLoss
BCELoss = nn.BCELoss


class MaskedCrossEntropyLoss(nn.Module):
    def __init__(
        self, separator_index: int, ignore_index: int = -100, target_dtype: str = "long"
    ):
        super().__init__()
        assert target_dtype in DTYPE_MAP, f"Invalid target dtype {target_dtype}"
        self.target_dtype = DTYPE_MAP[target_dtype]
        self.loss = nn.CrossEntropyLoss(
            ignore_index=ignore_index,
            reduction="none",  # We will apply the mask manually
        )
        self.separator_index = separator_index

    def forward(
        self,
        y_pred: Tensor,
        x: tuple[Tensor, tuple[str]],
        y_true: Tensor,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tensor:
        """
        Masking is required to prevent loss computation over the "prompt", which consists of
        precursor molecules joined by separator tokens.
        Args:
            y_pred: (N, T, E), the predicted logits
            y_true: (N, T), the true labels
        Other args included for interface consistency
        """
        assert len(y_pred.shape) == 3, f"Expected 3D tensor, got {len(y_pred.shape)}"
        assert len(y_true) == 2, f"Expected a tuple of tensors, got {len(y_true)}"
        # Unpack the tuple here
        _, y_true = y_true
        y_true = y_true.to(self.target_dtype)
        separator_mask = y_true == self.separator_index
        all_indices = torch.arange(y_true.shape[1], device=y_true.device)
        all_indices = repeat(all_indices, "t -> n t", n=y_true.shape[0])  # (N, T)
        prod = all_indices * separator_mask.long()  # (N, T)
        max_indices = torch.argmax(prod, dim=-1).reshape(-1, 1)  # (N, 1)
        # Map max_indices of 0 to -1. This ensures that sequences without precursors of the
        # form <smiles><eos> as the target and <separator_index><smiles> as the input
        # are not masked at all during
        max_indices[max_indices == 0] = -1
        mask_lteq = all_indices <= max_indices  # (N, T)
        mask_gt = all_indices > max_indices  # (N, T)
        all_indices = all_indices.masked_fill(mask_lteq, 0)  # (N, T)
        all_indices = all_indices.masked_fill(mask_gt, 1)  # (N, T)
        selection_mask = all_indices.bool()
        selection_mask = selection_mask.reshape(-1)  # (N * T)

        y_pred = y_pred.reshape(-1, y_pred.shape[-1])  # (N * T, E)
        y_true = y_true.reshape(-1)  # (N * T)
        loss = self.loss(y_pred, y_true)  # (N * T)
        loss = loss[selection_mask].mean()
        return loss


class MultiTaskLoss(nn.Module):
    def __init__(
        self,
        ignore_index: int,
        substructure_weight: float,
        structure_weight: float,
        use_substruct_logits: bool = True,
        masked_cross_entropy: bool = False,
        separator_index: Optional[int] = None,
    ):
        super().__init__()
        self.ignore_index = ignore_index
        self.SUBSTRUCTURE_weight = substructure_weight
        self.STRUCT_weight = structure_weight
        if masked_cross_entropy:
            assert separator_index is not None, (
                "separator_index must be provided for masked cross entropy loss"
            )
            log.info(
                f"Using masked cross entropy loss with separator index {separator_index} and ignore index {ignore_index}"
            )
            # MaskedCrossEntropyLoss is a custom loss that masks out the "prompt" in loss calculations
            self.structure_loss = MaskedCrossEntropyLoss(
                separator_index=separator_index, ignore_index=ignore_index
            )
        else:
            log.info(
                f"Using standard cross entropy loss with ignore index {ignore_index}"
            )
            self.structure_loss = nn.CrossEntropyLoss(ignore_index=self.ignore_index)
        # BCELossWithLogits is safer for autocasting by distributed training in torch lightning
        #   unlike the original implementation which uses BCELoss() after a sigmoid activation.
        # Both versions are maintained for compatibility.
        if use_substruct_logits:
            self.substructure_loss = nn.BCEWithLogitsLoss()
        else:
            self.substructure_loss = nn.BCELoss()

    def forward(self, mode: str, y_pred: Tensor, y_true: Tensor) -> Tensor:
        if mode == "substructure":
            return self.SUBSTRUCTURE_weight * self.substructure_loss(y_pred, y_true)
        elif mode == "structure":
            return self.STRUCT_weight * self.structure_loss(y_pred, y_true)


class SymmetricLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, sim_matrix: Tensor) -> Tensor:
        """
        Computes the symmetric cross entropy loss on a similarity matrix.
        sim_matrix: (batch_size, batch_size), the similarity matrix between two sets of vectors.

        This loss function maximizes the on-diagonal elements of the similarity matrix, thereby enforcing a
        contrastive learning objective
        """
        labels = torch.arange(sim_matrix.shape[0])
        loss_i = F.cross_entropy(sim_matrix, labels)
        loss_t = F.cross_entropy(sim_matrix.T, labels)
        return (loss_i + loss_t) / 2

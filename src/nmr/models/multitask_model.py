# ruff: noqa: E731
from nmr.networks import forward_fxns, embeddings
import torch
from torch import nn, Tensor
from typing import Tuple, Callable, Optional
import nmr.models
import pickle
from loguru import logger as log


class MultiTaskModel(nn.Module):
    """Model that predicts substructures and structures"""

    def __init__(
        self,
        src_embed: str,
        src_embed_options: dict,
        structure_model: str,
        structure_model_args: dict,
        substructure_model: str,
        substructure_model_args: dict,
        forward_fxn: str,
        structure_model_ckpt: str,
        substructure_model_ckpt: str,
        # Arguments for partial embedding mapping
        embedding_mapping: str = None,
        pretrained_embedding_tensor: str = None,
        target_embedding_key: str = None,
        # Arguments for parameter freezing
        freeze_components: Optional[list[str]] | str = None,
        device: torch.device = None,
        dtype: torch.dtype = torch.float,
    ):
        """Constructor for multitask model that takes in a src embedding used to produce a structure and substructure prediction

        The embedding_mapping argument is used to specify a mapping from the pretrained embedding tensor into the new embedding space. This is used
        for transferring SMILES embeddings when expanding the vocabulary during a second phase of training. The embedding_mapping and pretrained_embedding_tensor
        should be strings that map to pickle files that specify a mapping (2D tensor where first column is source index and second column is target index) and a tensor of
        shape (V, D) where V is the vocbulary size and D is the embedding dimension, respectively, of the pretrained embeddings.

        In the multitask case, this is only relevant for transferring the embeddings for the structure elucidation model, specifically for the
        target embedding which is related to SMILES strings. The target_embedding_key is the key that maps to the correct embedding in the state dictionary of the
        model.
        """
        super().__init__()
        self.src_embed = getattr(embeddings, src_embed)(**src_embed_options)
        self.structure_model = getattr(nmr.models, structure_model)(
            **structure_model_args
        )
        self.substructure_model = getattr(nmr.models, substructure_model)(
            **substructure_model_args
        )
        src_embed_dim = self.src_embed.d_model
        structure_model_dim = self.structure_model.network.d_model
        substructure_model_dim = self.substructure_model.network.d_model

        # Connecting linear transformations
        self.structure_connector = nn.Linear(src_embed_dim, structure_model_dim)
        self.substructure_connector = nn.Linear(src_embed_dim, substructure_model_dim)

        self.fwd_fn = getattr(forward_fxns, forward_fxn)
        self.device = device
        self.dtype = dtype
        self.initialize_weights()
        if structure_model_ckpt is not None:
            self._partial_load_weights(self.structure_model, structure_model_ckpt)
        if substructure_model_ckpt is not None:
            self._partial_load_weights(self.substructure_model, substructure_model_ckpt)

        if (
            (embedding_mapping is not None)
            and (pretrained_embedding_tensor is not None)
            and (target_embedding_key is not None)
        ):
            self._load_pretrained_embeddings(
                self.structure_model,
                embedding_mapping,
                pretrained_embedding_tensor,
                target_embedding_key,
            )
        self.freeze_components = freeze_components
        self.device = device
        self.dtype = dtype

    def initialize_weights(self) -> None:
        """initialize network weights"""
        self.structure_model.initialize_weights()
        self.substructure_model.initialize_weights()

    def freeze(self) -> None:
        """Disables gradients for specific network components"""
        if self.freeze_components is not None:
            if isinstance(self.freeze_components, str):
                if self.freeze_components.lower() == "all":
                    log.warning("Freeezing all components of the encoder network")
                    for param in self.parameters():
                        param.requires_grad = False
                else:
                    log.info(f"Loading freeze components from {self.freeze_components}")
                    with open(self.freeze_components, "rb") as f:
                        self.freeze_components = pickle.load(f)
                        for name, param in self.named_parameters():
                            if name in self.freeze_components:
                                log.info(f"Freezing parameter: {name}")
                                param.requires_grad = False
            elif isinstance(self.freeze_components, list):
                log.info(f"Freezing components: {self.freeze_components}")
                for name, param in self.named_parameters():
                    if name in self.freeze_components:
                        log.info(f"Freezing parameter: {name}")
                        param.requires_grad = False
            else:
                raise ValueError("freeze_components must be a list or a string")

    def _partial_load_weights(self, model: nn.Module, ckpt: str) -> None:
        ckpt = torch.load(ckpt, map_location=self.device)["model_state_dict"]
        model_state = model.state_dict()
        pretrained_dictionary = {}
        for k, v in ckpt.items():
            if k in model_state:
                if model_state[k].shape == v.shape:
                    pretrained_dictionary[k] = v
                else:
                    log.warning(
                        f"Could not load {k}: expected {model_state[k].shape} but got {v.shape}"
                    )
            else:
                log.warning(
                    f"Could not load {k} because it is not in the model state dictionary"
                )
        log.info("The following keys are ignored in the model:")
        for k in model_state:
            if k not in pretrained_dictionary:
                log.info(k)
        model.load_state_dict(pretrained_dictionary, strict=False)

    def _load_pretrained_embeddings(
        self,
        model: nn.Module,
        embedding_mapping: str,
        pretrained_embedding_tensor: str,
        target_embedding_key: str,
    ) -> None:
        log.info("Checking state dictionary key correctness")
        curr_state_dict = model.state_dict()
        if target_embedding_key not in curr_state_dict:
            log.warning(
                f"Target embedding key {target_embedding_key} not found in model state dictionary. Skipping loading pretrained embeddings."
            )
            return

        # Load embedding mapping
        log.info("Loading embedding mapping from {}".format(embedding_mapping))
        with open(embedding_mapping, "rb") as f:
            mapping = pickle.load(f)
        assert isinstance(mapping, Tensor) and mapping.ndim == 2, (
            "Embedding mapping should be a 2D tensor"
        )
        max_src_index = mapping[:, 0].max().item()
        max_target_index = mapping[:, 1].max().item()

        # Load pretrained embeddings
        log.info(
            "Loading pretrained embeddings from {}".format(pretrained_embedding_tensor)
        )
        with open(pretrained_embedding_tensor, "rb") as f:
            pretrained_embeddings = pickle.load(f)
        assert (
            isinstance(pretrained_embeddings, Tensor)
            and pretrained_embeddings.ndim == 2
        ), "Pretrained embeddings should be a 2D tensor"
        assert pretrained_embeddings.shape[0] > max_src_index, (
            "Pretrained embeddings should have at least as many rows as the maximum source index in the mapping"
        )
        assert pretrained_embeddings.shape[1] == model.network.d_model, (
            "Pretrained embeddings should match the model's embedding dimension"
        )

        # The goal is to map the pretrained embeddings into the new embedding weight
        log.info(
            f"Loading pretrained embeddings for target key {target_embedding_key} into model."
        )
        target_embedding_weights = curr_state_dict[target_embedding_key]
        assert target_embedding_weights.shape[0] > max_target_index, (
            "Target embedding weights should have at least as many rows as the maximum target index in the mapping"
        )
        assert target_embedding_weights.shape[1] == pretrained_embeddings.shape[1], (
            "Target embedding weights should match the pretrained embeddings dimension"
        )
        # Map the pretrained embeddings to the new embedding space
        tgt_indices = mapping[:, 1].long()
        src_indices = mapping[:, 0].long()
        target_embedding_weights[tgt_indices] = pretrained_embeddings[src_indices]
        # Update the state dictionary with the new target embedding weights
        curr_state_dict[target_embedding_key] = target_embedding_weights
        # Load the updated state dictionary back into the model, enforce strictness with loading
        model.load_state_dict(curr_state_dict, strict=True)
        log.info("Pretrained embeddings loaded successfully.")

    def _sanitize_forward_args(self, x, y):
        inp, _ = x
        structure_targets, substructure_targets = y
        return inp, structure_targets, substructure_targets

    def _unpack_to_list(self, x: Tensor, dim: int) -> list[Tensor]:
        """
        Given a tensor of elements, unpacks the tensor into a tuple of tensors. For exasmple,
        a tensor of shape (N, 2, E) -> ((N, E), (N, E))
        """
        return [torch.select(x, dim, i) for i in range(x.shape[dim])]

    def forward(
        self, x: Tuple[Tensor, Tuple], y: Tuple[Tensor, Tensor], eval_paths: list[str]
    ) -> Tensor:
        """
        The argument eval_paths indicates which submodels to evaluate. It can contain the following values:
            'structure': The structure model is evaluated on this forward pass
            'substructure': The substructure model is evaluated on this forward pass
        Note that the forward() function is not used in get_loss. This is because get_loss will always
        evaluate both submodels. If one wishes to only use one submodel, they should train the models
        using the convolutional embedding instead.
        """
        src, struct_targs, substruct_targs = self._sanitize_forward_args(x, y)
        if "structure" in eval_paths:
            src_struct_embedded, src_struct_key_pad_mask = self.fwd_fn(
                src,
                self.structure_model.network.d_model,
                self.src_embed,
                self.structure_model.network.src_pad_token,
                self.structure_model.network.pos_encoder,
            )
            src_struct_embedded = self.structure_connector(src_struct_embedded)
            structure_output = self.structure_model(
                ((src_struct_embedded, src_struct_key_pad_mask), None), struct_targs
            )
        else:
            structure_output = None
        if "substructure" in eval_paths:
            src_substruct_embedded, src_substruct_key_pad_mask = self.fwd_fn(
                src,
                self.substructure_model.network.d_model,
                self.src_embed,
                self.substructure_model.network.src_pad_token,
                self.substructure_model.network.pos_encoder,
            )

            src_substruct_embedded = self.substructure_connector(src_substruct_embedded)

            substructure_output = self.substructure_model(
                ((src_substruct_embedded, src_substruct_key_pad_mask), None)
            )
        else:
            substructure_output = None
        return structure_output, substructure_output

    def get_loss(
        self,
        x: Tuple[Tensor, Tuple],
        y: Tuple[Tensor],
        loss_fn: Callable[[Tensor, Tensor], Tensor],
    ) -> Tensor:
        structure_loss = lambda *args: loss_fn("structure", *args)
        substructure_loss = lambda *args: loss_fn("substructure", *args)
        src, struct_targs, substruct_targs = self._sanitize_forward_args(x, y)
        src_struct_embedded, src_struct_key_pad_mask = self.fwd_fn(
            src,
            self.structure_model.network.d_model,
            self.src_embed,
            self.structure_model.network.src_pad_token,
            self.structure_model.network.pos_encoder,
        )
        src_substruct_embedded, src_substruct_key_pad_mask = self.fwd_fn(
            src,
            self.substructure_model.network.d_model,
            self.src_embed,
            self.substructure_model.network.src_pad_token,
            self.substructure_model.network.pos_encoder,
        )
        src_struct_embedded = self.structure_connector(src_struct_embedded)
        src_substruct_embedded = self.substructure_connector(src_substruct_embedded)
        # Loss scaling factors are multiplied within forward() calls
        structure_loss = self.structure_model.get_loss(
            ((src_struct_embedded, src_struct_key_pad_mask), None),
            self._unpack_to_list(struct_targs, 1),
            structure_loss,
        )
        substructure_loss = self.substructure_model.get_loss(
            ((src_substruct_embedded, src_substruct_key_pad_mask), None),
            (substruct_targs,),
            substructure_loss,
        )
        return structure_loss + substructure_loss

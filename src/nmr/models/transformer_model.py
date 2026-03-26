from nmr.networks import transformer, forward_fxns, embeddings
import torch
from torch import nn, Tensor
from typing import Tuple, Callable, Optional, Any
import pickle
from loguru import logger as log


class TransformerModel(nn.Module):
    """Example model wrapper for transformer network"""

    def __init__(
        self,
        transformer_variant: str,
        src_embed: str,
        src_embed_options: dict,
        tgt_embed: str,
        tgt_embed_options: dict,
        out_head: str,
        out_head_options: dict,
        mem_out_head: str,
        mem_out_head_options: dict,
        src_pad_token: int,
        tgt_pad_token: int,
        src_forward_function: str,
        tgt_forward_function: str,
        freeze_components: Optional[list[str]] | str = None,
        d_model: int = 512,
        nhead: int = 8,
        num_encoder_layers: int = 6,
        num_decoder_layers: int = 6,
        dim_feedforward: int = 2048,
        dropout: float = 0.1,
        activation: str = "relu",
        custom_encoder: Optional[Any] = None,
        custom_decoder: Optional[Any] = None,
        target_size: int = 50,
        source_size: int = 957,
        layer_norm_eps: float = 1e-05,
        batch_first: bool = True,
        norm_first: bool = False,
        bias: bool = True,
        expose_memory: bool = False,
        device: torch.device = None,
        dtype: torch.dtype = torch.float,
    ):
        r"""Most parameters are standard for the PyTorch transformer class. A few specific ones that have been added:

        src_embed: The name of the embedding module for the src tensor passed to the model
        src_embed_options: Dictionary of options for the src embedding module
        tgt_embed: The name of the embedding module for the tgt tensor passed to the model
        tgt_embed_options: Dictionary of options for the tgt embedding module
        out_head: The name of the output head module for the model
        out_head_options: Dictionary of options for the output head module
        src_pad_token: The index used to indicate padding in the source sequence
        tgt_pad_token: The index used to indicate padding in the target sequence
        src_forward_function: Name of the function that processes the src tensor using the src embedding, src pad token, and positional encoding to generate
            the embedded src and the src_key_pad_mask
        tgt_forward_function: Name of the function that processes the tgt tensor using the tgt embedding, tgt pad token, and positional encoding to generate
            the embedded tgt and the tgt_key_pad_mask
        freeze_components: List of component names to freeze OR a string specifying the path to a pickle file containing the list of components to freeze OR
            the word "all" to freeze all components during training
        target_size (int): Size of the target alphabet (including start, stop, and pad tokens).
        source_size (int): Size of the source alphabet (including start, stop, and pad tokens).
        batch_first is set to be default True, more intuitive to reason about dimensionality if batching
            dimension is first
        mem_out_head: An output head that operates on the exposed memory in the decoupled transformer
        mem_out_head_optins: Dictionary of options for the memory output head
        """

        super().__init__()
        assert transformer_variant in ["regular_transformer", "decoupled_transformer"]

        # Selecting out the right embedding options
        if src_embed == "mlp":
            src_embed_layer = embeddings.ProbabilityEmbedding(
                d_model, **src_embed_options
            )
        elif src_embed == "single_linear":
            src_embed_layer = embeddings.SingleLinear(d_model, **src_embed_options)
        elif src_embed == "matrix_scale":
            src_embed_layer = embeddings.MatrixScaleEmbedding(
                d_model, source_size, **src_embed_options
            )
        elif src_embed == "spectra_continuous":
            src_embed_layer = embeddings.NMRContinuousEmbedding(
                d_model, **src_embed_options
            )
        elif src_embed == "nn.embed":
            src_embed_layer = nn.Embedding(
                source_size, d_model, padding_idx=src_pad_token
            )
        elif src_embed == "convolutional":
            src_embed_layer = embeddings.ConvolutionalEmbedding(
                d_model, **src_embed_options
            )
        elif src_embed == "conv_cross_attention":
            src_embed_layer = embeddings.ConvCrossAttnHC(d_model, **src_embed_options)

        elif src_embed == "fidnet":
            src_embed_layer = embeddings.FIDNetEmbedding(d_model, **src_embed_options)
        elif src_embed is None:
            src_embed_layer = None
        else:
            raise ValueError("Unsupported source embedding")

        assert tgt_embed == "nn.embed"
        tgt_embed_layer = nn.Embedding(target_size, d_model, padding_idx=tgt_pad_token)

        if mem_out_head == "nn.linear":
            mem_out_head_layer = nn.Linear(d_model, **mem_out_head_options)
        elif mem_out_head == "identity":
            mem_out_head_layer = nn.Identity()
        elif mem_out_head == "mem_to_substruct":
            mem_out_head_layer = transformer.MemToSubstruct(
                d_model, **mem_out_head_options
            )
        elif mem_out_head is None:
            mem_out_head_layer = None

        src_forward_function = getattr(forward_fxns, src_forward_function)
        tgt_forward_function = getattr(forward_fxns, tgt_forward_function)

        # Selecting the output head
        if out_head == "target_linear":
            out_head_layer = nn.Linear(d_model, target_size)
        elif out_head == "multitask_out":
            out_head_layer = transformer.MultitaskOut(d_model, **out_head_options)

        if transformer_variant == "regular_transformer":
            self.network = transformer.Transformer(
                src_embed_layer,
                tgt_embed_layer,
                out_head_layer,
                src_pad_token,
                tgt_pad_token,
                src_forward_function,
                tgt_forward_function,
                d_model,
                nhead,
                num_encoder_layers,
                num_decoder_layers,
                dim_feedforward,
                dropout,
                activation,
                custom_encoder,
                custom_decoder,
                target_size,
                source_size,
                layer_norm_eps,
                batch_first,
                norm_first,
                device,
                dtype,
            )
        elif transformer_variant == "decoupled_transformer":
            self.network = transformer.DecoupledTransformer(
                src_embed_layer,
                tgt_embed_layer,
                out_head_layer,
                mem_out_head_layer,
                src_pad_token,
                tgt_pad_token,
                src_forward_function,
                tgt_forward_function,
                d_model,
                nhead,
                num_encoder_layers,
                num_decoder_layers,
                dim_feedforward,
                dropout,
                activation,
                custom_encoder,
                custom_decoder,
                target_size,
                source_size,
                layer_norm_eps,
                batch_first,
                norm_first,
                bias,
                expose_memory,
                device,
                dtype,
            )
        self.initialize_weights()
        self.freeze_components = freeze_components
        self.device = device
        self.dtype = dtype

    def initialize_weights(self) -> None:
        """Initializes network weights
        Non-1D parameters are initialized using Xavier initialization
        """
        for p in self.network.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def freeze(self) -> None:
        """Disables gradients for specific network components"""
        if self.freeze_components is not None:
            if isinstance(self.freeze_components, str):
                if self.freeze_components.lower() == "all":
                    log.warning("Freeezing all components of the encoder network")
                    for param in self.network.parameters():
                        param.requires_grad = False
                else:
                    log.info(f"Loading freeze components from {self.freeze_components}")
                    with open(self.freeze_components, "rb") as f:
                        self.freeze_components = pickle.load(f)
                        for name, param in self.network.named_parameters():
                            if name in self.freeze_components:
                                log.info(f"Freezing parameter: {name}")
                                param.requires_grad = False
            elif isinstance(self.freeze_components, list):
                log.info(f"Freezing components: {self.freeze_components}")
                for name, param in self.network.named_parameters():
                    if name in self.freeze_components:
                        log.info(f"Freezing parameter: {name}")
                        param.requires_grad = False
            else:
                raise ValueError("freeze_components must be a list or a string")

    def forward(self, x: Tuple[Tensor, Tuple], y: Tuple[Tensor, Tensor]) -> Tensor:
        return self.network(x, y)

    def get_loss(
        self,
        x: Tuple[Tensor, Tuple],
        y: Tuple[Tensor],
        loss_fn: Callable[[Tensor, Tensor], Tensor],
    ) -> Tensor:
        return self.network.get_loss(x, y, loss_fn)



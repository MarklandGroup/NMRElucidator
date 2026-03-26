"""
Implementation of CLIP for mixing spectral and textual sources
"""

from torch import nn, Tensor
import torch
import numpy as np
import nmr.models
from typing import Callable
from loguru import logger as log


class SpectraCLIP(nn.Module):
    def __init__(
        self,
        txt_encoder_model: str,
        txt_encoder_model_args: dict,
        txt_encoder_ckpt: str,
        spec_encoder_model: str,
        spec_encoder_model_args: dict,
        spec_encoder_ckpt: str,
        joint_embedding_dim: int,
        temp_init_val: float = 0.07,
        temp_max_clamp: float = 100,
    ) -> None:
        super().__init__()
        self.txt_encoder = getattr(nmr.models, txt_encoder_model)(
            **txt_encoder_model_args
        )
        self.spec_encoder = getattr(nmr.models, spec_encoder_model)(
            **spec_encoder_model_args
        )
        self.txt_projection = nn.Linear(
            self.txt_encoder.network.d_model, joint_embedding_dim
        )
        self.spec_projection = nn.Linear(
            self.spec_encoder.network.d_model, joint_embedding_dim
        )
        # Taken from https://github.com/openai/CLIP/blob/main/clip/model.py#L295
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / temp_init_val))
        self.temp_max_clamp = temp_max_clamp
        self.initialize_weights()
        if txt_encoder_ckpt is not None:
            self._partial_load_weights(self.txt_encoder, txt_encoder_ckpt)
        if spec_encoder_ckpt is not None:
            self._partial_load_weights(self.spec_encoder, spec_encoder_ckpt)

    def initialize_weights(self) -> None:
        """initialize network weights"""
        self.structure_model.initialize_weights()
        self.substructure_model.initialize_weights()

    def freeze(self) -> None:
        """Disables gradients for specific components of the network"""
        self.structure_model.freeze()
        self.substructure_model.freeze()

    def _partial_load_weights(self, model: nn.Module, ckpt: str) -> None:
        ckpt = torch.load(ckpt, map_location=self.device)
        # Determine if the dictionary comes from a lightning model or from a standard model
        if ("callbacks" in ckpt) or ("pytorch-lightning_version" in ckpt):
            # Lightning
            ckpt = ckpt["state_dict"]
            ckpt = {".".join(k.split(".")[1:]): v for k, v in ckpt.items()}
        else:
            # Native code
            assert "model_state_dict" in ckpt
            ckpt = ckpt["model_state_dict"]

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

    def _sanitize_forward_args(self, x, y):
        inp_x, _ = x
        inp_y, tgt_y = y
        return inp_x, inp_y, tgt_y

    def forward(self, x: tuple[Tensor, tuple], y: tuple[Tensor, Tensor]) -> Tensor:
        """Implements the CLIP forward pass to generate the batched square matrix of dot product similarities"""
        inp_x, inp_y, _ = self._sanitize_forward_args(x, y)
        txt_embed = self.txt_encoder(inp_x)  # (B, d_txt)
        spec_embed = self.spec_encoder(inp_y)  # (B, d_spec)
        txt_embed = self.txt_projection(txt_embed)
        spec_embed = self.spec_projection(spec_embed)
        # L2 normalization
        txt_embed = txt_embed / txt_embed.norm(dim=-1, keepdim=True)
        spec_embed = spec_embed / spec_embed.norm(dim=-1, keepdim=True)
        # They clamped to a maximum of 100 for logit scale to ensure stability during softmax
        return torch.mm(txt_embed, spec_embed.T) * torch.exp(self.logit_scale).clamp(
            1e-6, self.temp_max_clamp
        )

    def get_loss(
        self,
        x: tuple[Tensor, tuple],
        y: tuple[Tensor],
        loss_fn: Callable[
            [
                Tensor,
            ],
            Tensor,
        ] = None,
    ) -> Tensor:
        """Implements the CLIP symmetric loss function"""
        sim_matrix = self.forward(x, y)
        # Symmetric loss
        return loss_fn(sim_matrix)

import torch
from torch import Tensor
from collections.abc import Iterable
from torch import nn
import math
from torch.nn import functional as F
from einops import repeat
from loguru import logger as log


class ProbabilityEmbedding(nn.Module):
    """MLP based connection between substructure predictions and transformer."""

    def __init__(self, d_model: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(1, d_model), nn.ReLU(), nn.Linear(d_model, d_model), nn.Tanh()
        )

    def forward(self, x: Tensor) -> Tensor:
        """
        x: (batch_size, seq_len, 1)
        """
        return self.layers(x)


class SingleLinear(nn.Module):
    """Single linear layer to connect value to correct model dimensionality"""

    def __init__(self, d_model: int):
        super().__init__()
        self.layers = nn.Linear(1, d_model)

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(x)


class MatrixScaleEmbedding(nn.Module):
    """Broadcast matrix multiplication connection between substructure predictions and transformer."""

    def __init__(self, d_model: int, n_substructures: int = 957):
        super().__init__()
        self.n_substructures = n_substructures
        self.layers = nn.Parameter(
            nn.init.xavier_uniform_(torch.empty(self.n_substructures, d_model))
        )

    def forward(self, x: Tensor) -> Tensor:
        """
        x: (batch_size, seq_len, 1)
        """
        return x * self.layers


class NMRContinuousEmbedding(nn.Module):
    def __init__(self, d_model: int, num_heads: int = 1, input_dim: int = 2):
        """
        For implementation simplicity, only use one head for now,
            extending to multiple heads is trivial.
        """
        super().__init__()
        self.heads = nn.ModuleList(
            [nn.Linear(input_dim, d_model // num_heads) for _ in range(num_heads)]
        )

    def forward(self, x):
        """
        x: Tensor, shape (batch_size, seq_len, 2)
        Returns the embedded tensor (batch_size, seq_len, d_model)
        """
        out = [head(x) for head in self.heads]
        return torch.cat(out, dim=-1)


class NNEmbedWithTypeFeature(nn.Module):
    """Embedding layer for spectral source data that includes a type feature
    denoting whether the point came from CNMR or HNMR
    """

    def __init__(
        self, source_size: int, d_model: int, padding_idx: int, embed_mode: str = "add"
    ):
        """embed_mode controls how the type feature is added. If 'add', the type feature is added to the
        intensity embedding. If 'concat', the type feature is concatenated to the intensity embedding and
        both components start as d_model//2"""
        assert d_model % 2 == 0
        assert embed_mode in ["add", "concat"]
        super().__init__()
        if embed_mode == "concat":
            d_model = d_model // 2
        self.intensity_embed = nn.Embedding(
            source_size, d_model, padding_idx=padding_idx
        )
        # Type embedding: 1 for HNMR, 2 for CNMR, and 3 for separating token (if present).
        #   0 remains consistent as padding
        self.type_embed = nn.Embedding(4, d_model, padding_idx=padding_idx)
        self.embed_mode = embed_mode

    def forward(self, x: Tensor) -> Tensor:
        """
        x: (batch_size, 3, seq_len)
        """
        src, src_type = x[:, 0, :], x[:, -1, :]
        if self.embed_mode == "add":
            return self.intensity_embed(src) + self.type_embed(src_type)
        elif self.embed_mode == "concat":
            return torch.cat(
                (self.intensity_embed(src), self.type_embed(src_type)), dim=-1
            )


class ConvolutionalEmbedding(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_hnmr_features: int = 28000,
        n_cnmr_features: int = 40,
        pool_variation: str = "max",
        pool_size_1: int = 12,
        out_channels_1: int = 64,
        kernel_size_1: int = 5,
        pool_size_2: int = 20,
        out_channels_2: int = 128,
        kernel_size_2: int = 9,
        add_pos_encode: bool = True,
        use_hnmr: bool = True,
        use_cnmr: bool = True,
        h_dropout_rate: float = 0.0,
        c_dropout_rate: float = 0.0,
        # Some additional arguments for embedding of CNMR features
        cnmr_embedding_method: str = "binary",
        cnmr_vocab_size: int = 1024,
        cnmr_max_shift: float = 250.0,
        cnmr_min_shift: float = -15.0,
    ):
        """Construct features over the spectrum using the same convolutional heads as
        the convolutional neural network. The convolutional head involves
        two 1D convolutions interspersed with max pooling. The channel dimensionalities
        are tunable, but default is out_channels_one = 64, out_channels_two = 128.
        Convolution strides are 1, padding is 'valid' (no padding), and the activation
        function is ReLU.

        Args:
            d_model: Model dimensionality for downstream transformer
            n_hnmr_features: The number of hnmr features, defaults to 28000
            n_cnmr_features: The number of cnmr features, defaults to 40, used to select out the section of the vector
                corresponding to the 13C NMR spectrum.
            pool_variation: The type of pooling to use, either 'max' or 'avg' where
                'max' is max pooling and 'avg' is average pooling, both 1D variants
            pool_size_1/2: Size and stride for the respective max pooling layer
            out_channels_1/2: Number of output channels after the respective convolutional layer
            kernel_size_1/2: Kernel size for the respective convolutional layer
            add_pos_encode: Whether to add a positional encoding to the output of this source
                embedding.
            use_hnmr: Whether HNMR information is used by the network, defaults to True
            use_cnmr: Whether CNMR information is used by the network, defaults to True
            h_dropout_rate: Dropout rate for H NMR spectra inputs, defaults to 0.0
            c_dropout_rate: Dropout rate for C NMR spectra inputs, defaults to 0.0
            cnmr_embedding_method (str): One of "binary", "continuous", "pre_tokenized", where:
                "binary": Assumes the CNMR features are provided as a binary vector indicating the presence or absence of each peak bin,
                    and n_cnmr_features is the number of bins total, which can be used to separate out the H and C NMR components of the
                    input vectors.
                "continuous": Assumes the CNMR features are provided as continuous values corresponding to the ppm shift of each peak,
                    and the embedding layer is just a single linear layer that projects the continuous value into the model dimensionality.
                "pre_tokenized": Assumes the CNMR features are provided as a vector of zero-padded, 1-indexed token indices that
                    can be fed directly to the embedding layer. Here, n_cnmr_features is the number of possible tokens in this vocabulary
                    of 13C NMR, and the padding index is still 0 due to the 1-indexed shifting
            cnmr_vocab_size (int): The number of tokens in the 13C NMR vocabulary. This is separate from the n_cnmr_features, which is used to
                separate out components of the 1H and 13C NMR vectors. This argument is ONLY USED in the case of the
                pre_tokenized embedding method, and is used to denote the size of the embedding layer
            cnmr_max_shift (float): The maximum CNMR shift value expected, for normalization in the case of the continuous embedding method
            cnmr_min_shift (float): The minimum CNMR shift value expected, for normalization in the case of the continuous embedding method

        Notes:
            Original architectures:
                conv1: Kernel size = 5, Filters (out channels) = 64, in channels = 1
                pool1: Max pool of size 12 with stride 12
                conv2: Kernel size of 9, Filters (out channels) = 128, in channels = 64
                pool2: Max pool of size 20 with stride 20
            Don't get cnmr_vocab_size and n_cnmr_features confused: the value of n_cnmr_features is only ever used
            for separating out the different components of the vector representing the spectrum.

        TODO:
            1) Make the C-NMR feature separation more robust to different input lengths, for instance when doing
                multiple shards or when the number of CNMR shifts changes. This might require just completely
                axing the inclusion of the molecular features in separating out the CNMR and HNMR components.
        """
        super().__init__()
        self.n_spectral_features = n_hnmr_features
        self.d_model = d_model
        self.cnmr_embedding_method = cnmr_embedding_method

        self.n_Cfeatures = (
            n_cnmr_features  # Used to separate out the 1H and 13C NMR vectors
        )
        self.cnmr_vocab_size = cnmr_vocab_size  # Used only in the case of the pre_tokenized 13C embedding method
        self.cnmr_max_shift = cnmr_max_shift
        self.cnmr_min_shift = cnmr_min_shift

        if self.cnmr_embedding_method == "binary":
            self.c_embed = nn.Embedding(
                self.n_Cfeatures + 1, self.d_model, padding_idx=0
            )
        elif self.cnmr_embedding_method == "continuous":
            # A single linear layer, but can also try a more complicated embedding scheme?
            self.c_embed = nn.Linear(1, self.d_model)
        elif self.cnmr_embedding_method == "pre_tokenized":
            self.c_embed = nn.Embedding(
                self.cnmr_vocab_size + 1, self.d_model, padding_idx=0
            )

        if pool_variation == "max":
            self.pool1 = nn.MaxPool1d(pool_size_1)
            self.pool2 = nn.MaxPool1d(pool_size_2)
        elif pool_variation == "avg":
            self.pool1 = nn.AvgPool1d(pool_size_1)
            self.pool2 = nn.AvgPool1d(pool_size_2)

        self.conv1 = nn.Conv1d(
            1, out_channels_1, kernel_size_1, stride=1, padding="valid"
        )
        self.conv2 = nn.Conv1d(
            out_channels_1, out_channels_2, kernel_size_2, stride=1, padding="valid"
        )
        self.relu = nn.ReLU()
        self.post_conv_transform = nn.Linear(out_channels_2, self.d_model)
        self.h_spectrum_final_seq_len = self._compute_final_seq_len(
            self.n_spectral_features,
            [
                (kernel_size_1, pool_size_1, pool_variation),
                (kernel_size_2, pool_size_2, pool_variation),
            ],
        )
        self.add_pos_encoder = add_pos_encode
        self.use_hnmr = use_hnmr
        self.use_cnmr = use_cnmr
        self.h_dropout = nn.Dropout(h_dropout_rate)
        self.c_dropout = nn.Dropout(c_dropout_rate)
        # Have to use at least one source of spectral information as input
        #   to the model!
        assert self.use_hnmr or self.use_cnmr

        log.info("Final sequence length after conv embedding:")
        log.info(self.h_spectrum_final_seq_len)

    # From https://pytorch.org/docs/stable/generated/torch.nn.Conv1d.html
    def _calculate_dim_after_conv(
        self, L_in: int, kernel: int, padding: int, dilation: int, stride: int
    ) -> int:
        numerator = L_in + (2 * padding) - (dilation * (kernel - 1)) - 1
        return math.floor((numerator / stride) + 1)

    # From https://pytorch.org/docs/stable/generated/torch.nn.AvgPool1d.html
    # and https://pytorch.org/docs/stable/generated/torch.nn.MaxPool1d.html
    def _calculate_dim_after_pool(
        self,
        pool_variation: str,
        L_in: int,
        kernel: int,
        padding: int,
        dilation: int,
        stride: int,
    ) -> int:
        if pool_variation == "max":
            numerator = L_in + (2 * padding) - (dilation * (kernel - 1)) - 1
            return math.floor((numerator / stride) + 1)
        elif pool_variation == "avg":
            numerator = L_in + (2 * padding) - kernel
            return math.floor((numerator / stride) + 1)

    def _compute_final_seq_len(self, L_in: int, block_args: list[tuple[int]]) -> int:
        """Computes the final sequence after a series of convolution + pooling operations
        Args:
            L_in: The initial sequence length
            block_args: A list of tuples, each containing the:
                convolution kernel
                pool kernel
                pooling_variation

        This function assumes:
            padding = 0
            dilation = 1
            stride = 1 for conv, stride = pool_size for pool
        """
        L_final = L_in
        for conv_kernel, pool_kernel, pool_variation in block_args:
            L_final = self._calculate_dim_after_conv(L_final, conv_kernel, 0, 1, 1)
            L_final = self._calculate_dim_after_pool(
                pool_variation, L_final, pool_kernel, 0, 1, pool_kernel
            )
        return L_final

    def _separate_spectra_components(self, x: Tensor):
        if len(x.shape) == 2:
            # (N, T) --> (N, 1, T) for Conv1D
            x = torch.unsqueeze(x, 1)
        spectral_x = x[:, :, : self.n_spectral_features]
        cnmr_x = x[
            :, :, self.n_spectral_features : self.n_spectral_features + self.n_Cfeatures
        ]
        mol_x = x[:, :, self.n_spectral_features + self.n_Cfeatures :]
        return spectral_x, cnmr_x, mol_x

    def _embed_cnmr_binary(self, cnmr: Tensor):
        """Embeds the binary tensor into a continuous space
        Convert to 1-indexed indices, pad with 0
        """
        assert cnmr.shape[-1] == self.n_Cfeatures
        if cnmr.ndim == 3:
            cnmr = cnmr.squeeze(1)
        padder_idx = self.n_Cfeatures * 2
        indices = torch.arange(0, self.n_Cfeatures) + 1
        indices = indices.to(cnmr.dtype).to(cnmr.device)
        cnmr = cnmr * indices
        cnmr[cnmr == 0] = padder_idx
        cnmr = torch.sort(cnmr).values
        cnmr[cnmr == padder_idx] = 0
        # print(torch.max(cnmr))
        # print(torch.min(cnmr))
        cnmr_embed = self.c_embed(cnmr.long())
        return self.c_dropout(cnmr_embed)

    def _embed_cnmr_continuous(self, cnmr: Tensor):
        """Embeds a continuous representation of the 13C NMR spectrum
        in terms of its chemical shifts. Shifts are padded with -infs"""
        assert cnmr.shape[-1] == self.n_Cfeatures
        if cnmr.ndim == 3:
            cnmr = cnmr.squeeze(1)  # (N, 1, T) --> (N, T)
        x_expanded = cnmr.unsqueeze(
            -1
        ).clone()  # (N, T, 1), break view chain to allow for in-place masking
        finite_value_masking = torch.isfinite(x_expanded)  # (N, T, 1)
        x_expanded[~finite_value_masking] = torch.inf
        x_expanded = torch.sort(x_expanded, dim=1).values
        # Do min-max scaling based on min/max CNMR shifts
        x_expanded = (x_expanded - self.cnmr_min_shift) / (
            self.cnmr_max_shift - self.cnmr_min_shift
        )
        # Correct to 0 for now
        x_expanded[~finite_value_masking] = 0
        x_out = self.c_embed(x_expanded)  # (N, T, E)
        x_out = x_out * finite_value_masking
        return x_out

    def _embed_cnmr_pre_tokenized(self, cnmr: Tensor):
        """Embeds the 13C NMR represented as a set of pre-tokenized
        shifts, with zero padding
        """
        assert cnmr.shape[-1] == self.n_Cfeatures
        if cnmr.ndim == 3:
            cnmr = cnmr.squeeze(1)  # (N, 1, T) --> (N, T)
        return self.c_embed(cnmr.long())

    def _embed_spectra(self, spectra: Tensor):
        assert spectra.ndim == 3
        spectra = self.conv1(spectra)
        spectra = self.relu(spectra)
        spectra = self.pool1(spectra)
        spectra = self.conv2(spectra)
        spectra = self.relu(spectra)
        spectra = self.pool2(spectra)  # (N, E, T)
        spectra = torch.transpose(spectra, 1, 2)  # (N, T, E)
        spectra = self.post_conv_transform(spectra)
        return self.h_dropout(spectra)

    def forward(self, x):
        spectra, cnmr, mol = self._separate_spectra_components(x)
        if self.use_cnmr:
            if self.cnmr_embedding_method == "binary":
                cnmr_embed = self._embed_cnmr_binary(cnmr)
            elif self.cnmr_embedding_method == "continuous":
                cnmr_embed = self._embed_cnmr_continuous(cnmr)
            elif self.cnmr_embedding_method == "pre_tokenized":
                cnmr_embed = self._embed_cnmr_pre_tokenized(cnmr)
        else:
            cnmr_embed = torch.tensor([]).to(x.device)
        if self.use_hnmr:
            spectra_embed = self._embed_spectra(spectra)
        else:
            spectra_embed = torch.tensor([]).to(x.device)
        # print(spectra_embed.shape)
        # print(cnmr_embed.shape)
        return torch.cat((spectra_embed, cnmr_embed), dim=1)


class FIDNetLayer(nn.Module):
    def __init__(
        self,
        filters: int,
        dilation: int,
        kernel: int,
        downsize: bool = True,
        down_size_kernel_size: int = 10,
    ):
        super().__init__()
        self.filters = filters
        self.dilation = dilation
        self.kernel = kernel
        self.downsize = downsize

        padding = (dilation * (kernel - 1)) // 2
        self.conv_1 = nn.Conv1d(
            in_channels=filters,
            out_channels=filters,
            kernel_size=kernel,
            dilation=dilation,
            padding=padding,
        )
        self.conv_2 = nn.Conv1d(
            in_channels=filters,
            out_channels=filters,
            kernel_size=kernel,
            dilation=dilation,
            padding=padding,
        )
        # like in FIDNet, 2*filters for out_channels
        self.conv_skip = nn.Conv1d(
            in_channels=filters,
            out_channels=2 * filters,
            kernel_size=kernel,
            dilation=dilation,
            padding=padding,
        )
        self.pool_skip = nn.MaxPool1d(kernel_size=down_size_kernel_size)

    def forward(self, x: Tensor):
        """
        x: (batch_size, filters, l)
        """
        x_1 = self.conv_1(x)
        x_2 = self.conv_2(x)

        x_1 = torch.tanh(x_1)
        x_2 = torch.sigmoid(x_2)

        x_skip = x_1 * x_2
        x_skip = self.conv_skip(x_skip)
        if self.downsize:
            x_skip = self.pool_skip(x_skip)

        return x_skip, x


class FIDNetDownsample(nn.Module):
    def __init__(
        self,
        in_channels: list[int],
        out_channels: list[int],
        kernels: list[int],
        pool_variations: list[str],
        pool_sizes: list[int],
        activation: str,
    ):
        super().__init__()
        assert (
            len(
                set(
                    [
                        len(in_channels),
                        len(out_channels),
                        len(pool_variations),
                        len(pool_sizes),
                        len(kernels),
                    ]
                )
            )
            == 1
        )
        self.in_channels = in_channels
        self.kernels = kernels
        self.out_channels = out_channels
        self.pool_variations = pool_variations
        self.pool_sizes = pool_sizes
        self.activation = activation

        M = []

        for channel_index in range(len(in_channels)):
            M.append(
                nn.Conv1d(
                    in_channels[channel_index],
                    out_channels[channel_index],
                    kernels[channel_index],
                    stride=1,
                    padding="valid",
                )
            )
            M.append(getattr(torch.nn, activation)())
            if pool_variations[channel_index] == "max":
                M.append(nn.MaxPool1d(pool_sizes[channel_index]))
            elif pool_variations[channel_index] == "avg":
                M.append(nn.AvgPool1d(pool_sizes[channel_index]))

        self.run_through = nn.Sequential(*M)

    def forward(self, x):
        return self.run_through(x)


class FIDNetEmbedding(nn.Module):
    def __init__(
        self,
        # general arguments
        d_model: int,
        in_channels: int = 1,
        # arguments that control the FID-Net layers
        filters: int = 32,
        kernel: int = 5,
        blocks: int = 1,
        dilations: list[int] = [1, 2, 4, 8, 16, 32],
        # arguments that determine the spectral representation sizes
        n_hnmr_features: int = 28000,
        n_cnmr_features: int = 40,
        use_hnmr: bool = True,
        use_cnmr: bool = True,
        # arguments that determine network that operates on summed skip connections
        downsample_in_channels: list[int] = [64, 64, 64],
        downsample_out_channels: list[int] = [64, 64, 64],
        downsample_kernels: list[int] = [5, 5, 5],
        downsample_pool_variations: list[str] = ["max", "max", "max"],
        downsample_pool_sizes: list[int] = [2, 2, 2],
        downsample_activation: str = "ReLU",
        add_pos_encoder: bool = True,
        # arguments for the downsize of each skipped conection
        apply_skip_downsize: bool = True,
        skip_downsize_kernel_size: int = 10,
    ):
        super().__init__()

        assert d_model == downsample_out_channels[-1]
        assert downsample_in_channels[0] == 2 * filters

        self.d_model = d_model
        self.in_channels = in_channels
        self.filters = filters
        self.kernel = kernel
        self.blocks = blocks
        self.dilations = dilations
        self.n_spectral_features = n_hnmr_features
        self.n_Cfeatures = n_cnmr_features
        self.use_hnmr = use_hnmr
        self.use_cnmr = use_cnmr
        self.add_pos_encoder = add_pos_encoder
        self.apply_skip_downsize = apply_skip_downsize
        self.skip_downsize_kernel_size = skip_downsize_kernel_size

        self.c_embed = nn.Embedding(self.n_Cfeatures + 1, self.d_model, padding_idx=0)
        self.input_conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=filters,
            kernel_size=kernel,
            padding="valid",
        )

        self.downsample = FIDNetDownsample(
            in_channels=downsample_in_channels,
            out_channels=downsample_out_channels,
            kernels=downsample_kernels,
            pool_variations=downsample_pool_variations,
            pool_sizes=downsample_pool_sizes,
            activation=downsample_activation,
        )

        self.post_conv_transform = nn.Linear(downsample_out_channels[-1], self.d_model)
        self.layers = nn.ModuleList()
        self._build_layers()
        self.h_spectrum_final_seq_len = None
        if self.h_spectrum_final_seq_len is None:
            # FH: Here, the final shape is (batch, n_channel, seq_len). We only need the
            # middle dimension to construct a correctly sized mask.
            final_shape = self._determine_final_shape()
            self.h_spectrum_final_seq_len = final_shape[1]

    def _determine_final_shape(self):
        """
        Do a dummy forwrd pass to determine the final shape of the embedding that comes out of
        the FidNET embedding. The shape should conform to the expected forward shape

        We only apply this in the case of the h_nmr embedding which is significantly more
        complicated than the cnmr_embedding
        """
        dummy_input = torch.zeros((1, 1, self.n_spectral_features))
        dummy_output = self._embed_hnmr(dummy_input)
        return dummy_output.shape

    def _build_layers(self):
        for i_block in range(self.blocks):
            for dil in self.dilations:
                self.layers.append(
                    FIDNetLayer(
                        filters=self.filters,
                        dilation=dil,
                        kernel=self.kernel,
                        downsize=self.apply_skip_downsize,
                        down_size_kernel_size=self.skip_downsize_kernel_size,
                    )
                )

    def _separate_spectra_components(self, x: Tensor):
        if len(x.shape) == 2:
            x = torch.unsqueeze(x, 1)
        spectral_x = x[:, :, : self.n_spectral_features]
        cnmr_x = x[
            :, :, self.n_spectral_features : self.n_spectral_features + self.n_Cfeatures
        ]
        mol_x = x[:, :, self.n_spectral_features + self.n_Cfeatures :]
        return spectral_x, cnmr_x, mol_x

    def _embed_cnmr(self, cnmr: Tensor):
        """Embeds the binary tensor into a continuous space
        Convert to 1-indexed indices, pad with 0
        """
        assert cnmr.shape[-1] == self.n_Cfeatures
        if cnmr.ndim == 3:
            cnmr = cnmr.squeeze(1)
        padder_idx = self.n_Cfeatures * 2
        indices = torch.arange(0, self.n_Cfeatures) + 1
        indices = indices.to(cnmr.dtype).to(cnmr.device)
        cnmr = cnmr * indices
        cnmr[cnmr == 0] = padder_idx
        cnmr = torch.sort(cnmr).values
        cnmr[cnmr == padder_idx] = 0
        return self.c_embed(cnmr.long())

    def _embed_hnmr(self, x: Tensor):
        """
        x: (batch_size, 1, self.n_spectral_features)
        """
        x = self.input_conv(x)
        all_skips = []
        for layer in self.layers:
            x_skip, x_out = layer(x)
            x = x_out + x  # residual connection
            all_skips.append(x_skip)

        out = torch.stack(all_skips)
        # print("After stack: ", out.shape)
        out = out.sum(0)  # check this based on dimensions
        # print("After sum: ", out.shape)

        out = self.downsample(out)
        # print("After pooling: ", out.shape)

        out = torch.transpose(out, 1, 2)
        # print("After transpose: ", out.shape)
        return self.post_conv_transform(out)

    def forward(self, x: Tensor):
        """
        x: (batch_size, 1, self.n_spectral_features + n_cnmr_features + n_mol_features)
        """
        h, c, m = self._separate_spectra_components(x)
        if self.use_cnmr:
            cnmr_embed = self._embed_cnmr(c)
        else:
            cnmr_embed = torch.tensor([]).to(x.device)
        if self.use_hnmr:
            hnmr_embed = self._embed_hnmr(h)
        else:
            hnmr_embed = torch.tensor([]).to(x.device)
        return torch.cat((hnmr_embed, cnmr_embed), dim=1)


class Spectra1DConvEmbedding(nn.Module):
    def __init__(
        self,
        n_layers: int,
        out_channel_dims: int | list[int],
        kernel_sizes: int | list[int],
        strides: int | list[int],
        padding: int | str | tuple[int] | list[int | str | tuple],
        pool_size: int | list[int],
        foreach_specifier: dict,
        pooling_variation: str,
        final_output_shape: int,
        activation: str,
        d_model: int,
    ):
        """1D conv embedding for spectra data.

        Args:
            n_layers: int
                Number of convolutional layers
            out_channel_dims: int | list[int]
                Number of output channels for each layer. This can either be a single integer, in which case the same
                    output dimensionality is used for all layers, or a list of integers, in which case it must be the
                    same length as n_layers
            kernel_sizes: int | list[int]
                Kernel size for each layer. This can either be a single integer, in which case the same kernel size is used for each layer
            strides: int | list[int]
                Stride for each layer. This can either be a single integer, in which case the same stride is used for each layer
            padding: int | str | tuple | list[int | str | tuple]
                Padding for each layer as an integer, string, tuple, or list of values.
            pool_sizes: int | list[int]
                Pooling size for each layer. This can either be a single integer, in which case the same pooling size is used for each layer
            foreach_specifier: dict
                A dictionary of keys to booleans indicating if the value provided for that parameter is an iterable with values for each layer
                or just one value that should be used for all layers. The dictionary should contain information for all the parameters that
                can vary between convolutional layers, such as the pooling, channel dimensions, kernels, etc.
                True means that the value is an iterable, False means value needs to be "broadcasted"
            pooling_variation: str
                Type of pooling to use, either 'max' or 'avg'
            final_output_shape: tuple[int]
                The final output shape of the embedding achieved through an adaptive pooling scheme
            activation: str
                Activation function to use after each convolutional layer
            d_model: int
                Model dimensionality for downstream transformer

        Notes:

        This convolutional bottleneck downsamples a large 1D signal into a set of smaller 1D filters. The final
        output is then pooled to a fixed size using an adaptive pooling scheme so that it can be combined with other
        embeddings in a multi-modal setting.

        Adaptive pooling should only be used for DOWNSAMPLING as the upsampling behavior is not well-documented or
        desirable.

        Adaptive pooling in the 1D case performs the transformation

        (N, C, L) -> (N, C, L') where L' is the specified output shape, where
            N is the batch size
            C is the number of channels
            L is the input length
        Because of this, the dimension C should be chosen to match with all other embeddings in the multi-modal setting!
        """
        super().__init__()
        assert "out_channel_dims" in foreach_specifier, "Missing key out_channel_dims"
        assert "kernel_sizes" in foreach_specifier, "Missing key kernel_sizes"
        assert "strides" in foreach_specifier, "Missing key strides"
        assert "pool_sizes" in foreach_specifier, "Missing key pool_sizes"
        self.n_layers = n_layers
        self.foreach_spec = foreach_specifier

        self._iterable_check(out_channel_dims, n_layers, "out_channel_dims")
        self._iterable_check(kernel_sizes, n_layers, "kernel_sizes")
        self._iterable_check(strides, n_layers, "strides")
        self._iterable_check(pool_size, n_layers, "pool_sizes")
        self._iterable_check(padding, n_layers, "padding")

        assert pooling_variation in ["max", "avg"]
        self.pooling_variation = pooling_variation
        assert final_output_shape == d_model
        if pooling_variation == "avg":
            self.final_out = nn.AdaptiveAvgPool1d(final_output_shape)
        elif pooling_variation == "max":
            self.final_out = nn.AdaptiveMaxPool1d(final_output_shape)
        self.activation = getattr(nn, activation)
        self._build_layers()

    def _iterable_check(self, val, n_layers, name):
        """Ensure the parameters are of the correct form"""
        if self.foreach_spec[name]:
            assert isinstance(val, Iterable), f"{name} is not an iterable"
            assert len(val) == n_layers, f"{name} is not the same length as n_layers"
            setattr(self, name, val)
        else:
            setattr(self, name, [val] * n_layers)

    # From https://pytorch.org/docs/stable/generated/torch.nn.Conv1d.html
    def _calculate_dim_after_conv(
        self, L_in: int, kernel: int, padding: int, dilation: int, stride: int
    ) -> int:
        numerator = L_in + (2 * padding) - (dilation * (kernel - 1)) - 1
        return math.floor((numerator / stride) + 1)

    # From https://pytorch.org/docs/stable/generated/torch.nn.AvgPool1d.html
    # and https://pytorch.org/docs/stable/generated/torch.nn.MaxPool1d.html
    def _calculate_dim_after_pool(
        self,
        pool_variation: str,
        L_in: int,
        kernel: int,
        padding: int,
        dilation: int,
        stride: int,
    ) -> int:
        if pool_variation == "max":
            numerator = L_in + (2 * padding) - (dilation * (kernel - 1)) - 1
            return math.floor((numerator / stride) + 1)
        elif pool_variation == "avg":
            numerator = L_in + (2 * padding) - kernel
            return math.floor((numerator / stride) + 1)

    def _compute_final_seq_len(self, L_in: int, block_args: list[tuple[int]]) -> int:
        """Computes the final sequence after a series of convolution + pooling operations
        Args:
            L_in: The initial sequence length
            block_args: A list of tuples, each containing the:
                convolution kernel
                strides
                pool kernel
                pooling_variation

        Notes:
        This function assumes dilation = 1 and that stride == pool_kernel for pooling operations.
        Because adaptive pooling is used at the end, this gives the penultimate sequence length of the input
        after the convolutional transformation blocks.
        """
        L_final = L_in
        for conv_kernel, stride, padding, pool_kernel, pool_variation in block_args:
            L_final = self._calculate_dim_after_conv(
                L_final, conv_kernel, padding, 1, stride
            )
            L_final = self._calculate_dim_after_pool(
                pool_variation, L_final, pool_kernel, padding, 1, pool_kernel
            )
        return L_final

    def _build_layers(self):
        self.layers = nn.ModuleList()
        for i in range(self.n_layers):
            self.layers.append(
                nn.Conv1d(
                    in_channels=1 if i == 0 else self.out_channel_dims[i - 1],
                    out_channels=self.out_channel_dims[i],
                    kernel_size=self.kernel_sizes[i],
                    stride=self.strides[i],
                    padding=self.padding[i],
                )
            )
            self.layers.append(self.activation())
            if self.pooling_variation == "avg":
                self.layers.append(nn.AvgPool1d(kernel_size=self.pool_sizes[i]))
            elif self.pooling_variation == "max":
                self.layers.append(nn.MaxPool1d(kernel_size=self.pool_sizes[i]))

    def forward(self, x: Tensor) -> Tensor:
        """
        To control the output size of the convolutional filtering, adaptive pooling is used

        Args:
            x: Tensor
                Input tensor of shape (batch_size, 1, seq_len) representing a batch of one spectral type. The 1 represents
                the number of input channels.
        """
        for layer in self.layers:
            x = layer(x)
        # Shape calculation correct up to here
        return self.final_out(x)


class ChannelSequencePooling(nn.Module):
    def __init__(self, pooled_output_shape: tuple[int], d_model: int):
        """Slight variation of sequence pooling to help reduce 2D conv outputs
        to the correct shape. It performs the following transformations:

        (N, C, H, W) -> (N, C, H * W)    (reshape)
        (N, C, H * W) -> (N, H * W)      (sequence pooling over channels)
        (N, H * W) -> (N, d_model)       (linear transformation to d_model)

        Here, H and W in the first line are given by pooled_output_shape
        """
        super().__init__()
        HW_product = pooled_output_shape[0] * pooled_output_shape[1]
        self.g = nn.Linear(HW_product, 1)
        self.final_out = nn.Linear(HW_product, d_model)

    def forward(self, x: Tensor) -> Tensor:
        """
        x: Tensor, shape (N, C, H, W)
        """
        N, C, H, W = x.shape
        x = x.reshape(N, C, H * W)
        x_p = F.softmax(self.g(x), dim=1)  # (N, C, 1)
        z = torch.bmm(
            x_p.transpose(1, 2), x
        )  # (N, 1, C) * (N, C, H * W) -> (N, 1, H * W)
        return self.final_out(z.squeeze(1))  # (N, 1, H * W) -> (N, d_model)


class Spectra2DConvEmbedding(nn.Module):
    def __init__(
        self,
        n_layers: int,
        out_channel_dims: int | list[int],
        kernel_sizes: int | tuple[int] | list[int | tuple[int]],
        strides: int | tuple[int] | list[int | tuple[int]],
        padding: int | str | tuple | list[int | str | tuple],
        pool_size: int | tuple[int] | list[int | tuple[int]],
        foreach_specifier: dict,
        pooling_variation: str,
        final_output_shape: tuple[int],
        activation: str,
        d_model: int,
    ):
        """Similar to Spectra1DConvEmbedding, but for 2D spectral data

        Notes:

        A 2D convolution operates on 2D objects of the form (C, H, W) where:
            C: Channel dimension
            H: Height dimension
            W: Width dimension
        Because of the additional dimension, parameters such as the out_channel_dims and kernel_sizes can be
        integers (in which case the same value is applied to both the height and width dimension) or tuples
        where the first element applies to the height and the second element applies to the width.
        """
        super().__init__()
        assert "out_channel_dims" in foreach_specifier, "Missing key out_channel_dims"
        assert "kernel_sizes" in foreach_specifier, "Missing key kernel_sizes"
        assert "strides" in foreach_specifier, "Missing key strides"
        assert "pool_sizes" in foreach_specifier, "Missing key pool_sizes"
        self.n_layers = n_layers
        self.foreach_spec = foreach_specifier

        self._iterable_check(out_channel_dims, n_layers, "out_channel_dims")
        self._iterable_check(kernel_sizes, n_layers, "kernel_sizes")
        self._iterable_check(strides, n_layers, "strides")
        self._iterable_check(pool_size, n_layers, "pool_sizes")
        self._iterable_check(padding, n_layers, "padding")

        assert pooling_variation in ["max", "avg"]
        self.pooling_variation = pooling_variation

        # The 2D pool should have two values (H, W)
        if pooling_variation == "avg":
            self.final_out = nn.AdaptiveAvgPool2d(final_output_shape)
        elif pooling_variation == "max":
            self.final_out = nn.AdaptiveMaxPool2d(final_output_shape)

        # Need to reduce 3D shape of size (N, C, H, W) to (N, C, L) where L is d_model
        self.last_pool = ChannelSequencePooling(final_output_shape, d_model)

        self.activation = getattr(nn, activation)
        self._build_layers()

    def _iterable_check(self, val, n_layers, name):
        """Ensure the parameters are of the correct form"""
        if self.foreach_spec[name]:
            assert isinstance(val, Iterable), f"{name} is not an iterable"
            assert len(val) == n_layers, f"{name} is not the same length as n_layers"
            setattr(self, name, val)
        else:
            setattr(self, name, [val] * n_layers)

    def _calculate_dim_after_conv(
        self,
        H_in: int,
        W_in: int,
        kernel: tuple[int],
        padding: tuple[int],
        dilation: tuple[int],
        stride: tuple[int],
    ) -> tuple[int]:
        # Taken from https://pytorch.org/docs/stable/generated/torch.nn.Conv2d.html
        H_numerator = H_in + 2 * padding[0] - dilation[0] * (kernel[0] - 1) - 1
        H_out = math.floor((H_numerator / stride[0]) + 1)
        W_numerator = W_in + 2 * padding[1] - dilation[1] * (kernel[1] - 1) - 1
        W_out = math.floor((W_numerator / stride[1]) + 1)
        return (H_out, W_out)

    def _calculate_dim_after_pool(
        self,
        pool_variation: str,
        H_in: int,
        W_in: int,
        kernel: tuple[int],
        padding: tuple[int],
        dilation: tuple[int],
        stride: tuple[int],
    ) -> tuple[int]:
        # Taken from https://pytorch.org/docs/stable/generated/torch.nn.AvgPool2d.html
        # and https://pytorch.org/docs/stable/generated/torch.nn.MaxPool2d.html
        if pool_variation == "avg":
            H_numerator = H_in + 2 * padding[0] - kernel[0]
            H_out = math.floor((H_numerator / stride[0]) + 1)
            W_numerator = W_in + 2 * padding[1] - kernel[1]
            W_out = math.floor((W_numerator / stride[1]) + 1)
        elif pool_variation == "max":
            H_numerator = H_in + 2 * padding[0] - dilation[0] * (kernel[0] - 1) - 1
            H_out = math.floor((H_numerator / stride[0]) + 1)
            W_numerator = W_in + 2 * padding[1] - dilation[1] * (kernel[1] - 1) - 1
            W_out = math.floor((W_numerator / stride[1]) + 1)
        return (H_out, W_out)

    # TODO: Do we even need methods for computing final sequence length if we're doing
    #   adaptive pooling?

    def _build_layers(self):
        self.layers = nn.ModuleList()
        for i in range(self.n_layers):
            self.layers.append(
                nn.Conv2d(
                    in_channels=1 if i == 0 else self.out_channel_dims[i - 1],
                    out_channels=self.out_channel_dims[i],
                    kernel_size=self.kernel_sizes[i],
                    stride=self.strides[i],
                    padding=self.padding[i],
                )
            )
            self.layers.append(self.activation())
            if self.pooling_variation == "avg":
                self.layers.append(nn.AvgPool2d(kernel_size=self.pool_sizes[i]))
            elif self.pooling_variation == "max":
                self.layers.append(nn.MaxPool2d(kernel_size=self.pool_sizes[i]))

    def forward(self, x: Tensor) -> Tensor:
        """
        To control the output size of the convolutional filtering, adaptive pooling is used

        Args:
            x: Tensor
                Input tensor of shape (batch_size, 1, height, width) representing a batch of one spectral type. The 1 represents
                the number of input channels.

        Returns:
            output tensor of shape (batch_size, channel, d_model)
        """
        for layer in self.layers:
            x = layer(x)
        # Shape calculation correct up to here
        x = self.final_out(x)
        return self.last_pool(x)


class MultiModalConvEmbedding(nn.Module):
    def __init__(
        self,
        d_model: int,
        spec_conv_type: list[str],
        spec_conv_args: list[dict],
        reduce_op: str = "add",
    ):
        super().__init__()
        assert reduce_op in ["concatenate", "add", "mean"]
        self.reduce_op = reduce_op
        assert len(spec_conv_type) == len(spec_conv_args)
        self.d_model = d_model
        self.spec_conv_type = spec_conv_type
        self.spec_conv_args = spec_conv_args
        # Check that every spectral convolution embedding has the same final channel dimension
        #   and the same d_model, so each embedding generates outputs of the same
        #   (batch_size, seq_len, d_model) shape
        self._channel_dim_check(self.spec_conv_args)

    def _channel_dim_check(self, args: list[dict]):
        """
        List of dictionaries for arguments specifying each convolutional embedding network
        """
        fixed_channel_out = None
        fixed_d_model = None
        for arg_dict in args:
            assert "out_channel_dims" in arg_dict, "Missing key out_channel_dims"
            assert "foreach_specifier" in arg_dict, "Missing key foreach_specifier"
            assert "d_model" in arg_dict, "Missing key d_model"

            if fixed_channel_out is None:
                if arg_dict["foreach_specifier"]["out_channel_dims"]:
                    fixed_channel_out = arg_dict["out_channel_dims"][-1]
                else:
                    fixed_channel_out = arg_dict["out_channel_dims"]
            else:
                if arg_dict["foreach_specifier"]["out_channel_dims"]:
                    assert arg_dict["out_channel_dims"][-1] == fixed_channel_out, (
                        "Channel dimension mismatch"
                    )
                else:
                    assert arg_dict["out_channel_dims"] == fixed_channel_out, (
                        "Channel dimension mismatch"
                    )

            if fixed_d_model is None:
                fixed_d_model = arg_dict["d_model"]
            else:
                assert arg_dict["d_model"] == fixed_d_model, (
                    "Model dimensionality mismatch"
                )

    def _build_layers(self):
        self.layers = nn.ModuleList()
        for layer_type, args in zip(self.spec_conv_type, self.spec_conv_args):
            if layer_type == "Spectra1DConvEmbedding":
                self.layers.append(Spectra1DConvEmbedding(**args))
            elif layer_type == "Spectra2DConvEmbedding":
                self.layers.append(Spectra2DConvEmbedding(**args))

    def forward(self, x: list[Tensor]) -> Tensor:
        """The different layers are always applied in the same order and the list of input tensors,
        representing different spectral sources, is assumed to be fixed at all times.

        x: list[Tensor]
            Each tensor is a representation of a different spectral source, either 1D spectra (NMR) or 2D spectrae (HSQC)
        """
        assert len(x) == len(self.spec_conv_type)
        outs = [layer(x[i]) for i, layer in enumerate(self.layers)]
        if self.reduce_op == "concatenate":
            return torch.cat(outs, dim=1)
        elif self.reduce_op == "add":
            return sum(outs)
        elif self.reduce_op == "mean":
            # Element-wise mean
            return sum(outs) / len(outs)


class ConvCrossAttnHC(ConvolutionalEmbedding):
    """
    Embedding layer that uses cross attention to embed the HNMR and CNMR into a shared
    latent space while leveraging the same convolutional architecture for the HNMR and CNMR spectra.
    Inspired by the Perceiver/Preceiver IO architecture.
    """

    def __init__(
        self,
        # Convolutional embedding parameters
        d_model: int,
        n_hnmr_features: int = 28000,
        n_cnmr_features: int = 40,
        pool_variation: str = "max",
        pool_size_1: int = 12,
        out_channels_1: int = 64,
        kernel_size_1: int = 5,
        pool_size_2: int = 20,
        out_channels_2: int = 128,
        kernel_size_2: int = 9,
        add_pos_encode: bool = True,
        use_hnmr: bool = True,
        use_cnmr: bool = True,
        # Perceiver IO parameters
        n_latents: int = 256,
        proj_heads: int = 8,
        proj_dropout: float = 0.1,
        proj_bias: bool = True,
        proj_add_bias_kv: bool = False,
        proj_add_zero_attn: bool = False,
        proj_kdim: int | None = None,
        proj_vdim: int | None = None,
        proj_batch_first: bool = True,
        combination_method: str = "add",
    ):
        assert combination_method in ["add", "concatenate"], (
            "Invalid combination method"
        )
        super().__init__(
            d_model=d_model,
            n_hnmr_features=n_hnmr_features,
            n_cnmr_features=n_cnmr_features,
            pool_variation=pool_variation,
            pool_size_1=pool_size_1,
            out_channels_1=out_channels_1,
            kernel_size_1=kernel_size_1,
            pool_size_2=pool_size_2,
            out_channels_2=out_channels_2,
            kernel_size_2=kernel_size_2,
            add_pos_encode=add_pos_encode,
            use_hnmr=use_hnmr,
            use_cnmr=use_cnmr,
        )
        self.n_latents = n_latents
        self.combination_method = combination_method
        self.q_h = nn.Parameter(
            nn.init.xavier_uniform_(torch.empty(self.n_latents, d_model))
        )
        self.q_c = nn.Parameter(
            nn.init.xavier_uniform_(torch.empty(self.n_latents, d_model))
        )
        self.h_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=proj_heads,
            dropout=proj_dropout,
            bias=proj_bias,
            add_bias_kv=proj_add_bias_kv,
            add_zero_attn=proj_add_zero_attn,
            kdim=proj_kdim,
            vdim=proj_vdim,
            batch_first=proj_batch_first,
        )
        self.c_attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=proj_heads,
            dropout=proj_dropout,
            bias=proj_bias,
            add_bias_kv=proj_add_bias_kv,
            add_zero_attn=proj_add_zero_attn,
            kdim=proj_kdim,
            vdim=proj_vdim,
            batch_first=proj_batch_first,
        )

    def forward(self, x: Tensor) -> Tensor:
        spectra, cnmr, mol = self._separate_spectra_components(x)
        b = spectra.shape[0]  # batch size
        if self.use_cnmr:
            cnmr_embed = self._embed_cnmr(cnmr)
            cnmr_embed = self.c_attn(
                repeat(self.q_c, "n d -> b n d", b=b), cnmr_embed, cnmr_embed
            )[0]
        else:
            cnmr_embed = None
        if self.use_hnmr:
            spectra_embed = self._embed_spectra(spectra)
            spectra_embed = self.h_attn(
                repeat(self.q_h, "n d -> b n d", b=b), spectra_embed, spectra_embed
            )[0]
        else:
            spectra_embed = None
        # If both are present, combine
        if self.use_hnmr and self.use_cnmr:
            if self.combination_method == "add":
                return spectra_embed + cnmr_embed
            elif self.combination_method == "concatenate":
                # (N, T, E) + (N, T, E) -> (N, 2*T, E), model dimension is fixed
                return torch.cat((spectra_embed, cnmr_embed), dim=1)

# Copyright 2026 FlagOS Contributors
# SPDX-License-Identifier: Apache-2.0
"""Single-frame residual VAE decoder for Qwen Image 2.1."""

from math import isfinite

from flagmega.errors import ImporterError
from flagmega.importer.models.qwen_image_21 import VAE, F, _broadcast, _Component, _extent, _splat

# Published Qwen/Qwen-Image-2.1 vae/config.json. Comfy files have no config.
_LATENTS_MEAN = (
    0.5126,
    0.7721,
    -0.0631,
    1.3506,
    -0.7855,
    -2.1025,
    -0.3458,
    1.3722,
    1.8873,
    -1.7177,
    -0.651,
    0.2732,
    0.7562,
    -0.6163,
    -1.0277,
    3.8363,
    2.021,
    0.0472,
    0.932,
    2.0087,
    2.4954,
    -0.1391,
    -1.4249,
    1.8464,
    -0.5236,
    1.2826,
    3.7046,
    -1.3035,
    2.7286,
    -1.4518,
    -1.9036,
    -1.9955,
    -0.0342,
    -1.0265,
    -0.7636,
    3.0555,
    0.0746,
    -3.0751,
    -0.1076,
    1.7376,
    -1.0914,
    -1.9435,
    -0.2784,
    -1.368,
    0.4809,
    -0.4433,
    0.3764,
    0.5729,
    -2.0595,
    1.096,
    -1.326,
    -2.0211,
    -5.0179,
    0.5275,
    4.0162,
    1.8505,
    0.3026,
    1.9373,
    1.4937,
    0.2632,
    0.5547,
    -1.7121,
    -0.1562,
    0.0304,
)
_LATENTS_STD = (
    3.2001,
    3.2936,
    3.4321,
    3.0091,
    3.1061,
    4.0379,
    4.0705,
    3.791,
    3.0785,
    3.65,
    3.9308,
    3.0904,
    2.8778,
    3.7675,
    3.732,
    5.0756,
    3.2864,
    4.0397,
    3.1317,
    4.0443,
    2.9249,
    3.9454,
    3.0988,
    4.2489,
    3.4896,
    3.8513,
    3.9323,
    3.4719,
    3.7498,
    4.283,
    3.5694,
    4.2467,
    3.9037,
    3.2947,
    5.077,
    3.5075,
    3.27,
    3.4767,
    2.8063,
    5.1125,
    3.5327,
    4.7833,
    3.1286,
    4.1819,
    3.8527,
    3.8312,
    3.5605,
    4.3875,
    3.9624,
    4.0168,
    3.5643,
    4.055,
    5.5614,
    4.2963,
    4.408,
    3.4959,
    3.8747,
    3.7608,
    3.5735,
    3.149,
    3.7662,
    3.6746,
    3.4563,
    3.8161,
)


class Decoder(_Component):
    def __init__(self, source, mode, rows, revision):
        cfg = source.config
        self.z_dim = int(cfg.get("z_dim", 64))
        self.height = int(cfg.get("latent_height", 64))
        self.width = int(cfg.get("latent_width", 64))
        self.blocks = len(cfg.get("dim_mult", (1, 2, 4, 8, 8)))
        self.resnets = int(cfg.get("num_res_blocks", 2)) + 1
        self.temporal = tuple(reversed(cfg.get("temperal_downsample", (False, True, True, True))))
        self.means = tuple(cfg.get("latents_mean", _LATENTS_MEAN))
        self.stds = tuple(cfg.get("latents_std", _LATENTS_STD))
        if (cfg.get("is_residual", True) is not True or cfg.get("patch_size") is not None
                or cfg.get("attn_scales") or len(self.temporal) != self.blocks - 1
                or self.z_dim != len(self.means) or self.z_dim != len(self.stds)
                or not all(isfinite(x) for x in (*self.means, *self.stds)) or min(self.stds) <= 0):
            raise ImporterError("Expected a residual, unpatched VAE and valid per-channel latent statistics.")
        super().__init__(source, VAE, mode, rows, revision, component="vae_decode",
                         latent_height=self.height, latent_width=self.width, latent_channels=self.z_dim,
                         spatial_scale=2 ** (self.blocks - 1))

    def conv(self, x, key):
        return F.nn.causal_conv_frame(x, self.parameter(key + ".weight"), self.parameter(key + ".bias"))

    def norm(self, x, key):
        gamma = self.parameter(key + ".gamma")
        gamma = F.tensors.reshape(gamma, (_extent(x)[-1],))
        return F.nn.row_normalize(x, gamma, mode="l2_scaled", epsilon=1e-12)

    def residual(self, x, key):
        a = self.conv(F.math.silu(self.norm(x, key + ".residual.0")), key + ".residual.2")
        b = self.conv(F.math.silu(self.norm(a, key + ".residual.3")), key + ".residual.6")
        skip = self.conv(x, key + ".shortcut") if _extent(x)[-1] != _extent(b)[-1] else x
        return F.math.add(b, skip)

    def attention(self, x):
        h, w, c = _extent(x)
        key = "decoder.middle.1"
        qkv = self.conv(self.norm(x, key + ".norm"), key + ".to_qkv")
        parts = tuple(F.tensors.reshape(F.tensors.slice(qkv, starts=(i * c,), ends=((i + 1) * c,), axes=(2,)),
                                        (h * w, 1, c)) for i in range(3))
        attended = F.tensors.reshape(F.nn.sequence_attention(*parts), (h, w, c))
        return F.math.add(x, self.conv(attended, key + ".proj"))

    def forward(self):
        latent = self.input("latent_tokens", (self.height * self.width, self.z_dim), "float32")
        x = F.tensors.reshape(latent, (self.height, self.width, self.z_dim))

        def channel_const(values):
            chunks = tuple(_splat((1,), value, "float32") for value in values)
            return _broadcast(F.tensors.concat(*chunks, axis=0) if len(chunks) > 1 else chunks[0], x)

        x = F.math.add(F.math.mul(x, channel_const(self.stds)), channel_const(self.means))
        x = F.tensors.cast(x, "bfloat16")
        x = self.conv(self.conv(x, "conv2"), "decoder.conv1")
        x = self.residual(x, "decoder.middle.0")
        x = self.attention(x)
        x = self.residual(x, "decoder.middle.2")
        for block in range(self.blocks):
            skip = x
            key = f"decoder.upsamples.{block}.upsamples"
            for residual in range(self.resnets):
                x = self.residual(x, f"{key}.{residual}")
            if block < self.blocks - 1:
                # For the first (and only) image frame, the temporal
                # convolution is skipped and the shortcut retains its last subframe.
                x = self.conv(F.nn.spatial_upsample(x), f"{key}.{self.resnets}.resample.1")
                skip = F.nn.spatial_upsample(skip, temporal_factor=2 if self.temporal[block] else 1,
                                             channels=_extent(x)[-1])
                x = F.math.add(x, skip)
        x = self.conv(F.math.silu(self.norm(x, "decoder.head.0")), "decoder.head.2")
        x = F.nn.pointwise_activation(x, mode="clamp_unit")
        channels = _extent(x)[-1]
        if channels != 4:
            raise ImporterError("The Qwen Image 2.1 decoder must produce four RGBA channels.")
        x = F.nn.channels_first_image(x, name="rgba")
        self.function("main", (latent,), (x,))

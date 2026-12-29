from dataclasses import fields, replace

import einops
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

__all__ = ["ViTCfg", "VisionTransformer"]


class ViTCfg(eqx.Module):
    embedding_dim: int = eqx.field(default=512, static=True)
    hidden_dim: int = eqx.field(default=256, static=True)
    no_heads: int = eqx.field(default=8, static=True)
    no_layers: int = eqx.field(default=6, static=True)
    dropout_rate: float | None = eqx.field(default=None, static=True)
    patch_size: int = eqx.field(default=4, static=True)
    no_patches: int = eqx.field(default=64, static=True)
    no_classes: int = eqx.field(default=10, static=True)
    input_channels: int = eqx.field(default=1, static=True)
    layer_sizes: tuple = eqx.field(default=(512, 10), static=True)


class PatchEmbeddingCfg(eqx.Module):
    input_channels: int = eqx.field(default=1, static=True)
    output_shape: int | None = eqx.field(default=None, static=True)
    patch_size: int | None = eqx.field(default=None, static=True)


class AttentionBlockCfg(eqx.Module):
    input_shape: int | None = eqx.field(default=None, static=True)
    hidden_dim: int | None = eqx.field(default=None, static=True)
    no_heads: int | None = eqx.field(default=None, static=True)
    dropout_rate: float | None = eqx.field(default=None, static=True)


class PatchEmbedding(eqx.Module):
    linear: eqx.nn.Embedding
    patch_size: int
    cfg: PatchEmbeddingCfg

    def __init__(
        self,
        cfg: dict | PatchEmbeddingCfg,
        key,
    ):
        if isinstance(cfg, PatchEmbeddingCfg):
            self.cfg = replace(PatchEmbeddingCfg(), **cfg.__dict__)
        elif isinstance(cfg, dict):
            self.cfg = replace(PatchEmbeddingCfg(), **cfg)
        else:
            raise TypeError(f"Error: got type {type(cfg)} for Patch Embedding cfg.")
        self._check_cfg()

        self.patch_size = self.cfg.patch_size

        self.linear = eqx.nn.Linear(
            self.patch_size**2 * self.cfg.input_channels,
            self.cfg.output_shape,
            key=key,
        )

    def __call__(self, x: jax.Array) -> jax.Array:
        x = einops.rearrange(
            x,
            "c (h ph) (w pw) -> (h w) (c ph pw)",
            ph=self.patch_size,
            pw=self.patch_size,
        )
        x = jax.vmap(self.linear)(x)
        return x

    def _check_cfg(self):

        for field in fields(self.cfg):
            if getattr(self.cfg, field.name) is None:
                raise ValueError(
                    f"Error: {field.name} value provided in configuration is None."
                )


class AttentionBlock(eqx.Module):
    layer_norm1: eqx.nn.LayerNorm
    layer_norm2: eqx.nn.LayerNorm
    attention: eqx.nn.MultiheadAttention
    linear1: eqx.nn.Linear
    linear2: eqx.nn.Linear
    dropout1: eqx.nn.Dropout
    dropout2: eqx.nn.Dropout
    cfg: AttentionBlockCfg

    def __init__(
        self,
        cfg: dict | AttentionBlockCfg,
        key,
    ):

        if isinstance(cfg, AttentionBlockCfg):
            self.cfg = replace(AttentionBlockCfg(), **cfg.__dict__)
        elif isinstance(cfg, dict):
            self.cfg = replace(AttentionBlockCfg(), **cfg)
        else:
            raise TypeError(f"Error: got type {type(cfg)} for AttentionBlock cfg.")

        key1, key2, key3 = jr.split(key, 3)

        self.layer_norm1 = eqx.nn.LayerNorm(self.cfg.input_shape)
        self.layer_norm2 = eqx.nn.LayerNorm(self.cfg.input_shape)
        self.attention = eqx.nn.MultiheadAttention(
            self.cfg.no_heads, self.cfg.input_shape, key=key1
        )

        self.linear1 = eqx.nn.Linear(
            self.cfg.input_shape, self.cfg.hidden_dim, key=key2
        )
        self.linear2 = eqx.nn.Linear(
            self.cfg.hidden_dim, self.cfg.input_shape, key=key3
        )
        self.dropout1 = eqx.nn.Dropout(self.cfg.dropout_rate)
        self.dropout2 = eqx.nn.Dropout(self.cfg.dropout_rate)

    def __call__(
        self,
        x: jax.Array,
        dropout_key=None,
    ) -> jax.Array:

        if dropout_key is None:
            dropout_key = jr.key(0)

        input_x = jax.vmap(self.layer_norm1)(x)
        x = x + self.attention(input_x, input_x, input_x)

        input_x = jax.vmap(self.layer_norm2)(x)
        input_x = jax.vmap(self.linear1)(input_x)
        input_x = jax.nn.gelu(input_x)

        key1, key2 = jr.split(dropout_key, num=2)

        enable_dropout = False
        if self.cfg.dropout_rate is not None and self.cfg.dropout_rate != 0:
            enable_dropout = True

        input_x = self.dropout1(input_x, inference=not enable_dropout, key=key1)
        input_x = jax.vmap(self.linear2)(input_x)
        input_x = self.dropout2(input_x, inference=not enable_dropout, key=key2)

        x = x + input_x

        return x

    def _check_cfg(self):

        for field in fields(self.cfg):
            if getattr(self.cfg, field.name) is None and field.name != "dropout_rate":
                raise ValueError(
                    f"Error: {field.name} value provided in configuration is None."
                )


class VisionTransformer(eqx.Module):
    patch_embedding: PatchEmbedding
    positional_embedding: jax.Array
    cls_token: jax.Array
    attention_blocks: list[AttentionBlock]
    dropout: eqx.nn.Dropout
    mlp: eqx.nn.Sequential
    no_layers: int
    cfg: ViTCfg

    def __init__(
        self,
        key: jax.Array | None = None,
        cfg: ViTCfg | dict | None = None,
    ):

        if key is None:
            key = jr.key(0)

        key1, key2, key3, key4, key5 = jr.split(key, 5)

        if cfg is None:
            self.cfg = ViTCfg()
        else:
            if isinstance(cfg, dict):
                self.cfg = replace(ViTCfg(), **cfg)
            elif isinstance(cfg, ViTCfg):
                self.cfg = replace(ViTCfg(), **cfg.__dict__)
            else:
                raise TypeError(f"Error: got type {type(cfg)} for ViT cfg.")

        self._check_cfg()

        patch_embedding_cfg = {
            "input_channels": self.cfg.input_channels,
            "patch_size": self.cfg.patch_size,
            "output_shape": self.cfg.embedding_dim,
        }
        self.patch_embedding = PatchEmbedding(patch_embedding_cfg, key1)

        self.positional_embedding = jr.normal(
            key2, (self.cfg.no_patches + 1, self.cfg.embedding_dim)
        )

        self.cls_token = jr.normal(key3, (1, self.cfg.embedding_dim))

        self.no_layers = self.cfg.no_layers

        block_cfg = {
            "input_shape": self.cfg.embedding_dim,
            "hidden_dim": self.cfg.hidden_dim,
            "no_heads": self.cfg.no_heads,
            "dropout_rate": self.cfg.dropout_rate,
        }
        self.attention_blocks = [
            AttentionBlock(
                block_cfg,
                key4,
            )
            for _ in range(self.no_layers)
        ]

        self.dropout = eqx.nn.Dropout(self.cfg.dropout_rate)

        self.mlp = eqx.nn.Sequential(
            [
                eqx.nn.LayerNorm(self.cfg.embedding_dim),
                eqx.nn.Linear(self.cfg.embedding_dim, self.cfg.no_classes, key=key5),
            ]
        )

    def _check_cfg(self):

        for field in fields(self.cfg):
            if getattr(self.cfg, field.name) is None and field.name != "dropout_rate":
                raise ValueError(
                    f"Error: {field.name} value provided in configuration is None."
                )

    def __call__(
        self,
        x: jax.Array,
        state=None,
        dropout_key=None,
    ) -> jax.Array:
        if dropout_key is None:
            dropout_key = jr.key(0)

        x = self.patch_embedding(x)

        x = jnp.concatenate((self.cls_token, x), axis=0)

        x += self.positional_embedding[
            : x.shape[0]
        ]  # Slice to the same length as x, as the positional embedding may be longer.

        d_key, *attention_keys = jr.split(dropout_key, num=self.no_layers + 1)

        enable_dropout = False
        if self.cfg.dropout_rate is not None and self.cfg.dropout_rate != 0:
            enable_dropout = True

        x = self.dropout(x, inference=not enable_dropout, key=d_key)

        for block, attention_key in zip(self.attention_blocks, attention_keys):
            x = block(x, dropout_key=attention_key)

        x = x[0]  # Select the CLS token.
        x = self.mlp(x)

        return x, state

from dataclasses import fields, replace

import einops
import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr

__all__ = ["ViTCfg", "VisionTransformer"]


class ViTCfg(eqx.Module):
    """Configuration class for the Visual Transformer. Acts as a container
    for all hyperparameters of the model, with default values for each.

    Attributes:
        embedding_dim (int):  Dimensionality of the vector embedding representations for input tokens.
        hidden_dim (int):     Number of neurons in the hidden layer of the MLP for each attention head.
        no_heads (int):       Number of attention heads in each attention block of the transformer..
        no_blocks (int):      Number of attention blocks that are stacked in series.
        dropout_rate (float): If not None, this is the Bernoulli parameter of the dropout layer in the MLP of the transformer.
        patch_size (int):     The height / width of a single patch (i.e. area of the patch is patch_size ** 2)
        no_patches (int):     Number of patches into which we will segment the image.
        input_channels (int): Number of channels in the input image. For an RGB image, this should be 3.
        layer_sizes (tuple):  Dimensions of the final (unembedding) layer; the tuple should therefore have 2 entries.
                              Final entry should be (e.g.) the number of classes in classification tasks.
        no_classes (int):     Number of classifications in the classification task.
    """

    embedding_dim: int = eqx.field(default=512, static=True)
    hidden_dim: int = eqx.field(default=256, static=True)
    no_heads: int = eqx.field(default=8, static=True)
    no_blocks: int = eqx.field(default=6, static=True)
    dropout_rate: float | None = eqx.field(default=None, static=True)
    patch_size: int = eqx.field(default=4, static=True)
    no_patches: int = eqx.field(default=64, static=True)
    input_channels: int = eqx.field(default=1, static=True)
    layer_sizes: tuple = (512, 10)
    no_classes: int = 10


class PatchEmbeddingCfg(eqx.Module):
    """Configuration class for the Patch Embedding submodule for the Visual Transformer.
    This is not meant to be interfaced with by the user and simply serves to wrap all attributes
    of the patch embedding in a neat fashion behind-the-scenes.

    Attributes:
            input_channels (int): Size of channel dimension for input images (i.e. would be 3 for RGB images).
            embedding_dim (int):  Dimensionality of the vector embedding representations for input tokens.
            patch_size (int):     The height / width of a single patch (i.e. area of the patch is patch_size ** 2)
    """

    input_channels: int = eqx.field(default=1, static=True)
    embedding_dim: int | None = eqx.field(default=None, static=True)
    patch_size: int | None = eqx.field(default=None, static=True)


class AttentionBlockCfg(eqx.Module):
    input_shape: int | None = eqx.field(default=None, static=True)
    hidden_dim: int | None = eqx.field(default=None, static=True)
    no_heads: int | None = eqx.field(default=None, static=True)
    dropout_rate: float | None = eqx.field(default=None, static=True)


class PatchEmbedding(eqx.Module):
    """Submodule responsible for producing embedding vectors from patches drawn from a raw image.
    In effect, this is a single linear layer, mapping from a vector of size (patch_size) x (patch_size) x (input_channels)
    -> (embedding_dim), where embedding_dim denotes the dimensionality of the vector embeddings.

    Attributes:
        linear (eqx.nn.Linear):  Embedding matrix, encoded as an equinox Linear submodule.
        patch_size (int):        Size of the height (width) of a single patch from the raw image. Note that
                                 this is not equal to the dimension of the image (e.g. a 2x2 image can be subdivided
                                 into four patches with patch_size = 1).
        cfg (PatchEmbeddingCfg): Configuration class for containing hyperparameters of the patch embedding at initialization.

    """

    linear: eqx.nn.Linear
    patch_size: int
    cfg: PatchEmbeddingCfg

    def __init__(
        self,
        cfg: dict | PatchEmbeddingCfg,
        key: jax.Array,
    ) -> None:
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
            self.cfg.embedding_dim,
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
        """Runs simple verification checks on the configuration of the PatchEmbedding."""

        # Ensure that no attribute is set to None. A bit boneheaded maybe, but will
        # suffice for now.
        for field in fields(self.cfg):
            if getattr(self.cfg, field.name) is None:
                raise ValueError(
                    f"Error: {field.name} value provided in configuration is None."
                )


class AttentionBlock(eqx.Module):
    """Equinox module implementation of a single attention head.

    Attributes:
        layer_norm1 (eqx.nn.LayerNorm):        First layer normalization layer, applied before the Self-Attention module.
        layer_norm2 (eqx.nn.LayerNorm):        Second layer normalization layer, applied before the Multilayer Perceptron.
        attention (eqx.nn.MultiheadAttention): Multiheaded attention module.
        linear1 (eqx.nn.Linear):               First of the two MLP layers in the Attention Block.
        linear2 (eqx.nn.Linear):               Second of the two MLP layers in the Attention Block.
        dropout1 (eqx.nn.Dropout):             First dropout module, applied after the activation of the linear1 layer.
        dropout2 (eqx.nn.Dropout):             Second dropout module, applied after the linear2 layer.
        cfg (AttentionBlockCfg):               Configuration class for the Attention block, containing all hyperparameters of the block.ß
    """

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
        cfg: AttentionBlockCfg,
        key: jax.Array,
    ) -> None:
        """Initialization function for the Attention Block module.

        Attributes:
            cfg (AttentionBlockCfg): Instance of the AttentionBlockCfg object used to set hyperparameters
                                     of the Attention Block.
            key: (jax.Array):        PRNG key for generating the Attention Block.
        """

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
        """Forwards pass for the Attention Block module."""

        if dropout_key is None:
            dropout_key = jr.key(0)

        input_x = jax.vmap(self.layer_norm1)(x)

        # Residual stream structure.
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
    """Equinox implementation of the Vision Transformer (ViT), based on the official version on the
    Equinox site (with modifications as necessary).

    The ViT is standard, and works by subdividing an input image into patches, creating an embedding
    for those patches, and then passing the vector embeddings for the patches into an attention head + MLP.

    Attributes:
        patch_embedding (PatchEmbedding): Instance of the custom PatchEmbedding class. This is a submodule
                                          responsible for
        positional_embedding (jax.Array): Array of positional embeddings. This is takes the same shape as the input X tensor, which
                                          has dimensions (no_patches + 1, embedding_dim), and is simply added to the input X tensor, i.e.
                                          X_positionally_encoded = X + positional_embedding.
        cls_token (jax.Array):            Learned "class" token. Ideally, the model learns to do something useful with this token in order to
                                          encapsulate global information about the image (e.g. its class).
        attention_blocks (list):          List of Attention Block objects, stored as a class attribute.
        dropout (eqx.nn.Dropout):         Dropout module.
        unembedding (eqx.nn.Sequential):  Unembedding head that changes dimensions of the data from (no_patches x embedding_dim) -> (no_patches x no_classes)
        no_blocks (int):                  Number of
    """

    patch_embedding: PatchEmbedding
    positional_embedding: jax.Array
    cls_token: jax.Array
    attention_blocks: list[AttentionBlock]
    dropout: eqx.nn.Dropout
    unembedding: eqx.nn.Sequential
    no_blocks: int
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

        patch_embedding_cfg = PatchEmbeddingCfg(
            input_channels=self.cfg.input_channels,
            patch_size=self.cfg.patch_size,
            embedding_dim=self.cfg.embedding_dim,
        )
        self.patch_embedding = PatchEmbedding(patch_embedding_cfg, key1)

        self.positional_embedding = jr.normal(
            key2, (self.cfg.no_patches + 1, self.cfg.embedding_dim)
        )

        self.cls_token = jr.normal(key3, (1, self.cfg.embedding_dim))

        self.no_blocks = self.cfg.no_blocks

        block_cfg = AttentionBlockCfg(
            input_shape=self.cfg.embedding_dim,
            hidden_dim=self.cfg.hidden_dim,
            no_heads=self.cfg.no_heads,
            dropout_rate=self.cfg.dropout_rate,
        )
        self.attention_blocks = [
            AttentionBlock(
                block_cfg,
                key4,
            )
            for _ in range(self.no_blocks)
        ]

        self.dropout = eqx.nn.Dropout(self.cfg.dropout_rate)

        self.unembedding = eqx.nn.Sequential(
            [
                eqx.nn.LayerNorm(self.cfg.embedding_dim),
                eqx.nn.Linear(
                    self.cfg.embedding_dim, self.cfg.layer_sizes[-1], key=key5
                ),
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

        d_key, *attention_keys = jr.split(dropout_key, num=self.no_blocks + 1)

        enable_dropout = False
        if self.cfg.dropout_rate is not None and self.cfg.dropout_rate != 0:
            enable_dropout = True

        x = self.dropout(x, inference=not enable_dropout, key=d_key)

        for block, attention_key in zip(self.attention_blocks, attention_keys):
            x = block(x, dropout_key=attention_key)

        x = x[0]  # Select the CLS token.
        x = self.unembedding(x)

        return x, state

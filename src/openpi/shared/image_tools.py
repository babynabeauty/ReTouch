import functools

import jax
import jax.numpy as jnp

import openpi.shared.array_typing as at


@functools.partial(jax.jit, static_argnums=(1, 2, 3))
@at.typecheck
def resize_with_pad(
    images: at.UInt8[at.Array, "*b h w c"] | at.Float[at.Array, "*b h w c"],
    height: int,
    width: int,
    method: jax.image.ResizeMethod = jax.image.ResizeMethod.LINEAR,
) -> at.UInt8[at.Array, "*b {height} {width} c"] | at.Float[at.Array, "*b {height} {width} c"]:
    """Resize images without distortion and pad the remaining area.

    Float images are expected in ``[-1, 1]`` and are padded with ``-1``.
    Uint8 images are padded with ``0``.
    """
    has_batch_dim = images.ndim == 4
    if not has_batch_dim:
        images = images[None]

    current_height, current_width = images.shape[1:3]
    ratio = max(current_width / width, current_height / height)
    resized_height = int(current_height / ratio)
    resized_width = int(current_width / ratio)
    resized_images = jax.image.resize(
        images,
        (images.shape[0], resized_height, resized_width, images.shape[3]),
        method=method,
    )

    if images.dtype == jnp.uint8:
        resized_images = jnp.round(resized_images).clip(0, 255).astype(jnp.uint8)
        pad_value = 0
    elif jnp.issubdtype(images.dtype, jnp.floating):
        resized_images = resized_images.clip(-1.0, 1.0)
        pad_value = -1.0
    else:
        raise ValueError(f"Unsupported image dtype: {images.dtype}")

    pad_height_before, pad_height_remainder = divmod(height - resized_height, 2)
    pad_width_before, pad_width_remainder = divmod(width - resized_width, 2)
    padded_images = jnp.pad(
        resized_images,
        (
            (0, 0),
            (pad_height_before, pad_height_before + pad_height_remainder),
            (pad_width_before, pad_width_before + pad_width_remainder),
            (0, 0),
        ),
        constant_values=pad_value,
    )

    return padded_images if has_batch_dim else padded_images[0]

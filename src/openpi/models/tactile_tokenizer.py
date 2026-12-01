import math

import einops
import flax.nnx as nnx
import jax
import jax.numpy as jnp


def _continuous_time_embedding(times_seconds: jax.Array, dim: int) -> jax.Array:
    """Sinusoidal encoding for physical time offsets in seconds."""
    half = dim // 2
    if half == 0:
        return jnp.zeros((*times_seconds.shape, dim), dtype=jnp.float32)
    frequencies = jnp.exp(jnp.linspace(jnp.log(1.0), jnp.log(1000.0), half, dtype=jnp.float32))
    angles = times_seconds[..., None].astype(jnp.float32) * (2.0 * math.pi) * frequencies
    embedding = jnp.concatenate([jnp.sin(angles), jnp.cos(angles)], axis=-1)
    if embedding.shape[-1] < dim:
        embedding = jnp.pad(embedding, [(0, 0)] * (embedding.ndim - 1) + [(0, dim - embedding.shape[-1])])
    return embedding


def _patch_reconstruction_targets(
    forces: jax.Array,
    *,
    point_patch_ids: tuple[tuple[int, ...], ...],
    num_fingers: int,
    num_points: int,
    dim_per_point: int,
    num_patches: int,
    contact_threshold: float,
    contact_temperature: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Build common 5-patch targets without exposing the patch map to the encoder."""
    if forces.ndim != 5:
        raise ValueError(f"Expected raw tactile force [B,T,F,P,C], got {forces.shape}.")
    if forces.shape[2:] != (num_fingers, num_points, dim_per_point):
        raise ValueError(
            f"Expected raw tactile finger/point shape {(num_fingers, num_points, dim_per_point)}, "
            f"got {forces.shape[2:]}."
        )

    forces_f32 = forces.astype(jnp.float32)
    magnitude = jnp.linalg.norm(forces_f32, axis=-1)
    temperature = jnp.asarray(max(contact_temperature, 1e-6), dtype=jnp.float32)
    gate = jax.nn.sigmoid((magnitude - contact_threshold) / temperature)

    patch_ids = jnp.asarray(point_patch_ids, dtype=jnp.int32)
    patch_masks = jax.nn.one_hot(patch_ids, num_patches, dtype=jnp.float32)
    patch_masks = einops.rearrange(patch_masks, "f p r -> f r p")

    masked_gate = gate[:, :, :, None, :] * patch_masks[None, None, :, :, :]
    gate_sum = jnp.sum(masked_gate, axis=-1)
    gate_denom = jnp.maximum(gate_sum, 1e-6)
    gated_force_mean = jnp.einsum("btfrp,btfpc->btfrc", masked_gate, forces_f32) / gate_denom[..., None]

    abs_forces = jnp.abs(forces_f32)
    patch_abs_max = jnp.max(
        jnp.where(patch_masks[None, None, :, :, :, None] > 0, abs_forces[:, :, :, None, :, :], 0.0),
        axis=-2,
    )
    patch_strength = jnp.max(
        jnp.where(patch_masks[None, None, :, :, :] > 0, magnitude[:, :, :, None, :], 0.0),
        axis=-1,
    )

    contact_mask = patch_strength > jnp.asarray(contact_threshold, dtype=jnp.float32)
    active_strength = jnp.where(contact_mask, patch_strength, 0.0)
    strength_sum = jnp.sum(active_strength, axis=-1, keepdims=True)
    uniform = jnp.full_like(active_strength, 1.0 / float(num_patches))
    distribution = jnp.where(strength_sum > 1e-6, active_strength / jnp.maximum(strength_sum, 1e-6), uniform)
    summary = jnp.concatenate([gated_force_mean, patch_abs_max, patch_strength[..., None]], axis=-1)
    return distribution, summary, contact_mask.astype(jnp.float32)


def _official_xhand_patch_ids(num_fingers: int, num_points: int) -> tuple[tuple[int, ...], ...]:
    if num_points != 120:
        raise ValueError("Official XHand patch map currently supports 120 taxels per finger.")

    # Patch IDs: 0=tip, 1=center, 2=base, 3=left, 4=right.
    # Taxels are assigned to the nearest of five anchors in normalized
    # tactile coordinates. This avoids making center a tiny middle cell.
    # T30 is the thumb sensor, using distal axis y and lateral axis x.
    t30_thumb = (
        2,
        3,
        3,
        3,
        3,
        3,
        3,
        3,
        3,
        3,
        3,
        3,
        2,
        3,
        3,
        3,
        3,
        3,
        3,
        3,
        3,
        3,
        3,
        3,
        2,
        2,
        3,
        3,
        3,
        3,
        3,
        3,
        3,
        0,
        0,
        0,
        2,
        2,
        2,
        1,
        1,
        1,
        1,
        1,
        0,
        0,
        0,
        0,
        2,
        2,
        2,
        1,
        1,
        1,
        1,
        0,
        0,
        0,
        0,
        0,
        2,
        2,
        2,
        1,
        1,
        1,
        1,
        0,
        0,
        0,
        0,
        0,
        2,
        2,
        2,
        1,
        1,
        1,
        1,
        1,
        0,
        0,
        0,
        0,
        2,
        2,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        0,
        0,
        0,
        2,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        2,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
    )
    # T16 is used by index/middle/ring/little, using distal axis z and
    # lateral axis y.
    t16_other = (
        2,
        3,
        3,
        3,
        3,
        3,
        3,
        3,
        3,
        3,
        3,
        0,
        3,
        3,
        3,
        3,
        3,
        3,
        3,
        3,
        3,
        3,
        0,
        0,
        2,
        3,
        3,
        3,
        3,
        3,
        3,
        3,
        3,
        0,
        0,
        0,
        2,
        2,
        2,
        1,
        1,
        3,
        3,
        3,
        0,
        0,
        0,
        0,
        2,
        2,
        2,
        1,
        1,
        1,
        1,
        1,
        0,
        0,
        0,
        0,
        2,
        2,
        2,
        1,
        1,
        1,
        1,
        1,
        0,
        0,
        0,
        0,
        2,
        2,
        2,
        1,
        1,
        4,
        4,
        4,
        0,
        0,
        0,
        0,
        2,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        0,
        0,
        0,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        0,
        0,
        2,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        4,
        0,
    )
    if len(t30_thumb) != num_points or len(t16_other) != num_points:
        raise ValueError("Internal XHand patch map has the wrong number of points.")
    if num_fingers < 1:
        raise ValueError("num_fingers must be positive.")
    return (t30_thumb, *(t16_other for _ in range(num_fingers - 1)))


class _PatchTokenizerBase(nnx.Module):
    """Shared temporal pooling used by the patch-informed encoder."""

    def __init__(
        self,
        *,
        output_dim: int,
        hidden_dim: int,
        num_fingers: int,
        num_points: int,
        dim_per_point: int,
        future_segments: int,
        future_steps_per_segment: int,
        contact_threshold: float,
        contact_temperature: float,
        rngs: nnx.Rngs,
    ):
        self.output_dim = int(output_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_fingers = int(num_fingers)
        self.num_points = int(num_points)
        self.dim_per_point = int(dim_per_point)
        self.future_segments = int(future_segments)
        self.future_steps_per_segment = int(future_steps_per_segment)
        self.contact_threshold = float(contact_threshold)
        self.contact_temperature = float(contact_temperature)
        self.time_embedding_dim = 64
        self.tokens_per_tactile_step = self.num_fingers

        self.time_proj = nnx.Linear(self.time_embedding_dim, self.output_dim, rngs=rngs)

        self.finger_embedding = nnx.Param(
            0.02 * jax.random.normal(rngs.params(), (self.num_fingers, self.output_dim), dtype=jnp.float32)
        )
        self.type_embedding = nnx.Param(
            0.02 * jax.random.normal(rngs.params(), (2, self.output_dim), dtype=jnp.float32)
        )
        self.segment_pool_logits = nnx.Param(jnp.zeros((self.future_steps_per_segment,), dtype=jnp.float32))

    def _add_time_type_embedding(self, tokens: jax.Array, times_seconds: jax.Array, *, future: bool) -> jax.Array:
        """Add policy-level temporal metadata after spatial tactile encoding."""
        batch_size, time_steps, token_count = tokens.shape[:3]
        time_feature = self.time_proj(_continuous_time_embedding(times_seconds, self.time_embedding_dim))
        time_feature = jnp.broadcast_to(
            time_feature[None, :, None, :],
            (batch_size, time_steps, token_count, self.output_dim),
        )
        type_feature = jnp.broadcast_to(
            self.type_embedding.value[int(future)][None, None, None, :],
            (batch_size, time_steps, token_count, self.output_dim),
        )
        return tokens + time_feature.astype(tokens.dtype) + type_feature.astype(tokens.dtype)

    def encode_history(self, forces: jax.Array, times_seconds: jax.Array) -> jax.Array:
        tokens = self.encode_steps(forces, times_seconds, future=False)
        return einops.rearrange(tokens, "b t f d -> b (t f) d")

    def encode_future(self, forces: jax.Array, times_seconds: jax.Array) -> jax.Array:
        expected_steps = self.future_segments * self.future_steps_per_segment
        if forces.shape[1] != expected_steps:
            raise ValueError(f"Expected {expected_steps} future tactile steps, got {forces.shape[1]}.")
        tokens = self.encode_steps(forces, times_seconds, future=True)
        tokens = einops.rearrange(
            tokens,
            "b (s p) f d -> b s p f d",
            s=self.future_segments,
            p=self.future_steps_per_segment,
        )
        weights = jax.nn.softmax(self.segment_pool_logits.value.astype(jnp.float32)).astype(tokens.dtype)
        pooled = jnp.einsum("p,bspfd->bsfd", weights, tokens)
        return einops.rearrange(pooled, "b s f d -> b (s f) d")


class PatchInformedFingerTokenizer(_PatchTokenizerBase):
    """Patch-aware raw tactile tokenizer that preserves one token per finger.

    The tokenizer first aggregates each finger's 120 taxels into five local
    patch features with patch identity embeddings, then attention-pools the
    five patch features back into one finger token. The external token budget is
        therefore remains shaped as [B, T, F, D].
    """

    def __init__(
        self,
        *,
        output_dim: int,
        hidden_dim: int,
        num_fingers: int,
        num_points: int,
        dim_per_point: int,
        future_segments: int,
        future_steps_per_segment: int,
        contact_threshold: float,
        contact_temperature: float,
        num_patches: int,
        rngs: nnx.Rngs,
    ):
        super().__init__(
            output_dim=output_dim,
            hidden_dim=hidden_dim,
            num_fingers=num_fingers,
            num_points=num_points,
            dim_per_point=dim_per_point,
            future_segments=future_segments,
            future_steps_per_segment=future_steps_per_segment,
            contact_threshold=contact_threshold,
            contact_temperature=contact_temperature,
            rngs=rngs,
        )
        self.num_patches = int(num_patches)
        if self.num_patches != 5:
            raise ValueError("PatchInformedFingerTokenizer currently expects num_patches=5.")
        if self.dim_per_point != 3:
            raise ValueError("PatchInformedFingerTokenizer currently expects 3D taxel forces.")

        self.patch_stat_dim = 2 * self.dim_per_point + 2
        self.patch_stat_proj_in = nnx.Linear(self.patch_stat_dim, self.hidden_dim, rngs=rngs)
        self.patch_stat_proj_out = nnx.Linear(self.hidden_dim, self.output_dim, rngs=rngs)
        self.patch_score = nnx.Linear(self.output_dim, 1, rngs=rngs)
        self.patch_norm = nnx.LayerNorm(num_features=self.output_dim, rngs=rngs)
        self.patch_embedding = nnx.Param(
            0.02 * jax.random.normal(rngs.params(), (self.num_patches, self.output_dim), dtype=jnp.float32)
        )
        self.point_patch_ids = _official_xhand_patch_ids(self.num_fingers, self.num_points)

    def encode_steps(
        self,
        forces: jax.Array,
        times_seconds: jax.Array,
        *,
        future: bool,
        include_temporal: bool = True,
    ) -> jax.Array:
        if forces.ndim != 5:
            raise ValueError(f"Expected raw tactile force [B,T,F,P,C], got {forces.shape}.")
        if forces.shape[2:] != (self.num_fingers, self.num_points, self.dim_per_point):
            raise ValueError(
                "Expected raw tactile finger/point shape "
                f"{(self.num_fingers, self.num_points, self.dim_per_point)}, got {forces.shape[2:]}."
            )
        if times_seconds.shape != (forces.shape[1],):
            raise ValueError(f"Expected {forces.shape[1]} time offsets, got {times_seconds.shape}.")

        batch_size, time_steps = forces.shape[:2]
        forces_f32 = forces.astype(jnp.float32)
        magnitude = jnp.linalg.norm(forces_f32, axis=-1)
        temperature = jnp.asarray(max(self.contact_temperature, 1e-6), dtype=jnp.float32)
        gate = jax.nn.sigmoid((magnitude - self.contact_threshold) / temperature)

        patch_ids = jnp.asarray(self.point_patch_ids, dtype=jnp.int32)
        patch_masks = jax.nn.one_hot(patch_ids, self.num_patches, dtype=jnp.float32)
        patch_masks = einops.rearrange(patch_masks, "f p r -> f r p")
        patch_counts = jnp.maximum(jnp.sum(patch_masks, axis=-1), 1.0)

        masked_gate = gate[:, :, :, None, :] * patch_masks[None, None, :, :, :]
        gate_sum = jnp.sum(masked_gate, axis=-1)
        gate_denom = jnp.maximum(gate_sum, 1e-6)
        gated_force_mean = jnp.einsum("btfrp,btfpc->btfrc", masked_gate, forces_f32) / gate_denom[..., None]

        abs_forces = jnp.abs(forces_f32)
        patch_abs_max = jnp.max(
            jnp.where(patch_masks[None, None, :, :, :, None] > 0, abs_forces[:, :, :, None, :, :], 0.0),
            axis=-2,
        )
        contact_area = gate_sum / patch_counts[None, None, :, :]
        patch_strength = jnp.max(
            jnp.where(patch_masks[None, None, :, :, :] > 0, magnitude[:, :, :, None, :], 0.0),
            axis=-1,
        )
        patch_stats = jnp.concatenate(
            [
                gated_force_mean,
                patch_abs_max,
                contact_area[..., None],
                patch_strength[..., None],
            ],
            axis=-1,
        ).astype(forces.dtype)

        patch_tokens = nnx.swish(self.patch_stat_proj_in(patch_stats))
        patch_tokens = self.patch_stat_proj_out(patch_tokens)

        finger_feature = jnp.broadcast_to(
            self.finger_embedding.value[None, None, :, None, :],
            (batch_size, time_steps, self.num_fingers, self.num_patches, self.output_dim),
        )
        patch_feature = jnp.broadcast_to(
            self.patch_embedding.value[None, None, None, :, :],
            (batch_size, time_steps, self.num_fingers, self.num_patches, self.output_dim),
        )
        patch_tokens = patch_tokens + finger_feature + patch_feature

        patch_scores = jnp.squeeze(self.patch_score(nnx.swish(patch_tokens)), axis=-1).astype(jnp.float32)
        patch_scores = patch_scores + jnp.log(contact_area + 1e-6)
        patch_weights = jax.nn.softmax(patch_scores, axis=-1).astype(patch_tokens.dtype)
        finger_tokens = jnp.einsum("btfr,btfrd->btfd", patch_weights, patch_tokens)
        if include_temporal:
            finger_tokens = self._add_time_type_embedding(finger_tokens, times_seconds, future=future)
        return self.patch_norm(finger_tokens)

    def patch_reconstruction_targets(self, forces: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
        """Return patch distribution, force summary, and contact mask targets.

        Shapes:
          distribution: [B, T, F, R]
          summary:      [B, T, F, R, 7] = mean_force(3), abs_max_force(3), strength(1)
          contact_mask: [B, T, F, R]
        """
        return _patch_reconstruction_targets(
            forces,
            point_patch_ids=self.point_patch_ids,
            num_fingers=self.num_fingers,
            num_points=self.num_points,
            dim_per_point=self.dim_per_point,
            num_patches=self.num_patches,
            contact_threshold=self.contact_threshold,
            contact_temperature=self.contact_temperature,
        )

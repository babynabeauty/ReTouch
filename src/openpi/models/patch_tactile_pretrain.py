import einops
import flax.nnx as nnx
import jax
import jax.numpy as jnp

from openpi.models import model as _model
from openpi.models import pi0_config
from openpi.models.tactile_tokenizer import PatchInformedFingerTokenizer


def _create_tactile_encoder(config, rngs: nnx.Rngs):
    """Build the patch-informed encoder used by the confirmed main experiment."""

    return PatchInformedFingerTokenizer(
        output_dim=config.encoder_width,
        hidden_dim=config.tactile_tokenizer_dim,
        num_fingers=config.tactile_num_fingers,
        num_points=config.tactile_points_per_finger,
        dim_per_point=config.tactile_dim_per_finger,
        future_segments=config.future_tactile_segments,
        future_steps_per_segment=config.future_steps_per_segment,
        contact_threshold=config.tactile_raw_contact_threshold,
        contact_temperature=config.tactile_raw_contact_temperature,
        num_patches=config.tactile_num_patches,
        rngs=rngs,
    )


def _sigmoid_bce_with_logits(logits: jax.Array, targets: jax.Array) -> jax.Array:
    logits = logits.astype(jnp.float32)
    targets = targets.astype(jnp.float32)
    return jnp.maximum(logits, 0.0) - logits * targets + jnp.log1p(jnp.exp(-jnp.abs(logits)))


def _smooth_l1(prediction: jax.Array, target: jax.Array) -> jax.Array:
    error = jnp.abs(prediction.astype(jnp.float32) - target.astype(jnp.float32))
    return jnp.where(error < 1.0, 0.5 * jnp.square(error), error - 0.5)


class XHandPatchBalancedThreeHeadEncoderPretrain(nnx.Module):
    """Balanced three-head pretraining for the patch-informed XHand encoder.

    The heads predict patch load distribution, patch mean 3D force, and patch
    contact. The force objective balances active vectors, active magnitudes,
    and inactive patches while preserving one policy-facing token per finger.
    """

    def __init__(
        self,
        config: pi0_config.XHandPatchBalancedThreeHeadEncoderPretrainConfig,
        rngs: nnx.Rngs,
    ):
        self.action_horizon = int(config.action_horizon)
        self.force_input_frames = int(config.force_input_frames)
        self.num_fingers = int(config.tactile_num_fingers)
        self.num_points = int(config.tactile_points_per_finger)
        self.dim_per_point = int(config.tactile_dim_per_finger)
        self.num_patches = int(config.tactile_num_patches)
        self.encoder_width = int(config.encoder_width)
        self.summary_dim = self.dim_per_point
        self.distribution_loss_weight = float(config.patch_distribution_loss_weight)
        self.summary_loss_weight = float(config.patch_summary_loss_weight)
        self.contact_loss_weight = float(config.patch_contact_loss_weight)
        self.active_force_magnitude_loss_weight = float(config.patch_active_force_magnitude_loss_weight)
        self.inactive_force_loss_weight = float(config.patch_inactive_force_loss_weight)
        self.pretrain_history_time_samples = int(config.pretrain_history_time_samples)
        self.pretrain_future_time_samples = int(config.pretrain_future_time_samples)
        self.history_times = tuple(
            float(offset) / float(config.tactile_sample_hz) for offset in config.tactile_history_offsets
        )
        self.future_times = tuple(
            float(step) / float(config.tactile_sample_hz) for step in range(1, config.action_horizon + 1)
        )

        self.patch_encoder = _create_tactile_encoder(config, rngs)
        self.patch_distribution_head = nnx.Linear(self.encoder_width, self.num_patches, rngs=rngs)
        self.patch_summary_head = nnx.Linear(self.encoder_width, self.num_patches * self.summary_dim, rngs=rngs)
        self.patch_contact_head = nnx.Linear(self.encoder_width, self.num_patches, rngs=rngs)

    def _split_effort(self, observation: _model.Observation, dtype: jnp.dtype) -> tuple[jax.Array, jax.Array]:
        if observation.effort is None:
            raise ValueError("XHand patch tactile encoder pretraining requires observation.effort.")
        effort = jnp.asarray(observation.effort, dtype=dtype)
        expected = (
            self.force_input_frames + self.action_horizon,
            self.num_fingers,
            self.num_points,
            self.dim_per_point,
        )
        if effort.ndim != 5 or effort.shape[1:] != expected:
            raise ValueError(f"Expected raw tactile effort [B,{expected}], got {effort.shape}.")
        return effort[:, : self.force_input_frames], effort[:, self.force_input_frames :]

    def _sample_time_axis(
        self,
        rng: jax.Array,
        effort: jax.Array,
        times: jax.Array,
        sample_count: int,
        *,
        train: bool,
    ) -> tuple[jax.Array, jax.Array]:
        total_steps = effort.shape[1]
        if sample_count <= 0 or sample_count >= total_steps:
            return effort, times
        if train:
            indices = jnp.sort(jax.random.permutation(rng, total_steps)[:sample_count])
        else:
            indices = jnp.linspace(0, total_steps - 1, sample_count).astype(jnp.int32)
        return jnp.take(effort, indices, axis=1), jnp.take(times, indices, axis=0)

    def _encode_all_steps(
        self,
        history_effort: jax.Array,
        future_effort: jax.Array,
        history_times: jax.Array,
        future_times: jax.Array,
    ) -> jax.Array:
        history_tokens = self.patch_encoder.encode_steps(
            history_effort,
            history_times,
            future=False,
            include_temporal=False,
        )
        future_tokens = self.patch_encoder.encode_steps(
            future_effort,
            future_times,
            future=True,
            include_temporal=False,
        )
        return jnp.concatenate([history_tokens, future_tokens], axis=1)

    def compute_loss_with_stats(self, rng, observation, actions, *, train=False):
        action_dtype = actions.dtype
        del actions
        history_effort, future_effort = self._split_effort(observation, dtype=action_dtype)
        history_times = jnp.asarray(self.history_times, dtype=jnp.float32)
        future_times = jnp.asarray(self.future_times, dtype=jnp.float32)
        history_rng, future_rng = jax.random.split(rng)
        history_effort, history_times = self._sample_time_axis(
            history_rng,
            history_effort,
            history_times,
            self.pretrain_history_time_samples,
            train=train,
        )
        future_effort, future_times = self._sample_time_axis(
            future_rng,
            future_effort,
            future_times,
            self.pretrain_future_time_samples,
            train=train,
        )
        effort = jnp.concatenate([history_effort, future_effort], axis=1)
        tokens = self._encode_all_steps(history_effort, future_effort, history_times, future_times)

        target_dist, target_summary, target_contact = self.patch_encoder.patch_reconstruction_targets(effort)
        target_force = target_summary[..., : self.dim_per_point]
        dist_logits = self.patch_distribution_head(tokens)
        summary_pred = self.patch_summary_head(tokens)
        summary_pred = einops.rearrange(
            summary_pred,
            "b t f (r c) -> b t f r c",
            r=self.num_patches,
            c=self.summary_dim,
        )
        contact_logits = self.patch_contact_head(tokens)

        dist_loss = -jnp.sum(
            jax.lax.stop_gradient(target_dist) * jax.nn.log_softmax(dist_logits.astype(jnp.float32), axis=-1),
            axis=-1,
        )
        dist_loss = jnp.mean(dist_loss, axis=(1, 2))
        target_force = jax.lax.stop_gradient(target_force.astype(jnp.float32))
        active_mask = jax.lax.stop_gradient(target_contact.astype(jnp.float32))[..., None]
        inactive_mask = 1.0 - active_mask
        summary_error = _smooth_l1(summary_pred, target_force)
        inactive_zero_error = _smooth_l1(summary_pred, jnp.zeros_like(summary_pred))

        pred_force_magnitude = jnp.sqrt(jnp.sum(jnp.square(summary_pred.astype(jnp.float32)), axis=-1) + 1e-8)
        target_force_magnitude = jnp.sqrt(jnp.sum(jnp.square(target_force), axis=-1) + 1e-8)
        active_patch_mask = active_mask[..., 0]
        active_magnitude_error = _smooth_l1(pred_force_magnitude, target_force_magnitude)

        active_denom = jnp.maximum(
            jnp.sum(active_mask, axis=(1, 2, 3, 4)) * self.dim_per_point,
            1.0,
        )
        active_patch_denom = jnp.maximum(
            jnp.sum(active_patch_mask, axis=(1, 2, 3)),
            1.0,
        )
        inactive_denom = jnp.maximum(
            jnp.sum(inactive_mask, axis=(1, 2, 3, 4)) * self.dim_per_point,
            1.0,
        )
        active_force_loss = jnp.sum(summary_error * active_mask, axis=(1, 2, 3, 4)) / active_denom
        active_force_magnitude_loss = (
            jnp.sum(active_magnitude_error * active_patch_mask, axis=(1, 2, 3)) / active_patch_denom
        )
        inactive_force_loss = jnp.sum(inactive_zero_error * inactive_mask, axis=(1, 2, 3, 4)) / inactive_denom
        summary_loss = (
            active_force_loss
            + self.active_force_magnitude_loss_weight * active_force_magnitude_loss
            + self.inactive_force_loss_weight * inactive_force_loss
        )
        active_pred_force_magnitude = (
            jnp.sum(pred_force_magnitude * active_patch_mask, axis=(1, 2, 3)) / active_patch_denom
        )
        active_target_force_magnitude = (
            jnp.sum(target_force_magnitude * active_patch_mask, axis=(1, 2, 3)) / active_patch_denom
        )
        contact_loss = jnp.mean(
            _sigmoid_bce_with_logits(contact_logits, jax.lax.stop_gradient(target_contact)),
            axis=(1, 2, 3),
        )
        total = (
            self.distribution_loss_weight * dist_loss
            + self.summary_loss_weight * summary_loss
            + self.contact_loss_weight * contact_loss
        )

        pred_contact = jax.nn.sigmoid(contact_logits.astype(jnp.float32)) > 0.5
        target_contact_bool = target_contact > 0.5
        contact_accuracy = jnp.mean(pred_contact == target_contact_bool, axis=(1, 2, 3))
        return total, {
            "loss/patch_distribution": dist_loss,
            "loss/patch_summary": summary_loss,
            "loss/active_patch_force": active_force_loss,
            "loss/active_patch_force_magnitude": active_force_magnitude_loss,
            "loss/inactive_patch_force": inactive_force_loss,
            "loss/patch_contact": contact_loss,
            "loss/total": total,
            "metric/active_pred_force_magnitude": active_pred_force_magnitude,
            "metric/active_target_force_magnitude": active_target_force_magnitude,
            "metric/contact_accuracy": contact_accuracy,
            "metric/pred_contact_ratio": jnp.mean(pred_contact.astype(jnp.float32), axis=(1, 2, 3)),
            "metric/target_contact_ratio": jnp.mean(target_contact, axis=(1, 2, 3)),
        }

    def compute_loss(self, rng, observation, actions, *, train=False):
        loss, _ = self.compute_loss_with_stats(rng, observation, actions, train=train)
        return loss

    def sample_actions(self, rng, observation, **kwargs):
        del rng, observation, kwargs
        raise NotImplementedError("XHandPatchBalancedThreeHeadEncoderPretrain is a stage-1 training-only model.")

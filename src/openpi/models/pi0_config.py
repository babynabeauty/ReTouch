import dataclasses
from typing import TYPE_CHECKING

import flax.nnx as nnx
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.models import model as _model
import openpi.models.gemma as _gemma
from openpi.shared import array_typing as at
import openpi.shared.nnx_utils as nnx_utils

if TYPE_CHECKING:
    from openpi.models.pi0 import Pi0


@dataclasses.dataclass(frozen=True)
class Pi0Config(_model.BaseModelConfig):
    dtype: str = "bfloat16"
    paligemma_variant: _gemma.Variant = "gemma_2b"
    action_expert_variant: _gemma.Variant = "gemma_300m"

    # Set the model specific defaults.
    action_dim: int = 32
    state_dim: int | None = None
    action_horizon: int = 50
    max_token_len: int = None  # type: ignore
    # Pi05 has two differences from Pi0:
    # - the state input is part of the discrete language tokens rather than a continuous input that is part of the suffix
    # - the action expert uses adaRMSNorm to inject the flow matching timestep
    pi05: bool = False
    # This config option is not used directly by the model, but it is read by the ModelTransformFactory.
    discrete_state_input: bool = None  # type: ignore

    def __post_init__(self):
        if self.state_dim is None:
            object.__setattr__(self, "state_dim", self.action_dim)
        if self.max_token_len is None:
            object.__setattr__(self, "max_token_len", 200 if self.pi05 else 48)
        if self.discrete_state_input is None:
            object.__setattr__(self, "discrete_state_input", self.pi05)

    @property
    @override
    def model_type(self) -> _model.ModelType:
        if self.pi05:
            return _model.ModelType.PI05
        return _model.ModelType.PI0

    @override
    def create(self, rng: at.KeyArrayLike) -> "Pi0":
        from openpi.models.pi0 import Pi0

        return Pi0(self, rngs=nnx.Rngs(rng))

    @override
    def inputs_spec(self, *, batch_size: int = 1) -> tuple[_model.Observation, _model.Actions]:
        image_spec = jax.ShapeDtypeStruct([batch_size, *_model.IMAGE_RESOLUTION, 3], jnp.float32)
        image_mask_spec = jax.ShapeDtypeStruct([batch_size], jnp.bool_)

        with at.disable_typechecking():
            observation_spec = _model.Observation(
                images={
                    "base_0_rgb": image_spec,
                    "left_wrist_0_rgb": image_spec,
                    "right_wrist_0_rgb": image_spec,
                },
                image_masks={
                    "base_0_rgb": image_mask_spec,
                    "left_wrist_0_rgb": image_mask_spec,
                    "right_wrist_0_rgb": image_mask_spec,
                },
                state=jax.ShapeDtypeStruct([batch_size, self.state_dim], jnp.float32),
                tokenized_prompt=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.int32),
                tokenized_prompt_mask=jax.ShapeDtypeStruct([batch_size, self.max_token_len], bool),
            )
        action_spec = jax.ShapeDtypeStruct([batch_size, self.action_horizon, self.action_dim], jnp.float32)

        return observation_spec, action_spec

    def get_freeze_filter(self) -> nnx.filterlib.Filter:
        """Returns the freeze filter based on the model config."""
        filters = []
        has_lora = False
        gemma_params_filter = nnx_utils.PathRegex(".*llm.*")
        action_expert_params_filter = nnx_utils.PathRegex(".*llm.*_1.*")
        if "lora" in self.paligemma_variant:
            filters.append(
                gemma_params_filter,
            )
            if "lora" not in self.action_expert_variant:
                # If only freeze gemma params, exclude action expert params.
                filters.append(
                    nnx.Not(action_expert_params_filter),
                )
            has_lora = True
        elif "lora" in self.action_expert_variant:
            filters.append(
                action_expert_params_filter,
            )
            has_lora = True

        if has_lora:
            # If any lora is used, exclude all lora params.
            filters.append(
                nnx.Not(nnx_utils.PathRegex(".*lora.*")),
            )
        if not filters:
            return nnx.Nothing
        return nnx.All(*filters)


@dataclasses.dataclass(frozen=True)
class Pi0LatentFlowConfig(Pi0Config):
    effort_dim: int = 1800
    force_input_frames: int = 10
    teacher_action_loss_weight: float = 1.0
    student_action_loss_weight: float = 1.0
    distill_layer_indices: tuple[int, ...] = (12,)
    future_force_align_loss_weight: float = 0.1
    distill_projector_hidden_dim: int | None = None
    tactile_history_offsets: tuple[int, ...] = tuple(range(-9, 1))
    future_tactile_segments: int = 4
    future_steps_per_segment: int = 4
    tactile_tokenizer_dim: int = 256
    tactile_num_fingers: int = 5
    tactile_points_per_finger: int = 120
    tactile_dim_per_finger: int = 3
    tactile_raw_contact_threshold: float = 1.0
    tactile_raw_contact_temperature: float = 0.5
    tactile_num_patches: int = 5
    tactile_sample_hz: float = 15.0
    cached_vlm_async_offsets: tuple[int, ...] = (4, 8, 12)
    cached_vlm_async_loss_weight: float = 1.0
    cached_vlm_async_future_align_loss_weight: float = 0.1

    @override
    def __post_init__(self):
        super().__post_init__()
        expected_effort_dim = self.tactile_num_fingers * self.tactile_points_per_finger * self.tactile_dim_per_finger
        if self.effort_dim != expected_effort_dim:
            raise ValueError(f"effort_dim must be {expected_effort_dim}, got {self.effort_dim}.")
        if len(self.tactile_history_offsets) != self.force_input_frames:
            raise ValueError("tactile_history_offsets length must equal force_input_frames.")
        if self.future_tactile_segments * self.future_steps_per_segment != self.action_horizon:
            raise ValueError("Future tactile segments must exactly cover action_horizon.")
        if self.tactile_points_per_finger <= 1 or self.tactile_num_patches != 5:
            raise ValueError("The patch-informed encoder requires 120 taxels and five patches per finger.")
        if self.tactile_sample_hz <= 0 or self.tactile_raw_contact_temperature <= 0:
            raise ValueError("Tactile sampling rate and contact temperature must be positive.")
        if not self.cached_vlm_async_offsets:
            raise ValueError("cached_vlm_async_offsets must be non-empty.")
        if any(offset <= 0 or offset >= self.action_horizon for offset in self.cached_vlm_async_offsets):
            raise ValueError("Cached asynchronous offsets must lie inside the action chunk.")
        if any(offset % self.future_steps_per_segment != 0 for offset in self.cached_vlm_async_offsets):
            raise ValueError("Cached asynchronous offsets must align with future tactile segments.")
        if self.cached_vlm_async_loss_weight < 0 or self.cached_vlm_async_future_align_loss_weight < 0:
            raise ValueError("Cached asynchronous loss weights must be non-negative.")

    @override
    def create(self, rng: at.KeyArrayLike) -> "Pi0":
        from openpi.models.pi0_latent_flow import Pi0LatentFlow

        return Pi0LatentFlow(self, rngs=nnx.Rngs(rng))

    @override
    def inputs_spec(self, *, batch_size: int = 1):
        image_spec = jax.ShapeDtypeStruct([batch_size, *_model.IMAGE_RESOLUTION, 3], jnp.float32)
        image_mask_spec = jax.ShapeDtypeStruct([batch_size], jnp.bool_)
        effort_shape = [
            batch_size,
            self.force_input_frames + self.action_horizon,
            self.tactile_num_fingers,
            self.tactile_points_per_finger,
            self.tactile_dim_per_finger,
        ]
        with at.disable_typechecking():
            observation_spec = _model.Observation(
                images={key: image_spec for key in _model.IMAGE_KEYS},
                image_masks={key: image_mask_spec for key in _model.IMAGE_KEYS},
                state=jax.ShapeDtypeStruct([batch_size, self.action_dim], jnp.float32),
                effort=jax.ShapeDtypeStruct(effort_shape, jnp.float32),
                tokenized_prompt=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.int32),
                tokenized_prompt_mask=jax.ShapeDtypeStruct([batch_size, self.max_token_len], bool),
            )
        return observation_spec, jax.ShapeDtypeStruct([batch_size, self.action_horizon, self.action_dim], jnp.float32)


@dataclasses.dataclass(frozen=True)
class XHandPatchBalancedThreeHeadEncoderPretrainConfig(_model.BaseModelConfig):
    """Balanced three-head pretraining for the patch-informed XHand encoder."""

    action_horizon: int = 16
    action_dim: int = 32
    max_token_len: int = 48
    effort_dim: int | None = 1800
    force_input_frames: int = 10
    tactile_history_offsets: tuple[int, ...] = tuple(range(-9, 1))
    tactile_num_fingers: int = 5
    tactile_points_per_finger: int = 120
    tactile_dim_per_finger: int = 3
    tactile_num_patches: int = 5
    future_tactile_segments: int = 4
    future_steps_per_segment: int = 4
    tactile_sample_hz: float = 15.0
    tactile_tokenizer_dim: int = 256
    encoder_width: int = 1024
    tactile_raw_contact_threshold: float = 0.5
    tactile_raw_contact_temperature: float = 0.5
    pretrain_history_time_samples: int = 2
    pretrain_future_time_samples: int = 2
    patch_distribution_loss_weight: float = 1.0
    patch_summary_loss_weight: float = 1.0
    patch_contact_loss_weight: float = 0.5
    patch_active_force_magnitude_loss_weight: float = 0.5
    patch_inactive_force_loss_weight: float = 0.25

    @property
    @override
    def model_type(self) -> _model.ModelType:
        return _model.ModelType.PI0

    def __post_init__(self):
        if len(self.tactile_history_offsets) != self.force_input_frames:
            raise ValueError("tactile_history_offsets length must equal force_input_frames.")
        if self.future_tactile_segments * self.future_steps_per_segment != self.action_horizon:
            raise ValueError("Future tactile segments must exactly cover action_horizon.")
        expected_effort_dim = self.tactile_num_fingers * self.tactile_points_per_finger * self.tactile_dim_per_finger
        if self.effort_dim != expected_effort_dim:
            raise ValueError(f"Expected effort_dim={expected_effort_dim}, got {self.effort_dim}.")
        if self.tactile_num_patches != 5:
            raise ValueError("Patch-informed XHand pretraining currently expects tactile_num_patches=5.")
        if self.tactile_raw_contact_temperature <= 0:
            raise ValueError("tactile_raw_contact_temperature must be positive.")
        if self.pretrain_history_time_samples < 0 or self.pretrain_future_time_samples < 0:
            raise ValueError("pretrain time sample counts must be non-negative.")
        if self.patch_active_force_magnitude_loss_weight < 0:
            raise ValueError("patch_active_force_magnitude_loss_weight must be non-negative.")
        if self.patch_inactive_force_loss_weight < 0:
            raise ValueError("patch_inactive_force_loss_weight must be non-negative.")

    @override
    def create(self, rng: at.KeyArrayLike):
        from openpi.models.patch_tactile_pretrain import XHandPatchBalancedThreeHeadEncoderPretrain

        return XHandPatchBalancedThreeHeadEncoderPretrain(self, rngs=nnx.Rngs(rng))

    @override
    def inputs_spec(self, *, batch_size: int = 1):
        image_spec = jax.ShapeDtypeStruct([batch_size, *_model.IMAGE_RESOLUTION, 3], jnp.float32)
        image_mask_spec = jax.ShapeDtypeStruct([batch_size], jnp.bool_)
        with at.disable_typechecking():
            observation_spec = _model.Observation(
                images={key: image_spec for key in _model.IMAGE_KEYS},
                image_masks={key: image_mask_spec for key in _model.IMAGE_KEYS},
                state=jax.ShapeDtypeStruct([batch_size, self.action_dim], jnp.float32),
                effort=jax.ShapeDtypeStruct(
                    [
                        batch_size,
                        self.force_input_frames + self.action_horizon,
                        self.tactile_num_fingers,
                        self.tactile_points_per_finger,
                        self.tactile_dim_per_finger,
                    ],
                    jnp.float32,
                ),
                tokenized_prompt=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.int32),
                tokenized_prompt_mask=jax.ShapeDtypeStruct([batch_size, self.max_token_len], bool),
            )
        return observation_spec, jax.ShapeDtypeStruct([batch_size, self.action_horizon, self.action_dim], jnp.float32)

import einops
import flax.nnx as nnx
import flax.nnx.bridge as nnx_bridge
import jax
import jax.numpy as jnp

from openpi.models import gemma as _gemma
from openpi.models import model as _model
from openpi.models import pi0_config
from openpi.models import siglip as _siglip
from openpi.models.pi0 import make_attn_mask
from openpi.models.pi0 import posemb_sincos
from openpi.models.tactile_tokenizer import PatchInformedFingerTokenizer
from openpi.shared import array_typing as at


class Pi0LatentFlow(_model.BaseModel):
    """Dual-expert policy with patch-informed tactile prediction and async revision."""

    def __init__(self, config: pi0_config.Pi0LatentFlowConfig, rngs: nnx.Rngs):
        super().__init__(config.action_dim, config.action_horizon, config.max_token_len)
        effort_dim_in = getattr(config, "effort_dim_in", None)
        if effort_dim_in is None:
            effort_dim_in = config.effort_dim
        if effort_dim_in is None or int(effort_dim_in) <= 0:
            raise ValueError("Pi0LatentFlow requires a positive `effort_dim_in`.")

        self.pi05 = config.pi05
        self.force_input_frames = int(config.force_input_frames)
        self.tactile_num_fingers = int(config.tactile_num_fingers)
        self.tactile_dim_per_finger = int(config.tactile_dim_per_finger)
        self.tactile_points_per_finger = int(config.tactile_points_per_finger)
        self.future_tactile_segments = int(config.future_tactile_segments)
        self.future_steps_per_segment = int(config.future_steps_per_segment)
        self.cached_vlm_async_offsets = tuple(int(offset) for offset in config.cached_vlm_async_offsets)
        self.cached_vlm_async_loss_weight = float(config.cached_vlm_async_loss_weight)
        self.cached_vlm_async_future_align_loss_weight = float(config.cached_vlm_async_future_align_loss_weight)
        self.tactile_num_patches = int(config.tactile_num_patches)
        self.tactile_tokens_per_step = self.tactile_num_fingers
        self.future_force_token_count = self.future_tactile_segments * self.tactile_tokens_per_step
        self.history_force_token_count = 2 * self.tactile_tokens_per_step
        self.history_times = tuple(
            float(offset) / float(config.tactile_sample_hz) for offset in config.tactile_history_offsets
        )
        self.future_times = tuple(
            float(step) / float(config.tactile_sample_hz) for step in range(1, config.action_horizon + 1)
        )
        self.distill_layer_indices = tuple(int(i) for i in config.distill_layer_indices)
        self.student_action_loss_weight = float(config.student_action_loss_weight)
        self.teacher_action_loss_weight = float(config.teacher_action_loss_weight)
        self.future_force_align_loss_weight = float(config.future_force_align_loss_weight)
        self.arm_action_dim = 6
        self.hand_action_start = 6
        self.hand_action_dim = 12
        paligemma_config = _gemma.get_config(config.paligemma_variant)
        student_config = _gemma.get_config(config.action_expert_variant)
        teacher_variant = getattr(config, "force_expert_variant", config.action_expert_variant)
        teacher_config = _gemma.get_config(teacher_variant)
        self.student_width = int(student_config.width)
        self.distill_projector_hidden_dim = int(
            config.distill_projector_hidden_dim
            if config.distill_projector_hidden_dim is not None
            else teacher_config.width
        )
        llm_configs = [paligemma_config, student_config, teacher_config]

        llm = nnx_bridge.ToNNX(
            _gemma.Module(
                configs=llm_configs,
                embed_dtype=config.dtype,
                adarms=config.pi05,
            )
        )
        llm.lazy_init(
            rngs=rngs,
            method="init",
            use_adarms=([False] + [True] * (len(llm_configs) - 1) if config.pi05 else [False] * len(llm_configs)),
        )

        img = nnx_bridge.ToNNX(
            _siglip.Module(
                num_classes=paligemma_config.width,
                variant="So400m/14",
                pool_type="none",
                scan=True,
                dtype_mm=config.dtype,
            )
        )
        img.lazy_init(next(iter(config.fake_obs().images.values())), train=False, rngs=rngs)
        self.PaliGemma = nnx.Dict(llm=llm, img=img)

        if config.pi05:
            self.student_time_mlp_in = nnx.Linear(student_config.width, student_config.width, rngs=rngs)
            self.student_time_mlp_out = nnx.Linear(student_config.width, student_config.width, rngs=rngs)
            self.teacher_time_mlp_in = nnx.Linear(teacher_config.width, teacher_config.width, rngs=rngs)
            self.teacher_time_mlp_out = nnx.Linear(teacher_config.width, teacher_config.width, rngs=rngs)
        else:
            self.student_time_mlp_in = nnx.Linear(2 * student_config.width, student_config.width, rngs=rngs)
            self.student_time_mlp_out = nnx.Linear(student_config.width, student_config.width, rngs=rngs)
            self.teacher_time_mlp_in = nnx.Linear(2 * teacher_config.width, teacher_config.width, rngs=rngs)
            self.teacher_time_mlp_out = nnx.Linear(teacher_config.width, teacher_config.width, rngs=rngs)

        self.state_proj_student = nnx.Linear(config.action_dim, student_config.width, rngs=rngs)
        self.state_proj_teacher = nnx.Linear(config.action_dim, teacher_config.width, rngs=rngs)
        self.action_in_proj_student = nnx.Linear(config.action_dim, student_config.width, rngs=rngs)
        self.action_in_proj_teacher = nnx.Linear(config.action_dim, teacher_config.width, rngs=rngs)
        self.action_out_proj_student = nnx.Linear(student_config.width, config.action_dim, rngs=rngs)
        self.action_out_proj_teacher = nnx.Linear(teacher_config.width, config.action_dim, rngs=rngs)

        tokenizer_kwargs = {
            "hidden_dim": config.tactile_tokenizer_dim,
            "num_fingers": self.tactile_num_fingers,
            "num_points": self.tactile_points_per_finger,
            "dim_per_point": self.tactile_dim_per_finger,
            "future_segments": self.future_tactile_segments,
            "future_steps_per_segment": self.future_steps_per_segment,
            "contact_threshold": config.tactile_raw_contact_threshold,
            "contact_temperature": config.tactile_raw_contact_temperature,
            "num_patches": self.tactile_num_patches,
        }
        self.student_force_tokenizer = PatchInformedFingerTokenizer(
            output_dim=student_config.width, rngs=rngs, **tokenizer_kwargs
        )
        self.teacher_force_tokenizer = PatchInformedFingerTokenizer(
            output_dim=teacher_config.width, rngs=rngs, **tokenizer_kwargs
        )
        self.student_query_base = nnx.Param(
            0.02 * jax.random.normal(rngs.params(), (student_config.width,), dtype=jnp.float32)
        )
        self.student_query_segment_embedding = nnx.Param(
            0.02
            * jax.random.normal(rngs.params(), (self.future_tactile_segments, student_config.width), dtype=jnp.float32)
        )
        self.student_query_finger_embedding = nnx.Param(
            0.02
            * jax.random.normal(rngs.params(), (self.tactile_tokens_per_step, student_config.width), dtype=jnp.float32)
        )
        self.student_history_pool_logits = nnx.Param(jnp.zeros((self.force_input_frames,), dtype=jnp.float32))
        self.teacher_history_pool_logits = nnx.Param(jnp.zeros((self.force_input_frames,), dtype=jnp.float32))
        self.student_history_type_embedding = nnx.Param(
            0.02 * jax.random.normal(rngs.params(), (2, student_config.width), dtype=jnp.float32)
        )
        self.teacher_history_type_embedding = nnx.Param(
            0.02 * jax.random.normal(rngs.params(), (2, teacher_config.width), dtype=jnp.float32)
        )
        self.prompt_distill_proj_in = nnx.Linear(student_config.width, self.distill_projector_hidden_dim, rngs=rngs)
        self.prompt_distill_proj_out = nnx.Linear(self.distill_projector_hidden_dim, teacher_config.width, rngs=rngs)

        self.cached_async_offset_embedding = nnx.Param(
            0.02 * jax.random.normal(rngs.params(), (self.action_horizon + 1, self.student_width), dtype=jnp.float32)
        )

        self.deterministic = True

    def _llm_streams(
        self,
        prefix: at.Array | None,
        student: at.Array | None,
        teacher: at.Array | None,
    ) -> list[at.Array | None]:
        return [prefix, student, teacher]

    def _llm_adarms(
        self,
        student: at.Array | None,
        teacher: at.Array | None,
    ) -> list[at.Array | None]:
        return [None, student, teacher]

    def _pad_or_crop_effort(
        self,
        effort: at.Float[at.Array, "b t d"],
        steps: int,
        *,
        from_end: bool,
    ) -> at.Float[at.Array, "b t d"]:
        if effort.shape[1] >= steps:
            return effort[:, -steps:, :] if from_end else effort[:, :steps, :]
        if effort.shape[1] == 0:
            raise ValueError("Pi0LatentFlow received an empty effort sequence.")
        pad_source = effort[:, :1, :] if from_end else effort[:, -1:, :]
        pad = jnp.repeat(pad_source, steps - effort.shape[1], axis=1)
        return jnp.concatenate([pad, effort], axis=1) if from_end else jnp.concatenate([effort, pad], axis=1)

    def _split_effort(
        self,
        observation: _model.Observation,
        *,
        require_future: bool,
        dtype: at.DTypeLike,
    ) -> tuple[at.Float[at.Array, "b h e"], at.Float[at.Array, "b f e"] | None]:
        if observation.effort is None:
            raise ValueError("Pi0LatentFlow requires `observation.effort`.")
        effort = jnp.asarray(observation.effort, dtype=dtype)
        if effort.ndim != 5:
            raise ValueError(f"Expected raw tactile effort [B,T,F,P,3], got {effort.shape}.")

        future_effort = None
        if effort.shape[1] > self.action_horizon:
            history_effort = effort[:, : effort.shape[1] - self.action_horizon, :]
            future_effort = effort[:, -self.action_horizon :, :]
        else:
            history_effort = effort

        if require_future and future_effort is None:
            raise ValueError(
                "Teacher training requires merged history+future effort. "
                f"Expected more than action_horizon={self.action_horizon} effort steps, got {effort.shape[1]}."
            )

        history_effort = self._pad_or_crop_effort(history_effort, self.force_input_frames, from_end=True)
        if future_effort is not None:
            future_effort = self._pad_or_crop_effort(future_effort, self.action_horizon, from_end=False)
        return history_effort, future_effort

    def _pool_history_current_tokens(
        self,
        tokens: at.Array,
        logits: at.Array,
        type_embedding: at.Array,
    ) -> at.Array:
        tokens = einops.rearrange(
            tokens,
            "b (h k) d -> b h k d",
            h=self.force_input_frames,
            k=self.tactile_tokens_per_step,
        )
        if self.force_input_frames < 2:
            raise ValueError("pooled_current history mode requires at least two history frames.")
        past_tokens = tokens[:, :-1, :, :]
        current_tokens = tokens[:, -1, :, :]
        past_logits = jnp.asarray(logits[:-1], dtype=jnp.float32)
        past_weights = jax.nn.softmax(past_logits).astype(tokens.dtype)
        past_summary = jnp.einsum("h,bhkd->bkd", past_weights, past_tokens)
        type_embedding = jnp.asarray(type_embedding, dtype=tokens.dtype)
        past_summary = past_summary + type_embedding[0][None, None, :]
        current_tokens = current_tokens + type_embedding[1][None, None, :]
        return jnp.concatenate([past_summary, current_tokens], axis=1)

    def _project_history_force_student(self, history_effort: at.Array) -> at.Array:
        tokens = self.student_force_tokenizer.encode_history(
            history_effort, jnp.asarray(self.history_times, dtype=jnp.float32)
        )
        return self._pool_history_current_tokens(
            tokens,
            self.student_history_pool_logits.value,
            self.student_history_type_embedding.value,
        )

    def _project_history_force_teacher(self, history_effort: at.Array) -> at.Array:
        tokens = self.teacher_force_tokenizer.encode_history(
            history_effort, jnp.asarray(self.history_times, dtype=jnp.float32)
        )
        return self._pool_history_current_tokens(
            tokens,
            self.teacher_history_pool_logits.value,
            self.teacher_history_type_embedding.value,
        )

    def _project_future_force_teacher(self, future_effort: at.Array) -> at.Array:
        return self.teacher_force_tokenizer.encode_future(
            future_effort, jnp.asarray(self.future_times, dtype=jnp.float32)
        )

    def _student_query_token(self, batch_size: int, dtype: jnp.dtype) -> at.Float[at.Array, "b 1 d"]:
        query = (
            self.student_query_base.value[None, None, :]
            + self.student_query_segment_embedding.value[:, None, :]
            + self.student_query_finger_embedding.value[None, :, :]
        )
        query = einops.rearrange(query, "s k d -> (s k) d").astype(dtype)
        return jnp.broadcast_to(query[None, :, :], (batch_size, query.shape[0], query.shape[1]))

    def _project_prompt_distill(self, hidden: at.Float[at.Array, "b t d"]) -> at.Float[at.Array, "b t d"]:
        hidden = self.prompt_distill_proj_in(hidden)
        hidden = nnx.swish(hidden)
        return self.prompt_distill_proj_out(hidden)

    @staticmethod
    def _cosine_distance(
        lhs: at.Float[at.Array, "b t d"],
        rhs: at.Float[at.Array, "b t d"],
    ) -> at.Float[at.Array, " b"]:
        lhs = lhs.astype(jnp.float32)
        rhs = rhs.astype(jnp.float32)
        lhs_norm = lhs / jnp.sqrt(jnp.sum(jnp.square(lhs), axis=-1, keepdims=True) + 1e-6)
        rhs_norm = rhs / jnp.sqrt(jnp.sum(jnp.square(rhs), axis=-1, keepdims=True) + 1e-6)
        cosine = jnp.sum(lhs_norm * rhs_norm, axis=-1)
        return jnp.mean(1.0 - cosine, axis=-1)

    @staticmethod
    def _cosine_distance_masked(
        lhs: at.Float[at.Array, "b t d"],
        rhs: at.Float[at.Array, "b t d"],
        token_mask: at.Bool[at.Array, "b t"],
    ) -> at.Float[at.Array, " b"]:
        lhs = lhs.astype(jnp.float32)
        rhs = rhs.astype(jnp.float32)
        lhs_norm = lhs / jnp.sqrt(jnp.sum(jnp.square(lhs), axis=-1, keepdims=True) + 1e-6)
        rhs_norm = rhs / jnp.sqrt(jnp.sum(jnp.square(rhs), axis=-1, keepdims=True) + 1e-6)
        cosine = jnp.sum(lhs_norm * rhs_norm, axis=-1)
        losses = 1.0 - cosine
        weights = token_mask.astype(losses.dtype)
        denom = jnp.maximum(jnp.sum(weights, axis=-1), jnp.asarray(1.0, dtype=losses.dtype))
        return jnp.sum(losses * weights, axis=-1) / denom

    @at.typecheck
    def embed_prefix(
        self, obs: _model.Observation
    ) -> tuple[at.Float[at.Array, "b s emb"], at.Bool[at.Array, "b s"], at.Bool[at.Array, " s"]]:
        input_mask = []
        ar_mask = []
        tokens = []

        for name in obs.images:
            image_tokens, _ = self.PaliGemma.img(obs.images[name], train=False)
            tokens.append(image_tokens)
            input_mask.append(einops.repeat(obs.image_masks[name], "b -> b s", s=image_tokens.shape[1]))
            ar_mask += [False] * image_tokens.shape[1]

        if obs.tokenized_prompt is not None:
            tokenized_inputs = self.PaliGemma.llm(obs.tokenized_prompt, method="embed")
            tokens.append(tokenized_inputs)
            input_mask.append(obs.tokenized_prompt_mask)
            ar_mask += [False] * tokenized_inputs.shape[1]

        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        return tokens, input_mask, ar_mask

    def _embed_action_tokens(
        self,
        noisy_actions: _model.Actions,
        timestep: at.Float[at.Array, " b"],
        *,
        expert: str,
    ) -> tuple[at.Float[at.Array, "b ah d"], at.Float[at.Array, "b d"] | None]:
        if expert == "student":
            action_tokens = self.action_in_proj_student(noisy_actions)
            width = self.action_in_proj_student.out_features
            time_mlp_in = self.student_time_mlp_in
            time_mlp_out = self.student_time_mlp_out
        elif expert == "teacher":
            action_tokens = self.action_in_proj_teacher(noisy_actions)
            width = self.action_in_proj_teacher.out_features
            time_mlp_in = self.teacher_time_mlp_in
            time_mlp_out = self.teacher_time_mlp_out
        else:
            raise ValueError(f"Unknown expert: {expert}")

        time_emb = posemb_sincos(timestep, width, min_period=4e-3, max_period=4.0)
        if self.pi05:
            time_emb = time_mlp_in(time_emb)
            time_emb = nnx.swish(time_emb)
            time_emb = time_mlp_out(time_emb)
            time_emb = nnx.swish(time_emb)
            return action_tokens, time_emb

        time_tokens = einops.repeat(time_emb, "b emb -> b s emb", s=noisy_actions.shape[1])
        action_time_tokens = jnp.concatenate([action_tokens, time_tokens], axis=-1)
        action_time_tokens = time_mlp_in(action_time_tokens)
        action_time_tokens = nnx.swish(action_time_tokens)
        action_time_tokens = time_mlp_out(action_time_tokens)
        return action_time_tokens, None

    def _suffix_slices(self, action_len: int) -> dict[str, slice]:
        """Return semantic token slices for the configured suffix ordering."""
        observation_end = 1 + self.history_force_token_count
        future_force_start = observation_end
        action_start = future_force_start + self.future_force_token_count
        return {
            "future_force": slice(future_force_start, action_start),
            "action": slice(action_start, action_start + action_len),
        }

    def _decode_base_action_velocity(self, hidden: at.Array, *, expert: str) -> _model.Actions:
        projection = (
            self.action_out_proj_student
            if expert == "student"
            else self.action_out_proj_teacher
            if expert == "teacher"
            else None
        )
        if projection is None:
            raise ValueError(f"Unknown expert: {expert}")
        return projection(hidden[:, -self.action_horizon :])

    def _decode_action_velocity(self, hidden: at.Array, *, expert: str) -> _model.Actions:
        return self._decode_base_action_velocity(hidden, expert=expert)

    def _action_losses(self, prediction: _model.Actions, target: _model.Actions) -> tuple[at.Array, at.Array, at.Array]:
        arm_loss = jnp.mean(
            jnp.square(prediction[..., : self.arm_action_dim] - target[..., : self.arm_action_dim]),
            axis=(-2, -1),
        )
        hand_slice = slice(self.hand_action_start, self.hand_action_start + self.hand_action_dim)
        hand_loss = jnp.mean(
            jnp.square(prediction[..., hand_slice] - target[..., hand_slice]),
            axis=(-2, -1),
        )
        physical_prediction = jnp.concatenate(
            [prediction[..., : self.arm_action_dim], prediction[..., hand_slice]], axis=-1
        )
        physical_target = jnp.concatenate([target[..., : self.arm_action_dim], target[..., hand_slice]], axis=-1)
        total_loss = jnp.mean(jnp.square(physical_prediction - physical_target), axis=(-2, -1))
        return total_loss, arm_loss, hand_loss

    def _action_loss_with_offset_mask(
        self,
        prediction: _model.Actions,
        target: _model.Actions,
        offset: at.Array,
    ) -> at.Array:
        hand_slice = slice(self.hand_action_start, self.hand_action_start + self.hand_action_dim)
        physical_prediction = jnp.concatenate(
            [prediction[..., : self.arm_action_dim], prediction[..., hand_slice]], axis=-1
        )
        physical_target = jnp.concatenate([target[..., : self.arm_action_dim], target[..., hand_slice]], axis=-1)
        mask = (
            jnp.arange(self.action_horizon, dtype=jnp.int32)[None, :, None] >= jnp.asarray(offset, dtype=jnp.int32)
        ).astype(physical_prediction.dtype)
        denom = jnp.maximum(jnp.sum(mask), 1.0) * float(self.arm_action_dim + self.hand_action_dim)
        return jnp.sum(jnp.square((physical_prediction - physical_target) * mask), axis=(-2, -1)) / denom

    def _history_effort_for_offset(
        self,
        history_effort: at.Array,
        future_effort: at.Array,
        offset: at.Array,
    ) -> at.Array:
        effort = jnp.concatenate([history_effort, future_effort], axis=1)
        return jax.lax.dynamic_slice_in_dim(
            effort,
            jnp.asarray(offset, dtype=jnp.int32),
            self.force_input_frames,
            axis=1,
        )

    def _cached_async_token_mask(self, batch_size: int, offset: at.Array) -> at.Array:
        segment_ids = jnp.repeat(
            jnp.arange(self.future_tactile_segments, dtype=jnp.int32),
            self.tactile_tokens_per_step,
        )
        segment_start = segment_ids * self.future_steps_per_segment
        token_mask = segment_start >= jnp.asarray(offset, dtype=jnp.int32)
        return jnp.broadcast_to(token_mask[None, :], (batch_size, token_mask.shape[0]))

    def _cached_async_future_query_override(
        self,
        base_future_hidden: at.Array,
        offset: at.Array,
        dtype: jnp.dtype,
    ) -> at.Array:
        query = self._student_query_token(base_future_hidden.shape[0], dtype)
        prefix_segments = jnp.asarray(offset, dtype=jnp.int32) // int(self.future_steps_per_segment)
        token_ids = jnp.arange(self.future_force_token_count, dtype=jnp.int32)
        prefix_token_count = prefix_segments * int(self.tactile_tokens_per_step)
        prefix_mask = (token_ids < prefix_token_count)[None, :, None]
        prefix = jax.lax.stop_gradient(base_future_hidden).astype(dtype)
        return jnp.where(prefix_mask, prefix, query)

    def _prefix_kv_cache(
        self,
        prefix_tokens: at.Array,
        prefix_mask: at.Array,
        prefix_ar_mask: at.Array,
    ) -> tuple[object, at.Array]:
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        prefix_positions = jnp.cumsum(prefix_mask, axis=1) - 1
        _, kv_cache = self.PaliGemma.llm(
            self._llm_streams(prefix_tokens, None, None),
            mask=prefix_attn_mask,
            positions=prefix_positions,
            adarms_cond=self._llm_adarms(None, None),
        )
        return kv_cache, prefix_positions

    def _student_suffix_with_prefix_cache(
        self,
        *,
        observation: _model.Observation,
        history_effort: at.Array,
        prefix_mask: at.Array,
        prefix_kv_cache: object,
        noisy_actions: _model.Actions,
        timestep: at.Array,
    ) -> tuple[at.Array, at.Array, at.Array, at.Array | None]:
        student_tokens, student_mask, student_ar_mask, student_adarms = self.embed_student_suffix(
            observation,
            history_effort,
            noisy_actions,
            timestep,
        )
        student_attn_mask = make_attn_mask(student_mask, student_ar_mask)
        prefix_to_student = einops.repeat(prefix_mask, "b p -> b s p", s=student_tokens.shape[1])
        prefix_to_student = jnp.logical_and(prefix_to_student, student_mask[:, :, None])
        full_attn_mask = jnp.concatenate([prefix_to_student, student_attn_mask], axis=-1)
        positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(student_mask, axis=-1) - 1
        outputs, kv_cache = self.PaliGemma.llm(
            self._llm_streams(None, student_tokens, None),
            mask=full_attn_mask,
            positions=positions,
            kv_cache=prefix_kv_cache,
            adarms_cond=self._llm_adarms(student_adarms, None),
        )
        _, student_out, _ = outputs[:3]
        return student_out, kv_cache, student_mask, student_adarms

    def _student_suffix_with_prefix_cache_multilayer(
        self,
        *,
        observation: _model.Observation,
        history_effort: at.Array,
        prefix_mask: at.Array,
        prefix_kv_cache: object,
        noisy_actions: _model.Actions,
        timestep: at.Array,
        future_force_query_override: at.Array | None = None,
        async_offset: at.Array | None = None,
    ) -> tuple[at.Array, tuple[at.Array, ...]]:
        student_tokens, student_mask, student_ar_mask, student_adarms = self.embed_student_suffix(
            observation,
            history_effort,
            noisy_actions,
            timestep,
            future_force_query_override=future_force_query_override,
            async_offset=async_offset,
        )
        student_attn_mask = make_attn_mask(student_mask, student_ar_mask)
        prefix_to_student = einops.repeat(prefix_mask, "b p -> b s p", s=student_tokens.shape[1])
        prefix_to_student = jnp.logical_and(prefix_to_student, student_mask[:, :, None])
        full_attn_mask = jnp.concatenate([prefix_to_student, student_attn_mask], axis=-1)
        positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(student_mask, axis=-1) - 1
        (outputs, selected_layers), _ = self.PaliGemma.llm(
            self._llm_streams(None, student_tokens, None),
            mask=full_attn_mask,
            positions=positions,
            kv_cache=prefix_kv_cache,
            adarms_cond=self._llm_adarms(student_adarms, None),
            return_layer_indices=self.distill_layer_indices,
        )
        return outputs[1], tuple(layer[1] for layer in selected_layers)

    def _build_suffix_ar_mask(self, action_len: int) -> at.Bool[at.Array, " s"]:
        observation_count = 1 + self.history_force_token_count
        observation_mask = [True] + [False] * (observation_count - 1)
        future_mask = [True] + [False] * (self.future_force_token_count - 1)
        action_mask = [True] + [False] * (action_len - 1)
        return jnp.array(observation_mask + future_mask + action_mask)

    @at.typecheck
    def embed_student_suffix(
        self,
        obs: _model.Observation,
        history_effort: at.Array,
        noisy_actions: _model.Actions,
        timestep: at.Float[at.Array, " b"],
        *,
        future_force_query_override: at.Array | None = None,
        async_offset: at.Array | None = None,
    ) -> tuple[
        at.Float[at.Array, "b s emb"],
        at.Bool[at.Array, "b s"],
        at.Bool[at.Array, " s"],
        at.Float[at.Array, "b emb"] | None,
    ]:
        history_token = self._project_history_force_student(history_effort)
        future_force_query = self._student_query_token(obs.state.shape[0], history_token.dtype)
        if future_force_query_override is not None:
            future_force_query = jnp.asarray(future_force_query_override, dtype=history_token.dtype)
        if async_offset is not None:
            offset_embedding = jnp.asarray(self.cached_async_offset_embedding.value, dtype=history_token.dtype)[
                jnp.asarray(async_offset, dtype=jnp.int32)
            ]
            history_token = history_token + offset_embedding[None, None, :]
            future_force_query = future_force_query + offset_embedding[None, None, :]
        state_token = self.state_proj_student(obs.state)[:, None, :]
        action_tokens, adarms_cond = self._embed_action_tokens(noisy_actions, timestep, expert="student")
        suffix_parts = [state_token, history_token, future_force_query, action_tokens]
        tokens = jnp.concatenate(suffix_parts, axis=1)
        input_mask = jnp.ones(tokens.shape[:2], dtype=jnp.bool_)
        ar_mask = self._build_suffix_ar_mask(noisy_actions.shape[1])
        return tokens, input_mask, ar_mask, adarms_cond

    @at.typecheck
    def embed_teacher_suffix(
        self,
        obs: _model.Observation,
        history_effort: at.Array,
        future_effort: at.Array,
        noisy_actions: _model.Actions,
        timestep: at.Float[at.Array, " b"],
    ) -> tuple[
        at.Float[at.Array, "b s emb"],
        at.Bool[at.Array, "b s"],
        at.Bool[at.Array, " s"],
        at.Float[at.Array, "b emb"] | None,
    ]:
        history_token = self._project_history_force_teacher(history_effort)
        future_force_token = self._project_future_force_teacher(future_effort)
        state_token = self.state_proj_teacher(obs.state)[:, None, :]
        action_tokens, adarms_cond = self._embed_action_tokens(noisy_actions, timestep, expert="teacher")
        suffix_parts = [state_token, history_token, future_force_token, action_tokens]
        tokens = jnp.concatenate(suffix_parts, axis=1)
        input_mask = jnp.ones(tokens.shape[:2], dtype=jnp.bool_)
        ar_mask = self._build_suffix_ar_mask(noisy_actions.shape[1])
        return tokens, input_mask, ar_mask, adarms_cond

    def _forward_train_joint_multilayer(
        self,
        *,
        prefix_tokens: at.Float[at.Array, "b p d"],
        prefix_mask: at.Bool[at.Array, "b p"],
        prefix_ar_mask: at.Bool[at.Array, " p"],
        student_suffix_tokens: at.Float[at.Array, "b a d"],
        student_suffix_mask: at.Bool[at.Array, "b a"],
        student_suffix_ar_mask: at.Bool[at.Array, " a"],
        student_adarms: at.Float[at.Array, "b d"] | None,
        teacher_suffix_tokens: at.Float[at.Array, "b f d"],
        teacher_suffix_mask: at.Bool[at.Array, "b f"],
        teacher_suffix_ar_mask: at.Bool[at.Array, " f"],
        teacher_adarms: at.Float[at.Array, "b d"] | None,
    ) -> tuple[
        at.Float[at.Array, "b a d"],
        at.Float[at.Array, "b f d"],
        tuple[at.Float[at.Array, "b a d"], ...],
        tuple[at.Float[at.Array, "b f d"], ...],
    ]:
        bsz = prefix_mask.shape[0]
        p_len = prefix_mask.shape[1]
        s_len = student_suffix_mask.shape[1]
        t_len = teacher_suffix_mask.shape[1]

        prefix_attn = make_attn_mask(prefix_mask, prefix_ar_mask)
        student_attn = make_attn_mask(student_suffix_mask, student_suffix_ar_mask)
        teacher_attn = make_attn_mask(teacher_suffix_mask, teacher_suffix_ar_mask)

        student_to_prefix = einops.repeat(prefix_mask, "b p -> b s p", s=s_len)
        student_to_prefix = jnp.logical_and(student_to_prefix, student_suffix_mask[:, :, None])
        teacher_to_prefix = einops.repeat(prefix_mask, "b p -> b t p", t=t_len)
        teacher_to_prefix = jnp.logical_and(teacher_to_prefix, teacher_suffix_mask[:, :, None])

        prefix_row = jnp.concatenate(
            [
                prefix_attn,
                jnp.zeros((bsz, p_len, s_len), dtype=jnp.bool_),
                jnp.zeros((bsz, p_len, t_len), dtype=jnp.bool_),
            ],
            axis=-1,
        )
        student_row = jnp.concatenate(
            [
                student_to_prefix,
                student_attn,
                jnp.zeros((bsz, s_len, t_len), dtype=jnp.bool_),
            ],
            axis=-1,
        )
        teacher_row = jnp.concatenate(
            [
                teacher_to_prefix,
                jnp.zeros((bsz, t_len, s_len), dtype=jnp.bool_),
                teacher_attn,
            ],
            axis=-1,
        )
        full_attn = jnp.concatenate([prefix_row, student_row, teacher_row], axis=1)

        prefix_positions = jnp.cumsum(prefix_mask, axis=1) - 1
        prefix_len = jnp.sum(prefix_mask, axis=-1)[:, None]
        student_positions = prefix_len + jnp.cumsum(student_suffix_mask, axis=-1) - 1
        teacher_positions = prefix_len + jnp.cumsum(teacher_suffix_mask, axis=-1) - 1
        positions = jnp.concatenate([prefix_positions, student_positions, teacher_positions], axis=1)

        (outputs, selected_layers), _ = self.PaliGemma.llm(
            self._llm_streams(prefix_tokens, student_suffix_tokens, teacher_suffix_tokens),
            mask=full_attn,
            positions=positions,
            adarms_cond=self._llm_adarms(student_adarms, teacher_adarms),
            return_layer_indices=self.distill_layer_indices,
        )
        student_out = outputs[1]
        teacher_out = outputs[2]
        student_layer_hiddens = tuple(layer[1] for layer in selected_layers)
        teacher_layer_hiddens = tuple(layer[2] for layer in selected_layers)
        return student_out, teacher_out, student_layer_hiddens, teacher_layer_hiddens

    def _forward_student_multilayer(
        self,
        *,
        prefix_tokens: at.Float[at.Array, "b p d"],
        prefix_mask: at.Bool[at.Array, "b p"],
        prefix_ar_mask: at.Bool[at.Array, " p"],
        student_suffix_tokens: at.Float[at.Array, "b s d"],
        student_suffix_mask: at.Bool[at.Array, "b s"],
        student_suffix_ar_mask: at.Bool[at.Array, " s"],
        student_adarms: at.Float[at.Array, "b d"] | None,
    ) -> tuple[at.Float[at.Array, "b s d"], tuple[at.Float[at.Array, "b s d"], ...]]:
        bsz = prefix_mask.shape[0]
        p_len = prefix_mask.shape[1]
        s_len = student_suffix_mask.shape[1]

        prefix_attn = make_attn_mask(prefix_mask, prefix_ar_mask)
        student_attn = make_attn_mask(student_suffix_mask, student_suffix_ar_mask)
        student_to_prefix = einops.repeat(prefix_mask, "b p -> b s p", s=s_len)
        student_to_prefix = jnp.logical_and(student_to_prefix, student_suffix_mask[:, :, None])

        prefix_row = jnp.concatenate(
            [
                prefix_attn,
                jnp.zeros((bsz, p_len, s_len), dtype=jnp.bool_),
            ],
            axis=-1,
        )
        student_row = jnp.concatenate([student_to_prefix, student_attn], axis=-1)
        full_attn = jnp.concatenate([prefix_row, student_row], axis=1)

        prefix_positions = jnp.cumsum(prefix_mask, axis=1) - 1
        prefix_len = jnp.sum(prefix_mask, axis=-1)[:, None]
        student_positions = prefix_len + jnp.cumsum(student_suffix_mask, axis=-1) - 1
        positions = jnp.concatenate([prefix_positions, student_positions], axis=1)

        (outputs, selected_layers), _ = self.PaliGemma.llm(
            self._llm_streams(prefix_tokens, student_suffix_tokens, None),
            mask=full_attn,
            positions=positions,
            adarms_cond=self._llm_adarms(student_adarms, None),
            return_layer_indices=self.distill_layer_indices,
        )
        student_out = outputs[1]
        student_layer_hiddens = tuple(layer[1] for layer in selected_layers)
        return student_out, student_layer_hiddens

    def compute_loss_with_stats(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        actions: _model.Actions,
        *,
        train: bool = False,
    ) -> tuple[at.Float[at.Array, "*b"], dict[str, at.Array]]:
        (
            preprocess_rng,
            noise_rng,
            time_rng,
            cached_async_offset_rng,
        ) = jax.random.split(rng, 4)
        observation = _model.preprocess_observation(preprocess_rng, observation, train=train)
        history_effort, future_effort = self._split_effort(observation, require_future=True, dtype=actions.dtype)
        if future_effort is None:
            raise ValueError("Pi0LatentFlow teacher training requires future effort.")

        batch_shape = actions.shape[:-2]
        noise = jax.random.normal(noise_rng, actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
        time_expanded = time[..., None, None]
        x_t_action = time_expanded * noise + (1 - time_expanded) * actions
        u_t_action = noise - actions

        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        (
            student_tokens,
            student_mask,
            student_ar_mask,
            student_adarms,
        ) = self.embed_student_suffix(
            observation,
            history_effort,
            x_t_action,
            time,
        )
        teacher_tokens, teacher_mask, teacher_ar_mask, teacher_adarms = self.embed_teacher_suffix(
            observation, history_effort, future_effort, x_t_action, time
        )
        student_out, teacher_out, student_layer_hiddens, teacher_layer_hiddens = self._forward_train_joint_multilayer(
            prefix_tokens=prefix_tokens,
            prefix_mask=prefix_mask,
            prefix_ar_mask=prefix_ar_mask,
            student_suffix_tokens=student_tokens,
            student_suffix_mask=student_mask,
            student_suffix_ar_mask=student_ar_mask,
            student_adarms=student_adarms,
            teacher_suffix_tokens=teacher_tokens,
            teacher_suffix_mask=teacher_mask,
            teacher_suffix_ar_mask=teacher_ar_mask,
            teacher_adarms=teacher_adarms,
        )
        student_v = self._decode_base_action_velocity(student_out, expert="student")
        student_action_loss = jnp.mean(jnp.square(student_v - u_t_action), axis=(-2, -1))
        _, student_arm_loss, student_hand_loss = self._action_losses(student_v, u_t_action)
        teacher_v = self._decode_action_velocity(teacher_out, expert="teacher")
        teacher_action_loss = jnp.mean(jnp.square(teacher_v - u_t_action), axis=(-2, -1))
        _, teacher_arm_loss, teacher_hand_loss = self._action_losses(teacher_v, u_t_action)
        force_losses = []
        future_force_slice = self._suffix_slices(self.action_horizon)["future_force"]

        cached_offsets = jnp.asarray(self.cached_vlm_async_offsets, dtype=jnp.int32)
        cached_async_offset = cached_offsets[
            jax.random.randint(cached_async_offset_rng, (), minval=0, maxval=cached_offsets.shape[0])
        ]
        cached_history_effort = self._history_effort_for_offset(
            history_effort,
            future_effort,
            cached_async_offset,
        )
        cached_future_override = self._cached_async_future_query_override(
            student_layer_hiddens[-1][:, future_force_slice, :],
            cached_async_offset,
            x_t_action.dtype,
        )
        (
            cached_student_tokens,
            cached_student_mask,
            cached_student_ar_mask,
            cached_student_adarms,
        ) = self.embed_student_suffix(
            observation,
            cached_history_effort,
            x_t_action,
            time,
            future_force_query_override=cached_future_override,
            async_offset=cached_async_offset,
        )
        cached_student_out, cached_student_layer_hiddens = self._forward_student_multilayer(
            prefix_tokens=prefix_tokens,
            prefix_mask=prefix_mask,
            prefix_ar_mask=prefix_ar_mask,
            student_suffix_tokens=cached_student_tokens,
            student_suffix_mask=cached_student_mask,
            student_suffix_ar_mask=cached_student_ar_mask,
            student_adarms=cached_student_adarms,
        )
        cached_student_v = self._decode_action_velocity(cached_student_out, expert="student")
        cached_async_action_loss = self._action_loss_with_offset_mask(
            cached_student_v,
            u_t_action,
            cached_async_offset,
        )
        cached_token_mask = self._cached_async_token_mask(actions.shape[0], cached_async_offset)
        cached_force_losses = []
        for cached_student_hidden, teacher_hidden in zip(
            cached_student_layer_hiddens, teacher_layer_hiddens, strict=True
        ):
            cached_student_force_hidden = self._project_prompt_distill(cached_student_hidden[:, future_force_slice, :])
            teacher_force_hidden = jax.lax.stop_gradient(teacher_hidden[:, future_force_slice, :])
            cached_force_losses.append(
                self._cosine_distance_masked(
                    cached_student_force_hidden,
                    teacher_force_hidden,
                    cached_token_mask,
                )
            )
        cached_async_future_align_loss = jnp.mean(jnp.stack(cached_force_losses, axis=0), axis=0)
        prefix_segments = jnp.asarray(cached_async_offset, dtype=jnp.float32) / float(self.future_steps_per_segment)
        for student_hidden, teacher_hidden in zip(student_layer_hiddens, teacher_layer_hiddens, strict=True):
            student_force_hidden = self._project_prompt_distill(student_hidden[:, future_force_slice, :])
            teacher_force_hidden = jax.lax.stop_gradient(teacher_hidden[:, future_force_slice, :])
            force_losses.append(self._cosine_distance(student_force_hidden, teacher_force_hidden))
        raw_future_force_align_loss = jnp.mean(jnp.stack(force_losses, axis=0), axis=0)
        future_force_align_loss = raw_future_force_align_loss

        total_loss = (
            self.student_action_loss_weight * student_action_loss
            + self.teacher_action_loss_weight * teacher_action_loss
            + self.future_force_align_loss_weight * future_force_align_loss
            + self.cached_vlm_async_loss_weight * cached_async_action_loss
            + self.cached_vlm_async_future_align_loss_weight * cached_async_future_align_loss
        )
        stats = {
            "loss/student_action": student_action_loss,
            "loss/teacher_action": teacher_action_loss,
            "loss/student_action_arm": student_arm_loss,
            "loss/student_action_hand": student_hand_loss,
            "loss/teacher_action_arm": teacher_arm_loss,
            "loss/teacher_action_hand": teacher_hand_loss,
            "loss/distill_future_force": future_force_align_loss,
            "loss/distill_future_force_mean": jnp.mean(raw_future_force_align_loss),
            "loss/cached_async_action": cached_async_action_loss,
            "loss/cached_async_future_align": cached_async_future_align_loss,
            "cached_async/offset": jnp.broadcast_to(
                jnp.asarray(cached_async_offset, dtype=jnp.float32), student_action_loss.shape
            ),
            "cached_async/prefix_segments": jnp.broadcast_to(
                jnp.asarray(prefix_segments, dtype=jnp.float32), student_action_loss.shape
            ),
            "loss/total": total_loss,
        }
        return total_loss, stats

    def compute_loss(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        actions: _model.Actions,
        *,
        train: bool = False,
    ) -> at.Float[at.Array, "*b ah"]:
        loss, _ = self.compute_loss_with_stats(rng, observation, actions, train=train)
        return loss

    def sample_actions(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        num_steps: int | at.Int[at.Array, ""] = 10,
        noise: at.Float[at.Array, "b ah ad"] | None = None,
    ) -> _model.Actions:
        observation = _model.preprocess_observation(None, observation, train=False)
        history_effort, _ = self._split_effort(observation, require_future=False, dtype=jnp.float32)

        dt = -1.0 / num_steps
        batch_size = observation.state.shape[0]
        if noise is None:
            noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))

        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
        prefix_positions = jnp.cumsum(prefix_mask, axis=1) - 1
        _, kv_cache = self.PaliGemma.llm(
            self._llm_streams(prefix_tokens, None, None),
            mask=prefix_attn_mask,
            positions=prefix_positions,
            adarms_cond=self._llm_adarms(None, None),
        )

        def step(carry):
            x_t, time = carry
            student_tokens, student_mask, student_ar_mask, student_adarms = self.embed_student_suffix(
                observation,
                history_effort,
                x_t,
                jnp.broadcast_to(time, batch_size),
            )
            student_attn_mask = make_attn_mask(student_mask, student_ar_mask)
            prefix_to_student = einops.repeat(prefix_mask, "b p -> b s p", s=student_tokens.shape[1])
            full_attn_mask = jnp.concatenate([prefix_to_student, student_attn_mask], axis=-1)
            positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(student_mask, axis=-1) - 1

            outputs, _ = self.PaliGemma.llm(
                self._llm_streams(None, student_tokens, None),
                mask=full_attn_mask,
                positions=positions,
                kv_cache=kv_cache,
                adarms_cond=self._llm_adarms(student_adarms, None),
            )
            student_out = outputs[1]
            v_t = self._decode_action_velocity(student_out, expert="student")
            return x_t + dt * v_t, time + dt

        def cond(carry):
            _, time = carry
            return time >= -dt / 2

        x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
        return x_0

    def _cached_vlm_async_denoise_with_prefix_cache(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        history_effort: at.Array,
        prefix_mask: at.Array,
        prefix_kv_cache: object,
        async_chunk_offset: at.Int[at.Array, ""] | int,
        prefix_future_hidden: at.Array | None,
        noise: at.Float[at.Array, "b ah ad"] | None = None,
        num_steps: int | at.Int[at.Array, ""] = 10,
    ) -> tuple[_model.Actions, at.Array]:
        batch_size = observation.state.shape[0]
        action_noise_rng, _ = jax.random.split(rng)
        if noise is None:
            noise = jax.random.normal(action_noise_rng, (batch_size, self.action_horizon, self.action_dim))

        dt = -1.0 / num_steps
        offset = jnp.asarray(async_chunk_offset, dtype=jnp.int32)
        suffix_slices = self._suffix_slices(self.action_horizon)
        future_force_slice = suffix_slices["future_force"]
        initial_future_hidden = jnp.zeros(
            (batch_size, self.future_force_token_count, self.student_width),
            dtype=noise.dtype,
        )

        def step(carry):
            x_t, time, final_future_hidden = carry
            timestep = jnp.broadcast_to(time, (batch_size,))
            future_query_override = (
                self._cached_async_future_query_override(
                    prefix_future_hidden,
                    offset,
                    x_t.dtype,
                )
                if prefix_future_hidden is not None
                else None
            )
            async_out, async_layer_hiddens = self._student_suffix_with_prefix_cache_multilayer(
                observation=observation,
                history_effort=history_effort,
                prefix_mask=prefix_mask,
                prefix_kv_cache=prefix_kv_cache,
                noisy_actions=x_t,
                timestep=timestep,
                future_force_query_override=future_query_override,
                async_offset=offset,
            )
            v_t = self._decode_action_velocity(async_out, expert="student")
            final_future_hidden = async_layer_hiddens[-1][:, future_force_slice, :].astype(final_future_hidden.dtype)
            return x_t + dt * v_t, time + dt, final_future_hidden

        def cond(carry):
            _, time, _ = carry
            return time >= -dt / 2

        x_0, _, final_future_hidden = jax.lax.while_loop(cond, step, (noise, 1.0, initial_future_hidden))
        return x_0, final_future_hidden

    def _preprocess_cached_vlm_async_observation(
        self,
        observation: _model.Observation,
    ) -> _model.Observation:
        return _model.preprocess_observation(None, observation, train=False)

    def sample_actions_cached_vlm_async_ae_slow(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        noise: at.Float[at.Array, "b ah ad"] | None = None,
        num_steps: int | at.Int[at.Array, ""] = 10,
    ) -> tuple[_model.Actions, object, at.Array, at.Array]:
        observation = self._preprocess_cached_vlm_async_observation(observation)
        history_effort, _ = self._split_effort(observation, require_future=False, dtype=jnp.float32)
        prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
        prefix_kv_cache, _ = self._prefix_kv_cache(prefix_tokens, prefix_mask, prefix_ar_mask)
        actions, final_future_hidden = self._cached_vlm_async_denoise_with_prefix_cache(
            rng,
            observation,
            history_effort=history_effort,
            prefix_mask=prefix_mask,
            prefix_kv_cache=prefix_kv_cache,
            async_chunk_offset=0,
            prefix_future_hidden=None,
            noise=noise,
            num_steps=num_steps,
        )
        return actions, prefix_kv_cache, prefix_mask, final_future_hidden

    def sample_actions_cached_vlm_async_ae_fast(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        prefix_kv_cache: object,
        prefix_mask: at.Array,
        prefix_future_hidden: at.Array,
        async_chunk_offset: at.Int[at.Array, ""] | int = 0,
        async_fresh_effort: at.Array | None = None,
        noise: at.Float[at.Array, "b ah ad"] | None = None,
        num_steps: int | at.Int[at.Array, ""] = 10,
    ) -> tuple[_model.Actions, at.Array]:
        observation = self._preprocess_cached_vlm_async_observation(observation)
        history_effort, _ = self._split_effort(observation, require_future=False, dtype=jnp.float32)
        fresh_history_effort = history_effort
        if async_fresh_effort is not None:
            fresh_history_effort = jnp.asarray(async_fresh_effort, dtype=jnp.float32)
            fresh_history_effort = self._pad_or_crop_effort(
                fresh_history_effort,
                self.force_input_frames,
                from_end=True,
            )
        if noise is None:
            action_noise_rng, _ = jax.random.split(rng)
            noise = jax.random.normal(
                action_noise_rng,
                (observation.state.shape[0], self.action_horizon, self.action_dim),
            )
        actions, final_future_hidden = self._cached_vlm_async_denoise_with_prefix_cache(
            rng,
            observation,
            history_effort=fresh_history_effort,
            prefix_mask=prefix_mask,
            prefix_kv_cache=prefix_kv_cache,
            async_chunk_offset=async_chunk_offset,
            prefix_future_hidden=prefix_future_hidden,
            noise=noise,
            num_steps=num_steps,
        )
        offset = jnp.asarray(async_chunk_offset, dtype=jnp.int32)
        step_mask = (jnp.arange(self.action_horizon, dtype=jnp.int32)[None, :, None] >= offset).astype(actions.dtype)
        actions = noise * (1.0 - step_mask) + actions * step_mask
        return actions, final_future_hidden

    def sample_actions_cached_vlm_async_ae(
        self,
        rng: at.KeyArrayLike,
        observation: _model.Observation,
        *,
        async_mode: str = "slow_and_fast",
        async_chunk_offset: at.Int[at.Array, ""] | int = 0,
        async_fresh_effort: at.Array | None = None,
        noise: at.Float[at.Array, "b ah ad"] | None = None,
        num_steps: int | at.Int[at.Array, ""] = 10,
    ) -> _model.Actions:
        if async_mode not in {"slow", "slow_and_fast"}:
            raise ValueError(
                "sample_actions_cached_vlm_async_ae no longer supports standalone fast requests. "
                "Use the policy server cache path."
            )
        actions, _, _, _ = self.sample_actions_cached_vlm_async_ae_slow(
            rng,
            observation,
            noise=noise,
            num_steps=num_steps,
        )
        return actions

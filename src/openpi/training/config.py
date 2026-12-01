"""See _CONFIGS for the list of available configs."""

import abc
from collections.abc import Sequence
import dataclasses
import difflib
import logging
import pathlib
from typing import Any, Protocol, TypeAlias

import etils.epath as epath
import flax.nnx as nnx
from typing_extensions import override
import tyro

import openpi.models.model as _model
import openpi.models.pi0_config as pi0_config
import openpi.models.tokenizer as _tokenizer
import openpi.policies.libero_policy as libero_policy
import openpi.policies.xhand_policy as xhand_policy
import openpi.shared.download as _download
import openpi.shared.nnx_utils as nnx_utils
import openpi.shared.normalize as _normalize
import openpi.training.optimizer as _optimizer
import openpi.training.weight_loaders as weight_loaders
import openpi.transforms as _transforms

ModelType: TypeAlias = _model.ModelType
# Work around a tyro issue with using nnx.filterlib.Filter directly.
Filter: TypeAlias = nnx.filterlib.Filter


@dataclasses.dataclass(frozen=True)
class AssetsConfig:
    """Determines the location of assets (e.g., norm stats) that will be used to set up the data pipeline.

    These assets will be replicated inside the checkpoint under the `assets/asset_id` directory.

    This can be used to load assets from a different checkpoint (e.g., base model checkpoint) or some other
    centralized location. For example, to load the norm stats for the Trossen robot from the base model checkpoint
    during fine-tuning, use:

    ```
    AssetsConfig(
        assets_dir="gs://openpi-assets/checkpoints/pi0_base/assets",
        asset_id="trossen",
    )
    ```
    """

    # Assets directory. If not provided, the config assets_dirs will be used. This is useful to load assets from
    # a different checkpoint (e.g., base model checkpoint) or some other centralized location.
    assets_dir: str | None = None

    # Asset id. If not provided, the repo id will be used. This allows users to reference assets that describe
    # different robot platforms.
    asset_id: str | None = None


@dataclasses.dataclass(frozen=True)
class DataConfig:
    # LeRobot repo id. If None, fake data will be created.
    repo_id: str | None = None
    # Directory within the assets directory containing the data assets.
    asset_id: str | None = None
    # Contains precomputed normalization stats. If None, normalization will not be performed.
    norm_stats: dict[str, _transforms.NormStats] | None = None
    # Used to adopt the inputs from a dataset specific format to a common format
    # which is expected by the data transforms.
    repack_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # Data transforms, typically include robot specific transformations. Will be applied
    # before the data is normalized. See `model.Observation` and `model.Actions` to learn about the
    # normalized data.
    data_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # Model specific transforms. Will be applied after the data is normalized.
    model_transforms: _transforms.Group = dataclasses.field(default_factory=_transforms.Group)
    # If true, will use quantile normalization. Otherwise, normal z-score normalization will be used.
    use_quantile_norm: bool = False

    # Names of keys that will be used by the data loader to generate the action sequence. The length of the
    # sequence is defined by the `action_horizon` field in the model config. This should be adjusted if your
    # LeRobot dataset is using different keys to represent the action.
    action_sequence_keys: Sequence[str] = ("actions",)
    effort_history: Sequence[int] = (0,)
    state_delta_timestamps: Sequence[int] = ()

    # If true, will use the LeRobot dataset task to define the prompt.
    prompt_from_task: bool = False
    # If true, training data is loaded directly from parquet state/action columns
    # without invoking LeRobot video decoding. Intended for tactile-only pretraining.
    state_action_only: bool = False


class GroupFactory(Protocol):
    def __call__(self, model_config: _model.BaseModelConfig) -> _transforms.Group:
        """Create a group."""


@dataclasses.dataclass(frozen=True)
class ModelTransformFactory(GroupFactory):
    """Creates model transforms for standard pi0 models."""

    # If provided, will determine the default prompt that be used by the model.
    default_prompt: str | None = None

    def __call__(self, model_config: _model.BaseModelConfig) -> _transforms.Group:
        match model_config.model_type:
            case _model.ModelType.PI0:
                return _transforms.Group(
                    inputs=[
                        _transforms.InjectDefaultPrompt(self.default_prompt),
                        _transforms.ResizeImages(224, 224),
                        _transforms.TokenizePrompt(
                            _tokenizer.PaligemmaTokenizer(model_config.max_token_len),
                        ),
                        _transforms.PadStatesAndActions(
                            model_config.action_dim,
                            getattr(model_config, "state_dim", None),
                        ),
                    ],
                )
            case _model.ModelType.PI05:
                assert isinstance(model_config, pi0_config.Pi0Config)
                return _transforms.Group(
                    inputs=[
                        _transforms.InjectDefaultPrompt(self.default_prompt),
                        _transforms.ResizeImages(224, 224),
                        _transforms.TokenizePrompt(
                            _tokenizer.PaligemmaTokenizer(model_config.max_token_len),
                            discrete_state_input=model_config.discrete_state_input,
                        ),
                        _transforms.PadStatesAndActions(
                            model_config.action_dim,
                            getattr(model_config, "state_dim", None),
                        ),
                    ],
                )
            case _model.ModelType.PI0_FAST:
                tokenizer_cls = (
                    _tokenizer.FASTTokenizer
                    if model_config.fast_model_tokenizer is None
                    else model_config.fast_model_tokenizer
                )
                tokenizer_kwargs = (
                    {} if model_config.fast_model_tokenizer_kwargs is None else model_config.fast_model_tokenizer_kwargs
                )
                return _transforms.Group(
                    inputs=[
                        _transforms.InjectDefaultPrompt(self.default_prompt),
                        _transforms.ResizeImages(224, 224),
                        _transforms.TokenizeFASTInputs(
                            tokenizer_cls(model_config.max_token_len, **tokenizer_kwargs),
                        ),
                    ],
                    outputs=[
                        _transforms.ExtractFASTActions(
                            tokenizer_cls(model_config.max_token_len, **tokenizer_kwargs),
                            action_horizon=model_config.action_horizon,
                            action_dim=model_config.action_dim,
                        )
                    ],
                )


@dataclasses.dataclass(frozen=True)
class DataConfigFactory(abc.ABC):
    # The LeRobot repo id.
    repo_id: str = tyro.MISSING
    # Determines how the assets will be loaded.
    assets: AssetsConfig = dataclasses.field(default_factory=AssetsConfig)
    # Base config that will be updated by the factory.
    base_config: tyro.conf.Suppress[DataConfig | None] = None

    @abc.abstractmethod
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        """Create a data config."""

    def create_base_config(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        repo_id = self.repo_id if self.repo_id is not tyro.MISSING else None
        asset_id = self.assets.asset_id or repo_id
        return dataclasses.replace(
            self.base_config or DataConfig(),
            repo_id=repo_id,
            asset_id=asset_id,
            norm_stats=self._load_norm_stats(epath.Path(self.assets.assets_dir or assets_dirs), asset_id),
            use_quantile_norm=model_config.model_type != ModelType.PI0,
        )

    def _load_norm_stats(self, assets_dir: epath.Path, asset_id: str | None) -> dict[str, _transforms.NormStats] | None:
        if asset_id is None:
            return None
        try:
            data_assets_dir = str(assets_dir / asset_id)
            norm_stats = _normalize.load(_download.maybe_download(data_assets_dir))
            logging.info(f"Loaded norm stats from {data_assets_dir}")
            return norm_stats
        except FileNotFoundError:
            logging.info(f"Norm stats not found in {data_assets_dir}, skipping.")
        return None


@dataclasses.dataclass(frozen=True)
class FakeDataConfig(DataConfigFactory):
    repo_id: str = "fake"

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        return DataConfig(repo_id=self.repo_id)


@dataclasses.dataclass(frozen=True)
class LeRobotLiberoDataConfig(DataConfigFactory):
    """
    This config is used to configure transforms that are applied at various parts of the data pipeline.
    For your own dataset, you can copy this class and modify the transforms to match your dataset based on the
    comments below.
    """

    extra_delta_transform: bool = False

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        # The repack transform is *only* applied to the data coming from the dataset,
        # and *not* during inference. We can use it to make inputs from the dataset look
        # as close as possible to those coming from the inference environment (e.g. match the keys).
        # Below, we match the keys in the dataset (which we defined in the data conversion script) to
        # the keys we use in our inference pipeline (defined in the inference script for libero).
        # For your own dataset, first figure out what keys your environment passes to the policy server
        # and then modify the mappings below so your dataset's keys get matched to those target keys.
        # The repack transform simply remaps key names here.
        repack_transform = _transforms.Group(
            inputs=[
                _transforms.RepackTransform(
                    {
                        "observation/image": "image",
                        "observation/wrist_image": "wrist_image",
                        "observation/state": "state",
                        "actions": "actions",
                        "prompt": "prompt",
                    }
                )
            ]
        )

        # The data transforms are applied to the data coming from the dataset *and* during inference.
        # Below, we define the transforms for data going into the model (``inputs``) and the transforms
        # for data coming out of the model (``outputs``) (the latter is only used during inference).
        # We defined these transforms in `libero_policy.py`. You can check the detailed comments there for
        # how to modify the transforms to match your dataset. Once you created your own transforms, you can
        # replace the transforms below with your own.
        data_transforms = _transforms.Group(
            inputs=[libero_policy.LiberoInputs(model_type=model_config.model_type)],
            outputs=[libero_policy.LiberoOutputs()],
        )

        # One additional data transform: pi0 models are trained on delta actions (relative to the first
        # state in each action chunk). IF your data has ``absolute`` actions (e.g. target joint angles)
        # you can uncomment the following line to convert the actions to delta actions. The only exception
        # is for the gripper actions which are always absolute.
        # In the example below, we would apply the delta conversion to the first 6 actions (joints) and
        # leave the 7th action (gripper) unchanged, i.e. absolute.
        # In Libero, the raw actions in the dataset are already delta actions, so we *do not* need to
        # apply a separate delta conversion (that's why it's commented out). Choose whether to apply this
        # transform based on whether your dataset uses ``absolute`` or ``delta`` actions out of the box.

        # LIBERO already represents actions as deltas, but we have some old Pi0 checkpoints that are trained with this
        # extra delta transform.
        if self.extra_delta_transform:
            delta_action_mask = _transforms.make_bool_mask(6, -1)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        # Model transforms include things like tokenizing the prompt and action targets
        # You do not need to change anything here for your own dataset.
        model_transforms = ModelTransformFactory()(model_config)

        # We return all data transforms for training and inference. No need to change anything here.
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            repack_transforms=repack_transform,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
        )


@dataclasses.dataclass(frozen=True)
class LeRobotXHandTactileFlowDataConfig(DataConfigFactory):
    """Data config for the raw XHand tactile main experiment."""

    use_delta_joint_actions: bool = False
    delta_action_mask_size: int = 6
    delta_action_mask_offset: int = -1

    default_prompt: str | None = None
    state_delta_timestamps: Sequence[int] = ()
    primary_image_key: str = "observation.images.cam_front"
    wrist_image_key: str = "observation.images.cam_right"
    extra_image_key: str | None = "observation.images.cam_left"
    action_dim: int = 18
    action_sequence_keys: Sequence[str] = ("action",)

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        history_frames = sum(1 for t in self.state_delta_timestamps if t <= 0) or 1
        data_transforms = _transforms.Group(
            inputs=[
                xhand_policy.XHandTactileFlowInputs(
                    tactile_history_frames=history_frames,
                    primary_image_key=self.primary_image_key,
                    wrist_image_key=self.wrist_image_key,
                    extra_image_key=self.extra_image_key,
                    state_dim=self.action_dim,
                )
            ],
            outputs=[xhand_policy.XHandTactileFlowOutputs(action_dim=self.action_dim)],
        )

        if self.use_delta_joint_actions:
            delta_action_mask = _transforms.make_bool_mask(self.delta_action_mask_size, self.delta_action_mask_offset)
            data_transforms = data_transforms.push(
                inputs=[_transforms.DeltaActions(delta_action_mask)],
                outputs=[_transforms.AbsoluteActions(delta_action_mask)],
            )

        if self.default_prompt and isinstance(self.repo_id, list):
            raise ValueError("Using default prompt when using multiple dataset is incorrect.")

        model_transforms = ModelTransformFactory(default_prompt=self.default_prompt)(model_config)

        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=self.action_sequence_keys,
            state_delta_timestamps=self.state_delta_timestamps,
            prompt_from_task=(self.default_prompt is None),
        )


@dataclasses.dataclass(frozen=True)
class LeRobotXHandPatchTactilePretrainDataConfig(DataConfigFactory):
    """Data config for patch tactile encoder pretraining without RGB decoding."""

    state_delta_timestamps: Sequence[int] = ()
    action_dim: int = 18
    action_sequence_keys: Sequence[str] = ("action",)

    @override
    def create(self, assets_dirs: pathlib.Path, model_config: _model.BaseModelConfig) -> DataConfig:
        history_frames = sum(1 for t in self.state_delta_timestamps if t <= 0) or 1
        data_transforms = _transforms.Group(
            inputs=[
                xhand_policy.XHandPatchTactilePretrainInputs(
                    tactile_history_frames=history_frames,
                    state_dim=self.action_dim,
                )
            ],
            outputs=[xhand_policy.XHandTactileFlowOutputs(action_dim=self.action_dim)],
        )
        model_transforms = _transforms.Group(
            inputs=[_transforms.PadStatesAndActions(model_config.action_dim)],
        )
        return dataclasses.replace(
            self.create_base_config(assets_dirs, model_config),
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=self.action_sequence_keys,
            state_delta_timestamps=self.state_delta_timestamps,
            prompt_from_task=False,
            state_action_only=True,
        )


@dataclasses.dataclass(frozen=True)
class TrainConfig:
    # Name of the config. Must be unique. Will be used to reference this config.
    name: tyro.conf.Suppress[str]
    # Project name.
    project_name: str = "openpi"
    # Experiment name. Will be used to name the metadata and checkpoint directories.
    exp_name: str = tyro.MISSING

    # Defines the model config. Some attributes (action_dim, action_horizon, and max_token_len) are shared by all models
    # -- see BaseModelConfig. Specific model implementations (e.g., Pi0Config) inherit from BaseModelConfig and may
    # define additional attributes.
    model: _model.BaseModelConfig = dataclasses.field(default_factory=pi0_config.Pi0Config)

    # A weight loader can optionally load (possibly partial) weights from disk after the model is initialized.
    weight_loader: weight_loaders.WeightLoader = dataclasses.field(default_factory=weight_loaders.NoOpWeightLoader)

    lr_schedule: _optimizer.LRScheduleConfig = dataclasses.field(default_factory=_optimizer.CosineDecaySchedule)
    optimizer: _optimizer.OptimizerConfig = dataclasses.field(default_factory=_optimizer.AdamW)
    ema_decay: float | None = 0.99

    # Specifies which weights should be frozen.
    freeze_filter: tyro.conf.Suppress[Filter] = dataclasses.field(default_factory=nnx.Nothing)

    # Determines the data to be trained on.
    data: DataConfigFactory = dataclasses.field(default_factory=FakeDataConfig)
    # Base directory for config assets (e.g., norm stats).
    assets_base_dir: str = "./assets"
    # Base directory for checkpoints.
    checkpoint_base_dir: str = "./checkpoints"

    # Random seed that will be used by random generators during training.
    seed: int = 42
    # Global batch size.
    batch_size: int = 32
    # Number of workers to use for the data loader. Increasing this number will speed up data loading but
    # will increase memory and CPU usage.
    num_workers: int = 2
    # Number of train steps (batches) to run.
    num_train_steps: int = 30_000

    # How often (in steps) to log training metrics.
    log_interval: int = 100
    # How often (in steps) to save checkpoints.
    save_interval: int = 1000
    # If set, any existing checkpoints matching step % keep_period == 0 will not be deleted.
    keep_period: int | None = 5000

    # Optional validation during training. Disabled when eval_interval <= 0.
    # Validation reuses the training data config unless eval_* overrides are
    # provided.
    eval_interval: int = 0
    eval_num_batches: int = 10
    eval_batch_size: int | None = None
    eval_num_workers: int | None = None
    eval_repo_id: str | None = None
    eval_asset_id: str | None = None
    eval_assets_dir: str | None = None
    eval_at_start: bool = False

    # If true, will overwrite the checkpoint directory if it already exists.
    overwrite: bool = False
    # If true, will resume training from the last checkpoint.
    resume: bool = False

    # If true, will enable wandb logging.
    wandb_enabled: bool = True

    # Used to pass metadata to the policy server.
    policy_metadata: dict[str, Any] | None = None

    # If the value is greater than 1, FSDP will be enabled and shard across number of specified devices; overall
    # device memory will be reduced but training could potentially be slower.
    # eg. if total device is 4 and fsdp devices is 2; then the model will shard to 2 devices and run
    # data parallel between 2 groups of devices.
    fsdp_devices: int = 1

    @property
    def assets_dirs(self) -> pathlib.Path:
        """Get the assets directory for this config."""
        return (pathlib.Path(self.assets_base_dir) / self.name).resolve()

    @property
    def checkpoint_dir(self) -> pathlib.Path:
        """Get the checkpoint directory for this config."""
        if not self.exp_name:
            raise ValueError("--exp_name must be set")
        return (pathlib.Path(self.checkpoint_base_dir) / self.name / self.exp_name).resolve()

    @property
    def trainable_filter(self) -> nnx.filterlib.Filter:
        """Get the filter for the trainable parameters."""
        return nnx.All(nnx.Param, nnx.Not(self.freeze_filter))

    def __post_init__(self) -> None:
        if self.resume and self.overwrite:
            raise ValueError("Cannot resume and overwrite at the same time.")
        data_effort_history = getattr(self.data, "effort_history", None)
        if not data_effort_history and hasattr(self.data, "base_config") and self.data.base_config is not None:
            data_effort_history = getattr(self.data.base_config, "effort_history", None)

        if data_effort_history and getattr(self.model, "effort_dim", None) is not None:
            object.__setattr__(
                self.model,
                "effort_dim_in",
                self.model.effort_dim,
            )


# Use `get_config` to resolve one of the intentionally small set of
# submission configs below.
_MAIN_ENCODER_PRETRAIN_STEPS = 20_000
_MAIN_POLICY_FREEZE_STEPS = 5_000
_MAIN_POLICY_TOTAL_STEPS = 80_000
_MAIN_POLICY_END_TO_END_STEPS = _MAIN_POLICY_TOTAL_STEPS - _MAIN_POLICY_FREEZE_STEPS


def _main_xhand_policy_config(name: str, *, freeze_encoder: bool) -> TrainConfig:
    """Confirmed AAAI main policy: pretrained patch encoder + f4/h16 async revision."""

    return TrainConfig(
        name=name,
        model=pi0_config.Pi0LatentFlowConfig(
            action_horizon=16,
            action_dim=32,
            paligemma_variant="gemma_2b",
            action_expert_variant="gemma_300m",
            effort_dim=1800,
            force_input_frames=10,
            tactile_num_fingers=5,
            tactile_points_per_finger=120,
            tactile_dim_per_finger=3,
            tactile_num_patches=5,
            tactile_history_offsets=tuple(range(-9, 1)),
            future_tactile_segments=4,
            future_steps_per_segment=4,
            tactile_tokenizer_dim=256,
            tactile_raw_contact_threshold=1.0,
            tactile_raw_contact_temperature=0.5,
            tactile_sample_hz=15.0,
            future_force_align_loss_weight=0.1,
            cached_vlm_async_offsets=(4, 8, 12),
            cached_vlm_async_loss_weight=1.0,
            cached_vlm_async_future_align_loss_weight=0.1,
        ),
        data=LeRobotXHandTactileFlowDataConfig(
            repo_id="grasp_pipette_and_press_button",
            state_delta_timestamps=tuple(list(range(-9, 1)) + list(range(1, 17))),
            primary_image_key="observation.images.cam_front",
            wrist_image_key="observation.images.cam_right",
            extra_image_key="observation.images.cam_left",
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.Pi0WithPatchTactileEncoderWeightLoader(
            pi0_params_path="checkpoints/pi0_base/params",
            encoder_params_path=None,
        ),
        freeze_filter=nnx_utils.PathRegex(".*force_tokenizer.*") if freeze_encoder else nnx.Nothing,
        # Both policy runs follow one 80k-step LR curve. Stage 2B starts at
        # global policy step 5k, so it does not repeat the 1k-step warmup.
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=1_000,
            peak_lr=2.5e-5,
            decay_steps=_MAIN_POLICY_TOTAL_STEPS,
            decay_lr=2.5e-6,
            step_offset=0 if freeze_encoder else _MAIN_POLICY_FREEZE_STEPS,
        ),
        # These are separate runs. The paper's 80k policy budget is split into
        # 5k frozen-encoder steps followed by 75k end-to-end steps.
        num_train_steps=_MAIN_POLICY_FREEZE_STEPS if freeze_encoder else _MAIN_POLICY_END_TO_END_STEPS,
        batch_size=8,
        num_workers=2,
        save_interval=5_000 if freeze_encoder else 10_000,
        keep_period=10_000,
        ema_decay=None,
    )


_CONFIGS = [
    # Original openpi example retained as the upstream reference configuration.
    TrainConfig(
        name="pi0_libero",
        model=pi0_config.Pi0Config(action_horizon=10),
        data=LeRobotLiberoDataConfig(
            repo_id="physical-intelligence/libero",
            base_config=DataConfig(prompt_from_task=True),
            extra_delta_transform=False,
        ),
        weight_loader=weight_loaders.CheckpointWeightLoader("checkpoints/pi0_base/params"),
        num_train_steps=30_000,
        save_interval=10_000,
        keep_period=10_000,
    ),
    # Stage 1: balanced three-head patch encoder pretraining.
    TrainConfig(
        name="xhand_patch_force_three_head_encoder_pretrain",
        model=pi0_config.XHandPatchBalancedThreeHeadEncoderPretrainConfig(
            action_horizon=16,
            action_dim=32,
            max_token_len=48,
            effort_dim=1800,
            force_input_frames=10,
            tactile_history_offsets=tuple(range(-9, 1)),
            tactile_num_fingers=5,
            tactile_points_per_finger=120,
            tactile_dim_per_finger=3,
            tactile_num_patches=5,
            future_tactile_segments=4,
            future_steps_per_segment=4,
            tactile_sample_hz=15.0,
            tactile_tokenizer_dim=256,
            encoder_width=1024,
            tactile_raw_contact_threshold=0.5,
            tactile_raw_contact_temperature=0.5,
            pretrain_history_time_samples=2,
            pretrain_future_time_samples=2,
            patch_distribution_loss_weight=1.0,
            patch_summary_loss_weight=1.0,
            patch_contact_loss_weight=0.5,
            patch_active_force_magnitude_loss_weight=0.5,
            patch_inactive_force_loss_weight=0.25,
        ),
        data=LeRobotXHandPatchTactilePretrainDataConfig(
            repo_id="grasp_pipette_and_press_button",
            state_delta_timestamps=tuple(list(range(-9, 1)) + list(range(1, 17))),
            base_config=DataConfig(prompt_from_task=True),
        ),
        weight_loader=weight_loaders.NoOpWeightLoader(),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=1_000,
            peak_lr=2.5e-5,
            decay_steps=_MAIN_ENCODER_PRETRAIN_STEPS,
            decay_lr=2.5e-6,
        ),
        num_train_steps=_MAIN_ENCODER_PRETRAIN_STEPS,
        batch_size=32,
        num_workers=2,
        save_interval=5_000,
        keep_period=5_000,
        ema_decay=None,
    ),
    # Stage 2A: initialize from pi0 + pretrained patch encoder, then freeze it.
    _main_xhand_policy_config(
        "pi0_xhand_dual_patch_pretrained_f4_h16_async_freeze",
        freeze_encoder=True,
    ),
    # Stage 2B: continue from Stage 2A and optimize the full policy end-to-end.
    _main_xhand_policy_config(
        "pi0_xhand_dual_patch_pretrained_f4_h16_async",
        freeze_encoder=False,
    ),
]


if len({config.name for config in _CONFIGS}) != len(_CONFIGS):
    raise ValueError("Config names must be unique.")
_CONFIGS_DICT = {config.name: config for config in _CONFIGS}


def cli() -> TrainConfig:
    return tyro.extras.overridable_config_cli({k: (k, v) for k, v in _CONFIGS_DICT.items()})


def get_config(config_name: str) -> TrainConfig:
    """Get a config by name."""
    if config_name not in _CONFIGS_DICT:
        closest = difflib.get_close_matches(config_name, _CONFIGS_DICT.keys(), n=1, cutoff=0.0)
        closest_str = f" Did you mean '{closest[0]}'? " if closest else ""
        raise ValueError(f"Config '{config_name}' not found.{closest_str}")

    return _CONFIGS_DICT[config_name]

import dataclasses

import einops
import numpy as np

from openpi import transforms

TACTILE_SENSOR_COUNT = 5
TACTILE_BLOCK_SIZE = 384
TACTILE_BLOCK_START = 52
TACTILE_RAW_FORCE_OFFSET = 24
TACTILE_RAW_FORCE_POINTS = 120
XHAND_JOINT_COUNT = 12

STATE_KEY_ALIASES = (
    "observation.state",
    "observation/state",
    "state",
    "observation_state",
    "robot_state",
)

ACTION_KEY_ALIASES = ("action", "actions")
PROMPT_KEY_ALIASES = ("prompt", "task")

IMAGE_KEY_ALIASES = {
    "cam_front": (
        "observation.images.cam_front",
        "observation/cam_front_image",
        "observation/cam_front",
        "observation.image.cam_front",
        "observation.cam_front",
        "images.cam_front",
        "image.cam_front",
        "cam_front",
        "front",
        "base_0_rgb",
    ),
    "cam_right": (
        "observation.images.cam_right",
        "observation/cam_right_image",
        "observation/cam_right",
        "observation.image.cam_right",
        "observation.cam_right",
        "images.cam_right",
        "image.cam_right",
        "cam_right",
        "right",
        "left_wrist_0_rgb",
    ),
    "cam_left": (
        "observation.images.cam_left",
        "observation/cam_left_image",
        "observation/cam_left",
        "observation.image.cam_left",
        "observation.cam_left",
        "images.cam_left",
        "image.cam_left",
        "cam_left",
        "left",
        "right_wrist_0_rgb",
    ),
}


def _parse_image(image) -> np.ndarray:
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.ndim == 3 and image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


def _as_state_sequence(state) -> np.ndarray:
    state = np.asarray(state, dtype=np.float32)
    if state.ndim == 1:
        return state[None, :]
    if state.ndim == 2:
        return state
    raise ValueError(f"Expected xhand observation.state with shape [D] or [T, D], got {state.shape}.")


def _first_present(data: dict, keys: tuple[str, ...]) -> str | None:
    for key in keys:
        if key and key in data:
            return key
    return None


def _lookup_nested_image(data: dict, key: str):
    image_dict = data.get("image")
    if isinstance(image_dict, dict) and key in image_dict:
        return image_dict[key]

    images_dict = data.get("images")
    if isinstance(images_dict, dict) and key in images_dict:
        return images_dict[key]

    observation_dict = data.get("observation")
    if isinstance(observation_dict, dict):
        obs_images = observation_dict.get("images")
        if isinstance(obs_images, dict) and key in obs_images:
            return obs_images[key]
        if key in observation_dict:
            return observation_dict[key]

    return None


def _get_required(data: dict, keys: tuple[str, ...], field_name: str):
    key = _first_present(data, keys)
    if key is not None:
        return data[key]

    for key in keys:
        value = _lookup_nested_image(data, key)
        if value is not None:
            return value

    available = ", ".join(sorted(map(str, data.keys())))
    raise KeyError(f"Missing `{field_name}`. Tried keys={keys}. Available top-level keys: [{available}]")


def _get_optional(data: dict, keys: tuple[str, ...]):
    key = _first_present(data, keys)
    if key is not None:
        return data[key]

    for key in keys:
        value = _lookup_nested_image(data, key)
        if value is not None:
            return value

    return None


def _image_keys(configured_key: str | None, camera: str) -> tuple[str, ...]:
    keys = []
    if configured_key:
        keys.append(configured_key)
    keys.extend(IMAGE_KEY_ALIASES[camera])
    return tuple(dict.fromkeys(keys))


@dataclasses.dataclass(frozen=True)
class XHandTactileFlowInputs(transforms.DataTransformFn):
    """Convert XHand samples into the raw structured tactile policy input."""

    tactile_history_frames: int = 10
    state_dim: int = 18
    primary_image_key: str = "observation.images.cam_front"
    wrist_image_key: str = "observation.images.cam_left"
    extra_image_key: str | None = "observation.images.cam_right"
    prompt_key: str = "prompt"
    task_key: str = "task"

    def __call__(self, data: dict) -> dict:
        state_seq = _as_state_sequence(_get_required(data, STATE_KEY_ALIASES, "observation.state"))
        current_state = state_seq[min(max(self.tactile_history_frames - 1, 0), state_seq.shape[0] - 1)]

        primary_image = _get_required(data, _image_keys(self.primary_image_key, "cam_front"), self.primary_image_key)
        wrist_camera = "cam_left" if self.wrist_image_key and "cam_left" in self.wrist_image_key else "cam_right"
        wrist_image = _get_required(data, _image_keys(self.wrist_image_key, wrist_camera), self.wrist_image_key)

        inputs = {
            "state": self._extract_proprio(current_state),
            "effort": self._extract_tactile(state_seq),
            "image": {
                "base_0_rgb": _parse_image(primary_image),
                "left_wrist_0_rgb": _parse_image(wrist_image),
            },
            "image_mask": {
                "base_0_rgb": np.True_,
                "left_wrist_0_rgb": np.True_,
            },
        }

        extra_camera = "cam_right" if self.extra_image_key and "cam_right" in self.extra_image_key else "cam_left"
        extra_image = (
            _get_optional(data, _image_keys(self.extra_image_key, extra_camera)) if self.extra_image_key else None
        )
        if extra_image is not None:
            inputs["image"]["right_wrist_0_rgb"] = _parse_image(extra_image)
            inputs["image_mask"]["right_wrist_0_rgb"] = np.True_
        action_key = _first_present(data, ACTION_KEY_ALIASES)
        if action_key is not None:
            inputs["actions"] = np.asarray(data[action_key], dtype=np.float32)

        prompt_key = _first_present(data, tuple(dict.fromkeys((self.prompt_key, self.task_key, *PROMPT_KEY_ALIASES))))
        if prompt_key is not None:
            inputs["prompt"] = data[prompt_key]

        return inputs

    def _extract_proprio(self, state: np.ndarray) -> np.ndarray:
        if state.shape[-1] == self.state_dim:
            return state.astype(np.float32)

        hand_joint_pos_indices = 28 + 2 * np.arange(XHAND_JOINT_COUNT)
        proprio = np.concatenate([state[:6], state[hand_joint_pos_indices]], axis=0).astype(np.float32)
        return proprio[: self.state_dim]

    def _extract_tactile(self, state_seq: np.ndarray) -> np.ndarray:
        sensor_chunks = [
            state_seq[
                :,
                TACTILE_BLOCK_START + sensor_id * TACTILE_BLOCK_SIZE + TACTILE_RAW_FORCE_OFFSET : TACTILE_BLOCK_START
                + sensor_id * TACTILE_BLOCK_SIZE
                + TACTILE_RAW_FORCE_OFFSET
                + TACTILE_RAW_FORCE_POINTS * 3,
            ]
            for sensor_id in range(TACTILE_SENSOR_COUNT)
        ]
        return np.stack(
            [chunk.reshape(state_seq.shape[0], TACTILE_RAW_FORCE_POINTS, 3) for chunk in sensor_chunks],
            axis=1,
        ).astype(np.float32)


@dataclasses.dataclass(frozen=True)
class XHandPatchTactilePretrainInputs(transforms.DataTransformFn):
    """Lightweight raw-tactile inputs for patch encoder pretraining.

    Stage-1 patch encoder pretraining does not use RGB or language, so this
    transform emits only proprioception, tactile input, and actions.
    """

    tactile_history_frames: int = 10
    state_dim: int = 18

    def __call__(self, data: dict) -> dict:
        state_seq = _as_state_sequence(_get_required(data, STATE_KEY_ALIASES, "observation.state"))
        current_state = state_seq[min(max(self.tactile_history_frames - 1, 0), state_seq.shape[0] - 1)]

        inputs = {
            "state": self._extract_proprio(current_state),
            "effort": self._extract_tactile(state_seq),
        }

        action_key = _first_present(data, ACTION_KEY_ALIASES)
        if action_key is not None:
            inputs["actions"] = np.asarray(data[action_key], dtype=np.float32)

        return inputs

    def _extract_proprio(self, state: np.ndarray) -> np.ndarray:
        if state.shape[-1] == self.state_dim:
            return state.astype(np.float32)

        hand_joint_pos_indices = 28 + 2 * np.arange(XHAND_JOINT_COUNT)
        proprio = np.concatenate([state[:6], state[hand_joint_pos_indices]], axis=0).astype(np.float32)
        return proprio[: self.state_dim]

    def _extract_tactile(self, state_seq: np.ndarray) -> np.ndarray:
        sensor_chunks = [
            state_seq[
                :,
                TACTILE_BLOCK_START + sensor_id * TACTILE_BLOCK_SIZE + TACTILE_RAW_FORCE_OFFSET : TACTILE_BLOCK_START
                + sensor_id * TACTILE_BLOCK_SIZE
                + TACTILE_RAW_FORCE_OFFSET
                + TACTILE_RAW_FORCE_POINTS * 3,
            ]
            for sensor_id in range(TACTILE_SENSOR_COUNT)
        ]
        tactile = np.stack(
            [chunk.reshape(state_seq.shape[0], TACTILE_RAW_FORCE_POINTS, 3) for chunk in sensor_chunks],
            axis=1,
        )
        return tactile.astype(np.float32)


@dataclasses.dataclass(frozen=True)
class XHandTactileFlowOutputs(transforms.DataTransformFn):
    action_dim: int = 18

    def __call__(self, data: dict) -> dict:
        return {"actions": np.asarray(data["actions"][:, : self.action_dim])}

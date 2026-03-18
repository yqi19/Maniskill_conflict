# ManiSkill: In-hand (wrist) camera configuration and observation

## 1. Use an in-hand camera

Use an agent that has a wrist/hand camera, e.g. **PandaWristCam**:

```python
import gymnasium as gym
import mani_skill.envs

env = gym.make(
    "PickCube-v1",
    robot_uids="panda_wristcam",
    obs_mode="rgb+depth+segmentation",
)
obs, info = env.reset(seed=0)
```

PandaWristCam adds a camera with **uid `"hand_camera"`** mounted on the gripper (`camera_link`). Other agents with in-hand cameras:

- **WidowXAIWristCam**: uid `"wrist_camera"`
- **XArm6RobotiqWristCamera** / **XArm6NoGripperWristCamera**: uid `"hand_camera"`

---

## 2. Retrieve in-hand camera **configuration**

After `env.reset()` or `gym.make()`, the base env stores sensor configs in `_sensor_configs` (keyed by sensor uid).

**Single agent (e.g. panda_wristcam):**

```python
env = gym.make("AssemblingKits-v1", robot_uids="panda_wristcam", obs_mode="rgbd")
base = env.unwrapped

# In-hand camera config (CameraConfig)
hand_cam_config = base._sensor_configs["hand_camera"]
print(hand_cam_config.uid)        # "hand_camera"
print(hand_cam_config.width)     # 128
print(hand_cam_config.height)    # 128
print(hand_cam_config.pose)      # camera pose (relative to mount)
print(hand_cam_config.mount)     # Link the camera is mounted on (e.g. camera_link)
```

**Multi-agent:** agent sensors are prefixed, e.g. `"panda_wristcam-0-hand_camera"`. List all sensor uids:

```python
print(list(base._sensor_configs.keys()))
# e.g. ["base_camera", "hand_camera"] or ["base_camera", "panda_wristcam-0-hand_camera", ...]
```

**Sensor object** (for low-level use):

```python
hand_cam_sensor = base._sensors["hand_camera"]
# or base.scene.sensors["hand_camera"]
```

---

## 3. Retrieve in-hand camera **observation**

Observations that include images have `obs["sensor_data"]`: a dict mapping **sensor_uid → {rgb, depth, segmentation, ...}** (depending on `obs_mode`).

**Single agent:**

```python
env = gym.make(
    "AssemblingKits-v1",
    robot_uids="panda_wristcam",
    obs_mode="rgb+depth+segmentation",
)
obs, info = env.reset(seed=0)

# In-hand camera observation
hand_cam_data = obs["sensor_data"]["hand_camera"]
# hand_cam_data["rgb"]         # (num_envs, H, W, 3)
# hand_cam_data["depth"]       # (num_envs, H, W, 1)
# hand_cam_data["segmentation"] # (num_envs, H, W, 1)

# Example: first env, RGB
rgb = hand_cam_data["rgb"]
if hasattr(rgb, "cpu"):
    rgb = rgb.cpu().numpy()
img = rgb[0]  # (H, W, 3)
```

**With state / extra:**

```python
# Full obs structure when using visual obs_mode
obs = {
    "agent": {...},
    "extra": {...},
    "sensor_param": {"base_camera": {...}, "hand_camera": {...}},
    "sensor_data": {
        "base_camera": {"rgb": ..., "depth": ..., "segmentation": ...},
        "hand_camera": {"rgb": ..., "depth": ..., "segmentation": ...},
    },
}
```

**Sensor params** (intrinsics, pose, etc.):

```python
params = base.get_sensor_params()
hand_cam_params = params["hand_camera"]
# e.g. intrinsic_cv, extrinsic_cv, cam2world_gl
```

---

## 4. Override in-hand camera resolution

When creating the env, pass `sensor_configs` with the camera uid:

```python
env = gym.make(
    "AssemblingKits-v1",
    robot_uids="panda_wristcam",
    obs_mode="rgb+depth+segmentation",
    sensor_configs={
        "hand_camera": {"width": 224, "height": 224},
    },
)
```

---

## 5. Summary

| What | How |
|------|-----|
| **Config** | `env.unwrapped._sensor_configs["hand_camera"]` |
| **Sensor object** | `env.unwrapped._sensors["hand_camera"]` |
| **Observation** | `obs["sensor_data"]["hand_camera"]` → `rgb`, `depth`, `segmentation` |
| **Params** | `env.unwrapped.get_sensor_params()["hand_camera"]` |
| **Uid (PandaWristCam)** | `"hand_camera"` |
| **Multi-agent uid** | `"<robot_uid>-<agent_idx>-hand_camera"` |

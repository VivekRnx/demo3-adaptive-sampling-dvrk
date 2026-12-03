"""Single-process Gymnasium adapter for SurRoL's dVRK PegTransfer task."""

import gymnasium as gym
import numpy as np


class PegTransferEnv(gym.Env):
    """Expose state or CHW RGB and a semi-sparse stage reward from 0 to 3."""

    n_stages = 3
    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, observation="rgb", image_size=64, horizon=100):
        import cv2
        from surrol.tasks.peg_transfer import PegTransfer

        if observation not in {"rgb", "state"}:
            raise ValueError("observation must be rgb or state")
        if image_size < 1 or horizon < 1:
            raise ValueError("image_size and horizon must be positive")
        self._cv2 = cv2
        self._task = PegTransfer(render_mode=None)
        self.render_mode = "rgb_array"
        self._observation = observation
        self._image_size = image_size
        self.max_episode_steps = horizon
        self.action_space = gym.spaces.Box(-1, 1, (self._task.action_size,), np.float32)
        if observation == "rgb":
            space = gym.spaces.Box(0, 255, (3, image_size, image_size), np.uint8)
            self.observation_space = gym.spaces.Dict({"rgb_base": space})
        else:
            spaces = self._task.observation_space.spaces
            size = sum(np.prod(spaces[key].shape) for key in ("observation", "desired_goal"))
            self.observation_space = gym.spaces.Box(-np.inf, np.inf, (int(size),), np.float32)

    def _format_obs(self, obs):
        if self._observation == "state":
            return np.concatenate((obs["observation"], obs["desired_goal"])).astype(np.float32)
        frame = self._cv2.resize(
            self.render(), (self._image_size, self._image_size),
            interpolation=self._cv2.INTER_AREA,
        )
        return {"rgb_base": np.ascontiguousarray(frame.transpose(2, 0, 1))}

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        # SurRoL uses NumPy's global RNG when laying out the peg board.
        rng_state = np.random.get_state()
        try:
            np.random.seed(int(self.np_random.integers(2**32)))
            # PyBullet clears constraints on reset, but the task retains this flag.
            self._task._activated = -1
            self._raw_obs = self._task.reset()
        finally:
            np.random.set_state(rng_state)
        self._steps = 0
        self._initial_height = self._raw_obs["achieved_goal"][2]
        self._grasped_once = False
        return self._format_obs(self._raw_obs), {"stage": 0, "success": False}

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        if not self.action_space.contains(action):
            raise ValueError("action must match the action space")
        self._raw_obs, _, terminated, info = self._task.step(action)
        self._steps += 1
        grasped = self._task._activated == 0
        self._grasped_once |= grasped
        lifted = self._raw_obs["achieved_goal"][2] > (
            self._initial_height + 0.01 * self._task.SCALING
        )
        success = bool(info["is_success"]) and self._grasped_once and not grasped
        stage = 3 if success else 2 if grasped and lifted else int(grasped)
        return (
            self._format_obs(self._raw_obs),
            float(stage),
            bool(terminated),
            self._steps >= self.max_episode_steps,
            {"stage": stage, "success": success},
        )

    def oracle_action(self):
        """Return SurRoL's scripted action for the current observation."""
        return self._task.get_oracle_action(self._raw_obs).astype(np.float32)

    def render(self):
        frame = self._task.render(mode="rgb_array")
        return np.asarray(frame, dtype=np.uint8)[..., :3]

    def close(self):
        self._task.close()

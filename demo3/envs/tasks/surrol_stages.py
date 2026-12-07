"""
SurRoL dVRK Peg Transfer with DEMO3 semi-sparse stage labels (single process, one PSM arm).

Adapted from surrol_backend/peg_transfer.py (branch surrol-dvrk, commit 272a233).

Stage label r_t (the semi-sparse reward) after each step:
  0  not grasping the red block
  1  grasping it (SurRoL's grasp flag: jaw closed on the block)
  2  grasping it and the block is > 0.01 * SCALING above its starting height
  3  success: the block sits on the goal peg (SurRoL's placement check), it was grasped
     earlier in the episode and it is no longer held
The label describes the current state; it can go down (e.g. a dropped block -> 0).

Observations:
  obs=rgb:   {"state": tip position, tip orientation (euler), jaw angle (7 floats),
              "rgb_base": 3 x S x S uint8 image of SurRoL's fixed camera}
              goal_in_state=True (task surrol-peg-transfer-semi4g): "state" also holds the goal
              peg position (desired_goal, 3 floats) -> 10 floats
  obs=state: SurRoL's observation vector + desired goal (22 floats)
info: success, is_grasped, is_lifted (bool flags, counted by the trainer).

goal_stage=True (task surrol-peg-transfer-semi4) inserts a transport waypoint, n_stages = 4:
  0 not grasping, 1 grasping, 2 grasped + lifted,
  3 grasped + lifted + block within OVER_GOAL_XY of the goal peg horizontally (2x the success
    tolerance), 4 success (as stage 3 above).
Added after the 3-stage arms (2026-12-07): there the learned stage-2 reward was flat in the
distance to the goal (tools/analyze_dvrk_disc.py), so nothing rewarded carrying the block.

goal_in_state (task surrol-peg-transfer-semi4g, 2026-12-07): with obs=rgb the 4-stage task did not
learn to reach the goal in 120k steps (laptop seed 1), while obs=state (which holds the goal) did.
The goal peg is ~2 px in the 128 px image, so the rgb agent gets its coordinates in "state".

simple_scene (task surrol-peg-transfer-simple4, 2026-12-07): semi4g in a simpler, closer scene,
following how ManiSkill's StackCube frames its camera (square native render, workspace fills the
frame, a large coloured target):
  - one block (no 3 blue distractors); only its start peg and the goal peg are visible and solid
    (the other 10 pegs of the board are transparent and have no collision)
  - the goal peg is green
  - square camera centred on the board (distance 0.75, pitch -45, fov 60, rendered 256x256 and
    downsampled to the image size) instead of SurRoL's 640x480 view squashed to a square
"""
import gymnasium as gym
import numpy as np


def _simple_peg_transfer_cls():
    """PegTransfer with one block, two visible pegs (start + green goal) and a close square camera.
    Built lazily so that SurRoL is only imported inside the env process."""
    import pybullet as p
    from surrol.tasks.peg_transfer import PegTransfer
    from surrol.utils.pybullet_utils import get_link_pose

    class SimplePegTransfer(PegTransfer):
        RENDER_SIZE = 256
        GOAL_RGBA = (0.10, 0.80, 0.20, 1.0)

        def _env_setup(self):
            # PegTransfer._env_setup with num_blocks = 1 (same RNG calls up to the block yaw)
            import os

            from surrol.const import ASSET_DIR_PATH
            from surrol.tasks.psm_env import PsmEnv

            PsmEnv._env_setup(self)
            self.has_object = True
            ws = self.workspace_limits1
            joints = self.psm1.inverse_kinematics(((ws[0][0], ws[1][1], ws[2][1]), (0.5, 0.5, -0.5, -0.5)),
                                                  self.psm1.EEF_LINK_INDEX)
            self.psm1.reset_joint(joints)
            self.block_gripper = False
            board = p.loadURDF(os.path.join(ASSET_DIR_PATH, "peg_board/peg_board.urdf"),
                               np.array(self.POSE_BOARD[0]) * self.SCALING,
                               p.getQuaternionFromEuler(self.POSE_BOARD[1]), globalScaling=self.SCALING)
            self.obj_ids["fixed"].append(board)
            self._pegs = np.arange(12)
            np.random.shuffle(self._pegs[:6])
            np.random.shuffle(self._pegs[6:12])
            start = int(self._pegs[6])
            pos, _ = get_link_pose(board, start)
            yaw = (np.random.rand() - 0.5) * np.deg2rad(60)
            block = p.loadURDF(os.path.join(ASSET_DIR_PATH, "block/block.urdf"),
                               np.array(pos) + np.array([0, 0, 0.03]), p.getQuaternionFromEuler((0, 0, yaw)),
                               useFixedBase=False, globalScaling=self.SCALING)
            p.changeVisualShape(block, -1, rgbaColor=(255 / 255, 69 / 255, 58 / 255, 1))
            self.obj_ids["rigid"].append(block)
            self._blocks = np.array([block])
            self.obj_id, self.obj_link1 = block, 1
            goal_peg = int(self._pegs[0])
            for i in range(12):
                if i not in (start, goal_peg):
                    p.changeVisualShape(board, i, rgbaColor=(0, 0, 0, 0))
                    p.setCollisionFilterGroupMask(board, i, 0, 0)
            p.changeVisualShape(board, goal_peg, rgbaColor=self.GOAL_RGBA)
            c = np.array(self.POSE_BOARD[0]) * self.SCALING
            self._view_matrix = p.computeViewMatrixFromYawPitchRoll(
                cameraTargetPosition=(c[0] - 0.05, c[1], c[2] + 0.16), distance=0.75,
                yaw=90, pitch=-45, roll=0, upAxisIndex=2)
            self._proj_matrix = p.computeProjectionMatrixFOV(fov=60, aspect=1.0, nearVal=0.05, farVal=20.0)

        def render(self, mode="rgb_array"):
            self._render_callback(mode)
            n = self.RENDER_SIZE
            _, _, px, _, _ = p.getCameraImage(n, n, viewMatrix=self._view_matrix, projectionMatrix=self._proj_matrix,
                                              shadow=1, lightDirection=(10, 0, 10),
                                              renderer=p.ER_BULLET_HARDWARE_OPENGL)
            return np.reshape(np.asarray(px, dtype=np.uint8), (n, n, 4))[..., :3]

    return SimplePegTransfer


class SurrolPegTransfer(gym.Env):
    n_stages = 3
    reward_mode = "semi_sparse"
    metadata = {"render_modes": ["rgb_array"]}

    OVER_GOAL_XY = 2 * 5e-3 * 5  # 2x PegTransfer's horizontal success tolerance (SCALING = 5)

    def __init__(self, obs="rgb", image_size=128, horizon=100, seed=None, goal_stage=False,
                 goal_in_state=False, simple_scene=False):
        import cv2
        from surrol.tasks.peg_transfer import PegTransfer

        if simple_scene:
            PegTransfer = _simple_peg_transfer_cls()  # noqa: N806

        if obs not in {"rgb", "state"}:
            raise ValueError("obs must be rgb or state")
        self._cv2 = cv2
        self._task = PegTransfer(render_mode=None)
        self.render_mode = "rgb_array"
        self._obs_mode = obs
        self._image_size = image_size
        self.max_episode_steps = horizon
        self.action_space = gym.spaces.Box(-1, 1, (self._task.action_size,), np.float32)
        self._goal_in_state = goal_in_state
        if obs == "rgb":
            self.observation_space = gym.spaces.Dict(
                {
                    "state": gym.spaces.Box(-np.inf, np.inf, (10 if goal_in_state else 7,), np.float32),
                    "rgb_base": gym.spaces.Box(0, 255, (3, image_size, image_size), np.uint8),
                }
            )
        else:
            spaces = self._task.observation_space.spaces
            size = sum(int(np.prod(spaces[k].shape)) for k in ("observation", "desired_goal"))
            self.observation_space = gym.spaces.Box(-np.inf, np.inf, (size,), np.float32)
        self._np_random, _ = gym.utils.seeding.np_random(seed)
        self._raw_obs = None
        self._goal_stage = goal_stage
        if goal_stage:
            self.n_stages = 4

    # ------------------------------------------------------------------ helpers
    def _format_obs(self, obs):
        if self._obs_mode == "state":
            return np.concatenate((obs["observation"], obs["desired_goal"])).astype(np.float32)
        frame = self._cv2.resize(
            self.render(), (self._image_size, self._image_size),
            interpolation=self._cv2.INTER_AREA,
        )
        state = obs["observation"][:7]
        if self._goal_in_state:
            state = np.concatenate((state, obs["desired_goal"]))
        return {
            "state": state.astype(np.float32),
            "rgb_base": np.ascontiguousarray(frame.transpose(2, 0, 1)),
        }

    def get_obs(self):
        return self._format_obs(self._raw_obs)

    def rand_act(self):
        return self.action_space.sample().astype(np.float32)

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._np_random, _ = gym.utils.seeding.np_random(seed)
        # SurRoL lays out the peg board with NumPy's global RNG: seed it from this env's RNG
        rng_state = np.random.get_state()
        try:
            np.random.seed(int(self._np_random.integers(2**32)))
            # PyBullet clears constraints on reset, but the task keeps this flag
            self._task._activated = -1
            self._raw_obs = self._task.reset()
        finally:
            np.random.set_state(rng_state)
        self._t = 0
        self._initial_height = self._raw_obs["achieved_goal"][2]
        self._grasped_once = False
        info = dict(success=False, is_grasped=False, is_lifted=False)
        return self._format_obs(self._raw_obs), info

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32).reshape(-1), -1.0, 1.0)
        self._raw_obs, _, _, sinfo = self._task.step(action)
        self._t += 1
        grasped = self._task._activated == 0
        self._grasped_once |= grasped
        lifted = bool(
            self._raw_obs["achieved_goal"][2]
            > self._initial_height + 0.01 * self._task.SCALING
        )
        success = bool(sinfo["is_success"]) and self._grasped_once and not grasped
        if self._goal_stage:
            over = bool(np.linalg.norm(self._raw_obs["achieved_goal"][:2] - self._raw_obs["desired_goal"][:2])
                        < self.OVER_GOAL_XY)
            stage = 4 if success else 3 if (grasped and lifted and over) else 2 if (grasped and lifted) else int(grasped)
        else:
            stage = 3 if success else 2 if (grasped and lifted) else int(grasped)
        info = dict(success=success, is_grasped=bool(grasped), is_lifted=bool(grasped and lifted))
        truncated = self._t >= self.max_episode_steps
        return self._format_obs(self._raw_obs), float(stage), False, truncated, info

    def oracle_action(self):
        """SurRoL's scripted waypoint controller (used to record demonstrations)."""
        return self._task.get_oracle_action(self._raw_obs).astype(np.float32)

    def render(self, *args, **kwargs):
        frame = self._task.render(mode="rgb_array")
        return np.asarray(frame, dtype=np.uint8)[..., :3]

    def close(self):
        self._task.close()

import numpy as np
import gymnasium as gym

from ppo_agent_v3 import make_env as make_v3_env

TARGET_DISTANCE = 5.0
MAX_STEPS = 1500

MAX_TORSO_Y = 1.5
LOW_POSTURE_LIMIT = 60


class CurriculumWrapper(gym.Wrapper):

    def __init__(self, env):

        super().__init__(env)

    def reset(self, **kwargs):

        obs, info = self.env.reset(**kwargs)

        self.start_distance = info["distance"]
        self.previous_distance = info["distance"]

        self.steps = 0
        self.low_posture_steps = 0

        return obs, info

    def step(self, action):

        obs, _, terminated, truncated, info = (
            self.env.step(action)
        )

        self.steps += 1

        distance = info["distance"]

        progress = distance - self.previous_distance
        total_progress = distance - self.start_distance

        torso_y = info["torso_y"]

        raw = np.asarray(
            self.env.unwrapped.last_reaction.data
        ).reshape(12, 5)

        head_above_torso = raw[1, 1] < raw[0, 1]

        # Track sustained low posture
        if torso_y > MAX_TORSO_Y:

            self.low_posture_steps += 1

        else:

            self.low_posture_steps = 0

        # Direct forward movement reward
        reward = 2.0 * progress

        success = False
        reason = "running"

        if terminated or truncated:

            reward -= 5.0
            reason = "native_game_end"

        elif self.low_posture_steps >= LOW_POSTURE_LIMIT:

            reward -= 5.0
            terminated = True
            reason = "low_posture"

        elif (
            total_progress >= TARGET_DISTANCE
            and torso_y <= MAX_TORSO_Y
            and head_above_torso
        ):

            reward += 5.0
            terminated = True
            success = True
            reason = "goal_reached"

        elif self.steps >= MAX_STEPS:

            reward -= 5.0
            terminated = True
            reason = "curriculum_timeout"

        self.previous_distance = distance

        info["race_success"] = info["is_success"]
        info["is_success"] = success
        info["curriculum_progress"] = total_progress
        info["termination_reason"] = reason
        info["low_posture_steps"] = self.low_posture_steps

        return (
            obs,
            float(reward),
            terminated,
            truncated,
            info
        )


def make_env():

    env = make_v3_env()

    return CurriculumWrapper(env)


def test_actions(env, name, actions, seed=None):

    print(f"\n========== {name} ==========")

    obs, info = env.reset(seed=seed)

    total_reward = 0.0
    heights = []

    for step, action in enumerate(actions, start=1):

        obs, reward, terminated, truncated, info = (
            env.step(int(action))
        )

        total_reward += reward
        heights.append(info["torso_y"])

        if terminated or truncated:
            break

    print(f"Steps: {step}")
    print(f"Distance: {info['distance']:.3f} m")

    print(
        f"Forward progress: "
        f"{info['curriculum_progress']:.3f} m"
    )

    print(f"Reward: {total_reward:.4f}")
    print(f"Average torso Y: {np.mean(heights):.4f}")
    print(f"Valid switches: {info['valid_switches']}")
    print(f"Success: {info['is_success']}")

    print(
        f"Termination: "
        f"{info['termination_reason']}"
    )


def main():

    env = make_env()

    try:

        # Test the previous V2 lunge
        v2_actions = np.load(
            "results/best_episode_actions.npy"
        )

        test_actions(
            env,
            "V2 LUNGE",
            v2_actions
        )

        # Test the successful V3 sliding strategy
        with np.load(
            "results/v3_best_stochastic.npz"
        ) as v3:

            test_actions(
                env,
                "V3 SUCCESSFUL SLIDE",
                v3["actions"],
                seed=int(v3["seed"].item())
            )

        # Test doing nothing
        test_actions(
            env,
            "NO ACTION",
            np.zeros(MAX_STEPS, dtype=np.int64),
            seed=42
        )

        # Test a random policy
        rng = np.random.default_rng(42)

        test_actions(
            env,
            "RANDOM ACTIONS",
            rng.integers(
                0,
                env.action_space.n,
                size=MAX_STEPS
            ),
            seed=42
        )

    finally:

        env.close()


if __name__ == "__main__":
    main()

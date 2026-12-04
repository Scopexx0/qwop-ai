import numpy as np
import gymnasium as gym
import qwop_gym

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback

BROWSER = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
DRIVER = "/opt/homebrew/bin/chromedriver"

TOTAL_TIMESTEPS = 100_000
MAX_STEPS = 60_000

TORSO = 0
HEAD = 1
LEFT_FOOT = 4
RIGHT_FOOT = 9

STRIDE_THRESHOLD = 2.0


class GaitRewardWrapper(gym.Wrapper):

    def __init__(self, env):

        super().__init__(env)

        self.previous_distance = 0.0
        self.previous_lead = 0

        self.last_switch_distance = 0.0
        self.last_switch_time = 0.0

        self.lead_changes = 0
        self.valid_switches = 0

    def reset(self, **kwargs):

        obs, info = self.env.reset(**kwargs)

        self.previous_distance = info["distance"]

        self.previous_lead = 0
        self.last_switch_distance = info["distance"]
        self.last_switch_time = info["time"]

        self.lead_changes = 0
        self.valid_switches = 0

        return obs, info

    def step(self, action):

        obs, original_reward, terminated, truncated, info = (
            self.env.step(action)
        )

        raw = np.asarray(
            self.env.unwrapped.last_reaction.data
        ).reshape(12, 5)

        torso = raw[TORSO]
        head = raw[HEAD]
        left_foot = raw[LEFT_FOOT]
        right_foot = raw[RIGHT_FOOT]

        distance = info["distance"]
        current_time = info["time"]

        progress = distance - self.previous_distance

        torso_y = torso[1]
        head_relative_y = head[1] - torso_y

        foot_gap = left_foot[0] - right_foot[0]

        # ==================================
        # 1. TORSO HEIGHT
        # ==================================

        height_factor = 0.05 + 0.95 * np.clip(
            (1.5 - torso_y) / 3.0,
            0.0,
            1.0,
        )

        # ==================================
        # 2. FORWARD AND BACKWARD MOVEMENT
        # ==================================

        if progress >= 0:

            movement_reward = (
                2.0 * progress * height_factor
            )

        else:

            movement_reward = 2.0 * progress

        # ==================================
        # 3. LEG ALTERNATION
        # ==================================

        lead = 0
        stride_reward = 0.0

        if foot_gap > STRIDE_THRESHOLD:
            lead = 1

        elif foot_gap < -STRIDE_THRESHOLD:
            lead = -1

        if lead != 0:

            if self.previous_lead == 0:

                self.last_switch_distance = distance
                self.last_switch_time = current_time

            elif lead != self.previous_lead:

                self.lead_changes += 1

                stride_progress = (
                    distance - self.last_switch_distance
                )

                stride_time = (
                    current_time - self.last_switch_time
                )

                valid_switch = (
                    stride_progress >= 0.10
                    and stride_time >= 0.08
                    and torso_y < 1.5
                    and head_relative_y < 0
                    and not terminated
                    and not truncated
                )

                if valid_switch:

                    stride_reward = 0.20
                    self.valid_switches += 1

                self.last_switch_distance = distance
                self.last_switch_time = current_time

            self.previous_lead = lead

        # ==================================
        # 4. TIME COST
        # ==================================

        time_penalty = -0.002

        # ==================================
        # 5. TERMINAL REWARD
        # ==================================

        terminal_reward = 0.0

        if terminated:

            if info["is_success"]:
                terminal_reward = 10.0

            else:
                terminal_reward = -2.0

        # ==================================
        # TOTAL REWARD
        # ==================================

        reward = (
            movement_reward
            + stride_reward
            + time_penalty
            + terminal_reward
        )

        self.previous_distance = distance

        info["original_reward"] = float(original_reward)
        info["height_factor"] = float(height_factor)
        info["torso_y"] = float(torso_y)
        info["foot_gap"] = float(foot_gap)
        info["lead_changes"] = self.lead_changes
        info["valid_switches"] = self.valid_switches

        return (
            obs,
            float(reward),
            terminated,
            truncated,
            info,
        )


def make_env():

    env = gym.make(
        "QWOP-v1",
        browser=BROWSER,
        driver=DRIVER,
        game_in_browser=False,
        reduced_action_set=True,
    )

    env = gym.wrappers.TimeLimit(
        env,
        max_episode_steps=MAX_STEPS,
    )

    env = GaitRewardWrapper(env)

    return env


def check_baseline():

    print("\n========== V2 REWARD CHECK ==========")

    actions = np.load(
        "results/best_episode_actions.npy"
    )

    env = make_env()

    original_total = 0.0
    shaped_total = 0.0

    try:

        obs, info = env.reset()

        for action in actions:

            obs, reward, terminated, truncated, info = (
                env.step(int(action))
            )

            original_total += info["original_reward"]
            shaped_total += reward

            if terminated or truncated:
                break

        print(f"Distance: {info['distance']:.3f} m")
        print(f"Original reward: {original_total:.4f}")
        print(f"New reward: {shaped_total:.4f}")
        print(f"Lead changes: {info['lead_changes']}")
        print(f"Valid switches: {info['valid_switches']}")

    finally:

        env.close()


def main():

    check_baseline()

    print("\n========== PPO V3 TRAINING ==========")

    env = Monitor(
        make_env(),
        filename="results/ppo_v3.monitor.csv",
        info_keywords=(
            "distance",
            "lead_changes",
            "valid_switches",
        ),
    )

    try:

        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            verbose=1,
            seed=42,
            tensorboard_log="./ppo_logs_v3/",
        )

        checkpoint_callback = CheckpointCallback(
            save_freq=10_000,
            save_path="./models/",
            name_prefix="ppo_qwop_v3",
        )

        model.learn(
            total_timesteps=TOTAL_TIMESTEPS,
            callback=checkpoint_callback,
        )

        model.save("models/ppo_qwop_v3_final")

        print("\n========== TRAINING FINISHED ==========")

        print("Saved: models/ppo_qwop_v3_final.zip")

    finally:

        env.close()


if __name__ == "__main__":
    main()

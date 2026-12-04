import numpy as np
import gymnasium as gym

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback

from ppo_agent_v3 import make_env as make_v3_env

ACTION_REPEAT = 12
TOTAL_TIMESTEPS = 20_480


class ActionRepeatWrapper(gym.Wrapper):

    def __init__(self, env, repeat=12):

        super().__init__(env)

        self.repeat = repeat
        self.raw_steps = 0

    def reset(self, **kwargs):

        self.raw_steps = 0

        return self.env.reset(**kwargs)

    def step(self, action):

        total_reward = 0.0
        original_reward = 0.0

        torso_heights = []

        for i in range(self.repeat):

            obs, reward, terminated, truncated, info = (
                self.env.step(action)
            )

            total_reward += reward
            original_reward += info["original_reward"]

            torso_heights.append(info["torso_y"])

            self.raw_steps += 1

            if terminated or truncated:
                break

        info["original_reward"] = original_reward
        info["repeat_steps"] = i + 1
        info["raw_steps"] = self.raw_steps
        info["mean_torso_y"] = float(
            np.mean(torso_heights)
        )

        return (
            obs,
            total_reward,
            terminated,
            truncated,
            info
        )


def make_env():

    env = make_v3_env()

    return ActionRepeatWrapper(
        env,
        repeat=ACTION_REPEAT
    )


def main():

    env = Monitor(
        make_env(),
        filename="results/ppo_v4.monitor.csv",
        info_keywords=(
            "distance",
            "lead_changes",
            "valid_switches",
            "raw_steps",
        )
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
            tensorboard_log="./ppo_logs_v4/",
        )

        checkpoint_callback = CheckpointCallback(
            save_freq=10_000,
            save_path="./models/",
            name_prefix="ppo_qwop_v4",
        )

        print("\n========== PPO V4 TRAINING ==========")
        print(f"Action repeat: {ACTION_REPEAT}")
        print(f"Policy decisions: {TOTAL_TIMESTEPS}")

        model.learn(
            total_timesteps=TOTAL_TIMESTEPS,
            callback=checkpoint_callback,
        )

        model.save("models/ppo_qwop_v4_final")

        print("\n========== TRAINING FINISHED ==========")
        print("Saved: models/ppo_qwop_v4_final.zip")

    finally:

        env.close()


if __name__ == "__main__":
    main()

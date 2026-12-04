
import gymnasium as gym
import qwop_gym
import os

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback

BROWSER = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
DRIVER = "/opt/homebrew/bin/chromedriver"

TOTAL_TIMESTEPS = 100_000


def make_env():
    env = gym.make(
        "QWOP-v1",
        browser=BROWSER,
        driver=DRIVER,
        game_in_browser=False,
        reduced_action_set=True
    )
    return Monitor(env)


def main():
    os.makedirs("models", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    env = make_env()

    checkpoint_callback = CheckpointCallback(
        save_freq=10_000,
        save_path="models/",
        name_prefix="ppo_qwop_v2"
    )

    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        verbose=1,
        tensorboard_log="logs/PPO_QWOP_v2"
    )

    model.learn(
        total_timesteps=TOTAL_TIMESTEPS,
        callback=checkpoint_callback,
        tb_log_name="PPO_QWOP_v2"
    )

    model.save("models/ppo_qwop_v2_final")
    env.close()

    print("Training completed. Model saved.")


if __name__ == "__main__":
    main()

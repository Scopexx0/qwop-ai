import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback

from ppo_agent_v5 import make_env

TOTAL_TIMESTEPS = 100_000


def main():

    env = Monitor(
        make_env(),
        filename="results/ppo_v5.monitor.csv",
        info_keywords=(
            "distance",
            "curriculum_progress",
            "termination_reason",
            "lead_changes",
            "valid_switches",
            "is_success",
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
            gamma=0.999,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            verbose=1,
            seed=42,
            tensorboard_log="./ppo_logs_v5/",
        )

        checkpoint_callback = CheckpointCallback(
            save_freq=10_000,
            save_path="./models/",
            name_prefix="ppo_qwop_v5",
        )

        print("\n========== PPO V5 TRAINING ==========")
        print("Curriculum target: 5 meters")
        print("Action repeat: 1")
        print("Gamma: 0.999")

        model.learn(
            total_timesteps=TOTAL_TIMESTEPS,
            callback=checkpoint_callback,
        )

        model.save("models/ppo_qwop_v5_final")

        print("\n========== TRAINING FINISHED ==========")
        print("Saved: models/ppo_qwop_v5_final.zip")

    finally:

        env.close()


if __name__ == "__main__":
    main()

from pathlib import Path

from sb3_contrib import QRDQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback

from qrdqn_agent import make_env


MODEL_PATH = Path(
    "models/qrdqn_finetuned_v5/qrdqn_ft_6275000_steps.zip"
)

BUFFER_PATH = Path(
    "models/qrdqn_finetuned_v5/qrdqn_ft_replay_buffer_6275000_steps.pkl"
)

OUTPUT_DIR = Path("models/qrdqn_finetuned_v6")

ADDITIONAL_TIMESTEPS = 500_000

LEARNING_RATE = 0.0001
EXPLORATION_RATE = 0.01


def main():

    # Verify that both original files exist
    for path in [MODEL_PATH, BUFFER_PATH]:

        if not path.is_file():

            raise FileNotFoundError(path)

    # Prevent accidentally overwriting a previous run
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False
    )

    env = Monitor(
        make_env(),
        filename="results/qrdqn_finetuned_v6.monitor.csv",
        info_keywords=("distance", "is_success")
    )

    try:

        # Restore trained model
        model = QRDQN.load(
            str(MODEL_PATH),
            env=env,
            device="cpu",
            learning_rate=LEARNING_RATE,
            exploration_initial_eps=EXPLORATION_RATE,
            exploration_final_eps=EXPLORATION_RATE,
            tensorboard_log="./qrdqn_finetuned_v6_logs/",
            verbose=1
        )

        # Restore training experience
        model.load_replay_buffer(
            str(BUFFER_PATH)
        )

        model.exploration_rate = EXPLORATION_RATE

        print("\n========== QRDQN FINE-TUNING ==========")

        print("Starting model:", MODEL_PATH)
        print("Starting timesteps:", model.num_timesteps)
        print("Replay buffer size:", model.replay_buffer.size())
        print("Additional timesteps:", ADDITIONAL_TIMESTEPS)
        print("Learning rate:", model.learning_rate)
        print("Exploration rate:", model.exploration_rate)
        print("Gamma:", model.gamma)
        print("Action space:", env.action_space)
        print("Observation space:", env.observation_space)

        checkpoint = CheckpointCallback(
            save_freq=25_000,
            save_path=str(OUTPUT_DIR),
            name_prefix="qrdqn_ft",
            save_replay_buffer=True,
            verbose=1
        )

        model.learn(
            total_timesteps=ADDITIONAL_TIMESTEPS,
            callback=checkpoint,
            reset_num_timesteps=False
        )

        model.save(
            str(OUTPUT_DIR / "qrdqn_ft_final")
        )

        model.save_replay_buffer(
            str(OUTPUT_DIR / "replay_buffer.pkl")
        )

        print("\n========== FINE-TUNING COMPLETE ==========")
        print("Total timesteps:", model.num_timesteps)
        print("Models saved to:", OUTPUT_DIR)

    finally:

        env.close()


if __name__ == "__main__":
    main()

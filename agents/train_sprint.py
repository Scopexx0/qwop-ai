from pathlib import Path

from sb3_contrib import QRDQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback

from qrdqn_agent import make_env


MODEL_PATH = Path(
    "models/qrdqn_finetuned_v5/"
    "qrdqn_ft_6275000_steps.zip"
)

OUTPUT_DIR = Path("models/qrdqn_sprint_v1")

TIME_COST_MULT = 20
LEARNING_RATE = 0.0001
EXPLORATION_RATE = 0.01

COLLECTION_STEPS = 100_000
TRAINING_STEPS = 1_500_000


def main():

    assert MODEL_PATH.is_file(), MODEL_PATH

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)

    env = make_env()

    try:

        assert float(env.unwrapped.time_cost_mult) == 10.0

        env.unwrapped.time_cost_mult = TIME_COST_MULT

        env = Monitor(
            env,
            filename="results/qrdqn_sprint_v1.monitor.csv",
            info_keywords=("distance", "is_success")
        )

        model = QRDQN.load(
            str(MODEL_PATH),
            env=env,
            device="cpu",
            learning_rate=LEARNING_RATE,
            exploration_initial_eps=EXPLORATION_RATE,
            exploration_final_eps=EXPLORATION_RATE,
            tensorboard_log="./qrdqn_sprint_v1_logs/",
            verbose=1
        )

        model.exploration_rate = EXPLORATION_RATE

        assert model.replay_buffer.size() == 0

        print("\n========== SPRINT TRAINING ==========")
        print("Starting checkpoint:", model.num_timesteps)
        print("Time cost:", env.unwrapped.time_cost_mult)
        print("Learning rate:", model.learning_rate)
        print("Exploration:", model.exploration_rate)

        # Phase 1: Collect experiences without changing
        # the existing running policy.

        print("\n========== COLLECTING EXPERIENCE ==========")

        model.gradient_steps = 0

        model.learn(
            total_timesteps=COLLECTION_STEPS,
            reset_num_timesteps=False
        )

        print("Replay buffer size:", model.replay_buffer.size())

        # Phase 2: Fine-tune using the new reward.

        print("\n========== OPTIMIZING SPRINT ==========")

        model.gradient_steps = 1

        checkpoint = CheckpointCallback(
            save_freq=25_000,
            save_path=str(OUTPUT_DIR),
            name_prefix="qrdqn_sprint",
            save_replay_buffer=True
        )

        model.learn(
            total_timesteps=TRAINING_STEPS,
            callback=checkpoint,
            reset_num_timesteps=False
        )

        model.save(str(OUTPUT_DIR / "qrdqn_sprint_final"))

        model.save_replay_buffer(
            str(OUTPUT_DIR / "replay_buffer.pkl")
        )

        print("\n========== TRAINING COMPLETE ==========")

    finally:
        env.close()


if __name__ == "__main__":
    main()

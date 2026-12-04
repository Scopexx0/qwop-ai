import argparse
import os
import shutil
from pathlib import Path
import time
import gymnasium as gym
import qwop_gym

from sb3_contrib import QRDQN
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback

def find_executable(variable, candidates):

    override = os.environ.get(variable)

    if override:
        candidates = [override]

    for candidate in candidates:
        path = shutil.which(os.path.expanduser(candidate))
        if path:
            return path

    raise FileNotFoundError(
        f"Could not locate {variable}. "
        f"Set the {variable} environment variable "
        "to the executable's full path."
    )


def find_browser():

    windows_paths = [
        str(Path(os.environ[key]) /
            "Google/Chrome/Application/chrome.exe")
        for key in (
            "PROGRAMFILES",
            "PROGRAMFILES(X86)",
            "LOCALAPPDATA"
        )
        if key in os.environ
    ]

    return find_executable("QWOP_BROWSER", [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "google-chrome",
        "google-chrome-stable",
        "chromium",
        "chromium-browser",
        "chrome",
        *windows_paths
    ])


def find_driver():

    return find_executable("QWOP_DRIVER", [
        "chromedriver",
        "/opt/homebrew/bin/chromedriver",
        "/usr/local/bin/chromedriver",
        "/usr/bin/chromedriver"
    ])


TOTAL_TIMESTEPS = 5_000_000
MAX_STEPS = 1000


def make_env(visible=False):

    env = gym.make(
        "QWOP-v1",
        browser=find_browser(),
        driver=find_driver(),
        render_mode="browser",
        failure_cost=10,
        success_reward=50,
        time_cost_mult=10,
        frames_per_step=4,
        reduced_action_set=True,
        game_in_browser=visible,
        stat_in_browser=visible,
        reload_on_reset=False,
        auto_draw=False,
        t_for_terminate=False,
    )

    env = gym.wrappers.TimeLimit(
        env,
        max_episode_steps=MAX_STEPS
    )

    return env


def train():

    Path("results").mkdir(exist_ok=True)

    env = Monitor(
        make_env(),
        filename="results/qrdqn.monitor.csv",
        info_keywords=("distance", "is_success")
    )

    try:

        model = QRDQN(
            "MlpPolicy",
            env,
            learning_rate=0.001,
            buffer_size=100000,
            learning_starts=100000,
            batch_size=64,
            tau=1.0,
            gamma=0.997,
            train_freq=4,
            gradient_steps=1,
            target_update_interval=512,
            exploration_fraction=0.3,
            exploration_initial_eps=0.2,
            exploration_final_eps=0.0,
            tensorboard_log="./qrdqn_logs/",
            device="cpu",
            seed=42,
            verbose=1
        )

        checkpoint = CheckpointCallback(
            save_freq=500_000,
            save_path="./models/qrdqn/",
            name_prefix="qrdqn_qwop",
            save_replay_buffer=True
        )

        print("\n========== QRDQN TRAINING ==========")
        print("Timesteps:", TOTAL_TIMESTEPS)
        print("Frames per step: 4")
        print("Actions:", env.action_space.n)
        print("Observation:", env.observation_space)
        print("Reward: Original QWOP reward")

        model.learn(
            total_timesteps=TOTAL_TIMESTEPS,
            callback=checkpoint
        )

        model.save("models/qrdqn/qrdqn_final")

        model.save_replay_buffer(
            "models/qrdqn/replay_buffer.pkl"
        )

    finally:

        env.close()


def evaluate(path, visible=False):

    model = QRDQN.load(path, device="cpu")
    env = make_env(visible=visible)

    try:

        episodes = 1

        for episode in range(episodes):

            obs, info = env.reset(seed=episode)
            reward_sum = 0.0
            steps = 0

            if visible:
                env.render()
                input("Press Enter to start...")

            while True:

                action, _ = model.predict(
                    obs,
                    deterministic=True
                )

                obs, reward, terminated, truncated, info = (
                    env.step(int(action))
                )

                reward_sum += reward
                steps += 1

                if visible:
                    env.render()
                    time.sleep(1 / 30)

                if terminated or truncated:
                    break

            print(
                f"Episode {episode + 1}/{episodes} | "
                f"Steps: {steps} | "
                f"Distance: {info['distance']:.3f} m | "
                f"Game time: {info['time']:.3f} s | "
                f"Reward: {reward_sum:.3f} | "
                f"Success: {info['is_success']}"
            )

        if visible:
            input("Press Enter to close...")

    finally:

        env.close()


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["train", "evaluate", "watch"],
        default="evaluate"
    )

    parser.add_argument(
        "--model",
        default="models/champion.zip"
    )

    args = parser.parse_args()

    if args.mode == "train":
        train()
    else:
        evaluate(
            args.model,
            visible=args.mode == "watch"
        )

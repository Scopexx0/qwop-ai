import argparse
import time
import numpy as np
import gymnasium as gym
import qwop_gym

from ppo_agent_v3 import GaitRewardWrapper
from ppo_agent_v5 import CurriculumWrapper

BROWSER = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
DRIVER = "/opt/homebrew/bin/chromedriver"


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--mode",
        choices=["deterministic", "stochastic"],
        default="deterministic"
    )

    args = parser.parse_args()

    filename = f"results/v5_best_{args.mode}.npz"

    with np.load(filename) as recording:

        actions = recording["actions"]
        seed = int(recording["seed"].item())
        expected_progress = float(
            recording["progress"].item()
        )

    print("\n========== V5 REPLAY ==========")
    print(f"Mode: {args.mode}")
    print(f"Seed: {seed}")
    print(f"Actions: {len(actions)}")
    print(f"Expected progress: {expected_progress:.3f} m")

    env = gym.make(
        "QWOP-v1",
        browser=BROWSER,
        driver=DRIVER,
        game_in_browser=True,
        render_mode="browser",
        auto_draw=False,
        reduced_action_set=True,
    )

    env = gym.wrappers.TimeLimit(
        env,
        max_episode_steps=60000
    )

    env = GaitRewardWrapper(env)
    env = CurriculumWrapper(env)

    try:

        obs, info = env.reset(seed=seed)

        env.render()

        input("Press Enter to start the replay...")

        previous_switches = 0

        for step, action in enumerate(actions, start=1):

            obs, reward, terminated, truncated, info = (
                env.step(int(action))
            )

            env.render()

            time.sleep(1 / 30)

            switches = info["lead_changes"]

            if switches != previous_switches:

                print(
                    f"Lead change at step {step} | "
                    f"Progress: {info['curriculum_progress']:.2f} m"
                )

                previous_switches = switches

            if step % 25 == 0:

                print(
                    f"Step: {step} | "
                    f"Progress: {info['curriculum_progress']:.2f} m | "
                    f"Torso Y: {info['torso_y']:.2f}"
                )

            if terminated or truncated:
                break

        print("\n========== REPLAY FINISHED ==========")

        print(f"Steps: {step}")
        print(f"Progress: {info['curriculum_progress']:.3f} m")
        print(f"Lead changes: {info['lead_changes']}")
        print(f"Valid switches: {info['valid_switches']}")
        print(f"Success: {info['is_success']}")
        print(f"Reason: {info['termination_reason']}")

        input("Press Enter to close the browser...")

    finally:

        env.close()


if __name__ == "__main__":
    main()


import qwop_gym
import time
import numpy as np
import gymnasium as gym

BROWSER = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
DRIVER = "/opt/homebrew/bin/chromedriver"

ACTIONS_FILE = "results/best_episode_actions.npy"


def main():
    actions = np.load(ACTIONS_FILE)

    print(f"Loaded {len(actions)} actions.")
    print("Starting browser replay in 3 seconds...")
    time.sleep(3)

    env = gym.make(
        "QWOP-v1",
        browser=BROWSER,
        driver=DRIVER,
        game_in_browser=True,
        render_mode="browser",
        auto_draw=False,
        reduced_action_set=True,
    )

    try:
        obs, info = env.reset()

        for step, action in enumerate(actions, start=1):
            obs, reward, terminated, truncated, info = env.step(int(action))

            env.render()
            time.sleep(1 / 30)

            if step % 250 == 0:
                print(
                    f"Step: {step} | "
                    f"Distance: {info['distance']:.2f} m | "
                    f"Action: {action}"
                )

            if terminated or truncated:
                break

        print("\n========== REPLAY FINISHED ==========")
        print(f"Steps: {step}")
        print(f"Distance: {info['distance']:.2f} m")
        print(f"Success: {info['is_success']}")

        input("Press Enter to close the browser...")

    finally:
        env.close()


if __name__ == "__main__":
    main()



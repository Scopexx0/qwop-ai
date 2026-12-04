
import time
import gymnasium as gym
import qwop_gym
from stable_baselines3 import PPO

BROWSER = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
DRIVER = "/opt/homebrew/bin/chromedriver"
MODEL_PATH = "models/ppo_qwop_final"


def main():
    env = gym.make(
        "QWOP-v1",
        browser=BROWSER,
        driver=DRIVER,
        game_in_browser=True,
        render_mode="browser",
        auto_draw=False,
    )

    model = PPO.load(MODEL_PATH)

    obs, info = env.reset()

    print("Starting QWOP visualization...")
    time.sleep(3)

    total_reward = 0
    steps = 0

    from collections import Counter

    action_counts = Counter()
    action_sequence = []

    while True:
        action, _ = model.predict(obs, deterministic=True)

        obs, reward, terminated, truncated, info = env.step(action)

        total_reward += reward
        steps += 1

        # Only visualize the final 1,000 steps
        if steps >= 54000:
            env.render()
            time.sleep(1 / 30)

        if steps % 10000 == 0:
            print(
                f"Steps: {steps} | "
                f"Distance: {info['distance']:.2f} | "
                f"Reward: {total_reward:.2f}"
            )

        if terminated or truncated:
            break

        time.sleep(1 / 30)

    print("\n========== WATCH RESULTS ==========")
    print("Steps:", steps)
    print("Reward:", total_reward)
    print("Final info:", info)

    print("\n========== ACTION ANALYSIS ==========")
    print("Action frequencies:", action_counts)
    print("First 50 actions:", action_sequence[:50])
    print("Unique actions:", len(action_counts))

    env.close()


if __name__ == "__main__":
    main()



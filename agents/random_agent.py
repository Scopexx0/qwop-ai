
import gymnasium as gym
import qwop_gym
import csv
import os

BROWSER = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
DRIVER = "/opt/homebrew/bin/chromedriver"

EPISODES = 10


def main():
    env = gym.make(
        "QWOP-v1",
        browser=BROWSER,
        driver=DRIVER,
        game_in_browser=False
    )

    results = []

    for episode in range(EPISODES):
        obs, info = env.reset()
        total_reward = 0
        steps = 0

        while True:
            action = env.action_space.sample()

            obs, reward, terminated, truncated, info = env.step(action)

            total_reward += reward
            steps += 1

            if terminated or truncated:
                break

        results.append({
            "episode": episode + 1,
            "steps": steps,
            "total_reward": total_reward,
            "terminated": terminated,
            "truncated": truncated
        })

        print(
            f"Episode {episode + 1}/{EPISODES} | "
            f"Steps: {steps} | "
            f"Reward: {total_reward:.4f}"
        )

    env.close()

    os.makedirs("results", exist_ok=True)

    with open("results/random_baseline.csv", "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    avg_reward = sum(r["total_reward"] for r in results) / EPISODES
    avg_steps = sum(r["steps"] for r in results) / EPISODES

    print("\n========== RANDOM BASELINE ==========")
    print(f"Average reward: {avg_reward:.4f}")
    print(f"Average steps: {avg_steps:.2f}")
    print("Results saved to results/random_baseline.csv")


if __name__ == "__main__":
    main()

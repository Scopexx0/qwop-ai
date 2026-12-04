
import gymnasium as gym
import qwop_gym
from stable_baselines3 import PPO
from collections import Counter
import numpy as np

BROWSER = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
DRIVER = "/opt/homebrew/bin/chromedriver"
MODEL_PATH = "models/ppo_qwop_v2_final"


def main():
    env = gym.make(
        "QWOP-v1",
        browser=BROWSER,
        driver=DRIVER,
        game_in_browser=False,
        reduced_action_set=True
    )

    model = PPO.load(MODEL_PATH)

    print("Model action space:", model.action_space)
    print("Environment action space:", env.action_space)
    print("Environment action count:", env.action_space.n)
    print("Reduced action set:", env.unwrapped.reduced_action_set)

    assert model.action_space.n == env.action_space.n, (
        "ERROR: Model and environment have different action spaces!"
    )

    obs, info = env.reset()
    total_reward = 0
    steps = 0

    NUM_EPISODES = 10
    MAX_STEPS = 60000

    results = []
    best_distance = float("-inf")

    for episode in range(NUM_EPISODES):
        obs, info = env.reset(seed=episode)
        action_counts = Counter()
        first_actions = []
        total_reward = 0
        steps = 0

        terminated = False
        truncated = False
        episode_actions = []

        while steps < MAX_STEPS:
            action, _ = model.predict(obs, deterministic=False)
            episode_actions.append(int(action))

            action = int(action)
            action_counts[action] += 1

            if len(first_actions) < 30:
                first_actions.append(action)

            obs, reward, terminated, truncated, info = env.step(action)

            total_reward += reward
            steps += 1

            if terminated or truncated:
                break

        results.append({
            "episode": episode + 1,
            "steps": steps,
            "reward": total_reward,
            "distance": info["distance"],
            "success": info["is_success"],
            "time": info["time"],
            "speed": info["avgspeed"]
        })

        print(
            f"Episode {episode + 1}/{NUM_EPISODES} | "
            f"Steps: {steps} | "
            f"Distance: {info['distance']:.2f} | "
            f"Reward: {total_reward:.2f} | "
            f"Success: {info['is_success']}"
        )
        print("Action distribution:", dict(sorted(action_counts.items())))
        print("First 30 actions:", first_actions)

        if info["distance"] > best_distance:
            best_distance = info["distance"]

            np.save(
                "results/best_episode_actions.npy",
                np.array(episode_actions, dtype=np.int64)
            )

            print(f"NEW BEST EPISODE: {best_distance:.2f} m")
            print(f"Saved {len(episode_actions)} actions.")

        if steps >= MAX_STEPS and not terminated and not truncated:
            print("WARNING: Maximum evaluation steps reached.")

    print("\n========== FINAL EVALUATION ==========")

    print(f"Average distance: {sum(r['distance'] for r in results) / len(results):.2f} m")
    print(f"Best distance: {max(r['distance'] for r in results):.2f} m")
    print(f"Average reward: {sum(r['reward'] for r in results) / len(results):.2f}")
    print(f"Average steps: {sum(r['steps'] for r in results) / len(results):.2f}")
    print(f"Average speed: {sum(r['speed'] for r in results) / len(results):.2f} m/s")
    print(f"Successful episodes: {sum(r['success'] for r in results)}/{len(results)}")

    env.close()


if __name__ == "__main__":
    main()

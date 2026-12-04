import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.utils import set_random_seed
from ppo_agent_v3 import make_env

MODEL_PATH = "models/ppo_qwop_v3_final"
EPISODES = 10
MAX_STEPS = 60000


def evaluate(model, env, deterministic):

    mode = "deterministic" if deterministic else "stochastic"

    print(f"\n========== {mode.upper()} ==========")

    results = []
    best_distance = -float("inf")

    for episode in range(1, EPISODES + 1):

        obs, info = env.reset(seed=episode)

        actions = []
        torso_heights = []
        total_reward = 0.0
        original_reward = 0.0

        for step in range(1, MAX_STEPS + 1):

            action, _ = model.predict(
                obs,
                deterministic=deterministic
            )

            action = int(action)
            actions.append(action)

            obs, reward, terminated, truncated, info = (
                env.step(action)
            )

            total_reward += reward
            original_reward += info["original_reward"]

            torso_heights.append(info["torso_y"])

            if terminated or truncated:
                break

        distance = info["distance"]
        switches = info["lead_changes"]
        valid = info["valid_switches"]
        success = info["is_success"]
        avg_height = np.mean(torso_heights)

        results.append([
            distance,
            switches,
            valid,
            avg_height,
            total_reward,
            original_reward,
            int(success)
        ])

        print(
            f"Episode {episode}/{EPISODES} | "
            f"Steps: {step} | "
            f"Distance: {distance:.2f} m | "
            f"Switches: {switches} | "
            f"Valid: {valid} | "
            f"Torso Y: {avg_height:.2f} | "
            f"Reward: {total_reward:.2f} | "
            f"Success: {success}",
            flush=True
        )

        if distance > best_distance:

            best_distance = distance

            np.savez(
                f"results/v3_best_{mode}.npz",
                actions=np.array(actions, dtype=np.int64),
                seed=episode,
                distance=distance
            )

    data = np.array(results)

    print(f"\n========== {mode.upper()} SUMMARY ==========")

    print(f"Average distance: {data[:, 0].mean():.2f} m")
    print(f"Best distance: {data[:, 0].max():.2f} m")
    print(f"Average lead changes: {data[:, 1].mean():.2f}")
    print(f"Average valid switches: {data[:, 2].mean():.2f}")
    print(f"Maximum valid switches: {data[:, 2].max():.0f}")
    print(f"Average torso Y: {data[:, 3].mean():.4f}")
    print(f"Average shaped reward: {data[:, 4].mean():.2f}")
    print(f"Average original reward: {data[:, 5].mean():.2f}")
    print(f"Successful episodes: {int(data[:, 6].sum())}/{EPISODES}")

    np.savetxt(
        f"results/evaluation_v3_{mode}.csv",
        data,
        delimiter=",",
        header=(
            "distance,lead_changes,valid_switches,"
            "torso_y,shaped_reward,original_reward,success"
        ),
        comments=""
    )


def main():

    set_random_seed(42)

    env = make_env()
    model = PPO.load(MODEL_PATH)

    try:

        evaluate(model, env, deterministic=True)
        evaluate(model, env, deterministic=False)

    finally:

        env.close()


if __name__ == "__main__":
    main()

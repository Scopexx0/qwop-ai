import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.utils import set_random_seed
from ppo_agent_v5 import make_env

MODEL_PATH = "models/ppo_qwop_v5_final"


def evaluate(model, env, deterministic, episodes):

    mode = "deterministic" if deterministic else "stochastic"

    print(f"\n========== {mode.upper()} ==========")

    results = []
    best_score = None

    for episode in range(1, episodes + 1):

        obs, info = env.reset(seed=episode)

        actions = []
        heights = []
        total_reward = 0.0

        while True:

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
            heights.append(info["torso_y"])

            if terminated or truncated:
                break

        progress = info["curriculum_progress"]
        success = info["is_success"]
        valid = info["valid_switches"]
        switches = info["lead_changes"]

        results.append([
            progress,
            int(success),
            valid,
            switches,
            np.mean(heights),
            total_reward
        ])

        print(
            f"Episode {episode}/{episodes} | "
            f"Steps: {len(actions)} | "
            f"Progress: {progress:.2f} m | "
            f"Switches: {switches} | "
            f"Valid: {valid} | "
            f"Torso Y: {np.mean(heights):.2f} | "
            f"Reward: {total_reward:.2f} | "
            f"Success: {success} | "
            f"Reason: {info['termination_reason']}",
            flush=True
        )

        # Prioritize successful episodes,
        # then leg alternation, then distance.
        score = (int(success), valid, progress)

        if best_score is None or score > best_score:

            best_score = score

            np.savez(
                f"results/v5_best_{mode}.npz",
                actions=np.array(
                    actions,
                    dtype=np.int64
                ),
                seed=episode,
                progress=progress,
                success=success,
                valid_switches=valid
            )

    data = np.array(results)

    print(f"\n========== {mode.upper()} SUMMARY ==========")

    print(f"Average progress: {data[:, 0].mean():.3f} m")
    print(f"Best progress: {data[:, 0].max():.3f} m")

    print(
        f"Successful episodes: "
        f"{int(data[:, 1].sum())}/{episodes}"
    )

    print(
        f"Success rate: "
        f"{100 * data[:, 1].mean():.2f}%"
    )

    print(f"Average valid switches: {data[:, 2].mean():.3f}")
    print(f"Maximum valid switches: {data[:, 2].max():.0f}")
    print(f"Average torso Y: {data[:, 4].mean():.4f}")
    print(f"Average reward: {data[:, 5].mean():.4f}")

    np.savetxt(
        f"results/evaluation_v5_{mode}.csv",
        data,
        delimiter=",",
        header=(
            "progress,success,valid_switches,"
            "lead_changes,torso_y,reward"
        ),
        comments=""
    )


def main():

    set_random_seed(42)

    model = PPO.load(MODEL_PATH)
    env = make_env()

    try:

        evaluate(model, env, True, 3)
        evaluate(model, env, False, 30)

    finally:

        env.close()


if __name__ == "__main__":
    main()

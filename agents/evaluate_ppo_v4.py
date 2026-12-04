import csv
import numpy as np

from stable_baselines3 import PPO
from stable_baselines3.common.utils import set_random_seed
from ppo_agent_v4 import make_env


def training_summary():

    with open("results/ppo_v4.monitor.csv") as f:

        next(f)
        rows = list(csv.DictReader(f))

    distances = np.array([
        float(r["distance"]) for r in rows
    ])

    switches = np.array([
        int(r["valid_switches"]) for r in rows
    ])

    print("\n========== FULL TRAINING SUMMARY ==========")

    print(f"Completed episodes: {len(rows)}")
    print(f"Average distance: {distances.mean():.3f} m")
    print(f"Best distance: {distances.max():.3f} m")
    print(f"Average valid switches: {switches.mean():.3f}")
    print(f"Maximum valid switches: {switches.max()}")
    print(f"Episodes above 5 m: {sum(distances > 5)}")
    print(f"Episodes above 10 m: {sum(distances > 10)}")

    print("\nTop 5 episodes:")

    for i in np.argsort(distances)[-5:][::-1]:

        print(rows[i])


def main():

    training_summary()

    set_random_seed(42)

    model = PPO.load("models/ppo_qwop_v4_final")
    env = make_env()

    try:

        for deterministic in [True, False]:

            mode = (
                "DETERMINISTIC"
                if deterministic
                else "STOCHASTIC"
            )

            episodes = 1 if deterministic else 10

            print(f"\n========== {mode} ==========")

            distances = []

            for episode in range(1, episodes + 1):

                obs, info = env.reset(seed=episode)

                total_reward = 0.0
                decisions = 0

                while True:

                    action, _ = model.predict(
                        obs,
                        deterministic=deterministic
                    )

                    obs, reward, terminated, truncated, info = (
                        env.step(int(action))
                    )

                    total_reward += reward
                    decisions += 1

                    if terminated or truncated:
                        break

                distances.append(info["distance"])

                print(
                    f"Episode {episode}/{episodes} | "
                    f"Decisions: {decisions} | "
                    f"Raw steps: {info['raw_steps']} | "
                    f"Distance: {info['distance']:.2f} m | "
                    f"Valid switches: {info['valid_switches']} | "
                    f"Reward: {total_reward:.2f} | "
                    f"Success: {info['is_success']}",
                    flush=True
                )

            print(f"Average distance: {np.mean(distances):.2f} m")
            print(f"Best distance: {max(distances):.2f} m")

    finally:

        env.close()


if __name__ == "__main__":
    main()

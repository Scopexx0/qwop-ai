import numpy as np

from sb3_contrib import QRDQN
from qrdqn_agent import make_env

MODEL_PATH = "models/qrdqn_finetuned/qrdqn_ft_final.zip"

PERTURBATION_STEPS = [50, 100, 150, 200, 300, 400]
TRIALS_PER_STEP = 5


def main():

    model = QRDQN.load(MODEL_PATH, device="cpu")
    env = make_env()
    rng = np.random.default_rng(42)

    results = []

    try:

        for perturbation_step in PERTURBATION_STEPS:

            print(
                f"\n===== DISTURBANCE AT STEP "
                f"{perturbation_step} ====="
            )

            for trial in range(TRIALS_PER_STEP):

                obs, info = env.reset(seed=trial)
                step = 0

                while True:

                    action, _ = model.predict(
                        obs,
                        deterministic=True
                    )

                    action = int(action)
                    step += 1

                    if step == perturbation_step:

                        alternatives = [
                            a for a in range(env.action_space.n)
                            if a != action
                        ]

                        action = int(
                            rng.choice(alternatives)
                        )

                    obs, reward, terminated, truncated, info = (
                        env.step(action)
                    )

                    if terminated or truncated:
                        break

                success = info["is_success"]

                results.append([
                    info["distance"],
                    info["time"],
                    int(success)
                ])

                print(
                    f"Trial {trial + 1} | "
                    f"Distance: {info['distance']:.3f} m | "
                    f"Time: {info['time']:.3f} s | "
                    f"Success: {success}"
                )

        data = np.array(results)
        successful = data[data[:, 2] == 1]

        print("\n========== ROBUSTNESS SUMMARY ==========")

        print(f"Total trials: {len(data)}")
        print(f"Successful trials: {len(successful)}")

        print(
            f"Success rate: "
            f"{100 * data[:, 2].mean():.2f}%"
        )

        print(
            f"Average distance: "
            f"{data[:, 0].mean():.3f} m"
        )

        if len(successful):

            print(
                f"Average successful time: "
                f"{successful[:, 1].mean():.3f} s"
            )

            print(
                f"Fastest successful time: "
                f"{successful[:, 1].min():.3f} s"
            )

        np.savetxt(
            "results/qrdqn_robustness.csv",
            data,
            delimiter=",",
            header="distance,time,success",
            comments=""
        )

    finally:

        env.close()


if __name__ == "__main__":
    main()

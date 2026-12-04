import csv
from pathlib import Path

from sb3_contrib import QRDQN
from qrdqn_agent import make_env

MODEL_PATH = (
    "models/qrdqn_finetuned_v5/"
    "qrdqn_ft_6275000_steps.zip"
)


def run(env, model, override_step=None, override_action=None):

    obs, info = env.reset(seed=0)
    actions = []

    while True:

        action, _ = model.predict(obs, deterministic=True)
        action = int(action)

        step = len(actions) + 1

        if step == override_step:
            action = override_action

        actions.append(action)

        obs, reward, terminated, truncated, info = (
            env.step(action)
        )

        if terminated or truncated:
            break

    return {
        "steps": len(actions),
        "time": float(info["time"]),
        "distance": float(info["distance"]),
        "success": bool(info["is_success"]),
        "actions": actions
    }


def main():

    model = QRDQN.load(MODEL_PATH, device="cpu")
    env = make_env()

    try:

        baseline = run(env, model)

        print("\n========== BASELINE ==========")
        print("Time:", baseline["time"])
        print("Steps:", baseline["steps"])
        print("Success:", baseline["success"])

        assert baseline["success"]

        best = baseline.copy()
        best_override = None

        results = []

        positions = range(20, baseline["steps"], 40)

        for step in positions:

            original = baseline["actions"][step - 1]

            for alternative in range(env.action_space.n):

                if alternative == original:
                    continue

                result = run(
                    env, model, step, alternative
                )

                results.append([
                    step,
                    original,
                    alternative,
                    result["steps"],
                    result["time"],
                    result["distance"],
                    result["success"]
                ])

                print(
                    f"Override step: {step} | "
                    f"Action: {original}->{alternative} | "
                    f"Time: {result['time']:.3f}s | "
                    f"Steps: {result['steps']} | "
                    f"Success: {result['success']}"
                )

                if result["success"] and (
                    result["steps"] < best["steps"]
                ):

                    best = result.copy()
                    best_override = (step, alternative)

                    print(">>> NEW BEST:", best["time"])

        Path("results").mkdir(exist_ok=True)

        with open(
            "results/action_search.csv", "w", newline=""
        ) as f:

            writer = csv.writer(f)

            writer.writerow([
                "override_step",
                "original_action",
                "replacement_action",
                "race_steps",
                "time",
                "distance",
                "success"
            ])

            writer.writerows(results)

        print("\n========== SEARCH SUMMARY ==========")
        print("Trials:", len(results))
        print("Successful:", sum(row[-1] for row in results))
        print("Baseline time:", baseline["time"])
        print("Best time:", best["time"])
        print("Best steps:", best["steps"])
        print("Best override:", best_override)
        print("Decisions saved:", baseline["steps"] - best["steps"])

    finally:
        env.close()


if __name__ == "__main__":
    main()

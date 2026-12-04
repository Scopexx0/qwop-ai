import csv
from pathlib import Path

import numpy as np
from sb3_contrib import QRDQN
from qrdqn_agent import make_env


MODELS = {
    "original": (
        "models/qrdqn/qrdqn_qwop_4000000_steps.zip"
    ),
    "champion": (
        "models/qrdqn_finetuned_v5/"
        "qrdqn_ft_6275000_steps.zip"
    ),
    "round6_best": (
        "models/qrdqn_finetuned_v6/"
        "qrdqn_ft_6525000_steps.zip"
    ),
}


def analyze(env, name, path):

    model = QRDQN.load(path, device="cpu")

    obs, info = env.reset(seed=0)

    previous_distance = float(info.get("distance", 0))
    previous_time = float(info.get("time", 0))

    start_time = previous_time

    splits = {}
    trajectory = []

    step = 0

    while True:

        action, _ = model.predict(
            obs,
            deterministic=True
        )

        action = int(action)

        obs, reward, terminated, truncated, info = (
            env.step(action)
        )

        step += 1

        distance = float(info["distance"])
        time = float(info["time"])

        dx = distance - previous_distance
        dt = time - previous_time

        speed = dx / dt if dt > 0 else 0.0

        trajectory.append([
            step,
            distance,
            time,
            speed,
            action,
            reward
        ])

        for mark in range(10, 101, 10):

            if mark in splits:
                continue

            if previous_distance < mark <= distance:

                fraction = (
                    (mark - previous_distance) / dx
                )

                crossing_time = (
                    previous_time + fraction * dt
                )

                splits[mark] = crossing_time

        previous_distance = distance
        previous_time = time

        if terminated or truncated:
            break

    print(f"\n========== {name.upper()} ==========")

    print(
        f"{'Section':<15}"
        f"{'Split':>10}"
        f"{'Total':>10}"
        f"{'Speed':>12}"
    )

    previous_split = start_time
    section_speeds = []

    for mark in sorted(splits):

        cumulative = splits[mark] - start_time
        split = splits[mark] - previous_split

        section_speed = 10 / split
        section_speeds.append(section_speed)

        print(
            f"{mark-10:>3}-{mark:<3} m      "
            f"{split:>9.3f}s"
            f"{cumulative:>9.3f}s"
            f"{section_speed:>9.2f}m/s"
        )

        previous_split = splits[mark]

    print("\n---------- SUMMARY ----------")

    print(f"Steps: {step}")
    print(f"Distance: {info['distance']:.3f} m")
    print(f"Game time: {info['time']:.3f} s")
    print(f"Success: {info['is_success']}")

    if section_speeds:

        print(
            f"Fastest section: "
            f"{max(section_speeds):.3f} m/s"
        )

        print(
            f"Slowest section: "
            f"{min(section_speeds):.3f} m/s"
        )

    if len(section_speeds) >= 10:

        middle = section_speeds[2:8]

        print(
            f"Average speed (20-80m): "
            f"{np.mean(middle):.3f} m/s"
        )

        print(
            f"Speed variability (20-80m): "
            f"{np.std(middle):.3f} m/s"
        )

    output = Path(f"results/speed_{name}.csv")

    output.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with output.open("w", newline="") as file:

        writer = csv.writer(file)

        writer.writerow([
            "step",
            "distance",
            "time",
            "speed",
            "action",
            "reward"
        ])

        writer.writerows(trajectory)

    print(f"\nTrajectory saved: {output}")


def main():

    env = make_env()

    try:

        for name, path in MODELS.items():
            analyze(env, name, path)

    finally:

        env.close()


if __name__ == "__main__":
    main()

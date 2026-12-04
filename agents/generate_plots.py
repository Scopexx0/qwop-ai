import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

OUTPUT = Path("plots")
OUTPUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "figure.figsize": (11, 5.5),
    "figure.dpi": 150,
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.2,
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUTPUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {OUTPUT / name}")


def plot_progression():

    stages = [
        "First success",
        "Original QR-DQN",
        "Fine-tune 1",
        "Fine-tune 2",
        "Fine-tune 3",
        "Fine-tune 4",
        "Fine-tune 5",
        "Fine-tune 6",
        "Sprint"
    ]

    # Best observed successful evaluation in each experiment.
    times = [
        10.340, 7.597, 6.730,
        6.817, 6.464, 6.384,
        6.164, 6.207, 6.160
    ]

    personal_best = np.minimum.accumulate(times)

    fig, ax = plt.subplots()

    ax.plot(
        stages, times,
        marker="o",
        linestyle="--",
        alpha=0.6,
        label="Experiment best"
    )

    ax.plot(
        stages, personal_best,
        marker="o",
        linewidth=2.5,
        label="Cumulative personal best"
    )

    ax.axhline(
        5.3,
        linestyle=":",
        linewidth=2,
        label="Developer benchmark (reported)"
    )

    for i, value in enumerate(times):
        ax.annotate(
            f"{value:.3f}",
            (i, value),
            xytext=(0, 10),
            textcoords="offset points",
            ha="center",
            fontsize=9
        )

    ax.set_title(
        "QWOP AI: Performance Across Training Experiments",
        fontweight="bold"
    )

    ax.set_ylabel("Completion time (game seconds)")
    ax.tick_params(axis="x", rotation=30)
    ax.set_ylim(5, 11)
    ax.legend()

    save(fig, "performance_progression.png")


def plot_speed():

    models = {
        "Original QR-DQN": "results/speed_original.csv",
        "Champion": "results/speed_champion.csv",
        "Round 6": "results/speed_round6_best.csv",
        "Sprint": "results/speed_sprint_best.csv"
    }

    fig, ax = plt.subplots()

    for name, path in models.items():

        data = np.genfromtxt(
            path,
            delimiter=",",
            names=True
        )

        distances = np.insert(data["distance"], 0, 0.0)
        times = np.insert(data["time"], 0, 0.0)

        crossings = [0.0]

        for mark in range(10, 101, 10):

            indices = np.where(
                (distances[:-1] < mark) &
                (distances[1:] >= mark)
            )[0]

            if len(indices) == 0:
                break

            i = indices[0]

            fraction = (
                (mark - distances[i]) /
                (distances[i + 1] - distances[i])
            )

            crossing = times[i] + fraction * (
                times[i + 1] - times[i]
            )

            crossings.append(crossing)

        speeds = 10 / np.diff(crossings)
        sections = np.arange(len(speeds)) * 10 + 5

        ax.plot(
            sections,
            speeds,
            marker="o",
            linewidth=2.5 if name == "Champion" else 1.5,
            label=name
        )

    ax.set_title(
        "Running Speed Across the 100m Race",
        fontweight="bold"
    )

    ax.set_xlabel("Race distance (m)")
    ax.set_ylabel("Average section speed (m/game second)")
    ax.set_xticks(range(0, 101, 10))
    ax.legend()

    save(fig, "running_speed.png")


def plot_learning():

    with open("results/qrdqn.monitor.csv") as f:

        rows = list(csv.DictReader(
            line for line in f
            if not line.startswith("#")
        ))

    rewards = np.array([
        float(row["r"]) for row in rows
    ])

    lengths = np.array([
        int(row["l"]) for row in rows
    ])

    successes = np.array([
        row["is_success"].strip().lower()
        in ("true", "1", "1.0")
        for row in rows
    ], dtype=float)

    steps = np.cumsum(lengths)

    window = 100
    kernel = np.ones(window) / window

    rolling_reward = np.convolve(
        rewards, kernel, mode="valid"
    )

    rolling_success = np.convolve(
        successes, kernel, mode="valid"
    ) * 100

    x = steps[window - 1:] / 1_000_000

    fig, ax = plt.subplots()

    ax.plot(x, rolling_success, linewidth=1.8)

    ax.set_title(
        "QR-DQN Training: Learning to Complete QWOP",
        fontweight="bold"
    )

    ax.set_xlabel("Training timesteps (millions)")
    ax.set_ylabel("Success rate (%)")
    ax.set_ylim(0, 105)

    save(fig, "training_success.png")

    fig, ax = plt.subplots()

    ax.plot(x, rolling_reward, linewidth=1.8)

    ax.set_title(
        "QR-DQN Training: Mean Episode Reward",
        fontweight="bold"
    )

    ax.set_xlabel("Training timesteps (millions)")
    ax.set_ylabel("Mean episode reward")

    save(fig, "training_reward.png")


if __name__ == "__main__":

    plot_progression()
    plot_speed()
    plot_learning()

    print("\nAll graphs generated successfully.")

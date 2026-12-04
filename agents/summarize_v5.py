import csv
import numpy as np

from collections import Counter


with open("results/ppo_v5.monitor.csv") as f:

    next(f)
    rows = list(csv.DictReader(f))


progress = np.array([
    float(r["curriculum_progress"])
    for r in rows
])

switches = np.array([
    int(r["valid_switches"])
    for r in rows
])

successes = [
    r for r in rows
    if r["termination_reason"] == "goal_reached"
]

reasons = Counter(
    r["termination_reason"] for r in rows
)


print("\n========== V5 TRAINING SUMMARY ==========")

print(f"Completed episodes: {len(rows)}")
print(f"Average progress: {progress.mean():.3f} m")
print(f"Best progress: {progress.max():.3f} m")

print(f"Successful episodes: {len(successes)}")

print(
    f"Success rate: "
    f"{100 * len(successes) / len(rows):.2f}%"
)

print(f"Average valid switches: {switches.mean():.3f}")
print(f"Maximum valid switches: {switches.max()}")

print(f"Episodes above 1 m: {sum(progress > 1)}")
print(f"Episodes above 2 m: {sum(progress > 2)}")
print(f"Episodes above 3 m: {sum(progress > 3)}")
print(f"Episodes above 4 m: {sum(progress > 4)}")

print("\n========== TERMINATION REASONS ==========")

for reason, count in reasons.most_common():

    print(
        f"{reason}: {count} "
        f"({100 * count / len(rows):.2f}%)"
    )

print("\n========== TOP 5 EPISODES ==========")

for i in np.argsort(progress)[-5:][::-1]:

    print(rows[i])


print("\n========== LAST 100 EPISODES ==========")

recent = rows[-100:]

recent_successes = sum(
    r["termination_reason"] == "goal_reached"
    for r in recent
)

recent_progress = np.array([
    float(r["curriculum_progress"])
    for r in recent
])

print(f"Average progress: {recent_progress.mean():.3f} m")
print(f"Best progress: {recent_progress.max():.3f} m")

print(
    f"Success rate: "
    f"{100 * recent_successes / len(recent):.2f}%"
)

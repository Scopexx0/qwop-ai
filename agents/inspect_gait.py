import numpy as np
import gymnasium as gym
import qwop_gym

BROWSER = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
DRIVER = "/opt/homebrew/bin/chromedriver"

ACTIONS_FILE = "results/best_episode_actions.npy"

BODY_PARTS = [
    "torso",
    "head",
    "leftArm",
    "leftCalf",
    "leftFoot",
    "leftForearm",
    "leftThigh",
    "rightArm",
    "rightCalf",
    "rightFoot",
    "rightForearm",
    "rightThigh",
]

SELECTED_PARTS = [0, 1, 3, 4, 6, 8, 9, 11]


def inspect_state(env, obs, info, step):

    raw = np.asarray(
        env.unwrapped.last_reaction.data
    ).reshape(12, 5)

    normalized = np.asarray(obs).reshape(12, 5)

    torso_x = raw[0, 0]

    print("\n" + "=" * 65)
    print(f"Step: {step}")
    print(f"Distance: {info['distance']:.3f} m")

    print(
        f"\n{'Body part':<14}"
        f"{'Rel. X':>10}"
        f"{'Y':>10}"
        f"{'Angle':>10}"
        f"{'VX':>10}"
        f"{'VY':>10}"
    )

    for i in SELECTED_PARTS:

        x, y, angle, vx, vy = raw[i]

        print(
            f"{BODY_PARTS[i]:<14}"
            f"{x - torso_x:>10.3f}"
            f"{y:>10.3f}"
            f"{angle:>10.3f}"
            f"{vx:>10.3f}"
            f"{vy:>10.3f}"
        )

    saturated_x = np.sum(
        np.abs(normalized[:, 0]) >= 0.9999
    )

    print(f"\nSaturated X positions: {saturated_x}/12")

    print(
        f"Raw foot X difference: "
        f"{raw[4, 0] - raw[9, 0]:.4f}"
    )

    print(
        f"Normalized foot X difference: "
        f"{normalized[4, 0] - normalized[9, 0]:.4f}"
    )


def main():

    actions = np.load(ACTIONS_FILE)

    print(f"Loaded {len(actions)} saved actions.")

    env = gym.make(
        "QWOP-v1",
        browser=BROWSER,
        driver=DRIVER,
        game_in_browser=False,
        reduced_action_set=True,
    )

    milestones = [1, 5, 10, 20, 40, 60]
    reached = set()

    try:

        obs, info = env.reset()

        inspect_state(env, obs, info, 0)

        for step, action in enumerate(actions, start=1):

            if step > 60000:
                break

            obs, reward, terminated, truncated, info = (
                env.step(int(action))
            )

            distance = info["distance"]

            for milestone in milestones:

                if distance >= milestone and milestone not in reached:

                    reached.add(milestone)

                    inspect_state(
                        env, obs, info, step
                    )

            if terminated or truncated:
                break

        print("\n========== FINAL STATE ==========")

        inspect_state(env, obs, info, step)

        print(f"\nSuccess: {info['is_success']}")

    finally:
        env.close()


if __name__ == "__main__":
    main()

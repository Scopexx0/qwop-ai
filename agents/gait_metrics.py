import numpy as np
import gymnasium as gym
import qwop_gym

BROWSER = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
DRIVER = "/opt/homebrew/bin/chromedriver"

ACTIONS_FILE = "results/best_episode_actions.npy"

# Body-part indices
TORSO = 0
HEAD = 1
LEFT_CALF = 3
LEFT_FOOT = 4
LEFT_THIGH = 6
RIGHT_CALF = 8
RIGHT_FOOT = 9
RIGHT_THIGH = 11

# Ignore small foot-position differences.
STRIDE_THRESHOLD = 2.0


def main():

    actions = np.load(ACTIONS_FILE)

    env = gym.make(
        "QWOP-v1",
        browser=BROWSER,
        driver=DRIVER,
        game_in_browser=False,
        reduced_action_set=True,
    )

    records = []
    switches = []
    previous_lead = 0

    try:

        obs, info = env.reset()

        for step, action in enumerate(actions, start=1):

            if step > 60000:
                break

            obs, reward, terminated, truncated, info = (
                env.step(int(action))
            )

            raw = np.asarray(
                env.unwrapped.last_reaction.data
            ).reshape(12, 5)

            torso = raw[TORSO]
            head = raw[HEAD]
            left_foot = raw[LEFT_FOOT]
            right_foot = raw[RIGHT_FOOT]

            foot_gap = left_foot[0] - right_foot[0]

            head_dx = head[0] - torso[0]
            head_dy = head[1] - torso[1]

            posture_angle = np.degrees(
                np.arctan2(head_dx, -head_dy)
            )

            lead = 0

            if foot_gap > STRIDE_THRESHOLD:
                lead = 1

            elif foot_gap < -STRIDE_THRESHOLD:
                lead = -1

            if lead != 0:

                if previous_lead != 0 and lead != previous_lead:

                    switches.append(
                        (step, info["distance"])
                    )

                previous_lead = lead

            records.append([
                step,
                info["time"],
                info["distance"],
                torso[1],
                torso[2],
                head_dy,
                posture_angle,
                left_foot[1],
                right_foot[1],
                foot_gap,
            ])

            if step == 1:

                print("\n========== INITIAL PHYSICAL STATE ==========")

                print(f"Torso Y: {torso[1]:.4f}")
                print(f"Torso angle: {torso[2]:.4f}")
                print(f"Head relative Y: {head_dy:.4f}")
                print(f"Posture angle: {posture_angle:.2f}")
                print(f"Left foot Y: {left_foot[1]:.4f}")
                print(f"Right foot Y: {right_foot[1]:.4f}")

            if terminated or truncated:
                break

        data = np.asarray(records)

        np.savetxt(
            "results/gait_metrics_v2.csv",
            data,
            delimiter=",",
            header=(
                "step,time,distance,torso_y,"
                "torso_angle,head_relative_y,"
                "posture_angle,left_foot_y,"
                "right_foot_y,foot_gap"
            ),
            comments="",
        )

        foot_gaps = data[:, 9]

        left_ahead = np.mean(
            foot_gaps > STRIDE_THRESHOLD
        ) * 100

        right_ahead = np.mean(
            foot_gaps < -STRIDE_THRESHOLD
        ) * 100

        neutral = 100 - left_ahead - right_ahead

        print("\n========== GAIT ANALYSIS ==========")

        print(f"Steps: {step}")
        print(f"Distance: {info['distance']:.3f} m")
        print(f"Time: {info['time']:.3f} s")
        print(f"Success: {info['is_success']}")

        print("\n---------- FOOT POSITION ----------")

        print(f"Left foot ahead: {left_ahead:.2f}%")
        print(f"Right foot ahead: {right_ahead:.2f}%")
        print(f"Neutral position: {neutral:.2f}%")

        print(f"Minimum foot gap: {foot_gaps.min():.4f}")
        print(f"Maximum foot gap: {foot_gaps.max():.4f}")

        print(f"Lead changes: {len(switches)}")

        for switch_step, distance in switches[:30]:

            print(
                f"Lead change at step {switch_step}"
                f" | Distance: {distance:.3f} m"
            )

        print("\n---------- BODY POSTURE ----------")

        print(f"Initial torso Y: {data[0, 3]:.4f}")
        print(f"Average torso Y: {data[:, 3].mean():.4f}")
        print(f"Minimum torso Y: {data[:, 3].min():.4f}")
        print(f"Maximum torso Y: {data[:, 3].max():.4f}")

        print(
            f"Average absolute posture angle: "
            f"{np.abs(data[:, 6]).mean():.2f} degrees"
        )

        print("\nSaved: results/gait_metrics_v2.csv")

    finally:
        env.close()


if __name__ == "__main__":
    main()

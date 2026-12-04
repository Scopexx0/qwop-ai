import sys
import csv
import inspect
import pathlib
import numpy as np
import qwop_gym

from itertools import groupby
from qwop_gym.envs.v1.qwop_env import Reaction
from ppo_agent_v5 import make_env


ROOT = pathlib.Path(inspect.getfile(qwop_gym)).parent
JS_FILE = ROOT / "envs/v1/game/extensions.js"

BACKUP = JS_FILE.with_name(
    "extensions.js.contact-probe.bak"
)

CONTACT_PATCH = """
    // QWOP CONTACT DIAGNOSTIC

    const world = CORE.game.m_world;

    if (world && "m_contactList" in world) {

        byte1 |= 128;

        for (
            let c = world.m_contactList;
            c != null;
            c = c.m_next
        ) {

            if (
                !c.isTouching() ||
                !c.isEnabled() ||
                c.isSensor()
            ) continue;

            const a = c.getFixtureA()
                .getBody().getUserData();

            const b = c.getFixtureB()
                .getBody().getUserData();

            let part = null;

            if (a === "track") part = b;
            if (b === "track") part = a;

            if (part === "leftFoot") byte1 |= 8;
            if (part === "rightFoot") byte1 |= 16;
            if (part === "leftCalf") byte1 |= 32;
            if (part === "rightCalf") byte1 |= 64;
        }
    }

"""


def patch_javascript():

    if BACKUP.exists():
        raise RuntimeError(
            "Backup already exists. Restore it first."
        )

    original = JS_FILE.read_bytes()

    anchor = b"    dv.setUint8(1, byte1);"

    if original.count(anchor) != 1:
        raise RuntimeError(
            "Could not uniquely identify insertion point."
        )

    BACKUP.write_bytes(original)

    patched = original.replace(
        anchor,
        CONTACT_PATCH.encode() + anchor,
        1
    )

    JS_FILE.write_bytes(patched)

    print("Temporary contact instrumentation installed.")


def restore_javascript():

    if BACKUP.exists():

        BACKUP.replace(JS_FILE)

        print("Original JavaScript restored.")


# Preserve the raw observation flags in Python.

original_init = Reaction.__init__


def patched_init(self, flags, *args, **kwargs):

    original_init(self, flags, *args, **kwargs)

    self.raw_flags = int(flags)


def analyze(env, name, actions, seed):

    print(f"\n========== {name.upper()} ==========")

    obs, info = env.reset(seed=seed)

    start_distance = info["distance"]

    records = []
    states = []

    for step, action in enumerate(actions, start=1):

        obs, reward, terminated, truncated, info = (
            env.step(int(action))
        )

        reaction = env.unwrapped.last_reaction
        flags = reaction.raw_flags

        if not flags & 128:

            raise RuntimeError(
                "Contact instrumentation not detected."
            )

        left = int(bool(flags & 8))
        right = int(bool(flags & 16))

        left_calf = int(bool(flags & 32))
        right_calf = int(bool(flags & 64))

        raw = np.asarray(reaction.data).reshape(12, 5)

        foot_gap = raw[4, 0] - raw[9, 0]

        if left and right:
            state = "BOTH"

        elif left:
            state = "LEFT"

        elif right:
            state = "RIGHT"

        else:
            state = "AIR"

        states.append(state)

        records.append([
            step,
            info["time"],
            info["distance"] - start_distance,
            left,
            right,
            left_calf,
            right_calf,
            raw[0, 1],
            foot_gap
        ])

        if terminated or truncated:
            break

    data = np.asarray(records)

    filename = f"results/contacts_{name}.csv"

    with open(filename, "w", newline="") as f:

        writer = csv.writer(f)

        writer.writerow([
            "step",
            "time",
            "progress",
            "left_contact",
            "right_contact",
            "left_calf_contact",
            "right_calf_contact",
            "torso_y",
            "foot_gap"
        ])

        writer.writerows(records)

    print(f"Steps: {len(records)}")
    print(f"Progress: {data[-1, 2]:.3f} m")

    print("\n---------- CONTACT DISTRIBUTION ----------")

    for state in ["LEFT", "RIGHT", "BOTH", "AIR"]:

        percentage = 100 * states.count(state) / len(states)

        print(f"{state}: {percentage:.2f}%")

    print(
        f"Left calf contact: "
        f"{100 * data[:, 5].mean():.2f}%"
    )

    print(
        f"Right calf contact: "
        f"{100 * data[:, 6].mean():.2f}%"
    )

    # Identify new foot contacts after the initial state.

    left_landings = np.where(
        np.diff(data[:, 3]) == 1
    )[0] + 1

    right_landings = np.where(
        np.diff(data[:, 4]) == 1
    )[0] + 1

    print("\n---------- LANDINGS ----------")

    print(f"Left foot landings: {len(left_landings)}")
    print(f"Right foot landings: {len(right_landings)}")

    events = []

    for i in range(1, len(data)):

        l = data[i, 3] > data[i - 1, 3]
        r = data[i, 4] > data[i - 1, 4]

        if l or r:

            side = "BOTH" if l and r else (
                "LEFT" if l else "RIGHT"
            )

            events.append(side)

            print(
                f"Step {int(data[i, 0])} | "
                f"{side} landing | "
                f"Progress: {data[i, 2]:.3f} m"
            )

    print("Landing sequence:", " -> ".join(events))

    print("\n---------- CONTACT PHASES ----------")

    phases = [
        (state, len(list(group)))
        for state, group in groupby(states)
    ]

    for state, duration in phases[:40]:

        print(f"{state}: {duration} steps")

    print(f"\nSaved: {filename}")

    return data


def main():

    if "--restore" in sys.argv:

        restore_javascript()
        return

    if BACKUP.exists():

        raise RuntimeError(
            "Existing backup detected. Run with --restore first."
        )

    env = None

    try:

        patch_javascript()

        Reaction.__init__ = patched_init

        env = make_env()

        # Validate contact detection on a standing runner.

        standing = analyze(
            env,
            "standing",
            np.zeros(150, dtype=np.int64),
            seed=42
        )

        if not np.any(standing[:, 3:5]):

            raise RuntimeError(
                "No foot contacts detected during standing test."
            )

        # Replay both saved V5 policies.

        for mode in ["deterministic", "stochastic"]:

            with np.load(
                f"results/v5_best_{mode}.npz"
            ) as recording:

                expected = float(
                    recording["progress"].item()
                )

                data = analyze(
                    env,
                    mode,
                    recording["actions"],
                    int(recording["seed"].item())
                )

                print(f"Expected progress: {expected:.3f} m")

                print(
                    f"Replay difference: "
                    f"{abs(data[-1, 2] - expected):.6f} m"
                )

    finally:

        try:

            if env is not None:
                env.close()

        finally:

            Reaction.__init__ = original_init
            restore_javascript()


if __name__ == "__main__":
    main()

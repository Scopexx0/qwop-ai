import sys
import numpy as np
import gymnasium as gym

from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback

from ppo_agent_v3 import make_env as make_v3_env

from inspect_contacts import (
    Reaction,
    patched_init,
    original_init,
    patch_javascript,
    restore_javascript,
    BACKUP,
)

TARGET_PROGRESS = 1.0
TARGET_TRANSFERS = 2

MIN_CONTACT_STEPS = 5
MIN_FOOT_GAP = 2.0
MIN_TRANSFER_PROGRESS = 0.15

MAX_TORSO_Y = 1.5
LOW_POSTURE_LIMIT = 60
MAX_STEPS = 1500

TOTAL_TIMESTEPS = 100_000


class ContactGaitWrapper(gym.Wrapper):

    def reset(self, **kwargs):

        obs, info = self.env.reset(**kwargs)

        self.start_distance = info["distance"]
        self.previous_distance = info["distance"]

        self.steps = 0
        self.low_posture_steps = 0

        self.candidate = 0
        self.contact_duration = 0

        self.last_support = 0
        self.last_support_distance = info["distance"]

        self.transfers = 0
        self.support_sequence = []

        return obs, info

    def step(self, action):

        obs, _, terminated, truncated, info = (
            self.env.step(action)
        )

        self.steps += 1

        reaction = self.env.unwrapped.last_reaction
        flags = reaction.raw_flags

        if not flags & 128:
            raise RuntimeError(
                "Contact instrumentation missing."
            )

        left = bool(flags & 8)
        right = bool(flags & 16)
        calf_contact = bool(flags & (32 | 64))

        raw = np.asarray(reaction.data).reshape(12, 5)

        torso_y = raw[0, 1]
        foot_gap = raw[4, 0] - raw[9, 0]

        distance = info["distance"]

        progress = distance - self.previous_distance
        total_progress = distance - self.start_distance

        # Forward movement reward
        previous_progress = (
            self.previous_distance - self.start_distance
        )

        reward = 2.0 * (
            min(total_progress, TARGET_PROGRESS)
            - min(previous_progress, TARGET_PROGRESS)
        )

        # Detect qualifying exclusive support
        candidate = 0

        eligible = (
            not calf_contact
            and torso_y <= MAX_TORSO_Y
            and raw[1, 1] < torso_y
            and not terminated
            and not truncated
        )

        if eligible:

            if left and not right:
                if foot_gap >= MIN_FOOT_GAP:
                    candidate = 1

            elif right and not left:
                if foot_gap <= -MIN_FOOT_GAP:
                    candidate = -1

        # Require persistent contact
        if candidate == 0:

            self.candidate = 0
            self.contact_duration = 0

        elif candidate == self.candidate:

            self.contact_duration += 1

        else:

            self.candidate = candidate
            self.contact_duration = 1

        # Register a support transfer
        if self.contact_duration >= MIN_CONTACT_STEPS:

            side = "LEFT" if candidate == 1 else "RIGHT"

            if self.last_support == 0:

                self.last_support = candidate
                self.last_support_distance = distance
                self.support_sequence.append(side)

            elif candidate != self.last_support:

                transfer_progress = (
                    distance - self.last_support_distance
                )

                if transfer_progress >= MIN_TRANSFER_PROGRESS:

                    self.transfers += 1
                    reward += 1.5

                    self.last_support = candidate
                    self.last_support_distance = distance
                    self.support_sequence.append(side)

        # Prevent sustained low posture
        if torso_y > MAX_TORSO_Y:

            self.low_posture_steps += 1

        else:

            self.low_posture_steps = 0

        # Termination conditions
        success = False
        reason = "running"

        if terminated or truncated:

            reward -= 5.0
            reason = "native_game_end"

        elif self.low_posture_steps >= LOW_POSTURE_LIMIT:

            terminated = True
            reward -= 5.0
            reason = "low_posture"

        elif (
            self.transfers >= TARGET_TRANSFERS
            and total_progress >= TARGET_PROGRESS
            and eligible
        ):

            terminated = True
            success = True
            reward += 5.0
            reason = "gait_goal_reached"

        elif self.steps >= MAX_STEPS:

            terminated = True
            reward -= 5.0
            reason = "curriculum_timeout"

        self.previous_distance = distance

        info["is_success"] = success
        info["progress"] = total_progress
        info["support_transfers"] = self.transfers
        info["support_sequence"] = " -> ".join(
            self.support_sequence
        )
        info["termination_reason"] = reason

        return (
            obs,
            float(reward),
            terminated,
            truncated,
            info
        )


def make_env():

    return ContactGaitWrapper(make_v3_env())


def test_actions(env, name, actions, seed=None):

    print(f"\n========== {name} ==========")

    obs, info = env.reset(seed=seed)

    total_reward = 0.0

    for step, action in enumerate(actions, start=1):

        obs, reward, terminated, truncated, info = (
            env.step(int(action))
        )

        total_reward += reward

        if terminated or truncated:
            break

    print(f"Steps: {step}")
    print(f"Progress: {info['progress']:.3f} m")
    print(f"Transfers: {info['support_transfers']}")
    print(f"Sequence: {info['support_sequence']}")
    print(f"Reward: {total_reward:.4f}")
    print(f"Success: {info['is_success']}")
    print(f"Reason: {info['termination_reason']}")


def validate():

    env = make_env()

    try:

        test_actions(
            env,
            "STANDING",
            np.zeros(1500, dtype=np.int64),
            seed=42
        )

        test_actions(
            env,
            "V2 LUNGE",
            np.load("results/best_episode_actions.npy")
        )

        for mode in ["deterministic", "stochastic"]:

            with np.load(
                f"results/v5_best_{mode}.npz"
            ) as recording:

                test_actions(
                    env,
                    f"V5 {mode.upper()}",
                    recording["actions"],
                    seed=int(recording["seed"].item())
                )

    finally:

        env.close()


def train():

    env = Monitor(
        make_env(),
        filename="results/ppo_v6.monitor.csv",
        info_keywords=(
            "distance",
            "progress",
            "support_transfers",
            "termination_reason",
            "is_success",
        ),
    )

    try:

        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=64,
            n_epochs=10,
            gamma=0.999,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.01,
            verbose=1,
            seed=42,
            tensorboard_log="./ppo_logs_v6/",
        )

        checkpoint = CheckpointCallback(
            save_freq=10_000,
            save_path="./models/",
            name_prefix="ppo_qwop_v6",
        )

        model.learn(
            total_timesteps=TOTAL_TIMESTEPS,
            callback=checkpoint
        )

        model.save("models/ppo_qwop_v6_final")

        print("Saved: models/ppo_qwop_v6_final.zip")

    finally:

        env.close()


def main():

    if BACKUP.exists():
        raise RuntimeError(
            "Restore the existing JavaScript backup first."
        )

    try:

        patch_javascript()

        Reaction.__init__ = patched_init

        if "--train" in sys.argv:

            train()

        else:

            validate()

    finally:

        Reaction.__init__ = original_init
        restore_javascript()


if __name__ == "__main__":
    main()

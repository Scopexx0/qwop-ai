from analyze_speed import analyze
from qrdqn_agent import make_env


def main():

    env = make_env()

    try:
        analyze(
            env,
            "champion_recheck",
            "models/qrdqn_finetuned_v5/qrdqn_ft_6275000_steps.zip"
        )

        analyze(
            env,
            "sprint_best",
            "models/qrdqn_sprint_v1/qrdqn_sprint_7550000_steps.zip"
        )

    finally:
        env.close()


if __name__ == "__main__":
    main()

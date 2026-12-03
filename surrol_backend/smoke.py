"""Check one simulator reset and one action without loading a learner."""

import argparse

from surrol_backend.peg_transfer import PegTransferEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--obs", choices=("state", "rgb"), default="rgb")
    args = parser.parse_args()
    env = PegTransferEnv(observation=args.obs, horizon=1)
    try:
        obs, _ = env.reset(seed=1)
        assert env.observation_space.contains(obs)
        obs, reward, _, truncated, info = env.step(env.oracle_action())
        assert env.observation_space.contains(obs)
        assert truncated and reward == info["stage"]
        print(f"PegTransfer {args.obs} reset and step passed")
    finally:
        env.close()


if __name__ == "__main__":
    main()

"""اجرای مستقیم ارزیابی checkpoint آموزش‌دیده."""

from __future__ import annotations

import argparse

from hilac_dlm.experiments.runner import evaluate_hilac, summarize_evaluation
from hilac_dlm.utils.config import load_yaml


def main() -> None:
    """checkpoint را بارگذاری کرده و معیارهای اصلی را چاپ می‌کند."""
    parser = argparse.ArgumentParser(description="ارزیابی HiLAC-DLM")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--episodes", type=int, default=1)
    args = parser.parse_args()

    config = load_yaml(args.config)
    frame = evaluate_hilac(
        config,
        args.checkpoint,
        synthetic=args.synthetic,
        episodes=args.episodes,
    )
    print(summarize_evaluation(frame))


if __name__ == "__main__":
    main()

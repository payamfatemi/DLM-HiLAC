"""اجرای مستقیم آموزش HiLAC-DLM بدون نیاز به subcommand اصلی."""

from __future__ import annotations

import argparse

from hilac_dlm.experiments.runner import train_hilac
from hilac_dlm.utils.config import load_yaml


def main() -> None:
    """آرگومان‌های ساده را خوانده و آموزش را شروع می‌کند."""
    parser = argparse.ArgumentParser(description="آموزش HiLAC-DLM")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--checkpoint")
    args = parser.parse_args()

    config = load_yaml(args.config)
    _, frame = train_hilac(
        config,
        synthetic=args.synthetic,
        training_steps=args.steps,
        checkpoint_path=args.checkpoint,
    )
    print(f"آموزش تمام شد. تعداد گام‌های ثبت‌شده: {len(frame)}")


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
from pathlib import Path

from .data.shanghai import preprocess_shanghai_csv
from .experiments.plots import plot_scenario
from .experiments.runner import (
    evaluate_baseline,
    evaluate_hilac,
    run_scenario,
    summarize_evaluation,
    train_hilac,
)
from .utils.config import load_yaml


def _print_summary(summary: dict[str, float]) -> None:
    """خلاصه معیارها را به شکل خوانا در ترمینال چاپ می‌کند."""
    print(f"تازگی داده: {summary['freshness']:.6f}")
    print(f"تأخیر انتهابه‌انتها: {summary['delay']:.6f} ثانیه")
    print(f"مصرف انرژی: {summary['energy']:.6f} ژول")
    print(f"ترافیک: {summary['traffic']:.6f} مگابایت")
    print(f"فشار ذخیره‌سازی: {summary['storage_pressure']:.6f}")
    print(f"قابلیت اطمینان: {summary['reliability']:.6f}")


def build_parser() -> argparse.ArgumentParser:
    """پارسر خط فرمان پروژه را می‌سازد."""
    parser = argparse.ArgumentParser(
        prog="hilac-dlm",
        description="اجرای شبیه‌ساز و عامل HiLAC-DLM",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    preprocess = sub.add_parser("preprocess", help="پیش‌پردازش Shanghai Telecom")
    preprocess.add_argument("--input", required=True)
    preprocess.add_argument("--output", required=True)
    preprocess.add_argument("--slot-minutes", type=int, default=10)

    train = sub.add_parser("train", help="آموزش HiLAC-DLM")
    train.add_argument("--config", default="configs/default.yaml")
    train.add_argument("--synthetic", action="store_true")
    train.add_argument("--training-steps", type=int)
    train.add_argument("--checkpoint")

    evaluate = sub.add_parser("evaluate", help="ارزیابی checkpoint")
    evaluate.add_argument("--config", default="configs/default.yaml")
    evaluate.add_argument("--checkpoint", required=True)
    evaluate.add_argument("--synthetic", action="store_true")
    evaluate.add_argument("--episodes", type=int)
    evaluate.add_argument("--output", default="results/raw/evaluation_hilac.csv")

    baseline = sub.add_parser("baseline", help="اجرای baseline")
    baseline.add_argument("--config", default="configs/default.yaml")
    baseline.add_argument("--method", required=True, choices=["lyadrl", "brps", "random"])
    baseline.add_argument("--synthetic", action="store_true")
    baseline.add_argument("--episodes", type=int)
    baseline.add_argument("--output")

    scenario = sub.add_parser("scenario", help="اجرای یکی از سناریوهای فصل چهارم")
    scenario.add_argument("--config", default="configs/default.yaml")
    scenario.add_argument("--scenario", required=True)
    scenario.add_argument("--checkpoint", required=True)
    scenario.add_argument("--synthetic", action="store_true")

    return parser


def main() -> None:
    """نقطه ورود اصلی برنامه خط فرمان."""
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "preprocess":
        frame = preprocess_shanghai_csv(args.input, args.output, args.slot_minutes)
        print(f"پیش‌پردازش تمام شد. تعداد رکورد خروجی: {len(frame)}")
        print(f"فایل خروجی: {args.output}")
        return

    config = load_yaml(args.config)

    if args.command == "train":
        _, frame = train_hilac(
            config,
            synthetic=args.synthetic,
            training_steps=args.training_steps,
            checkpoint_path=args.checkpoint,
        )
        checkpoint = args.checkpoint or config["training"]["checkpoint_path"]
        print(f"آموزش تمام شد. تعداد گام ثبت‌شده: {len(frame)}")
        print(f"checkpoint: {checkpoint}")
        return

    if args.command == "evaluate":
        frame = evaluate_hilac(
            config,
            args.checkpoint,
            synthetic=args.synthetic,
            episodes=args.episodes,
        )
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(output, index=False)
        _print_summary(summarize_evaluation(frame))
        print(f"خروجی کامل: {output}")
        return

    if args.command == "baseline":
        frame = evaluate_baseline(
            config,
            args.method,
            synthetic=args.synthetic,
            episodes=args.episodes,
        )
        output = Path(args.output or f"results/raw/evaluation_{args.method}.csv")
        output.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(output, index=False)
        _print_summary(summarize_evaluation(frame))
        print(f"خروجی کامل: {output}")
        return

    if args.command == "scenario":
        scenario_cfg = load_yaml(args.scenario)
        frame = run_scenario(
            config,
            scenario_cfg,
            args.checkpoint,
            synthetic=args.synthetic,
        )
        paths = plot_scenario(
            frame,
            scenario_cfg["name"],
            Path(config["experiment"]["output_dir"]) / "figures",
        )
        print(f"سناریو تمام شد. تعداد ردیف نتایج: {len(frame)}")
        for path in paths:
            print(f"نمودار: {path}")
        return


if __name__ == "__main__":
    main()

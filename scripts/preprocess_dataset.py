"""اجرای مستقیم پیش‌پردازش Shanghai Telecom."""

from __future__ import annotations

import argparse

from hilac_dlm.data.shanghai import preprocess_shanghai_csv


def main() -> None:
    """CSV خام را به workload trace تبدیل می‌کند."""
    parser = argparse.ArgumentParser(description="پیش‌پردازش Shanghai Telecom")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--slot-minutes", type=int, default=10)
    args = parser.parse_args()

    frame = preprocess_shanghai_csv(args.input, args.output, args.slot_minutes)
    print(f"تعداد ردیف خروجی: {len(frame)}")


if __name__ == "__main__":
    main()

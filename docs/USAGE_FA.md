# راهنمای استفاده فارسی

## مسیر پیشنهادی اجرای پروژه

ترتیب مناسب کار به این صورت است:

1. اجرای تست‌ها
2. اجرای Synthetic smoke test
3. پیش‌پردازش Shanghai Telecom
4. آموزش HiLAC-DLM
5. ارزیابی مدل آموزش‌دیده
6. اجرای baselineها
7. اجرای چهار سناریوی فصل چهارم
8. تولید CSV و نمودار
9. انتقال اعداد واقعی به پایان‌نامه

## آموزش HiLAC-DLM

```bash
hilac-dlm train \
  --config configs/default.yaml \
  --synthetic
```

برای تغییر تعداد گام آموزش بدون ویرایش YAML:

```bash
hilac-dlm train \
  --config configs/default.yaml \
  --synthetic \
  --training-steps 5000
```

## ارزیابی مدل

```bash
hilac-dlm evaluate \
  --config configs/default.yaml \
  --checkpoint checkpoints/hilac_dlm.pt \
  --synthetic \
  --episodes 5
```

## ارزیابی baselineها

```bash
hilac-dlm baseline \
  --config configs/default.yaml \
  --method lyadrl \
  --synthetic
```

یا:

```bash
hilac-dlm baseline \
  --config configs/default.yaml \
  --method brps \
  --synthetic
```

## اجرای سناریو

مثال نرخ ورود:

```bash
hilac-dlm scenario \
  --config configs/default.yaml \
  --scenario configs/scenarios/arrival_rate.yaml \
  --checkpoint checkpoints/hilac_dlm.pt \
  --synthetic
```

خروجی شامل CSV تجمیع‌شده و نمودار در پوشه `results/` خواهد بود.

## استفاده از trace واقعی

پس از پیش‌پردازش، `--synthetic` را حذف کنید:

```bash
hilac-dlm train --config configs/default.yaml
```

## تغییر پارامترها

بیشتر پارامترهای پایان‌نامه در `configs/default.yaml` متمرکز هستند. بهتر است برای هر سری آزمایش یک نسخه جداگانه از YAML نگه دارید تا نتایج قابل تکرار باشند.

## Seed و تکرارپذیری

در بخش `experiment.seeds` چند seed تعریف شده است. برای نتایج نهایی بهتر است هر نقطه سناریو با چند seed اجرا و میانگین و انحراف معیار گزارش شود.

## تفسیر خروجی‌ها

فایل CSV هر اجرا معمولاً شامل این ستون‌ها است:

- `step`
- `reward`
- `freshness`
- `delay`
- `energy`
- `traffic`
- `storage_pressure`
- `reliability`
- `active_batches`

برای فصل چهارم، سه ستون اصلی `freshness`، `delay` و `energy` مستقیماً به سه معیار اصلی گزارش‌شده مربوط هستند.

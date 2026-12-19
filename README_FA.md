# پیاده‌سازی پژوهشی HiLAC-DLM

این مخزن یک پیاده‌سازی ماژولار و قابل اجرا از چارچوب **HiLAC-DLM** برای مدیریت تطبیقی چرخه عمر داده در محیط‌های **IoT–Edge–Cloud** است. ساختار کد بر اساس فصل سوم و چهارم پایان‌نامه طراحی شده و اجزای اصلی روش شامل **PPO، معماری Actor–Critic، رمزگذار زمانی GRU، فضای کنش سلسله‌مراتبی، Action Masking، انتخاب Top-K، صف‌های مجازی Lyapunov، GAE و دروازه بازپیکربندی** را پوشش می‌دهد.

> نکته مهم پژوهشی: این مخزن، کد رسمی مقالات LYADRL و BRPS نیست. دو baseline داخل پروژه، بازپیاده‌سازی پژوهشی و سازگار با محیط مشترک این پروژه هستند. برای ادعای «بازتولید دقیق» نتایج مقاله‌های مرجع باید کد رسمی نویسندگان یا تمام جزئیات پارامترهای آن‌ها در دسترس باشد.

## قابلیت‌های اصلی

- شبیه‌ساز سه‌لایه IoT، Edge و Cloud
- پشتیبانی از Trace-driven Simulation
- بارگذاری و پیش‌پردازش Shanghai Telecom
- حالت Synthetic برای تست و اجرای سریع بدون دیتاست واقعی
- Micro-batching جریان داده
- محاسبه Age، Freshness، Utility و Context-aware Utility
- امتیاز سازگاری Data–Node
- انتخاب Top-K با Waiting Debt برای کاهش starvation
- فضای کنش چندبخشی شامل:
  - Retain
  - Process
  - Transfer
  - Archive
  - Discard
  - مقصد
  - سطح کاهش حجم
  - کلاس نگهداشت
  - تعداد نسخه
- اعمال Hard Constraint قبل از نمونه‌گیری اقدام
- کنترل قیود بلندمدت با Lyapunov virtual queues
- PPO با GAE و Rollout Buffer
- GRU برای نگهداری وابستگی زمانی
- Trigger / Gain / Hysteresis / Dwell-time برای کنترل مهاجرت و تکثیر
- سه معیار اصلی فصل ارزیابی:
  - Data Freshness
  - End-to-End Delay
  - Energy Consumption
- اجرای سناریوهای:
  - نرخ ورود داده
  - ظرفیت ذخیره‌سازی Edge
  - پهنای باند
  - تأخیر شبکه
- ذخیره checkpoint، CSV و نمودار
- تست واحد برای روابط اصلی مدل

## شروع سریع

برای نصب:

```bash
python -m venv .venv
```

در ویندوز:

```powershell
.venv\Scripts\activate
```

سپس:

```bash
python -m pip install --upgrade pip
pip install -e .
```

اجرای تست‌ها:

```bash
pytest -q
```

اجرای یک آموزش سریع با trace مصنوعی:

```bash
hilac-dlm train --config configs/default.yaml --synthetic
```

ارزیابی checkpoint:

```bash
hilac-dlm evaluate \
  --config configs/default.yaml \
  --checkpoint checkpoints/hilac_dlm.pt \
  --synthetic
```

اجرای سناریوی نرخ ورود:

```bash
hilac-dlm scenario \
  --config configs/default.yaml \
  --scenario configs/scenarios/arrival_rate.yaml \
  --checkpoint checkpoints/hilac_dlm.pt \
  --synthetic
```

## ساختار پروژه

```text
hilac_dlm_codebase/
├── configs/               تنظیمات پایه و سناریوها
├── data/                  داده خام و پردازش‌شده
├── docs/                  راهنمای نصب و استفاده فارسی
├── scripts/               اسکریپت‌های ساده برای اجرای مستقیم
├── src/hilac_dlm/
│   ├── agents/            شبکه‌های عصبی، PPO و baselineها
│   ├── core/              روابط مدل، قیدها، Top-K، Lyapunov و بازپیکربندی
│   ├── data/              دیتاست و workload trace
│   ├── envs/              محیط IoT–Edge–Cloud
│   ├── experiments/       آموزش، ارزیابی، سناریوها و نمودار
│   └── utils/             تنظیمات و reproducibility
└── tests/                 تست‌های واحد
```

## درباره Shanghai Telecom

فایل اصلی Shanghai Telecom به دلیل اینکه همراه این درخواست ارائه نشده است، داخل مخزن قرار نگرفته است. پروژه می‌تواند با حالت Synthetic کاملاً اجرا شود. برای استفاده از trace واقعی، CSV را داخل این مسیر قرار دهید:

```text
data/raw/shanghai_telecom/
```

سپس آن را پیش‌پردازش کنید. نمونه:

```bash
hilac-dlm preprocess \
  --input data/raw/shanghai_telecom/telecom.csv \
  --output data/processed/shanghai_workload.parquet \
  --slot-minutes 10
```

Loader چند نام متداول ستون را به‌صورت خودکار تشخیص می‌دهد. اگر نام ستون‌ها متفاوت باشد می‌توانید فایل CSV را قبل از اجرا rename کنید یا تابع نگاشت ستون‌ها را در `src/hilac_dlm/data/shanghai.py` توسعه دهید.

## اصل مهم در نتایج پایان‌نامه

کد عمداً از درج نتایج از پیش‌ساخته جلوگیری می‌کند. نتایج، CSVها و نمودارها باید از اجرای واقعی شبیه‌ساز تولید شوند. این موضوع برای جلوگیری از ناسازگاری میان متن فصل چهارم و اجرای واقعی پروژه مهم است.

## راهنماها

- نصب کامل: `docs/SETUP_FA.md`
- راهنمای استفاده: `docs/USAGE_FA.md`
- راهنمای معماری و نگاشت پایان‌نامه به کد: `docs/ARCHITECTURE_FA.md`

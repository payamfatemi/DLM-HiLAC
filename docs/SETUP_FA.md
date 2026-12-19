# راهنمای نصب فارسی

## 1. پیش‌نیازها

پیشنهاد می‌شود از Python 3.11 یا 3.12 استفاده کنید. اجرای CPU برای تست و شبیه‌سازی‌های کوچک کافی است؛ برای آموزش طولانی‌تر PPO استفاده از GPU انویدیا و نسخه CUDA-compatible از PyTorch مفید است ولی اجباری نیست.

## 2. ساخت محیط مجازی در ویندوز

در PowerShell وارد پوشه پروژه شوید:

```powershell
cd path\to\hilac_dlm_codebase
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e .
```

اگر PowerShell اجازه اجرای Activate.ps1 نداد، فقط برای همان پنجره این دستور را اجرا کنید:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

سپس دوباره محیط را فعال کنید.

## 3. نصب با requirements.txt

در صورت تمایل:

```bash
pip install -r requirements.txt
pip install -e . --no-deps
```

## 4. بررسی نصب

```bash
python -c "import torch, numpy, pandas; import hilac_dlm; print('OK')"
```

سپس:

```bash
pytest -q
```

## 5. اجرای بدون دیتاست واقعی

برای مطمئن شدن از سلامت سیستم، ابتدا از trace مصنوعی استفاده کنید:

```bash
hilac-dlm train --config configs/default.yaml --synthetic --training-steps 1024
```

اگر اجرا صحیح باشد فایل checkpoint در `checkpoints/` و لاگ‌ها در `results/raw/` ذخیره می‌شوند.

## 6. استفاده از GPU

پروژه به طور خودکار CUDA را در صورت موجود بودن انتخاب می‌کند. برای بررسی:

```bash
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

اگر CUDA در دسترس نیست، پروژه روی CPU اجرا می‌شود.

## 7. اضافه کردن Shanghai Telecom

فایل داده را در مسیر زیر قرار دهید:

```text
data/raw/shanghai_telecom/
```

پیش‌پردازش:

```bash
hilac-dlm preprocess \
  --input data/raw/shanghai_telecom/telecom.csv \
  --output data/processed/shanghai_workload.parquet \
  --slot-minutes 10
```

سپس در `configs/default.yaml` مقدار `data.processed_path` را بررسی کنید.

## 8. خطاهای رایج

### خطای ModuleNotFoundError

معمولاً پروژه به صورت editable نصب نشده است:

```bash
pip install -e .
```

### خطای pyarrow

```bash
pip install pyarrow
```

### کمبود حافظه GPU

در `configs/default.yaml` مقادیر زیر را کمتر کنید:

- `training.rollout_size`
- `training.minibatch_size`
- `model.hidden_dim`
- `environment.top_k`

### کند بودن شبیه‌سازی

برای تست اولیه مقدار `environment.simulation_steps` و `training.total_steps` را کاهش دهید.

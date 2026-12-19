# نگاشت معماری پایان‌نامه به کد

## مدل داده

`core/entities.py` شامل موجودیت‌های DataBatch، NodeState، LifecycleAction و enumهای مربوط به عملیات چرخه عمر است.

## روابط ریاضی

`core/models.py` روابط تازگی، مطلوبیت، سازگاری داده–گره، تأخیر، انرژی، قابلیت اطمینان و هزینه لحظه‌ای را پیاده‌سازی می‌کند.

## Top-K

`core/selection.py` امتیاز فوریت را با توجه به اولویت، سن، فشار ذخیره‌سازی، تقاضا و Waiting Debt محاسبه می‌کند.

## Action Masking

`core/constraints.py` قیدهای سخت مانند ظرفیت، حریم خصوصی، دسترس‌پذیری و محدودیت‌های قابلیت اطمینان را پیش از انتخاب اقدام اعمال می‌کند.

## Lyapunov

`core/lyapunov.py` صف‌های مجازی انرژی، ترافیک و تازگی را نگهداری می‌کند و فشار قید را به تابع پاداش اضافه می‌کند.

## عامل یادگیرنده

`agents/networks.py` شامل GRU، Actor چندسر و Critic است. `agents/ppo.py` شامل Rollout Buffer، GAE و PPO است.

## بازپیکربندی

`core/reconfiguration.py` منطق Trigger، Gain، Hysteresis، Migration Budget و Dwell Time را اعمال می‌کند.

## محیط

`envs/iot_edge_cloud.py` حلقه کامل شبیه‌سازی را اجرا می‌کند و تنها محل اصلی تغییر وضعیت سیستم است.

## Baselineها

`agents/baselines.py` دو baseline پژوهشی سازگار با محیط مشترک را ارائه می‌کند. این‌ها جایگزین کد رسمی مقاله‌های مرجع نیستند.

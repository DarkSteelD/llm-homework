# ДЗ2: оптимизация обучения и коммуникации

## Кольцевые коммуникации

`collectives.py` реализует сумму через `ring_reduce_scatter`, `ring_all_gather` и `ring_all_reduce`. Входные тензоры сохраняются. Reduce-scatter требует, чтобы размер тензора делился на число процессов.

Исходные проверки `check.py` прошли на 1, 2, 3 и 4 процессах CPU/Gloo с размерами частей 1, 7 и 31. В `communications.ipynb` сохранены реальные выводы проверок на 2 и 4 процессах. Для локального запуска на Mac добавлен `--local-addr=127.0.0.1`.

## Оптимизация обучения

Главная метрика — полезные токены в секунду из `summary.json`, рассчитанные кодом шаблона. Модель, данные, split, BF16, optimizer, learning rate, scheduler, seed и способ подсчёта метрик сохраняются. Базовый и итоговый запуски должны длиться по 300 секунд на одной A100; короткие проверки конфигураций — 75 секунд.

Для ДЗ2 используются данные из его собственного шаблона: абзацы первых 50500 статей Wikipedia, первые 500 статей относятся к validation. Подготовленные данные ДЗ1 здесь не используются. GPU-эксперименты ДЗ2 пока не выполнялись.


Подготовлены шесть конфигураций. Эффективный batch во всех случаях равен 64 примерам; LR, warmup и остальные общие настройки шаблона не меняются.

| Имя | Изменение относительно baseline | Длительность |
|---|---|---:|
| `baseline` | SDPA, batch 32 × accumulation 2 | 300 с |
| `batch64` | Batch 64 × accumulation 1 | 75 с |
| `fa2` | FlashAttention 2 | 75 с |
| `liger` | Liger Kernel | 75 с |
| `fa2-packing` | FlashAttention 2 + packing BFD | 75 с |
| `fa2-packing-liger` | FlashAttention 2 + packing BFD + Liger | 75 с |

Batch меняет размер микробатча, FA2 — вычисление attention, Liger — реализацию операций модели, packing уменьшает padding. BFD в TRL включает padding-free обработку; это фиксируется в фактическом конфиге. Таким образом проверяются четыре механизма и две их комбинации. При packing число полезных токенов в batch может измениться, поэтому сравнивается именно скорость в полезных токенах.

```bash
python hw2/check_training.py
CUDA_VISIBLE_DEVICES=<GPU_UUID> python hw2/train.py --experiment baseline \
  --data-dir data/hw2 --output-dir runs/hw2/baseline
CUDA_VISIBLE_DEVICES=<GPU_UUID> python hw2/train.py --experiment fa2-packing-liger \
  --data-dir data/hw2 --output-dir runs/hw2/fa2-packing-liger
# После выбора самого быстрого успешного пилота повторить его на 300 секунд:
CUDA_VISIBLE_DEVICES=<GPU_UUID> python hw2/train.py --experiment <winner> --seconds 300 \
  --data-dir data/hw2 --output-dir runs/hw2/final
```

Каждый запуск начинает модель с нуля и требует новый каталог результатов. Сохраняются `summary.json`, `actual_config.json`, `trainer_state.json` и `benchmark_steps.json`; stdout следует записать в отдельный лог. Метрика исключает первые 10 шагов оптимизатора, как в шаблоне. Validation считается на первых 512 абзацах validation после обучения. Loss 75-секундных пилотов нельзя напрямую сравнивать с 300-секундным baseline: итоговое сравнение качества требует повторного 300-секундного запуска выбранной конфигурации.

Проверка `check_training.py` подтверждает сохранение исходных модели, данных, расчёта метрик и базового конфига. Dockerfile подготовлен, но сборка контейнера пока не проверена; измерения будут проводиться в окружении с указанными версиями пакетов.

# ДЗ1: мини-претрейн Qwen3

Первый запуск: модель с нуля, одна A100 80GB, 900 секунд обучения. Архитектура сохранена из шаблона. Токенизатор — `ai-forever/rugpt3small_based_on_gpt2`, длина каждого примера — 512. Используется полный snapshot `wikimedia/wikipedia`, `20231101.ru`; исходные первые 5000 статей отложены для валидации.

## Настройки первого запуска

| Параметр | Значение |
|---|---|
| Batch size | 16 |
| Gradient accumulation | 1 |
| Learning rate | 0.0003 |
| Scheduler | constant_with_warmup |
| Warmup | 200 шагов |
| Optimizer | adamw_torch_fused |
| Precision | BF16, TF32 |
| Attention | FlashAttention 2 |
| torch.compile | выключен |
| Seed | 42 |

Сначала готовятся данные. Затем callback останавливает обучение на первом завершённом шаге после 900 секунд. Финальная оценка на всех 5000 примерах, сохранение модели и генерации выполняются после обучения.

## Проверка и запуск

Проверки подготовки данных запускаются обычным Python, без скачивания данных и создания модели:

```bash
python hw1/test_data.py
```

Для обучения нужны PyTorch 2.6.0 с CUDA, пакеты из `requirements.txt` и FlashAttention 2.7.3. В командах ниже следует указать UUID одной доступной A100 80GB. Каталог результатов должен быть новым.

```bash
python hw1/your_solution.py --prepare-only --data-dir data/hw1
CUDA_VISIBLE_DEVICES=<GPU_UUID> python hw1/your_solution.py --train \
  --data-dir data/hw1 --output-dir runs/hw1-first \
  --attention-implementation flash_attention_2
```

Подготовка сохраняет 32 последовательных Parquet-шарда, токенизатор и manifest с SHA256. Порядок статей сохраняется при повторной загрузке. В loss исключается только padding, определённый по `attention_mask`.

В каталоге запуска сохраняются фактический конфиг и окружение (`actual_config.json`), история loss (`trainer_state.json`), итоговые метрики (`summary.json`), примеры текста (`generations.json`) и модель (`model/`). Данные и веса исключены из Git; измеренные результаты будут добавлены после запуска.

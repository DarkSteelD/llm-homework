# ДЗ5. RL для вызова функций

Исходная модель Qwen3.5-2B и три варианта обучения с подкреплением оцениваются на одном учебном срезе BFCL из 350 примеров. [Условия задания](https://stepik.org/lesson/2663154/step/1?unit=2703098) · [PDF с критериями](https://drive.google.com/file/d/1GCFSSygmlVZvdhiRckeBrAcYDKxhLiHv/view)

Подготовка данных проверена, [манифест ToolACE](results/data_manifest.json) сохранён. Прогоны на GPU продолжаются. После их завершения здесь появятся результаты BFCL и отчёт.

## Данные и эксперименты

- Модель `Qwen/Qwen3.5-2B`, ревизия `15852e8c16360a2fea060d615a32b45270f8a8fc`.
- Данные для RL `Team-ACE/ToolACE`, ревизия `6bda777c88d21e5a204703c1ee45597a8fa4f734`. Из каждого диалога берётся первый запрос и следующий ответ. Одинаковые нормализованные запросы остаются в одном сплите. Seed для разбиения, обучения и генерации BFCL равен 42.
- `grpo_exact` использует бинарную награду за полное совпадение мультимножества вызовов. `grpo_shaped` меняет только награду и даёт частичный балл за совпавшие имена и аргументы. `dr_grpo_shaped` сохраняет эту награду и меняет нормировки advantage и длины в loss.
- В каждой конфигурации обновляются LoRA-адаптеры. Для BFCL веса адаптеров объединяются с исходными весами. Чекпоинт выбирается по последнему из заранее заданных 48 шагов.

## Воспроизведение

Скачайте `Dockerfile`, `evaluate.py` и `bfcl.jsonl` в `source/hw5/`. Команды выполняются из корня репозитория на Linux с Docker и одной CUDA GPU с BF16. [Файлы курса](https://drive.google.com/drive/folders/1Ps26iBLmLtfUhbZ6pLAZ98WA6mH0Yh-K)

```bash
docker build -t rlvr-homework source/hw5
docker run --rm --gpus device=0 --ipc=host \
  -v "$PWD":/repo -v rlvr-hf-cache:/cache -w /repo/source/hw5 \
  rlvr-homework bash -euc '
    hw=/repo/hw5_rlhf
    out="$hw/results"
    export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
    python3 -u "$hw/prepare.py" --output "$hw/data/prepared" --seed 42 --max-prompt-tokens 1536
    python3 -u evaluate.py Qwen/Qwen3.5-2B --output "$out/base"
    for variant in grpo_exact grpo_shaped dr_grpo_shaped; do
      model="$hw/data/checkpoints/$variant"
      python3 -u "$hw/train.py" --data-dir "$hw/data/prepared" --variant "$variant" \
        --output "$out/$variant" --export "$model"
      python3 -u evaluate.py "$model" --output "$out/$variant"
    done
    python3 "$hw/verify.py" --official . --results "$out"
  '
```

В каталоге `results/<вариант>/` официальный скрипт сохраняет `metrics.json` и `predictions.jsonl`. Обучаемые варианты также сохраняют конфигурацию, кривые в `training.jsonl` и метрики на фиксированной части ToolACE validation в `training_summary.json`. Манифест подготовленных данных с размерами, распределениями и SHA-256 лежит в `data/prepared/manifest.json`.

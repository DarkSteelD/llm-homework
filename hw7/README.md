# ДЗ 7. Квантизация и дистилляция LLM

## Данные и оценка

На текстовых запросах из MASSIVE ru-RU оцениваем JSON с intent и списком пар из типа и значения слота. Бейзлайн и ученик используют Qwen3-1.7B, учитель использует Qwen3-32B. Калибровка MASSIVE и дистилляция берут примеры из train. Все строки таблиц оценены на одних и тех же 256 примерах dev из задания, выбранных с seed 42. [Ноутбук задания](https://drive.google.com/file/d/12LwvohOmpqidb2OOQEUzDSP3A6smratC/view) · [MASSIVE](https://huggingface.co/datasets/AmazonScience/massive) · [Манифест dev](artifacts_compression_hw/data_manifest.json)

Quality равен среднему Intent Accuracy и Slot Micro F1. Слоты сравниваются как мультимножество пар с нормализацией пробелов и регистра значений. Frame Exact Match требует правильного intent и полного совпадения слотов. Valid JSON Rate учитывает разбор JSON и проверку схемы. Генерация жадная, без режима thinking, с общим промптом и лимитом 128 новых токенов.

## Квантизация

Метрики в процентах на общей выборке MASSIVE dev. Размер включает только файлы весов.

| Конфигурация | Калибровка | Quality | Intent Accuracy | Slot Micro F1 | Frame Exact Match | Valid JSON Rate | GiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Dense BF16](artifacts_compression_hw/baseline_dev.json) | | 17.73 | 25.00 | 10.45 | 3.52 | 44.53 | 3.20 |
| [GPTQ W4A16 g128](artifacts_compression_hw/gptq_massive_g128_dev.json) | MASSIVE | 11.29 | 17.19 | 5.39 | 1.17 | 40.23 | 1.84 |
| [GPTQ W4A16 g128](artifacts_compression_hw/gptq_wikitext_g128_dev.json) | WikiText-2 | 17.57 | 25.00 | 10.14 | 3.91 | 57.42 | 1.84 |
| [GPTQ W4A16 g64](artifacts_compression_hw/gptq_massive_g64_dev.json) | MASSIVE | 17.73 | 24.61 | 10.85 | 3.52 | 49.61 | 1.86 |
| [AWQ W4A16 g128](artifacts_compression_hw/awq_massive_g128_dev.json) | MASSIVE | 14.07 | 19.53 | 8.62 | 2.73 | 59.38 | 1.84 |
| [SmoothQuant + GPTQ W8A8](artifacts_compression_hw/smoothquant_massive_w8a8_dev.json) | MASSIVE | 19.01 | 25.00 | 13.02 | 3.12 | 48.83 | 2.47 |

MASSIVE и WikiText использовали общий chat template и по 128 строк train. Средняя длина промпта получилась 503.7 и 584.4 токена соответственно. При одинаковом GPTQ g128 WikiText дал +6.28 п. п. Quality. Датасеты различались и текстами, и длинами промптов, поэтому этот опыт оценивает замену калибровочной выборки целиком.

На тех же строках MASSIVE переход от группы 128 к 64 дал +6.44 п. п. Quality. Группа 64 сохранила Quality бейзлайна с округлением до сотых и сократила размер весов на 42.1%. Например, для dev ID `11061` GPTQ g128 на MASSIVE выбрал правильный intent `email_addcontact`, но вернул неизвестный тип слота `name`. При калибровке на WikiText GPTQ g128 вернул эталонный `person`.

Для W4A16 квантизовали Linear-слои с симметричными группами и оставляли `lm_head` в BF16. Для W8A8 применили SmoothQuant с коэффициентом 0.8 перед GPTQ. Этот рецепт дал наибольший Quality среди измеренных вариантов квантизации, на 1.29 п. п. выше dense. В сравнении меняются вместе битность и сглаживание. Размеры в таблице включают плотные тензоры и метаданные квантизации. Для оценки загружали сохранённые чекпоинты с распаковкой весов в BF16. В W8A8 сохраняется динамическая квантизация входных активаций. [Рецепт SmoothQuant W8A8](https://docs.vllm.ai/projects/llm-compressor/en/0.8.1/examples/quantization_w8a8_int8/)

## Hard-label дистилляция

На MASSIVE train учитель сгенерировал 2048 ответов, из них 1995 прошли проверку схемы и содержали токены для обучения. Loss считается по токенам ответа учителя. Prompt и padding маскируются. Во всех запусках обновлялись полные веса Qwen3-1.7B в течение двух эпох с микробатчем 8 и накоплением градиента 4. На 512 ответах меняли learning rate, затем оставили LR 3e-5 и увеличили число ответов. При фиксированном числе эпох рост выборки также увеличил число шагов оптимизатора. [Ответы учителя](artifacts_compression_hw/teacher_answers/answers.jsonl)

Метрики в процентах на общей выборке MASSIVE dev.

| Модель | Ответы train | LR | Quality | Intent Accuracy | Slot Micro F1 | Frame Exact Match | Valid JSON Rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Бейзлайн Qwen3-1.7B](artifacts_compression_hw/baseline_dev.json) | | | 17.73 | 25.00 | 10.45 | 3.52 | 44.53 |
| [Учитель Qwen3-32B](artifacts_compression_hw/teacher_dev.json) | | | 58.61 | 78.91 | 38.31 | 32.03 | 98.05 |
| [Ученик](artifacts_compression_hw/sft_512_lr1e5_dev.json) | 512 | 1e-05 | 57.92 | 75.00 | 40.84 | 29.30 | 98.83 |
| [Ученик](artifacts_compression_hw/sft_512_lr3e5_dev.json) | 512 | 3e-05 | 55.77 | 72.27 | 39.27 | 30.47 | 97.66 |
| [Выбранный ученик](artifacts_compression_hw/sft_full_lr3e5_dev.json) | 1995 | 3e-05 | 63.15 | 81.25 | 45.05 | 35.94 | 100.00 |

Ученик набрал 107.75% от Quality учителя. Разница составила +4.54 п. п. к учителю и +45.42 п. п. к бейзлайну. Порог 90% достигнут. Повышение LR на 512 ответах дало -2.15 п. п. Quality. Расширение выборки при LR 3e-5 дало +7.38 п. п. Лучший запуск выбран по Quality на dev, поэтому его результат отражает подбор на этой выборке. У выбранного ученика 11 нормализованных текстов в использованных train-ответах также встречаются в dev. ID примеров в сплитах не пересекаются. [Выбор чекпоинта](artifacts_compression_hw/student_selection.json) · [Конфигурация обучения](artifacts_compression_hw/distillation/sft_full_lr3e5/training.json)

![Quality квантизированных моделей, бейзлайна, учителя и ученика](artifacts_compression_hw/quality.png)

## Воспроизведение

Все измерения выполнены на одной NVIDIA H100 PCIe 80 GB с PyTorch 2.8.0 и CUDA 12.8. Команды выполняются из папки `hw7` на Linux. Нужен доступ к Hugging Face и свободное место для весов и окружения.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
CUDA_VISIBLE_DEVICES=0 .venv/bin/python -u run.py
```

Запуски можно выполнять по этапам через `--stages baseline quantization teacher distillation summary`. Квантизация использует сохранённый бейзлайн, дистилляция использует ответы учителя и метрики учителя и бейзлайна. `summary` сверяет фактические строки dev и пересчитывает метрики из сырых ответов. [Заполненный ноутбук](homework_compression_student.ipynb) · [Версии библиотек](artifacts_compression_hw/python_freeze.txt) · [Сводка метрик](artifacts_compression_hw/comparison.csv)

В [artifacts_compression_hw](artifacts_compression_hw) лежат чекпоинты пяти вариантов квантизации, результаты и сырые предсказания на dev, ответы учителя `teacher_answers/answers.jsonl` и выбранный чекпоинт `student_sft`. [Контрольные суммы весов и ответов учителя](artifacts_compression_hw/checksums.sha256)

## Скачать веса для проверки

Релиз HW7 содержит веса всех шести чекпоинтов. Для скачивания нужен доступ к этому репозиторию. После клонирования выполните из папки `hw7` с авторизованным GitHub CLI и установленным `zstd`. [Релиз HW7](https://github.com/DarkSteelD/llm-homework/releases/tag/hw7)

```bash
set -o pipefail
parts=$(mktemp -d)
gh release download hw7 --repo DarkSteelD/llm-homework --pattern 'hw7-weights.tar.zst.part-*' --dir "$parts"
cat "$parts"/hw7-weights.tar.zst.part-* | zstd -dc --long=31 | tar -xf - -C artifacts_compression_hw
(cd artifacts_compression_hw && sha256sum -c checksums.sha256)
```

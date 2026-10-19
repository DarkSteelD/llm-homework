# ДЗ3: SFT для function calling

Код в `sft_function_calling_hw.ipynb` заполнен: генерация, assistant-only маска, full SFT, агентный цикл и текстовые ответы. Исходные симулятор, UI, метрики и пять сценариев проверки сохранены. **Официальные данные получены 19 октября; обучение и настоящий eval пока не выполнены.** Выводы ноутбука пока пусты, `outputs/eval_results.csv` появится после фактического запуска.

[Условия](https://docs.google.com/document/d/1A3bwvZSsbFaCHYBvtfB4dIPuM4TXUW4cbQTRB3AKqy4/edit), [объявление и срок 19 октября](https://mt.avito.ru/_redirect/pl/oc5qhaxuxfg7bg187nbhpz6rpr).

## Что реализовано

- `generate`: схемы функций передаются в chat template, декодирование greedy, остановка на `<|im_end|>`, возвращаются только новые токены.
- Маска в шаблоне охватывает текст assistant, вызовы функций и конец реплики. System, user и результаты инструментов остаются входами, их токены не обучаются. Теги generation сохраняют исходный отрендеренный текст.
- Обучение всех весов `Qwen/Qwen2.5-0.5B-Instruct`, без адаптеров: 3 эпохи, BF16, max length 2048, batch4 × accumulation4, AdamW fused, LR 2e-5 с linear scheduler и warmup 10%, seed42. Validation — после каждой эпохи; train loss записывается на каждом шаге.
- `run_agent`: все вызовы одной реплики выполняются в симуляторе; JSON-результаты добавляются в историю как `tool`. Следующая генерация читает эти результаты. Ошибочный формат не выполняется частично, число раундов ограничено `max_steps`.

Модель закреплена на Hugging Face revision `7ae557604adf67be50417f59c2c2f167def9a775`. Версии библиотек — из шаблона, включая Transformers **4.56.1**, TRL0.23.1 и Datasets3.6.0; GPU runtime использует Torch2.6.0+cu124. Это отдельное окружение от ДЗ1/ДЗ2.

## Данные и запуск

Нужны исходные файлы с сохранением их официального train/validation/test split:

```text
hw3/data/train.jsonl
hw3/data/validation.jsonl
hw3/data/test_cases.jsonl
```

Первые два содержат диалоги `messages` и схемы `tools`; тест содержит ожидаемые вызовы и аргументы. По шаблону тест — 60 запросов, 40 EN и 20 RU. Организатор опубликовал [официальную папку Data](https://drive.google.com/drive/folders/10N_J3sVQ58neNOsLH3O2YQTmFTlDdbTe) [15 октября в обсуждении задания](https://mt.avito.ru/_redirect/pl/4ywbjjkyrbn6upawfqstdoj3ro). Получены исходные 831/91/60 строк; байты, SHA256 и источник зафиксированы в `data_manifest.json`. Train/validation не пересекаются по диалогам и scenario_id; все схемы совпадают с симулятором. Исходный split сохранён.

Для локального запуска установить `requirements.txt` в отдельный GPU kernel и выполнить ноутбук сверху вниз. Он запускается из `hw3/` или корня репозитория. Проверка наличия непустых файлов срабатывает до импорта ML-библиотек и загрузки модели. Для повторного полного запуска нужен новый `OUTPUT_DIR`.

Планируемый результат: десять ответов до/после, график train/eval loss, исходные `tool_set_accuracy`/`exact_match` по языкам и пять агентных сценариев. Метрики теста не используются для выбора гиперпараметров. Веса сохраняются в `outputs/full_sft/`, эта папка исключена из Git.

## Запуск в Aviflow

`run_aviflow.py` только компилирует pipeline. Он берёт код из точного Git commit и проверяет SHA256 официальных файлов в игнорируемой `source/hw3-data/`. CPU-задача проверяет входы и сохраняет native artifact; GPU-задача получает этот artifact, создаёт отдельное Python3.11 окружение и выполняет весь notebook через `execute.py`. Используется проверенный маршрут ДЗ2: `students/default`, одна A100 80GB, CPU8, RAM64GB, shared memory16GB.

В `results` сохраняются выполненный notebook, CSV, логи, версии runtime и audit; веса с trainer state сохраняются отдельным `weights` artifact. CPU-validator проверяет все ячейки без ошибок, четыре строки base/SFT × EN/RU и завершённые три эпохи. Компиляция не запускает обучение; submit выполняется отдельно один раз.

## Проверки

```bash
python3 hw3/check.py
```

Проверяются история и все вызовы за ход, относительные изменения температуры, отсутствие действий при ответе без вызова, неправильный JSON, восстановление после ошибки симулятора и ограничение шагов. Статические проверки фиксируют неизменность предоставленного evaluator, сценариев и симулятора, а также настройки full SFT.

Для проверки маски на настоящем tokenizer без загрузки весов модели:

```bash
python -m pip install transformers==4.56.1 jinja2==3.1.6
python hw3/check.py --tokenizer
```

Оба режима прошли 14 октября: шесть случаев с настоящим закреплённым tokenizer в Transformers4.56.1 сохраняют native rendering и token IDs, проверяют assistant body/EOS и исключение входящих сообщений. Эти CPU-проверки не загружают веса модели и не заменяют последующее обучение и test-set eval.

## Исходные материалы

- [Студенческий шаблон](https://drive.google.com/file/d/1EDJ1sKqHcZIHlQGl4HgTSaalOQfyaeKy/view).
- [Симулятор smart_home.py](https://drive.google.com/file/d/1KmI3TfYg-zgRtBIQQq1wSgl8PL0e6UbT/view).
- [UI chat_ui.py](https://drive.google.com/file/d/1GFOI9qp2p_mot9xvriFKFpw1rEFKVzf2/view).

На проверку требуется выполненный ноутбук со всеми фактическими выводами и `outputs/eval_results.csv`; веса модели прикладывать не нужно.

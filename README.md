# LLM homework

Домашние задания по курсу «Большие языковые и мультимодальные модели».

## Задания

- `hw1/` — мини-претрейн Qwen3 с нуля на русской Wikipedia: код, эксперименты, графики loss, оценка на валидации и примеры генераций.
- `hw2/` — оптимизация обучения на одной GPU и кольцевые операции reduce-scatter, all-gather, all-reduce: код, проверки и отчёт по скорости и памяти.
- `hw3/` — full SFT Qwen2.5-0.5B-Instruct для function calling: выполнены три эпохи и весь notebook, exact match EN 55% → 92.5%, RU 20% → 80%. Результаты и ограничение сценария относительной температуры — в `hw3/README.md`.
- [hw4_lora/](hw4_lora/): Full FT и LoRA для Qwen2.5-1.5B-Instruct на Emotion, четыре отдельные абляции LoRA, сравнение качества, времени и GPU-памяти.

## Условия

- [ДЗ 1: Pretrain](https://docs.google.com/document/d/1SmVSN7Ku06Q3cgTwZwJGXD7qqi90gc3W/edit)
- [ДЗ 2: Параллелизм](https://docs.google.com/document/d/1iSkQW1CGczC6W9aODuWpV7fq9mra-EAJXKuZ7qIuTt8/edit)
- [ДЗ 3: SFT](https://docs.google.com/document/d/1A3bwvZSsbFaCHYBvtfB4dIPuM4TXUW4cbQTRB3AKqy4/edit)
- [ДЗ 4: LoRA](https://docs.google.com/document/d/1FrZpfgrGLHotHI09id2wwTYzcFqay-VcW6HliQkVhXs/edit)

Решение ДЗ1 — `hw1/solution.py`; отчёт — в `hw1/README.md`, метрики и логи трёх LR-запусков — в `hw1/results/`. Лучший проверенный LR — 3e-4, eval loss 4.58831.

Репозиторий приватный. Доступ проверяющим alexnikko, venicewaffles0 и Tizzaann предоставлен.


В ДЗ2 все восемь конфигураций обучены с нуля по 300 секунд на одной A100 80GB; [Aviflow run](https://aviflow.k.avito.ru/pipeline/#/runs/details/b8c36727-032f-4457-aa41-60728e651f00) завершился SUCCEEDED. Максимальный throughput — FA2 + packing + Liger, batch64: 26609.06 полезных токенов/с, **3.8654× baseline**. Минимальный validation loss — **5.152126 у FA2 + padding-free без packing**. Отчёт — в `hw2/README.md`, новые метрики, логи и график — в `hw2/results/aviflow-300/`.

# LLM homework

Домашние задания по курсу «Большие языковые и мультимодальные модели».

## Задания

- `hw1/` — мини-претрейн Qwen3 с нуля на русской Wikipedia: код, эксперименты, графики loss, оценка на валидации и примеры генераций.
- `hw2/` — оптимизация обучения на одной GPU и кольцевые операции reduce-scatter, all-gather, all-reduce: код, проверки и отчёт по скорости и памяти.

## Условия

- [ДЗ 1: Pretrain](https://docs.google.com/document/d/1SmVSN7Ku06Q3cgTwZwJGXD7qqi90gc3W/edit)
- [ДЗ 2: Параллелизм](https://docs.google.com/document/d/1iSkQW1CGczC6W9aODuWpV7fq9mra-EAJXKuZ7qIuTt8/edit)

Решение ДЗ1 — `hw1/solution.py`; отчёт — в `hw1/README.md`, метрики и логи трёх LR-запусков — в `hw1/results/`. Лучший проверенный LR — 3e-4, eval loss 4.58831.

Репозиторий создан приватным. Перед сдачей потребуется настроить доступ согласно требованиям курса.

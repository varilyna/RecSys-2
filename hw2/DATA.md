# Данные

Коваль Мария Геннадьевна

[Скачать архив Дзена](https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=1).

## Подготовка данных

Из папки с `experiments.ipynb` установите зависимости:

```bash
python -m pip install -r requirements.txt
```

Выполните ячейки ноутбука с начала до конца раздела 1. Архив автоматически
скачается в `data/raw/`, из него будут распакованы `user_ratings.gz` и `item_meta.gz`.

По `trainRatings` оставляем пользователей с ≥20 оценками, ≥10 положительными
и хотя бы одной отрицательной. Из них случайно выбираем 5 000 пользователей
с `seed=42`; исходные `testRatings` сохраняем для финальной оценки.

Подготовленные данные сохраняются в `data/prepared/`:

- `user_ratings_sample.csv.gz` — исходные train/test выбранных пользователей.
- `train_ratings.csv.gz` — обучающие пары `user`, `item`, `rating`.

# Прогнозирование депрессии у студентов

ML-проект: классификация наличия депрессии у студентов и анализ связанных с ней факторов.

## Данные

Файл `Student_Depression_Dataset.csv`. Целевая переменная — `Depression` (Yes/No). Признаки:

- демография и семья: `Gender`, `Age`, `Family_background`, `Home_division`;
- личная жизнь: `Relationship_status`, `Marital_status`, `Living_style`, `friend_circle`;
- учёба и расходы: `Current_semester`, `CGPA`, `Cost_without_study`;
- здоровье: `Health_condition`.

## Этапы

1. EDA: матрица корреляций, violin plot по CGPA, доли депрессии по статусу отношений и состоянию здоровья.
2. Предобработка: One-Hot Encoding категориальных признаков, заполнение пропусков в числовых медианой.
3. Разбиение 80/20 со стратификацией.
4. Подбор гиперпараметров: `GridSearchCV`, 5-fold `StratifiedKFold`, метрика F1.
5. Модели: KNN (косинусная метрика) и Random Forest.
6. Анализ важности признаков.

## Результаты на тесте (893 объекта)

| Модель | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| KNN (k=3) | 0.96 | 0.96 | 0.90 | 0.92 |
| **Random Forest** | **0.98** | **1.00** | **0.94** | **0.97** |

Precision, recall и F1 указаны для класса «есть депрессия».

Параметры лучшего Random Forest: `n_estimators=200`, `max_depth=10`, `min_samples_split=5`, `class_weight='balanced'`.

## Выводы

По результатам EDA и важности признаков, критическое состояние здоровья и одиночество — ключевые факторы риска, а наличие отношений и хорошее здоровье связаны с меньшей вероятностью депрессии.

Это статистические связи, а не доказанные причины. Модель учебная и не подходит для диагностики.

## Запуск

```bash
pip install pandas numpy scikit-learn matplotlib seaborn jupyter
jupyter notebook Depression.ipynb
```

Положите `Student_Depression_Dataset.csv` рядом с ноутбуком. Использовался Python 3.13.

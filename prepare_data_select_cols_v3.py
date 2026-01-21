# prepare_data_select_cols_v3.py

import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import pickle
import os

# --- Настройки ---
# Путь к файлу Excel (в той же папке, что и скрипт)
excel_file_path = './product.xlsx' # Ищем файл в текущей директории

# Столбцы, которые будем использовать
feature_columns = ['xname', 'litrag']
target_columns = ['brand2', 'proizvod2', 'pack', 'category'] # Добавлен category
all_columns_needed = feature_columns + target_columns

# Пути для сохранения LabelEncoders
label_encoders_paths = {col: f'./label_encoder_{col}.pkl' for col in target_columns}

# --- Загрузка и подготовка данных ---

# Проверяем, существует ли файл
if not os.path.exists(excel_file_path):
    raise FileNotFoundError(f"Файл {excel_file_path} не найден в текущей директории.")

# Загрузка данных из Excel
df = pd.read_excel(excel_file_path)

# Проверка наличия необходимых колонок
for col in all_columns_needed:
    if col not in df.columns:
        raise ValueError(f"Колонка '{col}' не найдена в {excel_file_path}")

# Удаляем строки с NaN в 'xname' или в *любой* из целевых колонок
df_clean = df.dropna(subset=all_columns_needed)

# Дополнительно: удаляем строки, где в целевых колонках пустые строки или только пробелы
for col in target_columns:
    df_clean = df_clean[df_clean[col].astype(str).str.strip() != '']

# Преобразуем все целевые колонки в строковый тип и убираем лишние пробелы
for col in target_columns:
    df_clean[col] = df_clean[col].astype(str).str.strip()

# Проверяем, что остались данные
if df_clean.empty:
    raise ValueError("После удаления строк с NaN и пустыми значениями датасет пуст.")

print(f"Размер очищенного датасета: {len(df_clean)}")

# Извлекаем текстовые и числовые признаки
texts = df_clean['xname'].astype(str).tolist()
numeric_features = df_clean['litrag'].astype(float).fillna(0.0).values.reshape(-1, 1) # Заполняем NaN нулями и формируем столбец

# Подготовка меток для каждой задачи
label_encoders = {}
encoded_labels = {}

for target_col in target_columns:
    labels = df_clean[target_col].tolist()
    le = LabelEncoder()
    encoded_label_ids = le.fit_transform(labels)
    label_encoders[target_col] = le
    encoded_labels[target_col] = encoded_label_ids
    print(f"'{target_col}': Найдено уникальных меток: {len(le.classes_)}, Примеры: {list(le.classes_[:5])}") # Показать первые 5

# --- Сохранение LabelEncoders ---
for target_col, path in label_encoders_paths.items():
    with open(path, 'wb') as f:
        pickle.dump(label_encoders[target_col], f)
    print(f"LabelEncoder для '{target_col}' сохранён в {path}")

# --- Сохранение подготовленных признаков и меток ---
processed_data_path = './processed_data_select_cols_v3.pkl'
with open(processed_data_path, 'wb') as f:
    pickle.dump({
        'texts': texts,
        'numeric_features': numeric_features,
        'labels': encoded_labels,
        'label_encoders': label_encoders
    }, f)
print(f"Обработанные данные сохранены в {processed_data_path}")

# --- Разделение данных ---
# Все задачи используют одинаковый набор признаков, просто с разными метками
train_texts, val_texts = train_test_split(texts, test_size=0.2, random_state=42)
train_num_feat, val_num_feat = train_test_split(numeric_features, test_size=0.2, random_state=42)

train_labels = {}
val_labels = {}

for target_col in target_columns:
    tr_labels, v_labels = train_test_split(encoded_labels[target_col], test_size=0.2, random_state=42)
    train_labels[target_col] = tr_labels
    val_labels[target_col] = v_labels

print(f"Размер обучающей выборки: {len(train_texts)}")
print(f"Размер валидационной выборки: {len(val_texts)}")

# Сохранение разделённых данных
split_data_path = './split_data_select_cols_v3.pkl'
with open(split_data_path, 'wb') as f:
    pickle.dump({
        'train_texts': train_texts,
        'val_texts': val_texts,
        'train_numeric_features': train_num_feat,
        'val_numeric_features': val_num_feat,
        'train_labels': train_labels,
        'val_labels': val_labels,
    }, f)
print(f"Разделённые данные сохранены в {split_data_path}")

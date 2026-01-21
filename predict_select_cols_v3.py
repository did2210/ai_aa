# predict_select_cols_v3.py

import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import pickle
import os

# --- Загрузка данных ---
excel_file_path = './product.xlsx'
if not os.path.exists(excel_file_path):
    raise FileNotFoundError(f"Файл {excel_file_path} не найден в текущей директории.")

df = pd.read_excel(excel_file_path)

# Проверка наличия колонки xname
if 'xname' not in df.columns:
    print(f"Ошибка: колонка 'xname' не найдена в {excel_file_path}")
    exit()

# --- Загрузка моделей и LabelEncoders ---
# Включаем 'category'
target_columns = ['brand2', 'proizvod2', 'pack', 'category']
models_and_encoders = {}
for task_name in target_columns:
    models_and_encoders[task_name] = {
        'model_path': f'./my_distilbert_model_{task_name}_cpu',
        'encoder_path': f'./label_encoder_{task_name}.pkl'
    }

loaded_models = {}
loaded_encoders = {}

for task_name, paths in models_and_encoders.items():
    print(f"Загрузка модели и encoder для {task_name}...")
    try:
        model = AutoModelForSequenceClassification.from_pretrained(paths['model_path'])
        tokenizer = AutoTokenizer.from_pretrained(paths['model_path'])
        with open(paths['encoder_path'], 'rb') as f:
            le = pickle.load(f)

        loaded_models[task_name] = {'model': model, 'tokenizer': tokenizer}
        loaded_encoders[task_name] = le
        print(f"Успешно загружено для {task_name}.")
    except FileNotFoundError as e:
        print(f"Ошибка загрузки для {task_name}: файл не найден. {e}")
        print(f"Проверьте, существуют ли папки и файлы: {paths['model_path']}, {paths['encoder_path']}")
        # Если модель не обучилась, пропускаем её
        continue
    except Exception as e:
        print(f"Неизвестная ошибка при загрузке для {task_name}: {e}")
        continue

# Проверяем, удалось ли загрузить хотя бы одну модель
if not loaded_models:
    print("Не удалось загрузить ни одну модель. Проверьте логи выше.")
    exit()

# --- Функция предсказания ---
def predict_all_tasks(xname_text):
    results = {}
    for task_name in ['brand2', 'proizvod2', 'pack', 'category']: # Включена 'category'
        if task_name not in loaded_models:
            results[task_name] = "МОДЕЛЬ НЕ ЗАГРУЖЕНА"
            continue

        model_info = loaded_models[task_name]
        le = loaded_encoders[task_name]

        inputs = model_info['tokenizer'](xname_text, return_tensors="pt", truncation=True, padding=True, max_length=128)
        with torch.no_grad():
            outputs = model_info['model'](**inputs)
        predicted_class_id = outputs.logits.argmax().item()
        # Декодирование
        try:
            predicted_label = le.inverse_transform([predicted_class_id])[0]
        except IndexError:
            # Если predicted_class_id выходит за пределы диапазона, возвращаем неизвестную метку
            predicted_label = f"UNKNOWN_ID_{predicted_class_id}"
        results[task_name] = predicted_label

    return results

# --- Применение ---
print("\n--- Применение моделей к данным ---")
# Применяем функцию к первым нескольким строкам для демонстрации
num_samples_to_test = 5

print(f"\n--- Результаты предсказания (первые {num_samples_to_test} записей) ---")
for i in range(min(num_samples_to_test, len(df))):
    text = df.iloc[i]['xname']
    true_vals = {col: df.iloc[i].get(col, 'N/A') for col in ['brand2', 'proizvod2', 'pack', 'category']} # Включена 'category'
    predictions = predict_all_tasks(text)

    print(f"Текст: {text[:50]}...") # Печатаем начало текста
    for task in ['brand2', 'proizvod2', 'pack', 'category']: # Включена 'category'
        print(f"  Истинное значение '{task}': {true_vals[task]}")
        print(f"  Предсказанное значение '{task}': {predictions[task]}")
    print("-" * 20)

# Применяем модель ко всему датасету
print("\n--- Применяем обученные модели ко всему датасету... ---")
predictions_df = df[['xname']].copy() # Создаём новый DF с xname
prediction_results = df['xname'].apply(predict_all_tasks) # Получаем Series из словарей

# Распаковываем словари в отдельные колонки
pred_df = pd.json_normalize(prediction_results)
predictions_df = pd.concat([predictions_df, pred_df], axis=1)

# Добавляем предсказания к оригинальному DataFrame
df_result = pd.concat([df, predictions_df.add_suffix('_predicted')], axis=1)

# Сохраняем результаты
output_file_path = './product_with_predictions_selected_cols_v3.xlsx'
df_result.to_excel(output_file_path, index=False)
print(f"Результаты сохранены в {output_file_path}")

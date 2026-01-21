# train_single_task_select_cols_v3.py

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding
)
from torch.utils.data import Dataset
import torch
import pickle
import os

# --- Настройки ---
# Имя модели HuggingFace (используем более лёгкую версию для CPU)
model_name = "distilbert-base-multilingual-cased"
max_length = 128
batch_size = 4
num_epochs = 3
gradient_accumulation_steps = 2

class TextDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

def train_model_for_task(task_name, train_texts, train_labels, val_texts, val_labels, output_dir):
    print(f"\n--- Обучение модели для задачи: {task_name} ---")

    # Загрузка токенизатора
    print(f"Загрузка токенизатора {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, token=None) # Заменено use_auth_token

    # Определение количества меток
    num_labels = len(set(train_labels))
    print(f"Количество уникальных меток для {task_name}: {num_labels}")

    # Проверка на наличие меток вне диапазона
    max_label = num_labels - 1
    invalid_train_indices = [i for i, label in enumerate(train_labels) if label > max_label or label < 0]
    invalid_val_indices = [i for i, label in enumerate(val_labels) if label > max_label or label < 0]

    if invalid_train_indices:
        print(f"Найдено {len(invalid_train_indices)} неверных меток в обучающей выборке. Удаляем их.")
        # Удаляем неверные метки из train_texts и train_labels
        train_texts = [train_texts[i] for i in range(len(train_texts)) if i not in invalid_train_indices]
        train_labels = [train_labels[i] for i in range(len(train_labels)) if i not in invalid_train_indices]

    if invalid_val_indices:
        print(f"Найдено {len(invalid_val_indices)} неверных меток в валидационной выборке. Удаляем их.")
        # Удаляем неверные метки из val_texts и val_labels
        val_texts = [val_texts[i] for i in range(len(val_texts)) if i not in invalid_val_indices]
        val_labels = [val_labels[i] for i in range(len(val_labels)) if i not in invalid_val_indices]

    # Создание датасетов после очистки
    train_dataset = TextDataset(train_texts, train_labels, tokenizer, max_length)
    val_dataset = TextDataset(val_texts, val_labels, tokenizer, max_length)

    # Если после очистки нет данных, пропускаем обучение
    if len(train_dataset) == 0:
        print("После очистки обучающая выборка пуста. Пропускаем обучение для этой задачи.")
        return

    if len(val_dataset) == 0:
        print("После очистки валидационная выборка пуста. Используем обучающую выборку для валидации.")
        val_dataset = train_dataset

    print(f"Размер обучающей выборки после очистки: {len(train_dataset)}")
    print(f"Размер валидационной выборки после очистки: {len(val_dataset)}")

    # Загрузка модели
    print(f"Загрузка модели {model_name} для задачи {task_name}...")
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        token=None # Заменено use_auth_token
    )

    # Подготовка к обучению
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        eval_strategy="epoch",       # Заменено evaluation_strategy
        save_strategy="epoch",       # Заменено save_strategy
        logging_dir=f'./logs_{task_name}',
        logging_steps=10,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to=None,
        gradient_accumulation_steps=gradient_accumulation_steps,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
    )

    # Обучение
    print("Начало обучения...")
    trainer.train()

    # Сохранение модели и токенизатора
    print(f"Сохранение модели и токенизатора в {output_dir}...")
    trainer.save_model()
    tokenizer.save_pretrained(output_dir)
    print(f"Модель для задачи {task_name} сохранена в {output_dir}")


# Загрузка разделённых данных
split_data_path = './split_data_select_cols_v3.pkl'
if not os.path.exists(split_data_path):
    raise FileNotFoundError(f"Файл {split_data_path} не найден. Запустите prepare_data_select_cols_v3.py сначала.")

with open(split_data_path, 'rb') as f:
    split_data = pickle.load(f)

train_texts = split_data['train_texts']
val_texts = split_data['val_texts']
train_labels = split_data['train_labels']
val_labels = split_data['val_labels']

# Запуск обучения для каждой задачи
for task_name in ['brand2', 'proizvod2', 'pack', 'category']: # Добавлена 'category'
    output_dir = f'./my_distilbert_model_{task_name}_cpu'
    train_model_for_task(
        task_name=task_name,
        train_texts=train_texts,
        train_labels=train_labels[task_name],
        val_texts=val_texts,
        val_labels=val_labels[task_name],
        output_dir=output_dir
    )

print("\n--- Обучение всех моделей завершено ---")

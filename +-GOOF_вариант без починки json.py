import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig, LogitsProcessor
from transformers_re import RegexLogitsProcessor
import os

import pandas as pd
import json
import numpy as np

class Question_generator:

    def __init__(self, model,  tokenizer):
        self.model = model
        self.tokenizer = tokenizer

    @staticmethod
    def extract_json(text):
        start = text.find("{")
        end = text.rfind("}") + 1
    
        if start == -1 or end == 0:
            raise ValueError("JSON не найден")
    
        return text[start:end]
    
    
    def generate_test_question(self, scientific_text, max_retries=3, max_new_tokens=512, temperature=0.7, top_p=0.9, seed=None, do_sample=True):
        system_prompt = """
    Ты генератор тестовых вопросов.
    
    Твоя задача: на основе научного текста создать один вопрос для проверки студента.
    
    Правила:
    - Верни только валидный JSON.
    - Не пиши пояснения.
    - Не используй markdown.
    - Вопрос должен иметь ровно один правильный ответ.
    - Должно быть ровно 4 варианта ответа.
    - correct_index — индекс правильного ответа от 0 до 3.
    - Внутри строк JSON не используй обычные двойные кавычки ".
    - Если нужно выделить название, используй русские кавычки «...».
    - Все значения должны быть строками без неэкранированных символов.
    
    Формат ответа строго такой:
    {
      "question": "текст вопроса",
      "options": [
        "вариант 1",
        "вариант 2",
        "вариант 3",
        "вариант 4"
      ],
      "correct_index": 0
    }
    """
    
        user_prompt = f"""
    На основе следующего научного текста составь тестовый вопрос:
    
    {scientific_text}
    """
    
        messages = [
            {"role": "system", "content": system_prompt.strip()},
            {"role": "user", "content": user_prompt.strip()}
        ]
    
        input_tensor = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt"
        ).to(self.model.device)

        # Установка seed для воспроизводимости (если передан)
        if seed is not None:
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        
        for attempt in range(max_retries):
            outputs = self.model.generate(
                input_tensor,
                max_new_tokens=512,
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p,
                pad_token_id=self.tokenizer.eos_token_id
            )
    
            raw_text = self.tokenizer.decode(
                outputs[0][input_tensor.shape[1]:],
                skip_special_tokens=True
            ).strip()
    
            try:
                #data = json.loads(raw_text)
                data = json.loads(self.extract_json(raw_text))
                
                
    
                if not isinstance(data, dict):
                    raise ValueError("Ответ не является JSON-объектом")
    
                if "question" not in data:
                    raise ValueError("Нет поля question")
    
                if "options" not in data:
                    raise ValueError("Нет поля options")
    
                if "correct_index" not in data:
                    raise ValueError("Нет поля correct_index")
    
                if not isinstance(data["options"], list):
                    raise ValueError("options должен быть списком")
    
                if len(data["options"]) != 4:
                    raise ValueError("Должно быть ровно 4 варианта")
    
                if not isinstance(data["correct_index"], int):
                    raise ValueError("correct_index должен быть числом")
    
                if data["correct_index"] < 0 or data["correct_index"] > 3:
                    raise ValueError("correct_index должен быть от 0 до 3")
    
                data["correct_answer"] = data["options"][data["correct_index"]]
    
                return data
    
            except Exception as e:
                print(f"Попытка {attempt + 1} не удалась:")
                print(raw_text)
                print("Ошибка:", e)
    
        raise ValueError("Модель не смогла сгенерировать валидный JSON")
    
    def generate_multi_answer_question(self, scientific_text, max_retries=3, max_new_tokens=768, temperature=0.7, top_p=0.9, seed=None, do_sample=True):
        system_prompt = """
    Ты генератор тестовых вопросов с несколькими правильными ответами.
    
    Твоя задача: на основе научного текста создать один вопрос для проверки студента.
    
    Правила:
    - Верни только валидный JSON.
    - Не пиши пояснения.
    - Не используй markdown.
    - Вопрос должен иметь несколько правильных ответов.
    - Всего вариантов ответа должно быть от 4 до 8.
    - Правильных вариантов должно быть от 2 до 5.
    - correct_indices — список индексов правильных ответов.
    - Индексы вариантов начинаются с 0.
    - Все correct_indices должны ссылаться только на существующие варианты.
    - Вопрос должен быть таким, чтобы правильные ответы можно было определить из текста.
    - Неправильные варианты должны быть правдоподобными, но неверными.
    - Внутри строк JSON не используй обычные двойные кавычки ".
    - Если нужно выделить название, используй русские кавычки «...».
    - Все значения должны быть строками без неэкранированных символов.
    
    Формат ответа строго такой:
    {
      "question": "текст вопроса",
      "options": [
        "вариант 1",
        "вариант 2",
        "вариант 3",
        "вариант 4",
        "вариант 5"
      ],
      "correct_indices": [0, 2]
    }
    """
    
        user_prompt = f"""
    На основе следующего научного текста составь тестовый вопрос с несколькими правильными ответами:
    
    {scientific_text}
    """
    
        messages = [
            {"role": "system", "content": system_prompt.strip()},
            {"role": "user", "content": user_prompt.strip()}
        ]
    
        input_tensor = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt"
        ).to(self.model.device)
    
        for attempt in range(max_retries):
            outputs = self.model.generate(
                input_tensor,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p,
                pad_token_id=self.tokenizer.eos_token_id
            )
    
            raw_text = self.tokenizer.decode(
                outputs[0][input_tensor.shape[1]:],
                skip_special_tokens=True
            ).strip()
    
            try:
                json_text = self.extract_json(raw_text)
                data = json.loads(json_text)
    
                if not isinstance(data, dict):
                    raise ValueError("Ответ не является JSON-объектом")
    
                if "question" not in data:
                    raise ValueError("Нет поля question")
    
                if "options" not in data:
                    raise ValueError("Нет поля options")
    
                if "correct_indices" not in data:
                    raise ValueError("Нет поля correct_indices")
    
                if not isinstance(data["question"], str):
                    raise ValueError("question должен быть строкой")
    
                if not isinstance(data["options"], list):
                    raise ValueError("options должен быть списком")
    
                if not 4 <= len(data["options"]) <= 8:
                    raise ValueError("Вариантов ответа должно быть от 4 до 8")
    
                if not all(isinstance(option, str) for option in data["options"]):
                    raise ValueError("Все варианты ответа должны быть строками")
    
                if not isinstance(data["correct_indices"], list):
                    raise ValueError("correct_indices должен быть списком")
    
                if not 2 <= len(data["correct_indices"]) <= 5:
                    raise ValueError("Правильных ответов должно быть от 2 до 5")
    
                if not all(isinstance(index, int) for index in data["correct_indices"]):
                    raise ValueError("Все correct_indices должны быть числами")
    
                if len(set(data["correct_indices"])) != len(data["correct_indices"]):
                    raise ValueError("correct_indices не должен содержать дубликаты")
    
                option_count = len(data["options"])
    
                for index in data["correct_indices"]:
                    if index < 0 or index >= option_count:
                        raise ValueError("correct_indices содержит индекс вне диапазона вариантов")
    
                data["correct_indices"] = sorted(data["correct_indices"])
                data["correct_answers"] = [
                    data["options"][index] for index in data["correct_indices"]
                ]
    
                return data
    
            except Exception as e:
                print(f"Попытка {attempt + 1} не удалась:")
                print(raw_text)
                print("Ошибка:", e)
    
        raise ValueError("Модель не смогла сгенерировать валидный JSON")
    
    
    def generate_matching_question(self ,scientific_text, max_retries=3, max_new_tokens=1024, temperature=0.7, top_p=0.9, seed=None, do_sample=True):
        system_prompt = """
    Ты генератор заданий на соотнесение.
    
    Твоя задача: на основе научного текста создать задание, где студент должен соотнести определения с правильными ответами.
    
    Правила:
    - Верни только валидный JSON.
    - Не пиши пояснения.
    - Не используй markdown.
    - Должно быть ровно 5 элементов слева.
    - Должно быть ровно 5 элементов справа.
    - Каждый элемент слева должен иметь ровно одну правильную пару справа.
    - Каждый элемент справа должен использоваться ровно один раз.
    - left_items — это определения, признаки или описания.
    - right_items — это термины, понятия, названия или ответы.
    - correct_matches содержит правильные пары.
    - id элементов должны быть числами от 0 до 4.
    - Ответы справа желательно перемешивать, чтобы порядок не совпадал напрямую.
    - Внутри строк JSON не используй обычные двойные кавычки ".
    - Если нужно выделить название, используй русские кавычки «...».
    - Все значения должны быть строками без неэкранированных символов.
    
    Формат ответа строго такой:
    {
      "instruction": "Соотнесите определения с правильными терминами.",
      "left_items": [
        {"id": 0, "text": "определение 1"},
        {"id": 1, "text": "определение 2"},
        {"id": 2, "text": "определение 3"},
        {"id": 3, "text": "определение 4"},
        {"id": 4, "text": "определение 5"}
      ],
      "right_items": [
        {"id": 0, "text": "ответ 1"},
        {"id": 1, "text": "ответ 2"},
        {"id": 2, "text": "ответ 3"},
        {"id": 3, "text": "ответ 4"},
        {"id": 4, "text": "ответ 5"}
      ],
      "correct_matches": [
        {"left_id": 0, "right_id": 2},
        {"left_id": 1, "right_id": 4},
        {"left_id": 2, "right_id": 0},
        {"left_id": 3, "right_id": 1},
        {"left_id": 4, "right_id": 3}
      ]
    }
    """
    
        user_prompt = f"""
    На основе следующего научного текста составь задание на соотнесение.
    
    Нужно создать 5 определений и 5 ответов, которые студент должен сопоставить.
    
    Научный текст:
    {scientific_text}
    """
    
        messages = [
            {"role": "system", "content": system_prompt.strip()},
            {"role": "user", "content": user_prompt.strip()}
        ]
    
        input_tensor = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt"
        ).to(self.model.device)
    
        for attempt in range(max_retries):
            outputs = self.model.generate(
                input_tensor,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature,
                top_p=top_p,
                pad_token_id=self.tokenizer.eos_token_id,
 
            )
    
            raw_text = self.tokenizer.decode(
                outputs[0][input_tensor.shape[1]:],
                skip_special_tokens=True
            ).strip()
    
            try:
                json_text = self.extract_json(raw_text)
                data = json.loads(json_text)
    
                if not isinstance(data, dict):
                    raise ValueError("Ответ не является JSON-объектом")
    
                required_fields = ["instruction", "left_items", "right_items", "correct_matches"]
    
                for field in required_fields:
                    if field not in data:
                        raise ValueError(f"Нет поля {field}")
    
                if not isinstance(data["instruction"], str):
                    raise ValueError("instruction должен быть строкой")
    
                if not isinstance(data["left_items"], list):
                    raise ValueError("left_items должен быть списком")
    
                if not isinstance(data["right_items"], list):
                    raise ValueError("right_items должен быть списком")
    
                if not isinstance(data["correct_matches"], list):
                    raise ValueError("correct_matches должен быть списком")
    
                if len(data["left_items"]) != 5:
                    raise ValueError("left_items должен содержать ровно 5 элементов")
    
                if len(data["right_items"]) != 5:
                    raise ValueError("right_items должен содержать ровно 5 элементов")
    
                if len(data["correct_matches"]) != 5:
                    raise ValueError("correct_matches должен содержать ровно 5 пар")
    
                left_ids = []
                right_ids = []
    
                for item in data["left_items"]:
                    if not isinstance(item, dict):
                        raise ValueError("Каждый left_item должен быть объектом")
    
                    if "id" not in item or "text" not in item:
                        raise ValueError("Каждый left_item должен иметь id и text")
    
                    if not isinstance(item["id"], int):
                        raise ValueError("id в left_items должен быть числом")
    
                    if not isinstance(item["text"], str):
                        raise ValueError("text в left_items должен быть строкой")
    
                    left_ids.append(item["id"])
    
                for item in data["right_items"]:
                    if not isinstance(item, dict):
                        raise ValueError("Каждый right_item должен быть объектом")
    
                    if "id" not in item or "text" not in item:
                        raise ValueError("Каждый right_item должен иметь id и text")
    
                    if not isinstance(item["id"], int):
                        raise ValueError("id в right_items должен быть числом")
    
                    if not isinstance(item["text"], str):
                        raise ValueError("text в right_items должен быть строкой")
    
                    right_ids.append(item["id"])
    
                if sorted(left_ids) != [0, 1, 2, 3, 4]:
                    raise ValueError("id в left_items должны быть от 0 до 4 без повторов")
    
                if sorted(right_ids) != [0, 1, 2, 3, 4]:
                    raise ValueError("id в right_items должны быть от 0 до 4 без повторов")
    
                matched_left_ids = []
                matched_right_ids = []
    
                for match in data["correct_matches"]:
                    if not isinstance(match, dict):
                        raise ValueError("Каждый match должен быть объектом")
    
                    if "left_id" not in match or "right_id" not in match:
                        raise ValueError("Каждый match должен иметь left_id и right_id")
    
                    if not isinstance(match["left_id"], int):
                        raise ValueError("left_id должен быть числом")
    
                    if not isinstance(match["right_id"], int):
                        raise ValueError("right_id должен быть числом")
    
                    if match["left_id"] not in left_ids:
                        raise ValueError("left_id ссылается на несуществующий left_item")
    
                    if match["right_id"] not in right_ids:
                        raise ValueError("right_id ссылается на несуществующий right_item")
    
                    matched_left_ids.append(match["left_id"])
                    matched_right_ids.append(match["right_id"])
    
                if sorted(matched_left_ids) != [0, 1, 2, 3, 4]:
                    raise ValueError("Каждый left_id должен использоваться ровно один раз")
    
                if sorted(matched_right_ids) != [0, 1, 2, 3, 4]:
                    raise ValueError("Каждый right_id должен использоваться ровно один раз")
    
                left_map = {item["id"]: item["text"] for item in data["left_items"]}
                right_map = {item["id"]: item["text"] for item in data["right_items"]}
    
                data["resolved_matches"] = [
                    {
                        "definition": left_map[match["left_id"]],
                        "answer": right_map[match["right_id"]]
                    }
                    for match in data["correct_matches"]
                ]
    
                return data
    
            except Exception as e:
                print(f"Попытка {attempt + 1} не удалась:")
                print(raw_text)
                print("Ошибка:", e)
    
        raise ValueError("Модель не смогла сгенерировать валидное задание на соотнесение")

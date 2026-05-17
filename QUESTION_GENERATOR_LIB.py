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

    @staticmethod
    def _strip_code_fences(text):
        text = str(text).strip()
        if text.startswith("```"):
            lines = text.splitlines()
            if lines and lines[0].strip().startswith("```"):
                lines = lines[1:]
            if lines and lines[-1].strip().startswith("```"):
                lines = lines[:-1]
            text = "\n".join(lines).strip()
        return text

    @staticmethod
    def _repair_broken_json_lines(json_text):
        """Лечит частый кейс: объект списка оборвался без закрывающей кавычки/скобки."""
        lines = json_text.splitlines()
        fixed_lines = []

        for i, line in enumerate(lines):
            stripped = line.rstrip()
            next_non_empty = ""
            for j in range(i + 1, len(lines)):
                if lines[j].strip():
                    next_non_empty = lines[j].strip()
                    break

            # Например: {"id": 4, "text": "Кадровый дефицит"
            if '{"id"' in stripped and '"text"' in stripped and '}' not in stripped:
                need_comma = not next_non_empty.startswith("]")
                stripped = stripped + '"}' + ("," if need_comma else "")

            fixed_lines.append(stripped)

        return "\n".join(fixed_lines)

    @staticmethod
    def _escape_inner_quotes(json_text):
        """
        Экранирует невалидные двойные кавычки внутри строк.
        Пример: "ОЭЗ "Технополис Москва"" -> "ОЭЗ \"Технополис Москва\""
        """
        result = []
        in_string = False
        escaped = False
        n = len(json_text)

        for i, ch in enumerate(json_text):
            if ch == "\\" and in_string:
                result.append(ch)
                escaped = not escaped
                continue

            if ch == '"' and not escaped:
                if not in_string:
                    in_string = True
                    result.append(ch)
                else:
                    # Смотрим на следующий значимый символ: если это JSON-разделитель,
                    # то кавычка закрывает строку. Иначе это внутренняя кавычка.
                    j = i + 1
                    while j < n and json_text[j].isspace():
                        j += 1

                    next_ch = json_text[j] if j < n else ""
                    if next_ch in [":", ",", "}", "]", ""]:
                        in_string = False
                        result.append(ch)
                    else:
                        result.append('\\"')
                escaped = False
                continue

            result.append(ch)
            escaped = False

        return "".join(result)

    @classmethod
    def repair_json_text(cls, text):
        """
        Ремонтирует самые частые поломки JSON от LLM:
        - markdown fences;
        - обычные Python-значения True/False/None;
        - неэкранированные двойные кавычки внутри строк;
        - значения вида "text": «...». без открывающей двойной кавычки;
        - элементы вида {"id": 2, "какой-то текст"} без ключа "text";
        - висячие запятые перед ] или }.
        """
        import re

        json_text = cls.extract_json(cls._strip_code_fences(text))
        json_text = json_text.replace("\ufeff", "").strip()

        # Python-like литералы -> JSON-like литералы
        json_text = re.sub(r"\bNone\b", "null", json_text)
        json_text = re.sub(r"\bTrue\b", "true", json_text)
        json_text = re.sub(r"\bFalse\b", "false", json_text)

        # Значение после двоеточия начинается с русской кавычки, а не с JSON-кавычки:
        # "text": «Название».  -> "text": "«Название»."
        json_text = re.sub(
            r':\s*«([^\n\r{}\[\]]+?)»\s*\.?(?=\s*[,}\]])',
            lambda m: ': "«' + m.group(1).strip() + '»."',
            json_text,
        )
        json_text = re.sub(
            r':\s*«([^\n\r{}\[\]]+?)»\s*\.\s*"(?=\s*[,}\]])',
            lambda m: ': "«' + m.group(1).strip() + '»."',
            json_text,
        )

        # Частая ошибка matching: {"id": 2, "МЦОК НИИМЭ — ..."}
        # превращаем в {"id": 2, "text": "МЦОК НИИМЭ — ..."}
        json_text = re.sub(
            r'\{\s*"id"\s*:\s*(\d+)\s*,\s*"([^"{}\[\]\n\r:]+?)"\s*\}',
            r'{"id": \1, "text": "\2"}',
            json_text,
        )

        json_text = cls._repair_broken_json_lines(json_text)
        json_text = cls._escape_inner_quotes(json_text)

        # Убираем висячие запятые перед закрывающими скобками.
        json_text = re.sub(r",\s*([}\]])", r"\1", json_text)

        return json_text

    @classmethod
    def parse_model_json(cls, raw_text, context="generic"):
        """
        Сначала парсим как есть. Если не вышло — чиним JSON и парсим повторно.
        context нужен, чтобы после синтаксического ремонта сделать мягкую нормализацию структуры.
        """
        json_text = cls.extract_json(raw_text)

        try:
            data = json.loads(json_text)
        except Exception:
            fixed_json_text = cls.repair_json_text(raw_text)
            data = json.loads(fixed_json_text)

        if context == "single":
            data = cls._normalize_single_question(data)
        elif context == "multi":
            data = cls._normalize_multi_question(data)
        elif context == "matching":
            data = cls._normalize_matching_question(data)

        return data

    @staticmethod
    def _normalize_single_question(data):
        """Мягко чинит структуру вопроса с одним правильным ответом."""
        if not isinstance(data, dict):
            return data

        if "correct_index" in data and isinstance(data["correct_index"], str) and data["correct_index"].isdigit():
            data["correct_index"] = int(data["correct_index"])

        if isinstance(data.get("options"), list) and isinstance(data.get("correct_index"), int):
            options = data["options"]
            ci = data["correct_index"]

            # Если вариантов больше 4, сохраняем правильный ответ и добираем дистракторы.
            if len(options) > 4 and 0 <= ci < len(options):
                correct_answer = options[ci]
                new_options = []
                for idx, option in enumerate(options):
                    if idx != ci and option not in new_options:
                        new_options.append(option)
                    if len(new_options) == 3:
                        break
                new_options.append(correct_answer)
                data["options"] = new_options
                data["correct_index"] = len(new_options) - 1

        return data

    @staticmethod
    def _normalize_multi_question(data):
        """Мягко чинит структуру вопроса с несколькими правильными ответами."""
        if not isinstance(data, dict):
            return data

        if isinstance(data.get("correct_indices"), list):
            fixed_indices = []
            for index in data["correct_indices"]:
                if isinstance(index, int):
                    fixed_indices.append(index)
                elif isinstance(index, str) and index.isdigit():
                    fixed_indices.append(int(index))
            data["correct_indices"] = sorted(set(fixed_indices))

        if isinstance(data.get("options"), list) and isinstance(data.get("correct_indices"), list):
            options = data["options"]
            correct_indices = [i for i in data["correct_indices"] if 0 <= i < len(options)]

            # Если вариантов больше 8, сохраняем правильные и добираем неправильные до лимита.
            if len(options) > 8:
                keep = []
                for i in correct_indices:
                    if i not in keep:
                        keep.append(i)
                for i in range(len(options)):
                    if i not in keep:
                        keep.append(i)
                    if len(keep) == 8:
                        break

                old_to_new = {old_i: new_i for new_i, old_i in enumerate(keep)}
                data["options"] = [options[i] for i in keep]
                data["correct_indices"] = sorted(old_to_new[i] for i in correct_indices if i in old_to_new)

        return data

    @staticmethod
    def _normalize_matching_question(data):
        """Мягко чинит структуру задания на соотнесение."""
        if not isinstance(data, dict):
            return data

        for key in ["left_items", "right_items"]:
            if isinstance(data.get(key), list):
                fixed_items = []
                for item in data[key]:
                    if not isinstance(item, dict):
                        continue

                    # Если модель дала {"id": 2, "МЦОК НИИМЭ": "..."}, берём первый не-id ключ как text.
                    if "text" not in item:
                        for k, v in list(item.items()):
                            if k != "id":
                                if isinstance(v, str) and v:
                                    item["text"] = f"{k}: {v}"
                                else:
                                    item["text"] = str(k)
                                break

                    fixed_items.append(item)
                data[key] = fixed_items

        if not isinstance(data.get("correct_matches"), list):
            return data

        # Если right_items больше 5, но correct_matches ссылается только на 5 ответов,
        # оставляем только реально используемые ответы и перенумеровываем id в 0..4.
        if isinstance(data.get("right_items"), list) and len(data["right_items"]) > 5:
            used_right_ids = []
            for match in data["correct_matches"]:
                if isinstance(match, dict) and "right_id" in match and match["right_id"] not in used_right_ids:
                    used_right_ids.append(match["right_id"])

            right_by_id = {
                item.get("id"): item
                for item in data["right_items"]
                if isinstance(item, dict) and "id" in item
            }

            if len(used_right_ids) == 5 and all(rid in right_by_id for rid in used_right_ids):
                old_to_new = {old_id: new_id for new_id, old_id in enumerate(used_right_ids)}
                new_right_items = []
                for old_id in used_right_ids:
                    item = dict(right_by_id[old_id])
                    item["id"] = old_to_new[old_id]
                    new_right_items.append(item)

                for match in data["correct_matches"]:
                    if isinstance(match, dict) and match.get("right_id") in old_to_new:
                        match["right_id"] = old_to_new[match["right_id"]]

                data["right_items"] = new_right_items

        return data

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
                data = self.parse_model_json(raw_text, context="single")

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
                data = self.parse_model_json(raw_text, context="multi")
    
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
                data = self.parse_model_json(raw_text, context="matching")
    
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

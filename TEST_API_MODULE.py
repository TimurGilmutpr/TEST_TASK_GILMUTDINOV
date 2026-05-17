"""
test_api.py
API для автоматической генерации тестовых вопросов на основе статей с сайта.
Использует URL_SEARCH_LIB для парсинга статей и QUESTION_GENERATOR_LIB для генерации вопросов через LLM.
"""

import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
from tqdm import tqdm
from typing import List, Dict, Optional, Union

# Импорт существующих библиотек
from URL_SEARCH_LIB import get_article_links, parse_article
from QUESTION_GENERATOR_LIB import Question_generator

class TestGenerator:
    """
    Класс для автоматической генерации тестов на основе статей.
    Загружает модель, собирает статьи, генерирует вопросы разных типов и сохраняет в Excel.
    """
    def __init__(
        self,
        #model_name: str = "ai-sage/GigaChat3.1-10B-A1.8B-bf16",
        model_name: str = "my_gigachat_model",
        device_map: str = "auto",
        torch_dtype: torch.dtype = torch.bfloat16,
        trust_remote_code: bool = True
    ):
        """
        Инициализация генератора: загрузка модели и токенизатора.
        """
        print(f"Загрузка модели {model_name}...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, trust_remote_code=trust_remote_code
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=trust_remote_code,
            device_map=device_map,
            torch_dtype=torch_dtype
        )
        self.model.generation_config = GenerationConfig.from_pretrained(model_name)
        self.question_gen = Question_generator(self.model, self.tokenizer)
        print("Модель готова.")

    def collect_articles(self, base_url: str, max_articles: int = 5) -> pd.DataFrame:
        """
        Сбор статей с указанного URL.
        Возвращает DataFrame с колонками: link, title, date, text, full_text.
        """
        article_links = get_article_links(base_url, max_articles)
        data = []
        for link in article_links:
            article_data = parse_article(link)
            # Добавляем полный текст как заголовок + дата + текст
            article_data["full_text"] = (
                article_data["title"] + "\n" + article_data["date"] + "\n" + article_data["text"]
            )
            data.append(article_data)
        df = pd.DataFrame(data)
        return df

    def generate_single_question(self, text: str, **kwargs) -> Dict:
        """
        Генерация вопроса с одним правильным ответом.
        Дополнительные параметры передаются в generate_test_question.
        """
        return self.question_gen.generate_test_question(text, **kwargs)

    def generate_multi_question(self, text: str, **kwargs) -> Dict:
        """
        Генерация вопроса с несколькими правильными ответами.
        """
        return self.question_gen.generate_multi_answer_question(text, **kwargs)

    def generate_matching_task(self, text: str, **kwargs) -> Dict:
        """
        Генерация задания на соотнесение.
        """
        return self.question_gen.generate_matching_question(text, **kwargs)

    def generate_questions_for_article(
        self,
        full_text: str,
        num_single: int = 4,
        num_multi: int = 4,
        num_matching: int = 2,
        single_kwargs: Optional[Dict] = None,
        multi_kwargs: Optional[Dict] = None,
        matching_kwargs: Optional[Dict] = None
    ) -> List[Dict]:
        """
        Генерация набора вопросов для одной статьи.
        :param full_text: текст статьи (включая заголовок и дату)
        :param num_single: количество вопросов с одним ответом
        :param num_multi: количество вопросов с несколькими ответами
        :param num_matching: количество заданий на соотнесение
        :param single_kwargs: доп. параметры для generate_test_question
        :param multi_kwargs: доп. параметры для generate_multi_answer_question
        :param matching_kwargs: доп. параметры для generate_matching_question
        :return: список из (num_single+num_multi+num_matching) словарей с вопросами
        """
        questions = []

        # Генерация single-choice
        single_kwargs = single_kwargs or {}
        for i in range(num_single):
            try:
                q = self.generate_single_question(full_text, **single_kwargs)
                questions.append(q)
            except Exception as e:
                questions.append({"error": str(e), "type": "single"})
                print(f"Ошибка генерации single вопроса: {e}")

        # Генерация multi-choice
        multi_kwargs = multi_kwargs or {}
        for i in range(num_multi):
            try:
                q = self.generate_multi_question(full_text, **multi_kwargs)
                questions.append(q)
            except Exception as e:
                questions.append({"error": str(e), "type": "multi"})
                print(f"Ошибка генерации multi вопроса: {e}")

        # Генерация matching
        matching_kwargs = matching_kwargs or {}
        for i in range(num_matching):
            try:
                q = self.generate_matching_task(full_text, **matching_kwargs)
                questions.append(q)
            except Exception as e:
                questions.append({"error": str(e), "type": "matching"})
                print(f"Ошибка генерации matching задания: {e}")

        return questions

    def process_and_save(
        self,
        base_url: str,
        max_articles: int = 5,
        output_file: str = "generated_tests.xlsx",
        num_single: int = 4,
        num_multi: int = 4,
        num_matching: int = 2,
        single_kwargs: Optional[Dict] = None,
        multi_kwargs: Optional[Dict] = None,
        matching_kwargs: Optional[Dict] = None
    ) -> pd.DataFrame:
        """
        Полный пайплайн: сбор статей, генерация вопросов, сохранение в Excel.
        Возвращает итоговый DataFrame.
        """
        # 1. Сбор статей
        print(f"Сбор статей с {base_url}, не более {max_articles}...")
        articles_df = self.collect_articles(base_url, max_articles)
        if articles_df.empty:
            raise ValueError("Не удалось собрать ни одной статьи.")

        # 2. Генерация вопросов для каждой статьи
        all_questions = []
        for idx, row in tqdm(articles_df.iterrows(), total=len(articles_df), desc="Генерация вопросов"):
            full_text = row["full_text"]
            q_list = self.generate_questions_for_article(
                full_text,
                num_single=num_single,
                num_multi=num_multi,
                num_matching=num_matching,
                single_kwargs=single_kwargs,
                multi_kwargs=multi_kwargs,
                matching_kwargs=matching_kwargs
            )
            all_questions.append(q_list)

        # 3. Создание колонок Question_1 ... Question_N
        total_questions_per_article = num_single + num_multi + num_matching
        for q_idx in range(total_questions_per_article):
            col_name = f"Question_{q_idx+1}"
            articles_df[col_name] = [q_list[q_idx] if q_idx < len(q_list) else None for q_list in all_questions]

        # 4. Сохранение
        articles_df.to_excel(output_file, index=False)
        print(f"Результаты сохранены в {output_file}")
        return articles_df

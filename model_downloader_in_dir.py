from URL_SEARCH_LIB import *
from QUESTION_GENERATOR_LIB import Question_generator
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig, LogitsProcessor


model_name = "ai-sage/GigaChat3.1-10B-A1.8B-bf16"

tokenizer = AutoTokenizer.from_pretrained(model_name,
                                          trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(model_name,
                                             trust_remote_code=True,
                                             device_map="auto",
                                             torch_dtype=torch.bfloat16,
                                            )
model.generation_config = GenerationConfig.from_pretrained(model_name)


save_directory = "my_gigachat_model"
model.save_pretrained(save_directory)
tokenizer.save_pretrained(save_directory)
model.generation_config.save_pretrained(save_directory)

print(f"Модель и токенизатор сохранены в {save_directory}")
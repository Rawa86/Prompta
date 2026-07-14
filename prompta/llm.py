"""LLM loading and deterministic chat generation."""

from dataclasses import dataclass
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from .config import MODEL_NAME, RANDOM_SEED


@dataclass
class LLMGenerator:
    model_name: str = MODEL_NAME
    max_length: int = 4096

    def __post_init__(self):
        set_seed(RANDOM_SEED)
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        self.model.eval()

    def generate_chat(self, system_prompt: str, user_prompt: str, max_new_tokens: int = 180,
                      do_sample: bool = False, temperature: float = 0.15) -> str:
        messages = [
            {"role": "system", "content": system_prompt.strip()},
            {"role": "user", "content": user_prompt.strip()},
        ]
        text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        ).to(self.model.device)
        input_len = inputs["input_ids"].shape[1]
        kwargs = dict(
            **inputs,
            max_new_tokens=max_new_tokens,
            pad_token_id=self.tokenizer.pad_token_id,
            use_cache=True,
        )
        if do_sample:
            kwargs.update({"do_sample": True, "temperature": temperature, "top_p": 0.9})
        else:
            kwargs["do_sample"] = False
        with torch.no_grad():
            output = self.model.generate(**kwargs)
        new_tokens = output[0][input_len:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

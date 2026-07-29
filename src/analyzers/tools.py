import torch
from typing import Any, Dict, List, Tuple
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    BitsAndBytesConfig
)
import warnings

from src.analyzers.hooks import LayerOutputCollector

warnings.filterwarnings('ignore')

def load_model(model_name: str, force_eager: bool = False) -> Tuple[Any, Any]:
    """
    Загрузка модели независимо от устройства.
    ---

    Под CPU грузится модель в fp32. Под GPU - fp16.

    Args:
        model_name (str): Название модели.
        force_eager (bool): Использование eager внимания в ходе вычислений. <b>Defaults to False</b>. 

    Returns:
        Tuple[Any, Any]: Объекты модели и токенизатора.
    """
    cuda_available = torch.cuda.is_available()

    attn_implementation = "eager" if force_eager else None

    if cuda_available:
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        torch_dtype = torch.float16
    else:
        quantization_config = BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_enable_fp32_cpu_offload=True,
        )
        torch_dtype = torch.float32

    device_map = "auto" if cuda_available else {"": "cpu"}

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=quantization_config,
        device_map=device_map,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
        low_cpu_mem_usage=True,
        attn_implementation=attn_implementation
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


def __choose_by_top_p(logits: torch.Tensor, top_p: float = 0.9) -> torch.Tensor:
    """
    Выбор самых вероятных токенов с суммарной вероятностью не более `top_p`.
    ---

    Args:
        logits (torch.Tensor): Логиты от нейронной сети.
        top_p (float, optional): Суммарная пороговая вероятность. <b>Defaults to 0.9</b>.

    Returns:
        torch.Tensor: Уменьшенный тензор с токенами.
    """
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)

    sorted_indices_to_remove = cumulative_probs > top_p
    sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
    sorted_indices_to_remove[..., 0] = 0

    indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
    logits = logits.masked_fill(indices_to_remove, float('-inf'))
    return logits


def generate_step_by_step(model: Tuple[Any, Any], prompt: str, collector: LayerOutputCollector,
                           max_new_tokens: int = 50, temperature: float = 0.7, top_p: float = 0.9) -> Tuple[str, List]:
    """
    Генерация ответа моделью со сбором данных.
    ---

    Args:
        model (Tuple[Any, Any]): Языковая модель.
        prompt (str): Промпт в текстовом виде.
        collector (LayerOutputCollector): Хуковый сборщик для активаций слоёв.
        max_new_tokens (int, optional): Максимальная длина ответа. <b>Defaults to 50</b>.
        temperature (float, optional): Температура генерации для детерменированности ответаов. <b>Defaults to 0.7</b>.
        top_p (float, optional): Суммарная вероятность токенов при выборке в ответе. <b>Defaults to 0.9</b>.

    Returns:
        Tuple[str, Dict]: Ответ модели на промпт и словарь с активациями слоёв по токенам.
    """
    lm, tokenizer = model

    inputs = tokenizer(prompt, return_tensors="pt")
    device = next(lm.parameters()).device
    input_ids = inputs["input_ids"].to(device)

    attention_mask = inputs.get("attention_mask", None)
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    activations_per_token = []
    past_key_values = None

    with torch.no_grad():
        for step in range(max_new_tokens):
            collector.clear()

            outputs = lm(
                input_ids=input_ids,
                attention_mask=attention_mask,
                return_dict=True,
                past_key_values=past_key_values
            )
            past_key_values = outputs.past_key_values

            step_activations = {
                layer: act.clone() for layer, act in collector.outputs.items()
            }
            activations_per_token.append(step_activations)

            logits = outputs.logits[:, -1, :] / temperature

            if top_p < 1.0:
                logits = __choose_by_top_p(logits, top_p)

            probs = torch.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            input_ids = torch.cat([input_ids, next_token], dim=-1)
            if attention_mask is not None:
                attention_mask = torch.cat([attention_mask, torch.ones((1, 1), device=device)], dim=-1)

            if next_token.item() == tokenizer.eos_token_id:
                break

    return tokenizer.decode(input_ids[0], skip_special_tokens=True), activations_per_token


def generate(model: Tuple[Any, Any], prompt: str, max_new_tokens: int = 50,
             temperature: float = 0.7, top_p: float = 0.9) -> Tuple:
    """
    Генерация ответа моделью со сбором данных.
    ---

    Args:
        model (Tuple[Any, Any]): Языковая модель.
        prompt (str): Промпт в текстовом виде.
        max_new_tokens (int, optional): Максимальная длина ответа. <b>Defaults to 50</b>.
        temperature (float, optional): Температура генерации для детерменированности ответаов. <b>Defaults to 0.7</b>.
        top_p (float, optional): Суммарная вероятность токенов при выборке в ответе. <b>Defaults to 0.9</b>.

    Returns:
        Tuple: Ответ модели и внимание со слоёв.
    """

    lm, tokenizer = model

    inputs = tokenizer(prompt, return_tensors="pt")
    device = next(lm.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = lm.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            output_attentions=True,
            return_dict_in_generate=True
        )

    generated_text = tokenizer.decode(outputs.sequences[0], skip_special_tokens=True)

    attention_data = None
    if hasattr(outputs, 'attentions') and outputs.attentions is not None:
        attention_data = {
            'attention_per_step': outputs.attentions,
            'num_steps': len(outputs.attentions),
            'num_layers': len(outputs.attentions[0]) if outputs.attentions else 0,
        }

    return generated_text, attention_data

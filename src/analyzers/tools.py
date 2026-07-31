import torch
from typing import Any, Dict, List, Tuple, Optional
from transformers import (
    AutoTokenizer, 
    AutoModelForCausalLM, 
    BitsAndBytesConfig,
    LogitsProcessorList,
    RepetitionPenaltyLogitsProcessor,
    TemperatureLogitsWarper,
    TopPLogitsWarper,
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
            load_in_4bit              = True,
            bnb_4bit_compute_dtype    = torch.float16,
            bnb_4bit_use_double_quant = True,
            bnb_4bit_quant_type       = "nf4",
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


def generate_step_by_step(
        model: Tuple[Any, Any], 
        prompt: str,
        collector: LayerOutputCollector,
        max_new_tokens:int          = 50,
        temperature: float          = 0.7,
        top_p: float                = 0.9,
        repetition_penalty: float   = 1.1,
        do_sample: bool             = True,
        eos_token_id: Optional[int] = None,
        pad_token_id: Optional[int] = None,
        collect_attention: bool     = True,
    ) -> Tuple[str, List]:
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
        repetition_penalty (float, optional): Штраф за повторения. Defaults to 1.0.
        do_sample (bool, optional): Семплирование или жадный поиск. Defaults to True.
        eos_token_id (int, optional): ID токена конца строки.
        pad_token_id (int, optional): ID токена паддинга.
        collect_attention (bool, optional): Флаг сбора внимания или оптимизации MSA блоков.

    Returns:
        Tuple[str, Dict]: Ответ модели на промпт и список словарей с активациями слоёв по токенам.
    """
    lm, tokenizer = model

    if eos_token_id is None:
        eos_token_id = tokenizer.eos_token_id
    if pad_token_id is None:
        pad_token_id = tokenizer.pad_token_id

    inputs = tokenizer(prompt, return_tensors="pt")
    device = next(lm.parameters()).device
    input_ids = inputs["input_ids"].to(device)
    prompt_length = input_ids.shape[1]

    attention_mask = inputs.get("attention_mask", None)
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    processors = LogitsProcessorList()

    if repetition_penalty != 1.0:
        processors.append(
            RepetitionPenaltyLogitsProcessor(repetition_penalty)
        )

    if temperature != 1.0:
        processors.append(
            TemperatureLogitsWarper(temperature)
        )

    if top_p < 1.0:
        processors.append(
            TopPLogitsWarper(top_p)
        )

    activations_per_token = []
    past_key_values = None
    model_input_ids = input_ids

    with torch.no_grad():
        for step in range(max_new_tokens):
            collector.clear()

            if collect_attention:
                position_ids = None
                model_input_ids = input_ids
            else:
                position_ids = attention_mask.long().cumsum(-1) - 1
                position_ids = position_ids[:, -model_input_ids.shape[1]:]

            outputs = lm(
                input_ids         = model_input_ids,
                attention_mask    = attention_mask,
                position_ids      = position_ids,
                return_dict       = True,
                output_attentions = collect_attention,
                use_cache         = not collect_attention,
                past_key_values   = past_key_values
            )
            past_key_values = outputs.past_key_values

            if len(outputs.attentions) != len(collector._attention_layers):
                raise RuntimeError("Amount of attention layers doesn't equal to real amount of layers")

            step_activations = {
                layer: act.detach().clone() for layer, act in collector.outputs.items()
            }
            if outputs.attentions is not None:
                for layer_name, attn in zip(
                    collector._attention_layers,
                    outputs.attentions
                ):
                    step_activations[f"{layer_name}_weights"] = (
                        attn.detach().cpu()
                    )
            activations_per_token.append(step_activations)

            logits = outputs.logits[:, -1, :]

            logits = processors(input_ids, logits)

            if do_sample:
                probs = torch.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = torch.argmax(logits, dim=-1,keepdim=True)

            input_ids = torch.cat([input_ids, next_token], dim=-1)
            model_input_ids = next_token
            attention_mask = torch.cat(
                [attention_mask, attention_mask.new_ones((attention_mask.size(0), 1))], dim=-1
            )

            if next_token.item() == eos_token_id:
                break

    return tokenizer.decode(input_ids[0, prompt_length:], skip_special_tokens=True), activations_per_token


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

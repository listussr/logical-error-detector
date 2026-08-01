import torch
from typing import Any, Dict, List, Tuple, Union

from src.analyzers.math import attention_rollout, shannon_entropy, attention_flow, attention_flow_relative
from src.analyzers.tools import generate_step_by_step
from src.analyzers.hooks import LayerOutputCollector


class ModelEvaluator:
    def __init__(
            self,
            model:             Tuple[Any, Any],
            cosine_threshold:  float = 0.5,
            entropy_threshold: float = 2,
            max_new_tokens:    int   = 50,
            temperature:       float = 0.7,
            top_p:             float = 0.9,
        ):
        """
        Оценщик генерации по промпту.
        ---

        Класс собирает:
         1) скрытые состояния полносвязных слоёв для каджого токена,
         2) матрицы внимания для каждого токена,
         3) логиты модели для каждого токена.

        Далее собранные данные анализируются с использованием соответствующих операций:
         1) косинусное сходство векторов,
         2) развертка внимания,
         3) энтропия Шэннона при выборе нового токена.

        Args:
            model (Tuple[Any, Any]): Языковая модель с токенизатором - выход функции `src.analyzers.tools.load_model()`. 
            cosine_threshold (float, optional): Порог косинусного сходства. Defaults to 0.5.
            entropy_threshold (float, optional): Порог энтропии Шэннона. Defaults to 2.
            max_new_tokens (int, optional): Максимальное число токенов генерации. Defaults to 50.
            temperature (float, optional): Температура генерации. Defaults to 0.7.
            top_p (float, optional): Максимальная сумма наибольших вероятностей. Defaults to 0.9.
        """
        self.model              = model
        self._cosine_threshold  = cosine_threshold
        self._entropy_threshold = entropy_threshold
        self._max_new_tokens    = max_new_tokens
        self._temperature       = temperature
        self._top_p             = top_p
        self._evaluating_layers = []

    def set_layers(
            self, 
            attention_layers: List[str] = [], 
            mlp_layers:       List[str] = [],
            lm_head_layer:    str       = ""
        ) -> None:
        """
        Указание слоёв для сбора матриц внимания, активаций и логитов.
        ---

        Args:
            attention_layers (List[str], optional): Слои для сбора матриц внимания. Defaults to [].
            mlp_layers (List[str], optional): Слои для сбора скрытых состояний. Defaults to [].
            lm_head_layer (List[str], optional): Слой для сбора логитов. Defaults to [].
        """
        self._attention_layers  = attention_layers
        self._mlp_layers        = mlp_layers
        self._lm_head_layer     = lm_head_layer
        #self._value_layers      = self._find_value_layers()
        self._evaluating_layers = mlp_layers + [lm_head_layer] #+ attention_layers

    def __evaluate_attention_flow(self, attention_matrices: List[Dict]) -> List[torch.Tensor]:
        """
        Оценка внимания без rollout через граф внимания.
        ---

        Необходимо для борьбы с sink эффектом при последующей визуализации.

        Args:
            attention_matrices (List[Dict]): Список матриц внимания по слоям.

        Returns:
            List[torch.Tensor]: Список внимания для каждого токена.
        """
        flows_per_step = []

        for step_matrices in attention_matrices:
            layer_tensors = []
            for layer in self._attention_layers:
                attn_key = f"{layer}_weights"
                if attn_key not in step_matrices:
                    continue
                matrix = step_matrices[attn_key][0]
                matrix = matrix.permute(1, 2, 0)
                layer_tensors.append(matrix)

            if len(layer_tensors) != len(self._attention_layers):
                continue

            stacked = torch.stack(layer_tensors, dim=0)
            flow_map = attention_flow_relative(stacked)
            flows_per_step.append(flow_map)

        return flows_per_step

    def __evaluate_entropy(self, lm_head_outputs: List[torch.Tensor]) -> List[float]:
        """
        Вычисление энтропии Шэннона для генерации каждого токена.
        ---

        Args:
            lm_head_outputs (List[torch.Tensor]): Список логитов модели для каждого токена.

        Returns:
            List[float]: Список значений энтропии Шэннона для каждого токена.
        """
        entropy_series = []
        for logits in lm_head_outputs:
            entropy_val = shannon_entropy(logits)
            entropy_series.append(
                entropy_val.item() 
                if entropy_val.numel() == 1 
                else entropy_val.tolist()
            )

        return entropy_series

    def __evaluate_cosine_similarities(self, hidden_states: List[Dict[str, torch.Tensor]]) -> List[Dict]:
        """
        Вычисление косинусного сходства для всех заданных скрытых слоёв.
        ---

        Args:
            hidden_states (List[Dict[str, torch.Tensor]]): Список скрытых состояний по слоям для каждого токена.

        Returns:
            List[Dict]: Список косинусных сходств по слоям между соседними токенами.
        """
        if not hidden_states or len(hidden_states) < 2:
            return []

        layers_names = hidden_states[0].keys()

        similarities = []
        prev_token = hidden_states[0]

        for i in range(1, len(hidden_states)):
            cur_token = hidden_states[i]
            diff = {}
            for layer in layers_names:
                if layer in prev_token and layer in cur_token:
                    prev_vector = prev_token[layer][:, -1, :]
                    cur_vector = cur_token[layer][:, -1, :]
                    diff[layer] = torch.cosine_similarity(prev_vector, cur_vector)

            prev_token = cur_token
            similarities.append(diff)

        return similarities

    def __evaluate_attention_rollout(self, attention_matrices: List[Dict]) -> List[torch.Tensor]:
        """
        Вычисляет attention rollout для каждого шага генерации,
        агрегируя внимание по всем заданным слоям сразу (как того требует алгоритм).

        Args:
            attention_matrices: список словарей {f"{layer}_weights": tensor(batch, heads, N, N)}
                                по одному словарю на каждый сгенерированный токен.

        Returns:
            List[torch.Tensor]: список карт rollout (N x N) — по одной на каждый шаг генерации,
                                где N — длина последовательности на момент этого шага.
        """
        rollouts_per_step = []

        for step_matrices in attention_matrices:
            layer_tensors = []

            for layer in self._attention_layers:
                attn_key = f"{layer}_weights"
                if attn_key not in step_matrices:
                    continue

                matrix = step_matrices[attn_key][0]
                matrix = matrix.permute(1, 2, 0)
                layer_tensors.append(matrix)

            if not layer_tensors:
                continue

            if len(layer_tensors) != len(self._attention_layers):
                continue

            stacked = torch.stack(layer_tensors, dim=0)     # (L, N, N, Hd)
            rollout_map = attention_rollout(stacked)#, alpha=0.5)
            rollouts_per_step.append(rollout_map)

        return rollouts_per_step

    def __collect_layers_results(self, model_states: List[Dict[str, torch.Tensor]]) -> Tuple[List, List[Dict], List[Dict]]:
        """
        Аггрегация информации о логитах, скрытых состояниях и матрицах внимания по слоям.
        ---

        Args:
            model_states (List[Dict[str, torch.Tensor]]): Набор данных, полученный через `src.analyzers.tools.generate_step_by_step()`.

        Returns:
            Tuple[List, List[Dict], List[Dict]]: Списки скрытых состояний для каждого вида блока.
        """
        lm_head_result = []
        mlp_hidden_states = []
        attention_matrices = []
        
        for token_gen_states in model_states:
            if 'lm_head' in token_gen_states:
                lm_head_result.append(token_gen_states['lm_head'].clone())
            
            mlp_dict = {layer: token_gen_states[layer].clone() 
                    for layer in self._mlp_layers 
                    if layer in token_gen_states}
            if mlp_dict:
                mlp_hidden_states.append(mlp_dict)
            
            attn_dict = {}
            for layer in self._attention_layers:
                attn_key = f"{layer}_weights"
                if attn_key in token_gen_states:
                    attn_dict[attn_key] = token_gen_states[attn_key].clone()

            if attn_dict:
                attention_matrices.append(attn_dict)
        
        return lm_head_result, mlp_hidden_states, attention_matrices

    def evaluate_prompt(self, prompt: str) -> Dict:
        """
        Оценка генерации ответа моделью.
        ---

        Оценвается:
         1) косинусное сходство между скрытыми состояниями сети при соседних токенах,
         2) энтропия Шэннона на выходе языковой модели при генерации каждого токена,
         3) развертка внимания модели для нахождения учтённых и не учтённых мест промпта.

        Args:
            prompt (str): Текстовый промпт.

        Raises:
            RuntimeError: Ошибка отстутствия собираемых данных со слоёв.

        Returns:
            Dict: Словарь с ответом и выходными статистиками.
        """
        if len(self._evaluating_layers) == 0:
            raise RuntimeError("Call `set_layers()` method before evaluating prompt")

        collector = LayerOutputCollector(
            self.model,
            self._attention_layers,
            self._mlp_layers,
            self._lm_head_layer
        )

        response, model_states = generate_step_by_step(
            model          = self.model,
            prompt         = prompt,
            collector      = collector,
            max_new_tokens = self._max_new_tokens,
            temperature    = self._temperature,
            top_p          = self._top_p,
        )

        lm_head_result, mlp_hidden_states, attention_matrices = self.__collect_layers_results(model_states)
        entropy_series = self.__evaluate_entropy(lm_head_result)
        cosine_similarities = self.__evaluate_cosine_similarities(mlp_hidden_states)
        attentions = self.__evaluate_attention_flow(attention_matrices)

        collector.remove_hooks()

        return {
            'response': response,
            'entropy': entropy_series,
            'cosine_similarities': cosine_similarities,
            'attention': attentions
        }
import torch
from typing import Any, Dict, Tuple

class LayerOutputCollector:
    """
    Сборщиков выходов слоёв нейронной сети.
    ---
    """
    def __init__(
            self,
            model: Tuple[Any, Any],
            attention_layers: Tuple[str],
            mlp_layers: Tuple[str], 
            #value_layers: Tuple[str],
            lm_head: str
        ):
        """
        Сборщик выходов слоёв нейронной сети.
        ---

        Args:
            model (Tuple[Any, Any]): Выход функции `load_model()` из `src.analyzers.tools.py`.
            layers (Tuple[str]): Названия целевых слоёв для сбора данных.

        Raises:
            ValueError: _description_
        """
        self._layers_outputs  = {}
        self._model_structure = [name for name, _ in model[0].named_modules()]
        self._handles         = []

        self._attention_layers = attention_layers
        self._mlp_layers       = mlp_layers
        self._lm_head          = lm_head
        #self._value_layers     = value_layers

        layers = self._mlp_layers + [self._lm_head] #+ self._attention_layers

        for layer in layers:
            if layer not in self._model_structure:
                raise ValueError(
                    f"Incorrect layer name [{layer}]. Required: {self._model_structure}"
                )
            module = model[0].get_submodule(layer)

            handle = module.register_forward_hook(
                self._create_hook(layer)
            )
            self._handles.append(handle)


    def _create_hook(self, module_name: str):
        """
        Фабрика хуков для произвольных слоёв.
        ---

        Args:
            module_name (str): Название слоя.
        """
        def hook(module, input, output):
            if module_name == "lm_head":
                self._layers_outputs[module_name] = output[:, -1, :].detach().cpu()

            elif isinstance(output, tuple):
                self._layers_outputs[module_name] = output[0].detach().cpu()

            else:
                self._layers_outputs[module_name] = output.detach().cpu()
        return hook


    @property
    def outputs(self) -> Dict:
        """
        Выходы слоёв сети.
        ---

        Read-Only.

        Returns:
            Dict: Словарь с ключами - названиями слоёв, значениями - активациями.
        """
        return self._layers_outputs

    def clear(self):
        """
        Удаление предыдущих выходов сети при новом проходе.
        ---
        """
        self._layers_outputs.clear()
    
    def remove_hooks(self):
        """
        Удаление всех хуков и очищение памяти.
        ---
        """
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

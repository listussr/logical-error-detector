import torch

def shannon_entropy(tensor: torch.Tensor, device: str = "cpu") -> float:
    """
    Энтропия Шэннона для логитов на выходе из LM-head.
    ---

    Args:
        tensor (torch.Tensor): Логиты модели.
        device (str, optional): Вычислительное устройство. <b>Defaults to "cpu"</b>.

    Returns:
        float: Значение энтропии при выборе следующего токена.
    """
    tensor = tensor.to(device)

    probs = torch.softmax(tensor, dim=-1)

    mask = probs > 0
    log_tensor = torch.where(mask, torch.log2(probs), torch.zeros_like(probs))

    return (-1) * torch.dot(
        probs,
        log_tensor
    ).item()


def attention_rollout(tensor: torch.Tensor, device: str = "cpu", alpha: float = 0.5,) -> torch.Tensor:
    """
    Развертывание внимания с голов внимания.
    ---

    Тензоры в формате: L x H x W x Hd,<br>
    где L - количество слоёв,<br>
        H и W - размеры матрица внимания,<br>
        Hd - количество голов внимания по слою.


    Args:
        tensor (torch.Tensor): Тензор с вниманием со всех голов.
        device (str, optional): Вычислительное устройство. <b>Defaults to "cpu"</b>.
        tensor (float): Коэффицент для работы с остаточным соединением блоков. <b>Defaults to 0.5</b>.

    Returns:
        torch.Tensor: Усредненный тензор.
    """

    if len(tensor.shape) != 4:
        raise ValueError("Incorrect attention tensor's shape")

    tensor = tensor.to(device)
    L, N, _, H = tensor.shape

    tensor_mean = torch.mean(tensor, dim=-1)
    identity = torch.eye(N, device=device).unsqueeze(0)

    tensor_residuals = torch.add(
        torch.mul(alpha, tensor_mean),
        torch.mul((1 - alpha), identity),
    )

    attention_map = torch.linalg.multi_dot(list(tensor_residuals))

    return attention_map[0, :]

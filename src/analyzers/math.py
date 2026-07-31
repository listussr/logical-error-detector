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

    return (-1) * torch.sum(probs * log_tensor, dim=-1)


def attention_rollout(
    tensor: torch.Tensor,
    device: str           = "cpu",
    alpha: float          = 0.5,
    sink_tokens: int      = 2,
    sink_threshold: float = 0.0,
) -> torch.Tensor:
    """
    Развертывание внимания с коррекцией attention sink.
    ---

    Args:
        tensor (torch.Tensor): L x N x N x Hd.
        device (str, optional): Вычислительное устройство.
        alpha (float, optional): Вес содержательного внимания против identity (residual). Defaults to 0.5.
        sink_tokens (int, optional): Число начальных позиций, считающихся sink. Defaults to 1.
        sink_threshold (float, optional): Порог для дополнительного среза sink-столбца перед перенормировкой. Defaults to 0.0.

    Returns:
        torch.Tensor: Rollout-матрица N x N.
    """
    if len(tensor.shape) != 4:
        raise ValueError("Incorrect attention tensor's shape")

    tensor = tensor.to(device)
    L, N, _, H = tensor.shape

    tensor_mean = torch.mean(tensor, dim=-1)  # L x N x N
    identity = torch.eye(N, device=device)
    rollout = torch.eye(N, device=device)

    for layer in tensor_mean:
        layer = layer.clone()

        if sink_tokens > 0:
            sink_mass = layer[:, :sink_tokens].sum(dim=-1, keepdim=True)
            mask = (sink_mass.squeeze(-1) > sink_threshold)
            layer[mask, :sink_tokens] = 0.0
            row_sum = layer.sum(dim=-1, keepdim=True)
            row_sum = torch.where(row_sum > 0, row_sum, torch.ones_like(row_sum))
            layer = layer / row_sum

        layer = alpha * layer + (1 - alpha) * identity
        layer = layer / layer.sum(dim=-1, keepdim=True)

        rollout = layer @ rollout

    return rollout
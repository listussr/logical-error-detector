import torch
import networkx as nx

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

def attention_flow(
    tensor: torch.Tensor,
    device: str                   = "cpu",
    alpha: float                  = 0.5,
    sink_tokens: int              = 2,
    sink_threshold: float         = 0.3,
    min_query_pos: int            = None,
    entropy_percentile: float     = 0.5,
    entropy_hard_threshold: float = None,
) -> torch.Tensor:
    """
    Attention Flow с коррекцией по attention sink головам.
    ---
 
    Перед построением графа к каждому слою применяется та же коррекция, что и в attention_rollout.
 
    Args:
        tensor (torch.Tensor): L x N x N x H (query x key x heads).
        device (str, optional): Вычислительное устройство.
        alpha (float, optional): Вес содержательного внимания против identity.
        sink_tokens (int, optional): Число начальных позиций, считающихся sink.
        sink_threshold (float, optional): Максимально допустимая доля массы на sink-токенах.
        min_query_pos (int, optional): Минимальный индекс query-строки для коррекции и оценки энтропии головы.
        entropy_percentile (float, optional): Головы с энтропией ниже этого перцентиля отсеиваются.
        entropy_hard_threshold (float, optional): Абсолютный порог нормированной энтропии для отсева головы.
 
    Returns:
        torch.Tensor: N - flow каждого input-токена в последний query-токен.
    """
    if len(tensor.shape) != 4:
        raise ValueError("Incorrect attention tensor's shape")
 
    tensor = tensor.to(device)
    L, N, _, H = tensor.shape
    min_query_pos = sink_tokens if min_query_pos is None else min_query_pos
 
    identity = torch.eye(N, device=device)
    correctable = (torch.arange(N, device=device) >= min_query_pos)
    valid_len = torch.arange(1, N + 1, device=device).float()
 
    G = nx.DiGraph()
    for l in range(L + 1):
        for p in range(N):
            G.add_node((l, p))
 
    for l, layer in enumerate(tensor):  # layer: N x N x H (query x key x head)
        layer = layer.clone()
 
        if sink_tokens > 0:
            sink_mass = layer[:, :sink_tokens, :].sum(dim=1)  # N x H
            excess = (sink_mass - sink_threshold).clamp_min(0.0)
            excess = excess * correctable.unsqueeze(-1).float()
 
            scale = torch.where(
                sink_mass > 0,
                (sink_mass - excess) / sink_mass.clamp_min(1e-12),
                torch.ones_like(sink_mass),
            )
            layer[:, :sink_tokens, :] = layer[:, :sink_tokens, :] * scale.unsqueeze(1)
 
            rest_mass = layer[:, sink_tokens:, :].sum(dim=1, keepdim=True).clamp_min(1e-12)
            layer[:, sink_tokens:, :] = layer[:, sink_tokens:, :] + excess.unsqueeze(1) * (
                layer[:, sink_tokens:, :] / rest_mass
            )
 
        probs = layer.clamp_min(1e-12)
        ent = -(probs * torch.log2(probs)).sum(dim=1)  # N x H
        norm_ent = ent / torch.log2(valid_len).clamp_min(1e-12).unsqueeze(-1)
        mean_ent = norm_ent[correctable].mean(dim=0) if correctable.any() else norm_ent.mean(dim=0)
 
        if entropy_hard_threshold is not None:
            keep_mask = (mean_ent >= entropy_hard_threshold).float()
        else:
            thr = torch.quantile(mean_ent, entropy_percentile)
            keep_mask = (mean_ent >= thr).float()
        if keep_mask.sum() == 0:
            keep_mask = torch.ones_like(keep_mask)
 
        head_weight = keep_mask / keep_mask.sum()
        layer_mean = (layer * head_weight.view(1, 1, H)).sum(dim=-1)  # N x N
 
        row_sum = layer_mean.sum(dim=-1, keepdim=True)
        row_sum = torch.where(row_sum > 0, row_sum, torch.ones_like(row_sum))
        layer_mean = layer_mean / row_sum
 
        layer_mean = alpha * layer_mean + (1 - alpha) * identity
        layer_mean = layer_mean / layer_mean.sum(dim=-1, keepdim=True)
 
        for q in range(N):
            row = layer_mean[q]
            nz = torch.nonzero(row > 1e-6).squeeze(-1)
            for k in nz.tolist():
                G.add_edge((l, k), (l + 1, q), capacity=row[k].item())
 
    target = (L, N - 1)
    flow_from_input = torch.zeros(N, device=device)
    for p in range(N):
        source = (0, p)
        if source == target:
            continue
        flow_from_input[p] = nx.maximum_flow_value(G, source, target)
 
    return flow_from_input


def attention_rollout(
    tensor: torch.Tensor,
    device: str                   = "cpu",
    alpha: float                  = 0.5,
    sink_tokens: int              = 2,
    sink_threshold: float         = 0.3,
    min_query_pos: int            = None,
    entropy_percentile: float     = 0.5,
    entropy_hard_threshold: float = None,
) -> torch.Tensor:
    """
    Развертывание внимания с коррекцией attention sink.
    ---
 
    Sink-коррекция по каждой голове. Затем головы с низкой средней нормированной энтропией
    полностью исключаются из усреднения по головам.
 
    Args:
        tensor (torch.Tensor): L x N x N x H (query x key x heads).
        device (str, optional): Вычислительное устройство.
        alpha (float, optional): Вес содержательного внимания против identity.
        sink_tokens (int, optional): Число начальных позиций, считающихся sink.
        sink_threshold (float, optional): Максимально допустимая доля массы на sink-токенах.
        min_query_pos (int, optional): Минимальный индекс query-строки для коррекции и оценки энтропии головы.
        entropy_percentile (float, optional): Головы с энтропией ниже этого перцентиля отсеиваются.
        entropy_hard_threshold (float, optional): Абсолютный порог нормированной энтропии для отсева головы.
 
    Returns:
        torch.Tensor: Rollout-матрица N x N.
    """
    if len(tensor.shape) != 4:
        raise ValueError("Incorrect attention tensor's shape")
 
    tensor = tensor.to(device)
    L, N, _, H = tensor.shape
    min_query_pos = sink_tokens if min_query_pos is None else min_query_pos
 
    identity = torch.eye(N, device=device)
    rollout = torch.eye(N, device=device)
 
    correctable = (torch.arange(N, device=device) >= min_query_pos)  # bool (N,)
    valid_len = torch.arange(1, N + 1, device=device).float()
 
    for layer in tensor:  # layer: N x N x H (query x key x head)
        layer = layer.clone()
 
        if sink_tokens > 0:
            sink_mass = layer[:, :sink_tokens, :].sum(dim=1)  # N x H
            excess = (sink_mass - sink_threshold).clamp_min(0.0)
            excess = excess * correctable.unsqueeze(-1).float()
 
            scale = torch.where(
                sink_mass > 0,
                (sink_mass - excess) / sink_mass.clamp_min(1e-12),
                torch.ones_like(sink_mass),
            )
            layer[:, :sink_tokens, :] = layer[:, :sink_tokens, :] * scale.unsqueeze(1)
 
            rest_mass = layer[:, sink_tokens:, :].sum(dim=1, keepdim=True).clamp_min(1e-12)
            layer[:, sink_tokens:, :] = layer[:, sink_tokens:, :] + excess.unsqueeze(1) * (
                layer[:, sink_tokens:, :] / rest_mass
            )
 
        probs = layer.clamp_min(1e-12)  # N x N x H
        ent = -(probs * torch.log2(probs)).sum(dim=1)  # N x H, сумма по key-оси
        norm_ent = ent / torch.log2(valid_len).clamp_min(1e-12).unsqueeze(-1)  # N x H, в [0, 1]
 
        mean_ent = norm_ent[correctable].mean(dim=0) if correctable.any() else norm_ent.mean(dim=0)  # H
 
        if entropy_hard_threshold is not None:
            keep_mask = (mean_ent >= entropy_hard_threshold).float()
        else:
            thr = torch.quantile(mean_ent, entropy_percentile)
            keep_mask = (mean_ent >= thr).float()
 
        if keep_mask.sum() == 0:
            keep_mask = torch.ones_like(keep_mask)
 
        head_weight = keep_mask / keep_mask.sum()
 
        layer_mean = (layer * head_weight.view(1, 1, H)).sum(dim=-1)  # N x N
 
        row_sum = layer_mean.sum(dim=-1, keepdim=True)
        row_sum = torch.where(row_sum > 0, row_sum, torch.ones_like(row_sum))
        layer_mean = layer_mean / row_sum
 
        layer_mean = alpha * layer_mean + (1 - alpha) * identity
        layer_mean = layer_mean / layer_mean.sum(dim=-1, keepdim=True)
 
        rollout = layer_mean @ rollout
 
    return rollout

 
def uniform_causal_attention(L: int, N: int, H: int) -> torch.Tensor:
    """
    Создание синтетического тензора L x N x N x H с равномерным вниманием.
    ---

    Args:
        L (int): Количество слоёв.
        N (int): Размер матрицы внимания.
        H (int): Количество голов внимания.

    Returns:
        torch.Tensor: Тензорс распределением.
    """
    attn = torch.zeros(L, N, N, H)
    for q in range(N):
        attn[:, q, : q + 1, :] = 1.0 / (q + 1)
    return attn
 
 
def attention_flow_relative(
    tensor: torch.Tensor,
    device: str = "cpu",
    **flow_kwargs,
) -> torch.Tensor:
    """
    Нормировка потока внимания.
    ---

    Необходима для удаления sink attention эффекта.

    Args:
        tensor (torch.Tensor): Тензор с вниманием по слоям.
        device (str, optional): Вычислительное устройство. Defaults to "cpu".

    Returns:
        torch.Tensor: отношение actual_flow / baseline_flow.
    """
    L, N, _, H = tensor.shape
 
    actual = attention_flow(tensor, device=device, **flow_kwargs)
    baseline = attention_flow(
        uniform_causal_attention(L, N, H), device=device, **flow_kwargs
    )
 
    return actual / baseline.clamp_min(1e-6)
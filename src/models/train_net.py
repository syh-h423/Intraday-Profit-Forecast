"""训练期基线网络：MLP / GRU（自包含，只依赖 torch）。

这是用来做「同一数据同口径」对照的那一支，不是最终提交的集成网络
（后者见 `submission/network.py`）。特征三路拼接的设计依据：

  1. 特征按「原始 z-score + 逐 tick 截面去均值 + 离散 one-hot」三路拼接，
     市场级信息不会被归一化吃掉；
  2. 截面去均值只做减法、不除以截面标准差——除接近 0 的 std 会把噪声放大；
  3. 不做 per-code embedding（code 每日重排，跨日无稳定身份）；
  4. 状态只活在单日内，reset() 清空，对应每日 code 重排。
"""
import torch
from torch import nn
from torch.nn import functional as F

from .base import BaseModel

N_CONT = 83   # f000..f082
N_DISC = 17   # f083..f099
N_FEAT = N_CONT * 2 + N_DISC * 3   # 83(原始) + 83(截面去均值) + 51(离散 one-hot) = 217

# feat 三种模式，只为消融而存在（正式提交固定 full）：
#   full = z + 截面去均值 + 离散 one-hot  -> 217 维
#   cont = z + 截面去均值                 -> 166 维（去掉 one-hot，看它的贡献）
#   raw  = 全部 100 列直接 z-score         -> 100 维（完全不做特征工程）
FEAT_DIM = {"full": N_FEAT, "cont": N_CONT * 2, "raw": 100}


class Featurizer(nn.Module):
    def __init__(self, mode="full"):
        super().__init__()
        self.mode = mode
        n = 100 if mode == "raw" else N_CONT
        self.register_buffer("mu", torch.zeros(n))
        self.register_buffer("sd", torch.ones(n))

    def forward(self, x):
        if self.mode == "raw":
            return ((x - self.mu) / self.sd).clamp(-5.0, 5.0)
        cont = x[..., :N_CONT]
        z = ((cont - self.mu) / self.sd).clamp(-5.0, 5.0)
        zc = z - z.mean(dim=1, keepdim=True)
        if self.mode == "cont":
            return torch.cat([z, zc], dim=-1)
        disc = x[..., N_CONT:].round().to(torch.long).clamp(0, 2)
        oh = F.one_hot(disc, 3).to(z.dtype).flatten(-2)
        return torch.cat([z, zc, oh], dim=-1)


class MLP(BaseModel):
    """无时序分支：只用当前 tick 的截面。

    数据侧的发现是「标签极强持续、但推理时拿不到 y」，所以纯截面模型反而可能是
    更稳的起点——它不会因为长序列优化困难而退化。
    """

    def __init__(self, config):
        super().__init__(config)
        hidden = int(config.get("hidden", 128))
        self.feat = Featurizer(config.get("feat", "full"))
        self.drop = nn.Dropout(float(config.get("dropout", 0.0)))
        n_in = FEAT_DIM[self.feat.mode]
        self.body = nn.Sequential(
            nn.Linear(n_in, hidden), nn.GELU(), self.drop, nn.Linear(hidden, hidden // 2), nn.GELU(),
        )
        self.head = nn.Linear(hidden // 2, 1)

    def forward(self, x):
        z = self.feat(x)
        return self.head(self.body(z))

    def reset(self):
        pass

    @torch.no_grad()
    def predict(self, x):
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x, dtype=torch.float32)
        x = x.to(self.feat.mu.device, torch.float32)
        return self.forward(x[None])[0]


class GRU(BaseModel):
    def __init__(self, config):
        super().__init__(config)
        hidden = int(config.get("hidden", 64))
        self.window = int(config.get("window", 32))
        self.feat = Featurizer(config.get("feat", "full"))
        n_in = FEAT_DIM[self.feat.mode]
        self.enc = nn.Sequential(nn.Linear(n_in, hidden), nn.GELU(), nn.Linear(hidden, hidden))
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)
        self.history = None

    def encode(self, x):
        # x: (..., 50, 100) -> (..., 50, hidden)
        return self.enc(self.feat(x))

    def _run(self, z):
        # z: (B, W, 50, H) -> (B, 50, 1)
        b, w, s, h = z.shape
        out, _ = self.gru(z.permute(0, 2, 1, 3).reshape(b * s, w, h))
        return self.head(out[:, -1]).reshape(b, s, 1)

    def forward(self, x):
        # x: (B, W, 50, 100) 原始特征窗口
        return self._run(self.encode(x))

    def reset(self):
        self.history = None

    @torch.no_grad()
    def predict(self, x):
        if not isinstance(x, torch.Tensor):
            x = torch.as_tensor(x, dtype=torch.float32)
        x = x.to(self.feat.mu.device, torch.float32)
        cur = self.encode(x[None])  # (1, 50, H)
        self.history = cur if self.history is None else torch.cat([self.history, cur], dim=0)
        self.history = self.history[-self.window:]
        z = self.history[None]
        pad = self.window - z.shape[1]
        if pad > 0:
            z = F.pad(z, (0, 0, 0, 0, pad, 0))
        return self._run(z)[0]

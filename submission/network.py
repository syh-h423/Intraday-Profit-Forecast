import math

import torch
from torch import nn

try:                     # 参考评测器按「包内子模块」加载 network.py（见 script/evaluate.py）
    from .base import BaseModel
except ImportError:      # 若被直接 `import network`（无包上下文），退回同目录的 base
    from base import BaseModel

N_STOCK, N_FEAT = 50, 100
DISC0 = 83


def _cs_rank(v):
    # stable=True：并列值一律按股票下标先后排，使结果与设备/实现无关。
    # 本数据 83 个连续特征中有 56 个在同一 tick 内存在并列（f019 恒为常数），
    # 非稳定排序会让 CPU 与 CUDA 给出不同秩（实测最大差 0.92），
    # 进而使同一份提交在不同设备上得到不同分数。GPU 上本改动不改变任何输出。
    r = v.argsort(dim=-2, stable=True).argsort(dim=-2, stable=True).float()
    return (r - (N_STOCK - 1) / 2) / N_STOCK


class GRUMember(nn.Module):
    """逐 tick 截面编码 + GRU 时序编码 + 回归头。"""

    def __init__(self, hidden=64, window=16, use_rank=True, use_ctx=True, discrete_from=DISC0):
        super().__init__()
        self.window = window
        self.arch = "gru"
        self.discrete_from = discrete_from
        self.use_rank = use_rank
        self.use_ctx = use_ctx
        in_dim = N_FEAT + (discrete_from if use_rank else 0) + (N_FEAT if use_ctx else 0)
        self.enc = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.SiLU(),
            nn.Linear(hidden, hidden), nn.SiLU(),
        )
        self.temporal = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden), nn.Linear(hidden, hidden // 2), nn.SiLU(),
            nn.Linear(hidden // 2, 1),
        )

    def _features(self, x):
        parts = [x]
        if self.use_rank:
            parts.append(_cs_rank(x[..., :self.discrete_from]))
        if self.use_ctx:
            parts.append(x.mean(dim=2, keepdim=True).expand_as(x))
        return torch.cat(parts, dim=-1)

    def _forward_features(self, features):
        b, w, n, _ = features.shape
        h = self.enc(features)
        h = h.permute(0, 2, 1, 3).reshape(b * n, w, -1)
        h, _ = self.temporal(h)
        return self.head(h[:, -1].reshape(b, n, -1))

    def forward(self, x, valid=None):
        return self._forward_features(self._features(x))


class TFMemberV5(nn.Module):
    """与训练代码 common.Net(arch='tf') 逐层一致：两层 stem + 2 层 pre-norm Transformer。
    训练时未使用 padding mask（补齐行作为普通 token），推理同样不使用，保证对拍一致。"""

    def __init__(self, d=64, window=32, nlayers=2, nhead=4, ff=2.0, dropout=0.0):
        super().__init__()
        self.window = window
        self.arch = "tf"
        in_dim = N_FEAT + DISC0 + N_FEAT
        self.enc = nn.Sequential(
            nn.Linear(in_dim, d), nn.LayerNorm(d), nn.SiLU(),
            nn.Linear(d, d), nn.SiLU())
        layer = nn.TransformerEncoderLayer(d_model=d, nhead=nhead, dim_feedforward=int(d * ff),
                                           dropout=dropout, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.temporal = nn.TransformerEncoder(layer, num_layers=nlayers, enable_nested_tensor=False)
        pe = torch.zeros(256, d)
        pos = torch.arange(0, 256).float().unsqueeze(1)
        div = torch.exp(torch.arange(0, d, 2).float() * (-math.log(10000.0) / d))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe, persistent=False)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, max(d // 2, 16)),
                                  nn.SiLU(), nn.Linear(max(d // 2, 16), 1))

    def _features(self, x):
        return torch.cat([x, _cs_rank(x[..., :DISC0]),
                          x.mean(dim=2, keepdim=True).expand_as(x)], -1)

    def _forward_features(self, features, valid=None):
        b, w, n, _ = features.shape
        h = self.enc(features)
        h = h.permute(0, 2, 1, 3).reshape(b * n, w, -1)
        h = h + self.pe[:w]
        h = self.temporal(h)
        return self.head(h[:, -1].reshape(b, n, -1))

    def forward(self, x, valid=None):
        return self._forward_features(self._features(x), valid)


class SpatioTemporal(BaseModel):
    """集成版：内部含若干子网络（GRU 或 TF），可跨标签线性组合。

    输入 x: [50, 100]。输出 [50, 1]。
    状态: 每个子网络各自维护 window 长度的特征历史；'pfx' 子网络额外维护当日
          在线均值/方差（只用已见 tick）。reset() 清空全部状态。
    """
    # 三个标签模型含完全相同的成员副本；按 (成员, 当日 tick) 共享原始输出。
    # reset() 会清空缓存，因此不会跨交易日复用。
    _member_output_cache = {}

    def __init__(self, config):
        super().__init__(config)
        self.label = config.get('label', 0)
        self.groups_cfg = config['groups']
        self.kinds, self.scales, self.windows, self.archs = [], [], [], []
        groups = []
        for g in self.groups_cfg:
            members = []
            for m in g['members']:
                arch = m.get('arch', 'gru')
                self.archs.append(arch)
                if arch == 'tf':
                    mem = TFMemberV5(d=m.get('d', 64), window=m['window'],
                                     nlayers=m.get('nlayers', 2), nhead=m.get('nhead', 4),
                                     ff=m.get('ff', 2.0), dropout=m.get('dropout', 0.0))
                else:
                    mem = GRUMember(config.get('hidden', 64), m['window'], True, True,
                                    config.get('discrete_from', DISC0))
                members.append(mem)
                self.kinds.append(m['kind'])
                self.scales.append(float(m['scale']))
                self.windows.append(int(m['window']))
            groups.append(nn.ModuleList(members))
        self.groups = nn.ModuleList(groups)
        self.member_group = []
        for gi, g in enumerate(self.groups_cfg):
            self.member_group += [gi] * len(g['members'])
        self.group_weight = [float(g['weight']) for g in self.groups_cfg]
        self.register_buffer('std_mu', torch.zeros(DISC0))
        self.register_buffer('std_sd', torch.ones(DISC0))
        self.register_buffer('run_s1', torch.zeros(DISC0))
        self.register_buffer('run_s2', torch.zeros(DISC0))
        self.register_buffer('run_n', torch.zeros(()))
        self.hist = [None] * len(self.kinds)
        self.seen = 0

    def reset(self):
        self.hist = [None] * len(self.kinds)
        self.seen = 0
        self.run_s1.zero_()
        self.run_s2.zero_()
        self.run_n.zero_()
        SpatioTemporal._member_output_cache.clear()

    def _update_running(self, x):
        c = x[..., :DISC0].float()
        self.run_n += c.shape[0]
        self.run_s1 += c.sum(0)
        self.run_s2 += (c * c).sum(0)

    def _norm(self, x, kind):
        if kind == 'raw':
            return x
        if kind == 'std':
            c = x[..., :DISC0]
            return torch.cat([(c - self.std_mu) / self.std_sd, x[..., DISC0:]], dim=-1)
        c = x[..., :DISC0].float()
        mu = self.run_s1 / self.run_n.clamp(min=1)
        var = torch.clamp(self.run_s2 / self.run_n.clamp(min=1) - mu * mu, min=0)
        sd = torch.sqrt(var) + 1e-3
        return torch.cat([(c - mu) / sd, x[..., DISC0:]], dim=-1)

    def predict(self, x):
        cur = x.detach()
        self.seen += 1
        self._update_running(cur)
        scores = [None] * len(self.groups_cfg)
        # 同一 kind/window 的历史与特征完全相同；每 tick 只构建一次，
        # 避免集成成员重复执行开销较大的双 argsort 截面秩。
        window_cache = {}
        feature_cache = {}
        for i, kind in enumerate(self.kinds):
            w = self.windows[i]
            window_key = (kind, w)
            cached = window_cache.get(window_key)
            if cached is None:
                z = self._norm(cur, kind)
                cur4 = z[None, None]
                h = self.hist[i]
                history = cur4 if h is None else torch.cat([h, cur4], dim=1)[:, -w:]
                hh = history
                pad = w - hh.shape[1]
                valid = None
                if pad > 0:
                    hh = nn.functional.pad(hh, (0, 0, 0, 0, pad, 0))
                    valid = (torch.arange(w, device=hh.device) >= pad)[None, :]
                cached = (history, hh, valid)
                window_cache[window_key] = cached
            history, hh, valid = cached
            self.hist[i] = history
            gi = self.member_group[i]
            idx = sum(1 for j in range(i) if self.member_group[j] == gi)
            mem = self.groups[gi][idx]
            member_key = (self.groups_cfg[gi]['label'], idx)
            shared = SpatioTemporal._member_output_cache.get(member_key) if kind == 'raw' else None
            if shared is not None and shared[0] == self.seen:
                member_out = shared[1]
            else:
                if self.archs[i] == 'tf':
                    feature_spec = (True, True, DISC0)
                else:
                    feature_spec = (mem.use_rank, mem.use_ctx, mem.discrete_from)
                feature_key = (window_key, feature_spec)
                features = feature_cache.get(feature_key)
                if features is None:
                    features = mem._features(hh)
                    feature_cache[feature_key] = features
                member_out = (mem._forward_features(features, valid) if self.archs[i] == 'tf'
                              else mem._forward_features(features))[0]
                if kind == 'raw':
                    SpatioTemporal._member_output_cache[member_key] = (self.seen, member_out)
            out = member_out * self.scales[i]
            scores[gi] = out if scores[gi] is None else scores[gi] + out
        total = None
        for gi in range(len(self.groups_cfg)):
            n_m = len(self.groups_cfg[gi]['members'])
            val = scores[gi] / n_m * self.group_weight[gi]
            total = val if total is None else total + val
        return total

"""模型定义。

- `base.py`       上游提供的 `BaseModel` 接口（逐字节未改）。
- `train_net.py`  训练期基线网络：MLP / GRU，217 维三路特征。
- 最终提交的集成网络在 `submission/network.py`（自包含，评测器直接加载）。
"""

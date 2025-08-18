# %% [markdown]
# # EvolveGCN动态图神经网络销量预测（单月测试集）
# 
# 本Notebook实现：
# - 数据加载与特征处理
# - 构建商品共现图与节点特征
# - EvolveGCN动态图建模与训练
# - 新SKU冷启动处理
# - 以2023年8月为测试集，前序为训练集，滑动窗口可扩展

# %% [markdown]
# ## 1. 数据加载与预处理

# %%
import pandas as pd
import numpy as np
import torch
from tqdm import tqdm
from sklearn.preprocessing import StandardScaler

# 只保留非sku_id one-hot特征
# data = pd.read_pickle('F:/2025暑假/sales prediction/data/JD/JD/data/final_df_no_sku.pkl')
data = pd.read_pickle('final_df_no_sku.pkl')
print('数据维度:', data.shape)
print('特征示例:', data.columns[:10])

# 加载sku copurchase共现表（不区分线上线下）
# copurchase = pd.read_csv('F:/2025暑假/sales prediction/data/JD/JD/preprocessed/sku_cp.csv')
copurchase = pd.read_csv('sku_cp.csv') 
print('共现记录:', copurchase.shape)


# ========== 日志重定向，仿照setup_logger ==========
import time
import os
import sys
def setup_logger(prefix="main_gnn"):
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    pid = os.getpid()
    log_filename = f"{prefix}_{timestamp}_{pid}.log"
    logfile = open(log_filename, "w", buffering=1)  # 行缓冲
    sys.stdout = logfile
    sys.stderr = logfile
    print(f"[Logger initialized] Logging to: {log_filename}")
    return log_filename

setup_logger("evolvegcn")

# %% [markdown]
# ## 2. 构建商品共现图与节点特征（滑动窗口）

# %%
data.columns

# %%
# 1. 获取所有SKU列表
all_skus = sorted(set(data['sku_id']))
sku2idx = {sku: i for i, sku in enumerate(all_skus)}
N = len(all_skus)

# 2. 构建每天的共现邻接矩阵A_t
def build_adj_matrix(date):
    cp = copurchase[copurchase['date'] == date]
    A = np.zeros((N, N), dtype=np.float32)
    for _, row in cp.iterrows():
        i, j = sku2idx.get(row['sku_id_i']), sku2idx.get(row['sku_id_j'])
        if i is not None and j is not None:
            A[i, j] += row['num_order']
            A[j, i] += row['num_order']  # 对称
    np.fill_diagonal(A, 1.0)  # 保证自环
    return A

# 3. 构建节点特征（历史销量、价格、促销、品牌、类目、门店）
# 选取这些特征列，标准化后作为embedding输入
node_feature_cols = [c for c in data.columns if any(x in c for x in
                                                     ['lag', 'original_price', 'promotion', 'brand', 'item_first_cate', 
                                                      'item_second_cate', 'item_third_cate'])]
scaler = StandardScaler()
data[node_feature_cols] = scaler.fit_transform(data[node_feature_cols])

def get_node_features(date):
    # 取当天所有sku的特征，按sku顺序排列
    feats = np.zeros((N, len(node_feature_cols)), dtype=np.float32)
    day_df = data[data['date'] == date]
    for _, row in day_df.iterrows():
        idx = sku2idx.get(row['sku_id'])
        if idx is not None:
            feats[idx] = row[node_feature_cols].values
    return feats

# 4. 额外特征（channel, weather, price, promotion）在最后linear拼接
extra_feature_cols = [c for c in data.columns if any(x in c for x in 
                        ['channel', 'weather', 'original_price', 'promotion','store_id'])]

# %%
N

# %% [markdown]
# ## 3. EvolveGCN模型定义与训练流程

# %%
from torch_geometric_temporal.nn.recurrent import EvolveGCNH
import torch.nn as nn

class SalesEvolveGCN(nn.Module):
    def __init__(self, in_channels, extra_dim, num_nodes, add_self_loops=True):
        super().__init__()
        self.gcn = EvolveGCNH(
            num_of_nodes=num_nodes, 
            in_channels=in_channels, 
            add_self_loops=add_self_loops
        )
        self.linear = nn.Linear(in_channels + extra_dim, 1)
        
    def forward(self, X, edge_index, edge_weight, extra_feat):
        # 前向传播会自动更新GRU状态
        H = self.gcn(X, edge_index, edge_weight)
        out = self.linear(torch.cat([H, extra_feat], dim=-1))
        return out.view(-1)
    
    def reset_hidden_state(self):
        """手动重置隐藏状态"""
        # 方案1：重新初始化EvolveGCNH
        self.gcn = EvolveGCNH(
            num_of_nodes=self.gcn.num_of_nodes,
            in_channels=self.gcn.in_channels,
            add_self_loops=self.gcn.add_self_loops
        ).to(next(self.parameters()).device)
        
        # 方案2：直接重置GRU的隐藏状态（需要访问内部变量）
        if hasattr(self.gcn, 'gru'):  # 检查是否有GRU属性
            for layer in self.gcn.gru._all_layers:
                layer.reset_parameters()
# %% [markdown]
# ## 4. 新SKU冷启动处理机制

# %%
# 对于未上架SKU，仅保留自环边，节点特征初始化为同类目SKU嵌入均值
def cold_start_embedding(H, sku_idx, sku2cate, all_skus):
    # H: [N, d], sku_idx: 新sku的idx, sku2cate: sku->cate映射
    cate = sku2cate[all_skus[sku_idx]]
    idxs = [i for i, sku in enumerate(all_skus) if sku2cate[sku] == cate and i != sku_idx]
    if idxs:
        return H[idxs].mean(axis=0)
    else:
        return np.zeros(H.shape[1])  # 若无同类目则全零
# 构建A时，未上架sku只保留自环

# %% [markdown]
# ## 5. 训练/测试集划分与滑动窗口评估

# %%
def split_train_test(data):
    # 训练集：2023年1月到7月，测试集：2023年8月
    train_df = data[(data['date'] >= '2023-01-01') & (data['date'] < '2023-08-01')]
    test_df = data[(data['date'] >= '2023-08-01') & (data['date'] < '2023-09-01')]
    print(f'训练集: {train_df.shape}, 测试集: {test_df.shape}')
    return train_df, test_df

train_df, test_df = split_train_test(data)

# %% [markdown]
# ## 6. 训练与预测主流程

# %%
import logging
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# 配置logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s')

# 1. 构建动态图序列Dataset
class GraphSequenceDataset(Dataset):
    def __init__(self, data, copurchase, sku2idx, node_feature_cols, extra_feature_cols, seq_len=7):
        self.data = data
        self.copurchase = copurchase
        self.sku2idx = sku2idx
        self.node_feature_cols = node_feature_cols
        self.extra_feature_cols = extra_feature_cols
        self.seq_len = seq_len
        self.dates = sorted(data['date'].unique())
        self.N = len(sku2idx)
        self.valid_idx = list(range(seq_len, len(self.dates)))
    def __len__(self):
        return len(self.valid_idx)
    def __getitem__(self, idx):
        t = self.valid_idx[idx]
        seq_dates = self.dates[t-self.seq_len:t]
        A_seq, X_seq = [], []
        for date in seq_dates:
            cp = self.copurchase[self.copurchase['date'] == date]
            A = np.zeros((self.N, self.N), dtype=np.float32)
            for _, row in cp.iterrows():
                i, j = self.sku2idx.get(row['sku_id_i']), self.sku2idx.get(row['sku_id_j'])
                if i is not None and j is not None:
                    A[i, j] += row['num_order']
                    A[j, i] += row['num_order']
            np.fill_diagonal(A, 1.0)
            A_seq.append(A)
            feats = np.zeros((self.N, len(self.node_feature_cols)), dtype=np.float32)
            day_df = self.data[self.data['date'] == date]
            for _, row in day_df.iterrows():
                idx_ = self.sku2idx.get(row['sku_id'])
                if idx_ is not None:
                    feats[idx_] = row[self.node_feature_cols].values
            X_seq.append(feats)
        target_date = self.dates[t]
        day_df = self.data[self.data['date'] == target_date]
        extra_feat = np.zeros((self.N, len(self.extra_feature_cols)), dtype=np.float32)
        y_true = np.zeros(self.N, dtype=np.float32)
        for _, row in day_df.iterrows():
            idx_ = self.sku2idx.get(row['sku_id'])
            if idx_ is not None:
                extra_feat[idx_] = row[self.extra_feature_cols].values
                y_true[idx_] = np.log1p(row['quantity'])
        return {
            'A_seq': np.stack(A_seq),
            'X_seq': np.stack(X_seq),
            'extra_feat': extra_feat,
            'y_true': y_true,
        }

# 2. 构建Dataloader
seq_len = 4
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
dataset = GraphSequenceDataset(train_df, copurchase, sku2idx, node_feature_cols, extra_feature_cols, seq_len=seq_len)
loader = DataLoader(dataset, batch_size=1, shuffle=True)

epochs = 30
model = SalesEvolveGCN(
            in_channels=len(node_feature_cols),
            extra_dim=len(extra_feature_cols),
            num_nodes=N,
            add_self_loops=True
        ).to(device)
optimizer = optim.Adam(model.parameters(), lr=1e-3)
loss_fn = torch.nn.MSELoss()

# %%
for epoch in range(1, epochs+1):
    model.train()
    epoch_loss = 0
    
    # 修改后的训练循环

# =================== 训练 ===================
for epoch in range(1, epochs+1):
    import time
    model.train()
    epoch_loss = 0
    start_time = time.time()
    batch_count = len(loader)
    for i, batch in enumerate(loader, 1):
        A_seq = batch['A_seq'].squeeze(0).float().to(device)
        X_seq = batch['X_seq'].squeeze(0).float().to(device)
        extra_feat = batch['extra_feat'].squeeze(0).float().to(device)
        y_true = batch['y_true'].squeeze(0).float().to(device)
        model.reset_hidden_state()
        optimizer.zero_grad()
        for t in range(seq_len):
            A_t = A_seq[t]
            X_t = X_seq[t]
            edge_index = torch.nonzero(A_t, as_tuple=False).t()
            edge_weight = A_t[edge_index[0], edge_index[1]]
            if t == seq_len - 1:
                y_pred = model(X_t, edge_index, edge_weight, extra_feat)
                loss = loss_fn(y_pred, y_true)
            else:
                with torch.no_grad():
                    _ = model(X_t, edge_index, edge_weight, extra_feat)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item()
    avg_loss = epoch_loss / len(loader)
    elapsed = time.time() - start_time
    msg = f"Epoch {epoch}, Avg Loss: {avg_loss:.4f}, Time: {elapsed:.2f}s"
    print(msg, flush=True)

# =================== 测试集评估 ===================
import math
from torch.utils.data import DataLoader
model.eval()
test_dataset = GraphSequenceDataset(test_df, copurchase, sku2idx, node_feature_cols, extra_feature_cols, seq_len=seq_len)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)
all_preds = []
all_trues = []
test_count = len(test_loader)
with torch.no_grad():
    for i, batch in enumerate(test_loader, 1):
        if i == 1 or i == test_count or i % max(1, test_count // 5) == 0:
            print(f"Test [{i}/{test_count}]", flush=True)
        A_seq = batch['A_seq'].squeeze(0).float().to(device)
        X_seq = batch['X_seq'].squeeze(0).float().to(device)
        extra_feat = batch['extra_feat'].squeeze(0).float().to(device)
        y_true = batch['y_true'].squeeze(0).float().to(device)
        model.reset_hidden_state()
        for t in range(seq_len):
            A_t = A_seq[t]
            X_t = X_seq[t]
            edge_index = torch.nonzero(A_t, as_tuple=False).t()
            edge_weight = A_t[edge_index[0], edge_index[1]]
            if t == seq_len - 1:
                y_pred = model(X_t, edge_index, edge_weight, extra_feat)
        # 反log1p还原销量
        y_pred = y_pred.cpu().numpy()
        y_true = y_true.cpu().numpy()
        y_pred = np.expm1(y_pred)
        y_true = np.expm1(y_true)
        all_preds.append(y_pred)
        all_trues.append(y_true)
        # 实时输出每个batch的mae
        batch_mae = np.mean(np.abs(y_pred - y_true))
        print(f"Test Batch {i}/{test_count} MAE: {batch_mae:.4f}", flush=True)
all_preds = np.concatenate(all_preds)
all_trues = np.concatenate(all_trues)
# 只保留非负预测
all_preds = np.maximum(all_preds, 0)

# MAE
mae = np.mean(np.abs(all_preds - all_trues))
# MSE
mse = np.mean((all_preds - all_trues) ** 2)
# accuracy@5%
acc5 = np.mean(np.abs(all_preds - all_trues) / (all_trues + 1e-8) < 0.05)
# accuracy@10%
acc10 = np.mean(np.abs(all_preds - all_trues) / (all_trues + 1e-8) < 0.10)

print(f"\nTest MAE: {mae:.4f}, MSE: {mse:.4f}, Acc@5%: {acc5*100:.2f}%, Acc@10%: {acc10*100:.2f}%\n", flush=True)


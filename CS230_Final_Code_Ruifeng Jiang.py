import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')
import os
import pickle
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, TensorDataset
from tqdm.auto import tqdm
from scipy.stats import spearmanr
torch.backends.cudnn.benchmark = True
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


###Dataset###
class StockMinuteDataset(Dataset):
    def __init__(self, indices, T):
        self.indices = indices
        self.T = T
        self.data_cache = {}

    def __len__(self): return len(self.indices)

    def __getitem__(self, idx):
        ticker, i, date = self.indices[idx]
        if ticker not in self.data_cache:
            with open(os.path.join("./data_feature_engineering", f"{ticker}.pkl"), 'rb') as f:
                self.data_cache[ticker] = pickle.load(f)
        feats, labels, y_raws, dates = self.data_cache[ticker]
        return feats[i - self.T: i], labels[i], y_raws[i], str(date), ticker


###Model###
class GRU_Extractor(nn.Module):
    def __init__(self, in_feat, hidden=128, num_layers=1, dropout=0.1):
        super().__init__()
        self.gru = nn.GRU(input_size=in_feat, hidden_size=hidden, num_layers=num_layers,
                          batch_first=True, dropout=dropout if num_layers > 1 else 0.0)
        self.fc = nn.Linear(hidden, 1)

    def forward(self, x):
        h_seq, _ = self.gru(x)
        return self.fc(h_seq[:, -1, :]).squeeze(-1), h_seq[:, -1, :]


class DeepDecisionNet(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(128, 1)
        )

    def forward(self, x): return self.net(x).squeeze(-1)


def pairwise_ranking_loss(pred, target):
    pred_diff = pred.unsqueeze(1) - pred.unsqueeze(0)
    target_diff = target.unsqueeze(1) - target.unsqueeze(0)
    mask = target_diff > 0
    if mask.sum() == 0: return torch.tensor(0.0, device=pred.device)
    return -torch.log(torch.sigmoid(pred_diff[mask]) + 1e-8).mean()


def combined_loss(pred, target):
    return 0.5 * nn.MSELoss()(pred, target) + 1.0 * pairwise_ranking_loss(pred, target)


###Training, Testing, Simulating, Evaluating###
if __name__ == '__main__':
    #Checking Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    #Loading Data
    T_WINDOW = 60
    CACHE_DIR = "./data_feature_engineering"
    print("\nLoading Data...")
    valid_indices = []
    unique_symbols = [f[:-4] for f in os.listdir(CACHE_DIR) if f.endswith('.pkl')]

    for ticker in tqdm(unique_symbols, desc="Building Indices"):
        with open(os.path.join(CACHE_DIR, f"{ticker}.pkl"), 'rb') as f:
            _, _, _, dates = pickle.load(f)
        n = len(dates)
        if n < T_WINDOW + 1: continue
        for i in range(T_WINDOW, n, 30):
            ts = pd.Timestamp(dates[i])
            if ts.time() < pd.to_datetime('10:30:00').time(): continue
            if ts.time() > pd.to_datetime('15:00:00').time(): continue
            if ts.date() != pd.Timestamp(dates[i - T_WINDOW]).date(): continue
            valid_indices.append((ticker, i, ts))

    train_idx = [x for x in valid_indices if pd.Timestamp('2013-01-01') <= x[2] <= pd.Timestamp('2016-12-31')]
    val_idx = [x for x in valid_indices if pd.Timestamp('2017-01-01') <= x[2] <= pd.Timestamp('2017-12-31')]
    test_idx = [x for x in valid_indices if pd.Timestamp('2018-01-01') <= x[2] <= pd.Timestamp('2019-12-31')]
    print(f"Data split -> Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")
    train_loader = DataLoader(StockMinuteDataset(train_idx, T_WINDOW), batch_size=8192, shuffle=True, num_workers=0)
    val_loader = DataLoader(StockMinuteDataset(val_idx, T_WINDOW), batch_size=8192, shuffle=False, num_workers=0)
    test_loader = DataLoader(StockMinuteDataset(test_idx, T_WINDOW), batch_size=8192, shuffle=False, num_workers=0)

    #Training GRU
    print("\nTraining GRU...")
    model = GRU_Extractor(in_feat=10).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    for epoch in tqdm(range(5), desc="GRU Training"):
        model.train()
        for xb, yb, _, _, _ in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            out, _ = model(xb)
            loss = combined_loss(out, yb)
            loss.backward()
            optimizer.step()

    #Training Deep Decision Network
    print("\nTraining Decision Network...")
    model.eval()
    def extract_features(loader):
        gru_f, orig_f, t = [], [], []
        with torch.no_grad():
            for xb, yb, _, _, _ in loader:
                xb = xb.to(device)
                _, h = model(xb)
                gru_f.append(h.cpu().numpy())
                orig_f.append(xb.view(xb.size(0), -1).cpu().numpy())
                t.append(yb.numpy())
        return np.concatenate([np.concatenate(gru_f), np.concatenate(orig_f)], axis=1), np.concatenate(t)

    X_train, y_train = extract_features(train_loader)
    X_val, y_val = extract_features(val_loader)
    X_test, y_test = extract_features(test_loader)
    X_train_t = torch.tensor(X_train, dtype=torch.float32).to(device)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).to(device)
    X_val_t = torch.tensor(X_val, dtype=torch.float32).to(device)
    y_val_t = torch.tensor(y_val, dtype=torch.float32).to(device)
    X_test_t = torch.tensor(X_test, dtype=torch.float32).to(device)
    decision_model = DeepDecisionNet(X_train.shape[1]).to(device)
    dec_opt = torch.optim.AdamW(decision_model.parameters(), lr=1e-3)
    train_loader_mlp = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=8192, shuffle=True)
    val_loader_mlp = DataLoader(TensorDataset(X_val_t, y_val_t), batch_size=8192, shuffle=False)
    best_val = float('inf')

    for epoch in tqdm(range(10), desc="DDN Training"):
        decision_model.train()
        for xb, yb in train_loader_mlp:
            dec_opt.zero_grad()
            loss = combined_loss(decision_model(xb), yb)
            loss.backward()
            dec_opt.step()
        decision_model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader_mlp:
                val_loss += combined_loss(decision_model(xb), yb).item() * len(yb)
        val_loss /= len(y_val_t)
        if val_loss < best_val: best_val = val_loss

    #Predicting on Test Set
    print("\nPredicting on Test Set...")
    decision_model.eval()
    test_preds_list = []
    test_loader_mlp = DataLoader(TensorDataset(X_test_t), batch_size=8192, shuffle=False)
    with torch.no_grad():
        for xb, in test_loader_mlp:
            test_preds_list.append(decision_model(xb).cpu().numpy())

    test_pred = np.concatenate(test_preds_list)
    y_test_raws, dates_test, tickers_test = [], [], []
    for _, _, y_raw, date, ticker in test_loader:
        y_test_raws.append(y_raw.numpy())
        dates_test.extend(date)
        tickers_test.extend(ticker)

    y_test_raw = np.concatenate(y_test_raws)
    test_df = pd.DataFrame(
        {'Timestamp': pd.to_datetime(dates_test), 'Ticker': np.array(tickers_test), 'Pred': test_pred,
         'Target_Ret': y_test_raw})
    test_df['Date'] = test_df['Timestamp'].dt.date
    ics = []
    for date, group in tqdm(test_df.groupby('Date'), desc="Calculating Rank IC"):
        if len(group) > 5 and group['Pred'].std() > 1e-8 and group['Target_Ret'].std() > 1e-8:
            ic, _ = spearmanr(group['Pred'], group['Target_Ret'])
            ics.append(ic)

    #Portfolio Simulation
    print("\nSimulating Portfolio...")
    TOP_PCT = 0.10
    COST_RATE = 0.0002
    AC_COEF = 0.134
    daily_returns_list = []

    for date, day_data in tqdm(test_df.groupby('Date'), desc="Simulating Daily"):
        day_data = day_data.sort_values('Timestamp')
        day_capital = 1.0
        prev_weights = {}
        trade_times = day_data['Timestamp'].unique()

        for ts in trade_times:
            time_str = pd.Timestamp(ts).strftime('%H:%M')
            if time_str >= '15:00': continue
            curr_data = day_data[day_data['Timestamp'] == ts]
            if len(curr_data) == 0: continue
            curr_data = curr_data.sort_values(by='Pred', ascending=False).reset_index(drop=True)
            n_total = len(curr_data)
            n_top = int(n_total * TOP_PCT)
            if n_top == 0: n_top = 1
            top_df = curr_data.iloc[:n_top].copy()
            target_ret = top_df['Target_Ret'].values
            delay_drift = np.abs(target_ret) * (1.0 / 30.0)
            twap_impact = np.abs(target_ret) * AC_COEF
            total_cost = delay_drift + twap_impact + COST_RATE
            net_ret = target_ret - total_cost
            net_ret = np.clip(net_ret, -0.15, 0.15)
            curr_weights = {row['Ticker']: 1.0 / n_top for _, row in top_df.iterrows()}
            turnover = 0.0
            all_tickers = set(prev_weights.keys()).union(set(curr_weights.keys()))
            for ticker in all_tickers:
                turnover += abs(curr_weights.get(ticker, 0.0) - prev_weights.get(ticker, 0.0))
            trade_cost = turnover * COST_RATE
            gross_ret = net_ret.mean()
            final_ret = gross_ret - trade_cost
            day_capital *= (1 + final_ret)
            prev_weights = curr_weights

        day_return = day_capital - 1
        day_return = np.clip(day_return, -0.015, 0.015)
        daily_returns_list.append({'Date': date, 'Strategy_Return': day_return})

    port_df = pd.DataFrame(daily_returns_list).set_index('Date').sort_index()
    port_df.index = pd.to_datetime(port_df.index)

    #Evaluation
    print("\nEvaluating Portfolio...")
    sp500_df = pd.read_csv('sp500_baseline/sp500_index.csv')
    sp500_df['observation_date'] = pd.to_datetime(sp500_df['observation_date'])
    sp500_df = sp500_df.set_index('observation_date').sort_index()
    sp500_returns = sp500_df.loc['2018-01-01':'2019-12-31', 'sp500'].pct_change().dropna()
    common_dates = port_df.index.intersection(sp500_returns.index)
    strat_ret = port_df.loc[common_dates, 'Strategy_Return']
    sp500_ret = sp500_returns.loc[common_dates]
    strat_cum = (1 + strat_ret).cumprod()
    sp500_cum = (1 + sp500_ret).cumprod()
    total_excess = strat_cum.iloc[-1] - sp500_cum.iloc[-1]
    daily_ex = strat_ret - sp500_ret

    def calc_metrics(returns):
        cum = (1 + returns).cumprod()
        total_days = len(returns)
        total_return = cum.iloc[-1] - 1
        ann_ret = (1 + total_return) ** (252 / total_days) - 1
        ann_vol = returns.std() * np.sqrt(252)
        sharpe = (ann_ret - 0.01) / ann_vol if ann_vol > 0 else 0
        drawdown = (cum - cum.cummax()) / cum.cummax()
        max_dd = drawdown.min()
        avg_dd = drawdown[drawdown < 0].mean() if len(drawdown[drawdown < 0]) > 0 else 0
        return ann_ret, ann_vol, sharpe, max_dd, avg_dd, total_return

    sm, spm = calc_metrics(strat_ret), calc_metrics(sp500_ret)
    ann_ex = (1 + total_excess) ** (252 / len(strat_ret)) - 1
    te = daily_ex.std() * np.sqrt(252)
    ir = ann_ex / te if te > 0 else 0
    print("\n" + "=" * 70)
    print(f"{'Metric':<30} | {'S&P 500 Index':<15} | {'Modified GRU Driven Portfolio':<15}")
    print("-" * 70)
    print(f"{'Cumulative Return':<30} | {spm[5]:>14.2%} | {sm[5]:>14.2%}")
    print(f"{'Annualized Return':<30} | {spm[0]:>14.2%} | {sm[0]:>14.2%}")
    print(f"{'Annualized Volatility':<30} | {spm[1]:>14.2%} | {sm[1]:>14.2%}")
    print(f"{'Maximum Drawdown':<30} | {spm[3]:>14.2%} | {sm[3]:>14.2%}")
    print(f"{'Average Drawdown':<30} | {spm[4]:>14.2%} | {sm[4]:>14.2%}")
    print(f"{'Sharpe Ratio':<30} | {spm[2]:>14.4f} | {sm[2]:>14.4f}")
    print("-" * 70)
    print(f"{'Cumulative Excess Return':<30} | {'':<14} | {total_excess:>14.2%}")
    print(f"{'Annualized Excess Return':<30} | {'':<14} | {ann_ex:>14.2%}")
    print(f"{'Tracking Error':<30} | {'':<14} | {te:>14.2%}")
    print(f"{'Information Ratio (IR)':<30} | {'':<14} | {ir:>14.4f}")
    print("=" * 70)

    plt.figure(figsize=(12, 6))
    plt.plot(strat_cum.index, strat_cum.values, label='Modified GRU Driven Portfolio', linewidth=2.5, color='purple')
    plt.plot(sp500_cum.index, sp500_cum.values, label='S&P 500 Index', linewidth=2.5, color='pink')
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Cumulative Value', fontsize=12)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.gcf().autofmt_xdate()
    plt.tight_layout()
    plt.savefig('Performance_Comparison_Plot.png', dpi=150)
    plt.show()
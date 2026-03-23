import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from scipy import stats
import warnings
warnings.filterwarnings("ignore")
 
 
tickers = [
    "0700.HK",  # 腾讯
    "9988.HK",  # 阿里巴巴
    "0005.HK",  # 汇丰
    "1299.HK",  # 友邦保险
    "0941.HK",  # 中国移动
    "2318.HK",  # 中国平安
    "0388.HK",  # 港交所
    "0001.HK",  # 长和
    "0027.HK",  # 银河娱乐
    "1928.HK",  # 金沙中国
    "0023.HK",  # 恒生银行
    "0016.HK",  # 新鸿基地产
    "0002.HK",  # 中电控股
    "0003.HK",  # 中华煤气
    "0006.HK",  # 电能实业
    "1038.HK",  # 长江基建
    "0012.HK",  # 恒基地产
    "0017.HK",  # 新世界发展
    "0066.HK",  # 港铁公司
    "0883.HK",  # 中海油
]
 

data = yf.download(tickers, start="2022-01-01", end="2024-12-31", progress=False)
close = data["Close"]
volume = data["Volume"]

 

 
returns = close.pct_change().dropna()
log_returns = np.log(close / close.shift(1)).dropna()
 
#构建三个因子 
 
LOOKBACK = 20
LOOKBACK_RE = 5
LOOKBACK_VOL = 20
 
momentum = log_returns.rolling(window=LOOKBACK).sum()
reversal = -log_returns.rolling(window=LOOKBACK_RE).sum()
volatility = -log_returns.rolling(window=LOOKBACK_VOL).std()
 
momentum_clean = momentum.dropna()
 

 
def zscore_cross_section(df):
   
    return df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1), axis=0)
 
mom_z = zscore_cross_section(momentum_clean)
rev_z = zscore_cross_section(-log_returns.rolling(window=LOOKBACK_RE).sum().dropna())
vol_z = zscore_cross_section(-log_returns.rolling(window=LOOKBACK_VOL).std().dropna())
 
common_dates = mom_z.index.intersection(rev_z.index).intersection(vol_z.index)
combo_factor = (mom_z.loc[common_dates] + rev_z.loc[common_dates] + vol_z.loc[common_dates]) / 3
 
#构造回归数据 X 和 y 
 
x_mom = mom_z.loc[common_dates].stack()
x_rev = rev_z.loc[common_dates].stack()
x_vol = vol_z.loc[common_dates].stack()
 
X_df = pd.DataFrame({'动量因子': x_mom, '反转因子': x_rev, '波动率因子': x_vol})
 
next_day = log_returns.shift(-1)
Y_df = next_day.loc[common_dates].stack()
 
valid = X_df.dropna().index.intersection(Y_df.dropna().index)
X_clean = X_df.loc[valid]
Y_clean = Y_df.loc[valid]
 
print(f"X shape: {X_clean.shape}, Y shape: {Y_clean.shape}")
 
 
print("\nalpha对权重的影响：")
for a in [0.001, 0.01, 0.1, 1, 10, 100]:
    m = Ridge(alpha=a)
    m.fit(X_clean, Y_clean)
    print(f"  alpha={a:<6} 动量:{m.coef_[0]:.6f}  反转:{m.coef_[1]:.6f}  波动率:{m.coef_[2]:.6f}")
 

 
all_months = X_clean.index.get_level_values(0).to_period('M').unique()
dates_index = X_clean.index.get_level_values(0)
months_index = dates_index.to_period('M')
 
train_window = 12
ALPHA = 1.0
weight = []
 
for i in range(train_window, len(all_months)):
    train_start = all_months[i - 12]
    train_end = all_months[i - 1]
    use_month = all_months[i]
 
    range1 = (months_index >= train_start) & (months_index <= train_end)
    X_train = X_clean[range1]
    Y_train = Y_clean[range1]
 
    model = Ridge(alpha=ALPHA)
    model.fit(X_train, Y_train)
 
    weight.append({
        'month': use_month,
        'w_momentum': model.coef_[0],
        'w_reversal': model.coef_[1],
        'w_volatility': model.coef_[2]
    })
 
weight_total = pd.DataFrame(weight)
print(weight_total)
 

 
plt.figure(figsize=(12, 5))
plt.plot(weight_total['month'].astype(str), weight_total['w_momentum'], label='momentum', color='#2E75B6', linewidth=1.5)
plt.plot(weight_total['month'].astype(str), weight_total['w_reversal'], label='reversal', color='#E74C3C', linewidth=1.5)
plt.plot(weight_total['month'].astype(str), weight_total['w_volatility'], label='volatility', color='#2ECC71', linewidth=1.5)
plt.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
plt.title('Rolling Ridge Weights Over Time')
plt.ylabel('Weight')
plt.xticks(rotation=45)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('rolling_weights.png', dpi=150)
plt.show()
 
 
ridge_factor_pieces = []
 
for _, row in weight_total.iterrows():
    use_month = row['month']
    w1 = row['w_momentum']
    w2 = row['w_reversal']
    w3 = row['w_volatility']
 
    mask = pd.Series(common_dates).apply(lambda x: x.to_period('M') == use_month).values
    month_dates = common_dates[mask]
 
    if len(month_dates) == 0:
        continue
 
    
    combo = w1 * mom_z.loc[month_dates] + w2 * rev_z.loc[month_dates] + w3 * vol_z.loc[month_dates]
    ridge_factor_pieces.append(combo)
 
ridge_factor = pd.concat(ridge_factor_pieces)
 
 
def backtest_factor(factor, returns, n_long=5, n_short=5, name="Factor"):
    factor_clean = factor.dropna(how="all")
    factor_shifted = factor_clean.shift(1).dropna()
    common = factor_shifted.index.intersection(returns.index)
    factor_shifted = factor_shifted.loc[common]
    future_ret = returns.loc[common]
 
    ranks = factor_shifted.rank(axis=1, ascending=False)
    portfolio_returns = []
 
    for date in ranks.index:
        r = ranks.loc[date].dropna()
        ret = future_ret.loc[date].dropna()
        valid_stocks = r.index.intersection(ret.index)
 
        if len(valid_stocks) < n_long + n_short:
            continue
 
        r_valid = r[valid_stocks]
        ret_valid = ret[valid_stocks]
 
        long_stocks = r_valid.nsmallest(n_long).index
        short_stocks = r_valid.nlargest(n_short).index
 
        ls_ret = ret_valid[long_stocks].mean() - ret_valid[short_stocks].mean()
        portfolio_returns.append({"date": date, "return": ls_ret})
 
    pf = pd.DataFrame(portfolio_returns).set_index("date")
    pf["cumulative"] = pf["return"].cumsum()
 
    ann_ret = pf["return"].mean() * 252
    ann_vol = pf["return"].std() * np.sqrt(252)
    sharpe = ann_ret / ann_vol if ann_vol > 0 else 0
    max_dd = (pf["cumulative"] - pf["cumulative"].cummax()).min()
 
    return {"name": name, "portfolio": pf, "ann_return": ann_ret,
            "ann_vol": ann_vol, "sharpe": sharpe, "max_drawdown": max_dd}
 
 
def calc_ic(factor, returns):
    factor_clean = factor.dropna(how="all")
    factor_shifted = factor_clean.shift(1).dropna()
    common = factor_shifted.index.intersection(returns.index)
 
    ic_list = []
    for date in common:
        f = factor_shifted.loc[date].dropna()
        r = returns.loc[date].dropna()
        valid_stocks = f.index.intersection(r.index)
        if len(valid_stocks) < 10:
            continue
        ic, _ = stats.spearmanr(f[valid_stocks], r[valid_stocks])
        ic_list.append({"date": date, "IC": ic})
 
    return pd.DataFrame(ic_list).set_index("date")
 
#回测 
 
results = {}
for fname, fdata in {"动量(20D)": momentum, "反转(5D)": reversal, "低波动(20D)": volatility}.items():
    fdata_z = zscore_cross_section(fdata.dropna(how="all"))
    results[fname] = backtest_factor(fdata_z, log_returns, name=fname)
 
results["等权组合"] = backtest_factor(combo_factor, log_returns, name="等权组合")
results["Ridge组合"] = backtest_factor(ridge_factor, log_returns, name="Ridge组合")
 
ic_equal = calc_ic(combo_factor, log_returns)
ic_ridge = calc_ic(ridge_factor, log_returns)
 

print(f"\n{'因子':<14} {'年化收益':>10} {'年化波动':>10} {'Sharpe':>8} {'最大回撤':>10}")
print("-" * 56)
for fname, res in results.items():
    print(f"{fname:<14} {res['ann_return']:>10.4f} {res['ann_vol']:>10.4f} "
          f"{res['sharpe']:>8.4f} {res['max_drawdown']:>10.4f}")
 
print(f"\n{'因子':<14} {'IC均值':>10} {'ICIR':>8} {'IC>0比例':>10}")
print("-" * 44)
for label, ic_df in [("等权组合", ic_equal), ("Ridge组合", ic_ridge)]:
    ic_mean = ic_df["IC"].mean()
    icir = ic_mean / ic_df["IC"].std() if ic_df["IC"].std() > 0 else 0
    ic_pos = (ic_df["IC"] > 0).mean()
    print(f"{label:<14} {ic_mean:>10.4f} {icir:>8.4f} {ic_pos:>10.2%}")
 
# Alpha调参实验 
 
print("\nAlpha调参：")
alphas = [0.001, 0.01, 0.1, 1, 5, 10, 50, 100]
alpha_results = []
 
for alpha_val in alphas:
    pieces_temp = []
 
    for i in range(train_window, len(all_months)):
        train_start = all_months[i - 12]
        train_end = all_months[i - 1]
        use_month = all_months[i]
 
        train_mask = (months_index >= train_start) & (months_index <= train_end)
        X_t = X_clean[train_mask]
        Y_t = Y_clean[train_mask]
 
        m = Ridge(alpha=alpha_val)
        m.fit(X_t, Y_t)
 
        mask = pd.Series(common_dates).apply(lambda x: x.to_period('M') == use_month).values
        month_dates = common_dates[mask]
        if len(month_dates) == 0:
            continue
 
        combo = m.coef_[0] * mom_z.loc[month_dates] + m.coef_[1] * rev_z.loc[month_dates] + m.coef_[2] * vol_z.loc[month_dates]
        pieces_temp.append(combo)
 
    if len(pieces_temp) == 0:
        continue
 
    ridge_temp = pd.concat(pieces_temp)
    res_temp = backtest_factor(ridge_temp, log_returns, name=f"a={alpha_val}")
    alpha_results.append({"alpha": alpha_val, "sharpe": res_temp["sharpe"]})
    print(f"  alpha={alpha_val:<6} Sharpe={res_temp['sharpe']:.4f}")
 
alpha_df = pd.DataFrame(alpha_results)
best = alpha_df.loc[alpha_df["sharpe"].idxmax()]
print(f"最优alpha: {best['alpha']}, Sharpe: {best['sharpe']:.4f}")
 

 
fig, axes = plt.subplots(2, 2, figsize=(16, 10))
fig.suptitle("Project 02: Ridge vs Equal Weight", fontsize=16, fontweight="bold")
 
# 累计收益
ax1 = axes[0, 0]
colors = {"动量(20D)": "#2E75B6", "反转(5D)": "#E74C3C", "低波动(20D)": "#2ECC71",
          "等权组合": "#F39C12", "Ridge组合": "#9B59B6"}
for fname, res in results.items():
    lw = 2.5 if fname in ["等权组合", "Ridge组合"] else 1
    ls = "--" if fname in ["等权组合", "Ridge组合"] else "-"
    ax1.plot(res["portfolio"]["cumulative"], label=fname, color=colors[fname], linewidth=lw, linestyle=ls)
ax1.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
ax1.set_title("Cumulative Returns")
ax1.legend(fontsize=8)
ax1.grid(True, alpha=0.3)
 
# 权重变化
ax2 = axes[0, 1]
ax2.plot(weight_total['month'].astype(str), weight_total['w_momentum'], label='动量', color='#2E75B6')
ax2.plot(weight_total['month'].astype(str), weight_total['w_reversal'], label='反转', color='#E74C3C')
ax2.plot(weight_total['month'].astype(str), weight_total['w_volatility'], label='波动率', color='#2ECC71')
ax2.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
ax2.set_title("Rolling Weights")
ax2.legend(fontsize=9)
ax2.tick_params(axis='x', rotation=45)
ax2.grid(True, alpha=0.3)
 
# 回撤
ax3 = axes[1, 0]
for label, c in [("等权组合", "#F39C12"), ("Ridge组合", "#9B59B6")]:
    cum = results[label]["portfolio"]["cumulative"]
    dd = cum - cum.cummax()
    ax3.fill_between(dd.index, dd.values, alpha=0.3, color=c, label=label)
ax3.set_title("Drawdown")
ax3.legend(fontsize=9)
ax3.grid(True, alpha=0.3)
 
# 夏普
ax4 = axes[1, 1]
names = list(results.keys())
sharpes = [results[f]["sharpe"] for f in names]
bars = ax4.bar(names, sharpes, color=[colors[n] for n in names], alpha=0.8)
ax4.axhline(y=0, color="gray", linestyle="--")
for bar, val in zip(bars, sharpes):
    ax4.text(bar.get_x() + bar.get_width() / 2., bar.get_height() + 0.02,
             f'{val:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
ax4.set_title("Sharpe Ratio")
ax4.tick_params(axis='x', rotation=20)
ax4.grid(True, alpha=0.3, axis="y")
 
plt.tight_layout()
plt.savefig('factor_report_p02.png', dpi=150, bbox_inches="tight")
plt.show()
 

plt.figure(figsize=(10, 5))
plt.semilogx(alpha_df["alpha"], alpha_df["sharpe"], "o-", color="#9B59B6", linewidth=2, markersize=8)
plt.axhline(y=0, color="gray", linestyle="--", alpha=0.5)
plt.xlabel("Alpha (log scale)")
plt.ylabel("Sharpe Ratio")
plt.title("Alpha Tuning: Sharpe vs Alpha")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('alpha_tuning.png', dpi=150)
plt.show()
 


import streamlit as st
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots

import yfinance as yf
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from scipy.stats import spearmanr
import networkx as nx
from datetime import datetime, timedelta

# --- Configuration (Copied from Notebook) ---
ASSETS = {
    'BTC-USD':  'Bitcoin',
    'ETH-USD':  'Ethereum',
    'BNB-USD':  'BNB',
    'SOL-USD':  'Solana',
    'AVAX-USD': 'Avalanche',
    'MATIC-USD':'Polygon',
    'LINK-USD': 'Chainlink',
    'ADA-USD':  'Cardano',
    'XRP-USD':  'XRP',
    'DOGE-USD': 'Dogecoin',
}
TICKERS   = list(ASSETS.keys())
NAMES     = list(ASSETS.values())
START     = '2021-01-01'
END       = datetime.today().strftime('%Y-%m-%d')
N_REGIMES = 4          # HMM hidden states
ROLL_VOL  = 21         # days for realized vol
ROLL_CORR = 30         # days for rolling correlation
CORR_THRESHOLD = 0.55  # edge threshold for network graph

REGIME_COLORS = {
    0: '#00c896',   # Low        — green
    1: '#f5c518',   # Elevated   — amber
    2: '#ff7043',   # High       — orange
    3: '#e53935',   # Crisis     — red
}
REGIME_LABELS = {0: 'Low', 1: 'Elevated', 2: 'High', 3: 'Crisis'}

# --- Data Loading and Feature Computation (Copied from Notebook) ---
@st.cache_data
def load_data():
    # print(f'Downloading {len(TICKERS)} assets from {START} to {END} ...') # Streamlit doesn't show print to console by default
    raw = yf.download(TICKERS, start=START, end=END, auto_adjust=True, progress=False)

    close = raw['Close'][TICKERS].dropna(how='all')
    high  = raw['High'][TICKERS].dropna(how='all')
    low   = raw['Low'][TICKERS].dropna(how='all')
    open_ = raw['Open'][TICKERS].dropna(how='all')

    # forward-fill minor gaps
    close = close.ffill().dropna()
    high  = high.ffill().reindex(close.index)
    low   = low.ffill().reindex(close.index)
    open_ = open_.ffill().reindex(close.index)
    return close, high, low, open_

@st.cache_data
def compute_volatility_features(close, high, low, open_):
    def garman_klass(o, h, l, c):
        log_hl = (np.log(h / l)) ** 2
        log_co = (np.log(c / o)) ** 2
        gk = 0.5 * log_hl - (2 * np.log(2) - 1) * log_co
        return np.sqrt(gk * 252)

    log_ret = np.log(close / close.shift(1)).dropna()
    realized_vol = log_ret.rolling(ROLL_VOL).std() * np.sqrt(252)
    gk_daily = garman_klass(open_, high, low, close)
    gk_vol   = gk_daily.rolling(ROLL_VOL).mean()
    vov = realized_vol.rolling(ROLL_VOL).std()
    rolling_max = close.rolling(90, min_periods=1).max()
    drawdown    = (close - rolling_max) / rolling_max

    idx = realized_vol.dropna().index
    realized_vol = realized_vol.loc[idx]
    gk_vol       = gk_vol.loc[idx]
    vov          = vov.loc[idx]
    drawdown     = drawdown.loc[idx]
    log_ret      = log_ret.loc[idx]

    return log_ret, realized_vol, gk_vol, vov, drawdown

@st.cache_data
def fit_hmm_models(realized_vol):
    def fit_hmm(vol_series, n_states=4, n_iter=200):
        X = vol_series.dropna().values.reshape(-1, 1)
        scaler = StandardScaler()
        X_sc   = scaler.fit_transform(X)

        model = GaussianHMM(
            n_components=n_states,
            covariance_type='full',
            n_iter=n_iter,
            random_state=42
        )
        model.fit(X_sc)
        raw_states = model.predict(X_sc)

        means = [X[raw_states == s].mean() if (raw_states == s).any() else 0
                 for s in range(n_states)]
        order     = np.argsort(means)
        state_map = {old: new for new, old in enumerate(order)}
        states    = np.array([state_map[s] for s in raw_states])
        return states, model, state_map, scaler

    regime_df = pd.DataFrame(index=realized_vol.index, columns=TICKERS, dtype=int)
    hmm_models = {}

    for ticker in TICKERS:
        vol_s = realized_vol[ticker].dropna()
        if not vol_s.empty:
            states, model, state_map, scaler = fit_hmm(vol_s, n_states=N_REGIMES)
            regime_df.loc[vol_s.index, ticker] = states
            hmm_models[ticker] = {'model': model, 'state_map': state_map, 'scaler': scaler}

    regime_df = regime_df.dropna().astype(int)
    return regime_df, hmm_models

@st.cache_data
def compute_csi_data(realized_vol, regime_df, drawdown):
    def zscore(s, window=90):
        mu  = s.rolling(window).mean()
        sig = s.rolling(window).std()
        return (s - mu) / (sig + 1e-9)

    stress_components = {}

    for ticker in TICKERS:
        z_vol = zscore(realized_vol[ticker]).clip(0, 3) / 3
        r_score = regime_df[ticker].reindex(z_vol.index).ffill() / 3
        dd_score = drawdown[ticker].reindex(z_vol.index).abs()
        dd_score = (dd_score / dd_score.rolling(180).max().replace(0, 1)).clip(0, 1)

        stress_components[ticker] = (0.45 * z_vol +
                                      0.35 * r_score +
                                      0.20 * dd_score).fillna(0)

    stress_df = pd.DataFrame(stress_components)
    csi = stress_df.mean(axis=1)
    csi_smooth = csi.rolling(7).mean()
    return stress_df, csi, csi_smooth

@st.cache_data
def build_network_data(log_ret):
    def build_corr_network(returns_window, threshold=CORR_THRESHOLD):
        corr = returns_window.corr(method='spearman')
        G = nx.Graph()
        G.add_nodes_from(TICKERS)
        for i, t1 in enumerate(TICKERS):
            for j, t2 in enumerate(TICKERS):
                if i >= j: continue
                c = corr.loc[t1, t2]
                if abs(c) > threshold:
                    G.add_edge(t1, t2, weight=c, abs_weight=abs(c))
        return G, corr

    recent_ret = log_ret.iloc[-ROLL_CORR:]
    G_recent, corr_recent = build_corr_network(recent_ret)
    return G_recent, corr_recent

@st.cache_data
def compute_centrality_metrics(_G_recent, realized_vol, regime_df):
    def compute_centrality(G):
        if G.number_of_edges() == 0:
            return pd.DataFrame()

        degree_c   = nx.degree_centrality(G)
        between_c  = nx.betweenness_centrality(G, weight='abs_weight')
        try:
            eigen_c = nx.eigenvector_centrality(G, weight='abs_weight', max_iter=500)
        except nx.PowerIterationFailedConvergence:
            eigen_c = {n: 0 for n in G.nodes()}

        df = pd.DataFrame({
            'Asset':       [ASSETS[t] for t in G.nodes()],
            'Degree':      [round(degree_c.get(t, 0), 3) for t in G.nodes()],
            'Betweenness': [round(between_c.get(t, 0), 3) for t in G.nodes()],
            'Eigenvector': [round(eigen_c.get(t, 0), 3) for t in G.nodes()],
            'Regime':      [REGIME_LABELS[regime_df[t].iloc[-1]] for t in G.nodes()],
            'Vol%':        [round(realized_vol[t].iloc[-1] * 100, 1) for t in G.nodes()],
        }, index=list(G.nodes()))

        df['Influence'] = (0.4 * df['Degree'] +
                           0.4 * df['Betweenness'] +
                           0.2 * df['Eigenvector']).round(3)
        return df.sort_values('Influence', ascending=False)

    cent_df = compute_centrality(_G_recent)
    return cent_df

# --- Plotting Functions ---
def plot_regime_timeline_st(ticker, close_df, regime_df, realized_vol):
    fig, axes = plt.subplots(3, 1, figsize=(16, 10), sharex=True,
                             gridspec_kw={'height_ratios': [3, 1, 1]})
    fig.patch.set_facecolor('#0d0d0d')
    for ax in axes:
        ax.set_facecolor('#0d0d0d')

    name   = ASSETS[ticker]
    prices = close_df[ticker].reindex(regime_df.index)
    regimes= regime_df[ticker]
    vol    = realized_vol[ticker].reindex(regime_df.index)

    ax = axes[0]
    ax.plot(prices.index, prices.values, color='#e0e0e0', lw=1, zorder=5)

    prev = regimes.iloc[0]
    start = regimes.index[0]
    for date, state in regimes.items():
        if state != prev:
            ax.axvspan(start, date, alpha=0.25, color=REGIME_COLORS[prev], lw=0)
            start = date
            prev  = state
    ax.axvspan(start, regimes.index[-1], alpha=0.25, color=REGIME_COLORS[prev], lw=0)

    ax.set_ylabel('Price (USD)', color='#aaa', fontsize=10)
    ax.set_yscale('log')
    ax.set_title(f'{name} ({ticker})  —  Volatility Regime Timeline',
                 color='white', fontsize=13, fontweight='bold', pad=10)

    legend_patches = [mpatches.Patch(color=REGIME_COLORS[k], alpha=0.6,
                                      label=REGIME_LABELS[k])
                      for k in range(N_REGIMES)]
    ax.legend(handles=legend_patches, loc='upper left', fontsize=9,
              facecolor='#1a1a1a', edgecolor='#444')

    ax = axes[1]
    for state in range(N_REGIMES):
        mask = regimes == state
        ax.fill_between(regimes.index, 0, regimes.where(mask),
                        step='mid', color=REGIME_COLORS[state], alpha=0.85)
    ax.set_yticks([0, 1, 2, 3])
    ax.set_yticklabels(['Low', 'Elev.', 'High', 'Crisis'], color='#aaa', fontsize=8)
    ax.set_ylabel('Regime', color='#aaa', fontsize=10)
    ax.set_ylim(-0.3, 3.5)

    ax = axes[2]
    ax.plot(vol.index, vol.values * 100, color='#64b5f6', lw=1)
    ax.fill_between(vol.index, 0, vol.values * 100, alpha=0.2, color='#64b5f6')
    ax.set_ylabel('Realized Vol %', color='#aaa', fontsize=10)
    ax.set_xlabel('Date', color='#aaa', fontsize=10)

    for ax in axes:
        ax.tick_params(colors='#888')
        for spine in ax.spines.values():
            spine.set_edgecolor('#333')

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

def plot_vol_heatmap_st(realized_vol, regime_df):
    vol_weekly   = realized_vol.resample('W').mean()
    regime_weekly= regime_df.resample('W').median().round().astype(int)

    fig, axes = plt.subplots(2, 1, figsize=(20, 9),
                             gridspec_kw={'height_ratios': [2, 1]})
    fig.patch.set_facecolor('#0d0d0d')

    ax = axes[0]
    ax.set_facecolor('#0d0d0d')
    data = vol_weekly[TICKERS].T * 100  # percent
    data.index = [ASSETS[t] for t in TICKERS]

    im = ax.imshow(data.values, aspect='auto', cmap='RdYlGn_r',
                   vmin=0, vmax=120,
                   extent=[0, data.shape[1], -0.5, data.shape[0] - 0.5])

    ax.set_yticks(range(len(NAMES)))
    ax.set_yticklabels(reversed(NAMES), color='white', fontsize=9)
    tick_step = max(1, data.shape[1] // 12)
    ax.set_xticks(range(0, data.shape[1], tick_step))
    ax.set_xticklabels(
        [str(vol_weekly.index[i].date()) for i in range(0, data.shape[1], tick_step)],
        rotation=45, ha='right', color='#aaa', fontsize=7
    )
    ax.set_title('Realized Volatility Heatmap (Weekly, %)',
                 color='white', fontsize=13, fontweight='bold')
    plt.colorbar(im, ax=ax, label='Ann. Realized Vol %', fraction=0.02, pad=0.01)

    ax = axes[1]
    ax.set_facecolor('#0d0d0d')
    reg_data = regime_weekly[TICKERS].T
    reg_data.index = [ASSETS[t] for t in TICKERS]

    from matplotlib.colors import ListedColormap, BoundaryNorm
    cmap_reg = ListedColormap(['#00c896', '#f5c518', '#ff7043', '#e53935'])
    norm_reg = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], cmap_reg.N)

    im2 = ax.imshow(reg_data.values, aspect='auto',
                    cmap=cmap_reg, norm=norm_reg,
                    extent=[0, reg_data.shape[1], -0.5, reg_data.shape[0] - 0.5])

    ax.set_yticks(range(len(NAMES)))
    ax.set_yticklabels(reversed(NAMES), color='white', fontsize=9)
    ax.set_xticks(range(0, reg_data.shape[1], tick_step))
    ax.set_xticklabels(
        [str(regime_weekly.index[i].date()) for i in range(0, reg_data.shape[1], tick_step)],
        rotation=45, ha='right', color='#aaa', fontsize=7
    )
    ax.set_title('Regime Heatmap (0=Low → 3=Crisis)',
                 color='white', fontsize=13, fontweight='bold')
    cbar2 = plt.colorbar(im2, ax=ax, fraction=0.02, pad=0.01)
    cbar2.set_ticks([0, 1, 2, 3])
    cbar2.set_ticklabels(['Low', 'Elevated', 'High', 'Crisis'])

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

def plot_csi_st(stress_df, csi, csi_smooth):
    fig, axes = plt.subplots(2, 1, figsize=(18, 8), sharex=True,
                             gridspec_kw={'height_ratios': [3, 1]})
    fig.patch.set_facecolor('#0d0d0d')
    for ax in axes: ax.set_facecolor('#0d0d0d')

    ax = axes[0]
    ax.fill_between(csi_smooth.index, 0, csi_smooth,
                    where=csi_smooth < 0.3, alpha=0.4, color='#00c896', label='Low')
    ax.fill_between(csi_smooth.index, 0, csi_smooth,
                    where=(csi_smooth >= 0.3) & (csi_smooth < 0.55),
                    alpha=0.4, color='#f5c518', label='Elevated')
    ax.fill_between(csi_smooth.index, 0, csi_smooth,
                    where=(csi_smooth >= 0.55) & (csi_smooth < 0.75),
                    alpha=0.5, color='#ff7043', label='High')
    ax.fill_between(csi_smooth.index, 0, csi_smooth,
                    where=csi_smooth >= 0.75, alpha=0.6, color='#e53935', label='Crisis')

    ax.plot(csi_smooth.index, csi_smooth, color='white', lw=1.2)
    ax.axhline(0.30, color='#f5c518', lw=0.8, ls='--', alpha=0.7)
    ax.axhline(0.55, color='#ff7043', lw=0.8, ls='--', alpha=0.7)
    ax.axhline(0.75, color='#e53935', lw=0.8, ls='--', alpha=0.7)
    ax.set_ylim(0, 1)
    ax.set_ylabel('CSI (0–1)', color='#aaa')
    ax.set_title('Crypto Stress Index — Market Wide (7-day smoothed)',
                 color='white', fontsize=13, fontweight='bold')
    ax.legend(loc='upper right', facecolor='#1a1a1a', edgecolor='#444', fontsize=9)

    ax = axes[1]
    for ticker in ['BTC-USD', 'ETH-USD', 'SOL-USD']:
        ax.plot(stress_df.index, stress_df[ticker].rolling(7).mean(),
                lw=1, label=ASSETS[ticker], alpha=0.85)
    ax.set_ylabel('Asset Stress', color='#aaa')
    ax.set_xlabel('Date', color='#aaa')
    ax.legend(facecolor='#1a1a1a', edgecolor='#444', fontsize=8)

    for ax in axes:
        ax.tick_params(colors='#888')
        for sp in ax.spines.values(): sp.set_edgecolor('#333')

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

def plot_network_st(G, corr, regime_df, title='Stress Propagation Network'):
    fig, axes = plt.subplots(1, 2, figsize=(18, 8))
    fig.patch.set_facecolor('#0d0d0d')

    ax = axes[0]
    ax.set_facecolor('#0d0d0d')
    ax.set_title(title, color='white', fontsize=12, fontweight='bold')

    pos = nx.spring_layout(G, seed=42, k=2.5)
    degree = dict(G.degree())
    node_sizes  = [800 + 400 * degree.get(n, 0) for n in G.nodes()]

    node_colors = [REGIME_COLORS[regime_df[t].iloc[-1]] for t in G.nodes()]

    edges     = G.edges(data=True)
    weights   = [d['abs_weight'] for _, _, d in edges]
    edge_cols = ['#e53935' if d['weight'] > 0 else '#2196f3'
                 for _, _, d in G.edges(data=True)]

    nx.draw_networkx_nodes(G, pos, ax=ax,
                           node_size=node_sizes,
                           node_color=node_colors, alpha=0.9)
    nx.draw_networkx_edges(G, pos, ax=ax,
                           width=[w * 4 for w in weights],
                           edge_color=edge_cols, alpha=0.6)
    nx.draw_networkx_labels(G, pos, ax=ax,
                            labels={t: ASSETS[t] for t in G.nodes()},
                            font_size=8, font_color='white')
    ax.axis('off')

    legend_patches = [mpatches.Patch(color=REGIME_COLORS[k],
                                      label=f'Regime: {REGIME_LABELS[k]}')
                      for k in range(N_REGIMES)]
    ax.legend(handles=legend_patches, loc='lower left',
              facecolor='#1a1a1a', edgecolor='#444', fontsize=8)

    ax = axes[1]
    ax.set_facecolor('#0d0d0d')
    ax.set_title('Spearman Correlation Matrix', color='white',
                 fontsize=12, fontweight='bold')
    mask = np.eye(len(TICKERS), dtype=bool)
    corr.index   = NAMES
    corr.columns = NAMES
    sns.heatmap(corr, ax=ax, cmap='RdYlGn', vmin=-1, vmax=1,
                annot=True, fmt='.2f', annot_kws={'size': 7},
                mask=mask, linewidths=0.5, linecolor='#222',
                cbar_kws={'shrink': 0.8})
    ax.tick_params(colors='#aaa', labelsize=8)
    corr.index   = TICKERS
    corr.columns = TICKERS

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

def plot_transition_matrix_st(regime_df, ticker):
    def compute_transition_matrix(states_series, n_states=4):
        T = np.zeros((n_states, n_states))
        s = states_series.values
        for k in range(len(s) - 1):
            T[s[k], s[k+1]] += 1
        row_sums = T.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        return T / row_sums

    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor('#0d0d0d')
    ax.set_facecolor('#111')

    T = compute_transition_matrix(regime_df[ticker])
    labels = ['Low', 'Elev.', 'High', 'Crisis']

    im = ax.imshow(T, cmap='YlOrRd', vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f'{T[i,j]:.2f}',
                    ha='center', va='center',
                    color='black' if T[i,j] > 0.6 else 'white',
                    fontsize=8)

    ax.set_xticks(range(4))
    ax.set_yticks(range(4))
    ax.set_xticklabels(labels, fontsize=7, color='#ccc', rotation=30)
    ax.set_yticklabels(labels, fontsize=7, color='#ccc')
    ax.set_title(f'{ASSETS[ticker]} Transition Matrix', color='white', fontsize=9, fontweight='bold')
    ax.set_ylabel('Current', color='#aaa', fontsize=8)
    ax.set_xlabel('Next', color='#aaa', fontsize=8)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)



# --- Streamlit App ---
st.set_page_config(layout='wide', page_title='Crypto Volatility & Stress Lab')

st.title('🔬 Crypto Volatility Regime & Stress Propagation Lab')
st.markdown('**By Aditya Nadar**')
st.markdown('---')

# Load Data
with st.spinner('Loading and processing data... This might take a moment.'):
    close, high, low, open_ = load_data()
    log_ret, realized_vol, gk_vol, vov, drawdown = compute_volatility_features(close, high, low, open_)
    regime_df, hmm_models = fit_hmm_models(realized_vol)
    stress_df, csi, csi_smooth = compute_csi_data(realized_vol, regime_df, drawdown)
    G_recent, corr_recent = build_network_data(log_ret)
    cent_df = compute_centrality_metrics(G_recent, realized_vol, regime_df)

st.sidebar.header('Configuration')

selected_asset = st.sidebar.selectbox(
    'Select Asset for Detailed View:',
    options=TICKERS,
    format_func=lambda x: ASSETS[x]
)

selected_plot = st.sidebar.selectbox(
    'Select Plot to Display:',
    options=['Regime Timeline', 'Volatility Heatmap', 'CSI', 'Network', 'Transition Matrix']
)

st.write(f"## Displaying: {selected_plot}")

if selected_plot == 'Regime Timeline':
    plot_regime_timeline_st(selected_asset, close, regime_df, realized_vol)
elif selected_plot == 'Volatility Heatmap':
    plot_vol_heatmap_st(realized_vol, regime_df)
elif selected_plot == 'CSI':
    plot_csi_st(stress_df, csi, csi_smooth)
elif selected_plot == 'Network':
    plot_network_st(G_recent, corr_recent, regime_df=regime_df, title=f'Stress Propagation Network — Last {ROLL_CORR} Days')
elif selected_plot == 'Transition Matrix':
    plot_transition_matrix_st(regime_df, selected_asset)

st.markdown("""
---
#### How to run this application locally:
1.  **Save the files:** Download `app.py`, `requirements.txt`, and the `.streamlit` folder (containing `config.toml`) from the Colab file browser to a local directory.
2.  **Open Terminal:** Navigate to that directory in your terminal or command prompt.
3.  **Install dependencies:** Run `pip install -r requirements.txt`
4.  **Launch Streamlit:** Run `streamlit run app.py`

The app will open in your web browser. Enjoy!
""")

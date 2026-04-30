"""
Gold Price Prediction using Kronos
===================================
Adapts the Kronos financial foundation model to forecast gold prices.

Supported data sources (tried in order):
  1. AKShare – Shanghai Gold Exchange (Au9999, CNY/gram)
  2. yfinance – COMEX gold futures GC=F (USD/oz)
  3. Synthetic – realistic random-walk data for offline testing

Usage:
    cd examples/
    python prediction_gold.py
"""

import os
import sys
import warnings
from datetime import datetime, timedelta

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

sys.path.append("../")
try:
    from model import Kronos, KronosPredictor, KronosTokenizer
except ImportError:
    print("Cannot import Kronos – ensure you are running from examples/ with the repo on PYTHONPATH.")
    sys.exit(1)


# ---------------------------------------------------------------------------
# Data fetching
# ---------------------------------------------------------------------------

def _rename_columns(df: pd.DataFrame, mapping: dict) -> pd.DataFrame:
    actual = {k: v for k, v in mapping.items() if k in df.columns}
    return df.rename(columns=actual)


def fetch_gold_akshare() -> tuple[pd.DataFrame | None, str]:
    """Fetch Au9999 daily OHLCV from the Shanghai Gold Exchange via AKShare."""
    try:
        import akshare as ak

        print("  [AKShare] Fetching Au9999 from Shanghai Gold Exchange...")
        df = ak.spot_hist_sge(symbol="Au9999")

        col_map = {
            "日期": "timestamps",
            "开盘价": "open",
            "最高价": "high",
            "最低价": "low",
            "收盘价": "close",
            "成交量": "volume",
            "成交额": "amount",
            # alternative column names seen in some versions
            "开盘": "open",
            "最高": "high",
            "最低": "low",
            "收盘": "close",
        }
        df = _rename_columns(df, col_map)

        if "timestamps" not in df.columns:
            # some versions use the index as the date
            df = df.reset_index().rename(columns={"index": "timestamps", "date": "timestamps"})

        df["timestamps"] = pd.to_datetime(df["timestamps"])
        df = df.sort_values("timestamps").reset_index(drop=True)
        df = df.dropna(subset=["close"])

        if len(df) < 100:
            print(f"  [AKShare] Too few rows ({len(df)}), skipping.")
            return None, ""

        print(f"  [AKShare] OK – {len(df)} rows, {df['timestamps'].iloc[0].date()} to {df['timestamps'].iloc[-1].date()}")
        return df, "CNY/gram (SGE Au9999)"

    except Exception as exc:
        print(f"  [AKShare] Failed: {exc}")
        return None, ""


def fetch_gold_yfinance() -> tuple[pd.DataFrame | None, str]:
    """Fetch COMEX gold futures (GC=F) daily OHLCV via yfinance."""
    try:
        import yfinance as yf

        print("  [yfinance] Fetching GC=F (COMEX gold futures)...")
        ticker = yf.Ticker("GC=F")
        raw = ticker.history(period="3y")

        if raw.empty:
            print("  [yfinance] Empty response.")
            return None, ""

        raw = raw.reset_index()

        col_map = {
            "Date": "timestamps",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Volume": "volume",
        }
        df = _rename_columns(raw, col_map)

        # Strip timezone info so it matches the rest of the pipeline
        df["timestamps"] = pd.to_datetime(df["timestamps"]).dt.tz_localize(None)
        df = df[["timestamps", "open", "high", "low", "close", "volume"]].dropna()
        df = df.sort_values("timestamps").reset_index(drop=True)

        if len(df) < 100:
            print(f"  [yfinance] Too few rows ({len(df)}), skipping.")
            return None, ""

        print(f"  [yfinance] OK – {len(df)} rows, {df['timestamps'].iloc[0].date()} to {df['timestamps'].iloc[-1].date()}")
        return df, "USD/oz (COMEX GC=F)"

    except Exception as exc:
        print(f"  [yfinance] Failed: {exc}")
        return None, ""


def create_synthetic_gold() -> tuple[pd.DataFrame, str]:
    """
    Synthetic gold OHLCV data using a realistic random-walk model.
    Starting price ~2000 USD/oz, ~8 % annual volatility.
    Used only when live data sources are unavailable.
    """
    print("  [Synthetic] Generating 2-year synthetic gold data...")
    rng = np.random.default_rng(seed=42)

    end_date = datetime.now()
    start_date = end_date - timedelta(days=2 * 365)
    dates = pd.bdate_range(start=start_date, end=end_date, freq="B")

    base_price = 2000.0
    daily_vol = 0.008  # ~8 % annualised
    drift = 0.0001     # slight upward drift

    log_returns = rng.normal(drift, daily_vol, size=len(dates))
    prices = base_price * np.exp(np.cumsum(log_returns))

    records = []
    for date, close in zip(dates, prices):
        spread = close * abs(rng.normal(0, 0.004))
        open_p = close * (1 + rng.normal(0, 0.003))
        high = max(open_p, close) + spread
        low = min(open_p, close) - spread
        volume = int(abs(rng.normal(280_000, 70_000)))
        records.append({
            "timestamps": date,
            "open": round(open_p, 2),
            "high": round(high, 2),
            "low": round(low, 2),
            "close": round(close, 2),
            "volume": max(volume, 10_000),
        })

    df = pd.DataFrame(records)
    print(f"  [Synthetic] {len(df)} rows generated.")
    return df, "USD/oz (synthetic)"


def get_gold_data() -> tuple[pd.DataFrame, str]:
    """Return gold OHLCV data from the best available source."""
    print("Fetching gold price data...")

    df, unit = fetch_gold_akshare()
    if df is not None:
        return df, unit

    df, unit = fetch_gold_yfinance()
    if df is not None:
        return df, unit

    return create_synthetic_gold()


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def generate_future_business_days(last_date: datetime, n: int) -> list[datetime]:
    """Return the next *n* business days (Mon–Fri) after *last_date*."""
    future: list[datetime] = []
    current = last_date + timedelta(days=1)
    while len(future) < n:
        if current.weekday() < 5:
            future.append(current)
        current += timedelta(days=1)
    return future


# ---------------------------------------------------------------------------
# Visualisation
# ---------------------------------------------------------------------------

def plot_gold_prediction(
    hist_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    future_dates: list[datetime],
    unit: str,
    lookback: int,
    pred_len: int,
    save_path: str,
) -> None:
    """Two-panel chart: full history + forecast, and a zoomed view."""

    hist_dates = pd.to_datetime(hist_df["timestamps"])
    hist_close = hist_df["close"].values
    pred_dates = pd.to_datetime(future_dates)
    pred_close = pred_df["close"].values

    # Colour palette
    C_HIST = "#2563EB"   # blue
    C_PRED = "#DC2626"   # red
    C_VLINE = "#6B7280"  # gray

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8))

    # ---- Panel 1: full view ------------------------------------------------
    ax1.plot(hist_dates, hist_close, color=C_HIST, linewidth=1.4, label="Historical")
    # Connecting segment + prediction
    conn_dates = [hist_dates.iloc[-1], pred_dates[0]]
    conn_prices = [hist_close[-1], pred_close[0]]
    ax1.plot(conn_dates, conn_prices, color=C_PRED, linewidth=1.8)
    ax1.plot(pred_dates, pred_close, color=C_PRED, linewidth=1.8, label="Kronos Forecast")
    ax1.axvline(x=hist_dates.iloc[-1], color=C_VLINE, linestyle="--", alpha=0.6, linewidth=1)

    ax1.set_title(
        f"Gold Price Forecast — Kronos Foundation Model\nPrice unit: {unit}",
        fontsize=13, fontweight="bold", pad=10,
    )
    ax1.set_ylabel("Price", fontsize=11)
    ax1.legend(fontsize=10, loc="upper left")
    ax1.grid(True, alpha=0.25)
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=30, ha="right")

    # ---- Panel 2: zoomed view ---------------------------------------------
    zoom_n = min(60, lookback)
    z_dates = hist_dates.iloc[-zoom_n:]
    z_close = hist_close[-zoom_n:]

    ax2.plot(z_dates, z_close, color=C_HIST, linewidth=1.6, label=f"Historical (last {zoom_n} days)")
    ax2.plot(conn_dates, conn_prices, color=C_PRED, linewidth=2)
    ax2.plot(pred_dates, pred_close, color=C_PRED, linewidth=2,
             label=f"Forecast ({pred_len} trading days)")
    ax2.axvline(x=hist_dates.iloc[-1], color=C_VLINE, linestyle="--", alpha=0.6,
                linewidth=1, label="Forecast start")

    ax2.set_title("Zoomed View: Recent History + Forecast", fontsize=12)
    ax2.set_ylabel("Price", fontsize=11)
    ax2.legend(fontsize=10, loc="upper left")
    ax2.grid(True, alpha=0.25)
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=30, ha="right")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Chart saved → {save_path}")
    plt.show()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 55)
    print("  Gold Price Prediction with Kronos")
    print("=" * 55)

    # ------------------------------------------------------------------
    # 1. Load Kronos model
    # ------------------------------------------------------------------
    print("\n[1/5] Loading Kronos model and tokenizer...")
    try:
        tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
        model = Kronos.from_pretrained("NeoQuasar/Kronos-small")
        predictor = KronosPredictor(model, tokenizer, max_context=512)
        print("      Model loaded OK.")
    except Exception as exc:
        print(f"      Model load failed: {exc}")
        print("      Make sure the pretrained weights are downloaded (first run requires internet).")
        return

    # ------------------------------------------------------------------
    # 2. Get gold price data
    # ------------------------------------------------------------------
    print("\n[2/5] Acquiring gold data...")
    df, unit = get_gold_data()

    print(f"\n      Source  : {unit}")
    print(f"      Rows    : {len(df)}")
    print(f"      Dates   : {df['timestamps'].iloc[0].date()} → {df['timestamps'].iloc[-1].date()}")
    print(f"      Close   : min={df['close'].min():.2f}  max={df['close'].max():.2f}  last={df['close'].iloc[-1]:.2f}")

    # ------------------------------------------------------------------
    # 3. Prepare inputs for the predictor
    # ------------------------------------------------------------------
    print("\n[3/5] Preparing input data...")

    # Use up to 400 bars as context (Kronos-small max context = 512)
    lookback = min(400, len(df) - 30)
    pred_len = 30  # forecast 30 trading days (~6 weeks)

    input_cols = ["open", "high", "low", "close"]
    if "volume" in df.columns:
        input_cols.append("volume")
    if "amount" in df.columns:
        input_cols.append("amount")

    x_df = df.iloc[-lookback:][input_cols].reset_index(drop=True)
    x_timestamp = df.iloc[-lookback:]["timestamps"].reset_index(drop=True)

    last_date = df["timestamps"].iloc[-1].to_pydatetime()
    future_dates = generate_future_business_days(last_date, pred_len)
    y_timestamp = pd.Series(future_dates)

    print(f"      Lookback  : {lookback} bars")
    print(f"      Pred len  : {pred_len} trading days")
    print(f"      Forecast  : {future_dates[0].strftime('%Y-%m-%d')} → {future_dates[-1].strftime('%Y-%m-%d')}")
    print(f"      Features  : {input_cols}")

    # ------------------------------------------------------------------
    # 4. Run prediction
    # ------------------------------------------------------------------
    print("\n[4/5] Running Kronos prediction...")
    pred_df = predictor.predict(
        df=x_df,
        x_timestamp=x_timestamp,
        y_timestamp=y_timestamp,
        pred_len=pred_len,
        T=1.0,
        top_p=0.9,
        sample_count=1,
        verbose=True,
    )

    # ------------------------------------------------------------------
    # 5. Report & visualise
    # ------------------------------------------------------------------
    print("\n[5/5] Results")
    print("-" * 45)

    current_price = df["close"].iloc[-1]
    forecast_end_price = pred_df["close"].iloc[-1]
    forecast_peak = pred_df["high"].max()
    forecast_trough = pred_df["low"].min()
    change_pct = (forecast_end_price / current_price - 1) * 100

    print(f"  Current price       : {current_price:>10.2f}  [{unit}]")
    print(f"  Forecast end price  : {forecast_end_price:>10.2f}  [{unit}]")
    print(f"  Expected change     : {change_pct:>+10.2f} %")
    print(f"  Forecast high       : {forecast_peak:>10.2f}")
    print(f"  Forecast low        : {forecast_trough:>10.2f}")
    print()
    print("  Predicted OHLC – first 5 trading days:")
    display_cols = [c for c in ["open", "high", "low", "close"] if c in pred_df.columns]
    print(pred_df[display_cols].head().to_string(index=False, float_format="%.2f"))

    # Save chart alongside this script
    script_dir = os.path.dirname(os.path.abspath(__file__))
    save_path = os.path.join(script_dir, "gold_prediction.png")

    plot_gold_prediction(
        hist_df=df.iloc[-lookback:].reset_index(drop=True),
        pred_df=pred_df,
        future_dates=future_dates,
        unit=unit,
        lookback=lookback,
        pred_len=pred_len,
        save_path=save_path,
    )

    print("\nDone.")


if __name__ == "__main__":
    main()

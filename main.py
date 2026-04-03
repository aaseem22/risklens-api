import numpy as np
import pandas as pd
import yfinance as yf
from scipy.stats import norm
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
from statsmodels.tsa.arima.model import ARIMA

app = FastAPI()

RISK_FREE_RATE = 0.05  # 5% annual


# =========================================================
# ---------------------- SCHEMAS ---------------------------
# =========================================================

class ETLInput(BaseModel):
    tickers: List[str]
    period: str = "6mo"


class RiskInput(BaseModel):
    returns: List[float]

class MonteCarloInput(BaseModel):
    returns: List[List[float]]  # multiple assets
    num_simulations: int = 1000
    num_days: int = 252

class ForecastInput(BaseModel):
    returns: List[float]
    steps: int = 7   # future days

class ScenarioInput(BaseModel):
    returns: List[float]
    shock: float   # e.g. -0.2 for -20%


# =========================================================
# ---------------------- ETL LOGIC -------------------------
# =========================================================

def fetch_prices(tickers: List[str], period: str) -> pd.DataFrame:
    data = yf.download(tickers, period=period, auto_adjust=True)

    if data.empty:
        raise HTTPException(status_code=400, detail="No data fetched")

    if isinstance(data, pd.Series):
        data = data.to_frame()

    if "Close" in data:
        prices = data["Close"]
    else:
        prices = data

    return prices.dropna()


def compute_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return prices.pct_change().dropna()


def compute_volatility_etl(returns: pd.DataFrame) -> dict:
    vol = returns.std() * np.sqrt(252)
    return vol.round(4).to_dict()


def compute_correlation(returns: pd.DataFrame) -> dict:
    return returns.corr().round(3).to_dict()


# =========================================================
# ------------------- RISK ENGINE LOGIC --------------------
# =========================================================

def annualized_volatility(returns: np.ndarray) -> float:
    return float(np.std(returns) * np.sqrt(252))


def sharpe_ratio(returns: np.ndarray, risk_free_rate: float = RISK_FREE_RATE) -> float:
    mean_daily = np.mean(returns)
    mean_annual = mean_daily * 252
    vol = annualized_volatility(returns)

    if vol == 0:
        return 0.0

    return float((mean_annual - risk_free_rate) / vol)


def value_at_risk_95(returns: np.ndarray) -> float:
    mean = np.mean(returns)
    std = np.std(returns)
    return float(norm.ppf(0.05, mean, std))


def max_drawdown(returns: np.ndarray) -> float:
    cumulative = np.cumprod(1 + returns)
    peak = np.maximum.accumulate(cumulative)
    drawdown = (cumulative - peak) / peak
    return float(np.min(drawdown))


def monte_carlo_simulation(returns: np.ndarray, num_simulations: int, num_days: int):
    """
    returns shape: (days, assets)
    """

    mean_returns = np.mean(returns, axis=0)
    cov_matrix = np.cov(returns.T)

    num_assets = returns.shape[1]

    # Store final portfolio values
    final_portfolio_values = []

    for _ in range(num_simulations):
        simulated_returns = np.random.multivariate_normal(
            mean_returns, cov_matrix, num_days
        )

        # Assume equal weights
        weights = np.ones(num_assets) / num_assets

        portfolio_returns = simulated_returns @ weights

        # Start with 1 (normalized portfolio value)
        portfolio_value = np.cumprod(1 + portfolio_returns)

        final_portfolio_values.append(portfolio_value[-1])

    final_portfolio_values = np.array(final_portfolio_values)

    return {
        "expected_return": float(np.mean(final_portfolio_values) - 1),
        "worst_case": float(np.percentile(final_portfolio_values, 5) - 1),
        "best_case": float(np.percentile(final_portfolio_values, 95) - 1)
    }

def arima_forecast(returns: np.ndarray, steps: int):
    """
    returns: 1D array (single stock)
    """

    # Fit ARIMA model (simple config for project)
    model = ARIMA(returns, order=(1, 1, 1))
    model_fit = model.fit()

    forecast = model_fit.forecast(steps=steps)

    return forecast.tolist()

def apply_shock(returns: np.ndarray, shock: float):
    """
    shock = -0.2 → market crash
    shock = +0.1 → bull market
    """

    shocked_returns = returns * (1 + shock)

    return shocked_returns

def compute_risk_metrics(returns: np.ndarray):
    vol = annualized_volatility(returns)
    sharpe = sharpe_ratio(returns)
    var_95 = value_at_risk_95(returns)
    mdd = max_drawdown(returns)

    return {
        "volatility": round(vol * 100, 2),
        "sharpe_ratio": round(sharpe, 3),
        "var_95": round(var_95 * 100, 2),
        "max_drawdown": round(mdd * 100, 2)
    }

# =========================================================
# ---------------------- ENDPOINTS -------------------------
# =========================================================

@app.get("/")
def root():
    return {"status": "RiskLens API running (ETL + Risk Engine)"}


# -------- ETL Endpoint --------

@app.post("/etl")
def run_etl(data: ETLInput):
    tickers = data.tickers
    period = data.period

    if not tickers:
        raise HTTPException(status_code=400, detail="Tickers list cannot be empty")

    prices = fetch_prices(tickers, period)
    returns = compute_returns(prices)

    volatility = compute_volatility_etl(returns)
    correlation = compute_correlation(returns)

    return {
        "tickers": tickers,
        "period": period,
        "data_points": len(returns),
        "volatility": volatility,
        "correlation_matrix": correlation,
        "returns_list": returns.values.tolist()
    }


# -------- Risk Endpoint --------

@app.post("/risk")
def compute_risk(data: RiskInput):
    returns = np.array(data.returns)

    if len(returns) < 30:
        raise HTTPException(status_code=400, detail="At least 30 data points required")

    vol = annualized_volatility(returns)
    sharpe = sharpe_ratio(returns)
    var_95 = value_at_risk_95(returns)
    mdd = max_drawdown(returns)

    return {
        "volatility": round(vol * 100, 2),
        "sharpe_ratio": round(sharpe, 3),
        "var_95": round(var_95 * 100, 2),
        "max_drawdown": round(mdd * 100, 2)
    }

@app.post("/simulate")
def run_simulation(data: MonteCarloInput):
    returns = np.array(data.returns)

    if returns.shape[0] < 30:
        raise HTTPException(status_code=400, detail="Not enough data")

    result = monte_carlo_simulation(
        returns,
        data.num_simulations,
        data.num_days
    )

    return {
        "simulations": data.num_simulations,
        "days": data.num_days,
        "results": result
    }

@app.post("/forecast")
def forecast(data: ForecastInput):
    returns = np.array(data.returns)

    if len(returns) < 30:
        raise HTTPException(status_code=400, detail="Not enough data")

    predictions = arima_forecast(returns, data.steps)

    return {
        "steps": data.steps,
        "forecast": predictions
    }

@app.post("/scenario")
def scenario_analysis(data: ScenarioInput):
    returns = np.array(data.returns)

    if len(returns) < 30:
        raise HTTPException(status_code=400, detail="Not enough data")

    # Original metrics
    original_metrics = compute_risk_metrics(returns)

    # Apply shock
    shocked_returns = apply_shock(returns, data.shock)

    # New metrics
    shocked_metrics = compute_risk_metrics(shocked_returns)

    return {
        "shock_applied": data.shock,
        "original": original_metrics,
        "after_shock": shocked_metrics
    }
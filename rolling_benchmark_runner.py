# ============================================================
# rolling_benchmark_runner.py
#
# PURPOSE
# Verify quarterly rolling models can:
#
# 1. Load successfully
# 2. Load matching VecNormalize
# 3. Run inference successfully
# 4. Produce portfolio values
# 5. Produce Sharpe ratios
#
# Uses:
# Q1 models
# Q1 trade period (2016-01-01 ~ 2016-03-31)
# ============================================================

import numpy as np
import pandas as pd

from stable_baselines3 import (
    PPO,
    A2C,
    DDPG,
)

from stable_baselines3.common.vec_env import (
    DummyVecEnv,
    VecNormalize,
)

from data_loader import (
    load_real_indicator_csvs,
    select_date_period,
)

from config import (
    INDICATOR_FILES,
    HMAX,
    REWARD_SCALING,
    TURBULENCE_THRESHOLD,
)

from environment import (
    FEA_StockTradingEnv,
)

# ============================================================
# SETTINGS
# ============================================================

Q = 1

TRADE_START = "2016-01-01"
TRADE_END = "2016-03-31"

MODELS = {
    "PPO": {
        "model": f"models/rolling/ppo_q{Q}.zip",
        "vec": f"models/rolling/ppo_vec_q{Q}.pkl",
        "algo": PPO,
    },

    "A2C": {
        "model": f"models/rolling/a2c_q{Q}.zip",
        "vec": f"models/rolling/a2c_vec_q{Q}.pkl",
        "algo": A2C,
    },

    "DDPG": {
        "model": f"models/rolling/ddpg_q{Q}.zip",
        "vec": f"models/rolling/ddpg_vec_q{Q}.pkl",
        "algo": DDPG,
    },
}

# ============================================================
# ENV
# ============================================================

def make_env(data, ticker_order):

    def _init():

        return FEA_StockTradingEnv(
            data=data,

            ticker_order=ticker_order,

            initial_cash=1_000_000.0,

            risk_mode="turbulence",

            turbulence_threshold=
            TURBULENCE_THRESHOLD,

            hmax=HMAX,

            reward_scaling=
            REWARD_SCALING,

            cost_mode="paper",

            buy_cost_pct=0.001,
            sell_cost_pct=0.001,
        )

    return _init

# ============================================================
# SHARPE
# ============================================================

def annualized_sharpe(
    portfolio_values
):

    values = pd.Series(
        portfolio_values
    )

    returns = (
        values
        .pct_change()
        .dropna()
    )

    if len(returns) == 0:
        return 0.0

    if returns.std() == 0:
        return 0.0

    return float(
        (
            returns.mean()
            * np.sqrt(252)
        )
        /
        returns.std()
    )

# ============================================================
# RUN MODEL
# ============================================================

def run_model(
    model,
    vec_path,
    env_data,
    ticker_order,
):

    vec_env = DummyVecEnv([
        make_env(
            env_data,
            ticker_order
        )
    ])

    env = VecNormalize.load(
        vec_path,
        vec_env
    )

    env.training = False

    env.norm_reward = False

    real_env = env.envs[0]

    obs = env.reset()

    done = False

    portfolio_values = [
        real_env._total_asset()
    ]

    while not done:

        action, _ = model.predict(
            obs,
            deterministic=True
        )

        (
            obs,
            reward,
            dones,
            infos
        ) = env.step(action)

        portfolio_values.append(
            infos[0]["total_asset"]
        )

        done = dones[0]

    return portfolio_values

# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 70)
    print("LOADING DATA")
    print("=" * 70)

    dow30_data, ticker_order = (
        load_real_indicator_csvs(
            INDICATOR_FILES
        )
    )

    trade_data = (
        select_date_period(
            dow30_data,
            TRADE_START,
            TRADE_END,
        )
    )

    print(
        f"Trade period:\n"
        f"{TRADE_START}"
        f" -> "
        f"{TRADE_END}"
    )

    print()

    results = {}

    for name, cfg in MODELS.items():

        print("=" * 70)
        print(
            f"RUNNING {name}"
        )
        print("=" * 70)

        model = cfg["algo"].load(
            cfg["model"]
        )

        values = run_model(
            model=model,

            vec_path=
            cfg["vec"],

            env_data=
            trade_data,

            ticker_order=
            ticker_order,
        )

        sharpe = (
            annualized_sharpe(
                values
            )
        )

        final_value = values[-1]

        cumulative_return = (
            final_value
            /
            values[0]
            - 1
        )

        results[name] = {
            "start":
                values[0],

            "end":
                final_value,

            "return":
                cumulative_return,

            "sharpe":
                sharpe,
        }

    print()

    print("=" * 70)
    print("RESULTS")
    print("=" * 70)

    for name, result in results.items():

        print(
            f"{name:<5}"
            f" | Final: "
            f"${result['end']:,.2f}"
            f" | Return: "
            f"{result['return']:.2%}"
            f" | Sharpe: "
            f"{result['sharpe']:.3f}"
        )

    print()

    print("=" * 70)
    print("ROLLING BENCHMARK PASSED")
    print("=" * 70)
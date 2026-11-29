# ============================================================
# benchmark_runner.py
# Verify PPO / A2C / DDPG inference before
# running the full rolling-window ensemble pipeline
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

from config import (
    INDICATOR_FILES,
    HMAX,
    REWARD_SCALING,
    TURBULENCE_THRESHOLD,
)

from data_loader import (
    load_real_indicator_csvs,
    select_date_period,
)

from environment import (
    FEA_StockTradingEnv,
)

# ============================================================
# SETTINGS
# ============================================================

TEST_START = "2016-01-01"
TEST_END = "2016-03-31"

MODEL_PATHS = {
    "PPO": (
        "models/ppo.zip",
        "models/ppo_vec.pkl",
        PPO,
    ),

    "A2C": (
        "models/a2c.zip",
        "models/a2c_vec.pkl",
        A2C,
    ),

    "DDPG": (
        "models/ddpg.zip",
        "models/ddpg_vec.pkl",
        DDPG,
    ),
}

# ============================================================
# ENV CREATOR
# ============================================================

def make_env(
    data,
    ticker_order,
):

    def _init():

        return FEA_StockTradingEnv(
            data=data,

            ticker_order=ticker_order,

            initial_cash=1_000_000.0,

            hmax=HMAX,

            reward_scaling=REWARD_SCALING,

            risk_mode="turbulence",

            turbulence_threshold=
            TURBULENCE_THRESHOLD,

            cost_mode="paper",

            buy_cost_pct=0.001,

            sell_cost_pct=0.001,

            strict_accounting=True,
        )

    return _init

# ============================================================
# CALCULATE SHARPE
# ============================================================

def calculate_sharpe(
    portfolio_values,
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

    volatility = returns.std()

    if volatility == 0:
        return 0.0

    sharpe = (
        returns.mean()
        * np.sqrt(252)
    ) / volatility

    return float(sharpe)

# ============================================================
# RUN MODEL
# ============================================================

def run_model(
    model,
    vec_path,
    test_data,
    ticker_order,
):

    vec_env = DummyVecEnv(
        [
            make_env(
                test_data,
                ticker_order
            )
        ]
    )

    env = VecNormalize.load(
        vec_path,
        vec_env
    )

    env.training = False

    env.norm_reward = False

    real_env = env.envs[0]

    obs = env.reset()

    done = False

    portfolio_values = []

    portfolio_values.append(
        real_env._total_asset()
    )

    printed = False

    while not done:

        action, _ = model.predict(
            obs,
            deterministic=True,
        )

        (
            obs,
            reward,
            dones,
            infos,
        ) = env.step(action)

        if not printed:

            print("\nFIRST INFO RECORD")
            print("=" * 60)

            for k, v in infos[0].items():
                print(f"{k}: {v}")

            printed = True

        portfolio_values.append(
            infos[0]["total_asset"]
        )

        done = dones[0]


    return portfolio_values

# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("Loading data...")
    print("=" * 60)

    dow30_data, ticker_order = (
        load_real_indicator_csvs(
            INDICATOR_FILES
        )
    )

    test_data = (
        select_date_period(
            dow30_data,
            TEST_START,
            TEST_END
        )
    )

    print()
    print("=" * 60)
    print("2016 Q1 BENCHMARK")
    print("=" * 60)

    results = {}

    for (
        model_name,
        (
            model_path,
            vec_path,
            algo
        )
    ) in MODEL_PATHS.items():

        print()
        print(
            f"Running {model_name}..."
        )

        model = algo.load(
            model_path
        )

        values = run_model(
            model,
            vec_path,
            test_data,
            ticker_order
        )

        final_value = values[-1]

        cumulative_return = (
            final_value
            /
            values[0]
            - 1
        )

        sharpe = calculate_sharpe(
            values
        )

        results[model_name] = {
            "Final Value":
                final_value,

            "Return":
                cumulative_return,

            "Sharpe":
                sharpe,
        }

    print()
    print("=" * 60)
    print("RESULTS")
    print("=" * 60)

    for (
        model_name,
        result
    ) in results.items():

        print(
            f"{model_name:<6}"
            f" | Final: ${result['Final Value']:,.2f}"
            f" | Return: {result['Return']:.2%}"
            f" | Sharpe: {result['Sharpe']:.3f}"
        )

    print()
    print("=" * 60)
    print("BENCHMARK COMPLETE")
    print("=" * 60)
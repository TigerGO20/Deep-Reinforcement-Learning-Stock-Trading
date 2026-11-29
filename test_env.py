from gymnasium.utils.env_checker import check_env

from environment import FEA_StockTradingEnv
from data_loader import load_real_indicator_csvs
from config import INDICATOR_FILES

data, ticker_order = (
    load_real_indicator_csvs(
        INDICATOR_FILES
    )
)

env = FEA_StockTradingEnv(
    data=data,
    ticker_order=ticker_order,
)

check_env(env)

obs, info = env.reset()

action = env.action_space.sample()

obs, reward, terminated, truncated, info = (
    env.step(action)
)

print("PASS")
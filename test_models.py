from stable_baselines3 import (
    PPO,
    A2C,
    DDPG,
)

PPO.load("models/ppo.zip")
A2C.load("models/a2c.zip")
DDPG.load("models/ddpg.zip")

print("ALL MODELS LOADED")
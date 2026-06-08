import wandb

# 初始化 W&B API
api = wandb.Api()

# 获取项目的所有运行
runs = api.runs("mingxus-team/omnisafe")  # 替换为您的项目路径

# 筛选名称中包含 "CPPOADRC" 和 "RacecarGoal" 的运行
filtered_runs = [
    run for run in runs if "CPPOADRC" in run.name and "RacecarGoal" in run.name
]

# 打印筛选结果
for run in filtered_runs:
    print(f"Run ID: {run.id}, Name: {run.name}")

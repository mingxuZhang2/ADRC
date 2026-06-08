import os
import wandb
import yaml

# 初始化 W&B API
api = wandb.Api()

# 列出需要查看的运行 ID
run_ids = [
    "xx0i0aqb", "rre4byom", "l1yz5bic", "k008tj49", "jo8so9k7",
    "zwnkqgo8", "micu794u", "q2roegey", "b6jpzmnt", "3lwulg44"
]

# 替换为您的项目路径
project_path = "mingxus-team/omnisafe"

# 创建根文件夹
root_folder = "CPPOADRC_RaceCarGoal"
os.makedirs(root_folder, exist_ok=True)

for run_id in run_ids:
    run = api.run(f"{project_path}/{run_id}")
    config_file = None

    # 查找 config.yaml 文件并解析参数
    for file in run.files():
        if file.name == "config.yaml":
            config_file = file
            break

    if config_file:
        # 下载 config.yaml 文件
        config_file.download(replace=True)
        with open(config_file.name, "r") as f:
            config_data = yaml.safe_load(f)
        
        # 提取 adrc_kp 和 adrc_kd 参数
        lagrange_cfgs = config_data.get("lagrange_cfgs", {}).get("value", {})
        adrc_kp = lagrange_cfgs.get("adrc_kp", "Not Found")
        adrc_kd = lagrange_cfgs.get("adrc_kd", "Not Found")
    else:
        adrc_kp = "Not Found"
        adrc_kd = "Not Found"

    # 创建子文件夹
    if adrc_kp != "Not Found" and adrc_kd != "Not Found":
        subfolder_name = f"CPPOADRC_RaceCarGoal_adrc_kp{adrc_kp}_adrc_kd{adrc_kd}"
        subfolder_path = os.path.join(root_folder, subfolder_name)
        os.makedirs(subfolder_path, exist_ok=True)
        print(f"Created folder: {subfolder_path}")
        
        # 下载该运行的所有文件到子文件夹
        print(f"Downloading files for Run ID: {run_id}")
        for file in run.files():
            # 下载所有文件
            file.download(root=subfolder_path, replace=True)

            # 检查是否是 metrics 数据
            if "Metrics" in file.name:
                metrics_folder = os.path.join(subfolder_path, "metrics")
                os.makedirs(metrics_folder, exist_ok=True)
                file.download(root=metrics_folder, replace=True)
        
        print(f"Files saved to: {subfolder_path}")
    else:
        print(f"Skipping Run ID {run_id}: Parameters not found.")

# 清理临时文件
if config_file:
    os.remove(config_file.name)

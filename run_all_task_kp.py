import os
import subprocess

# 1. 算法列表（和原先一致）
algos = ["TRPOADRC","CPPOADRC"]

# 2. 环境列表（和原先一致）
env_ids = ["SafetyCarPush1-v0"]

# 3. 需要调整的 adrc_kp 取值
adrc_kp_values = [0.01, 0.05, 0.1, 0.5, 1.0]

base_command = (
    "omnisafe train --algo {algo} --env-id {env_id} --render --parallel 1 "
    "--total-steps 4000000 --device {device} "
    "--custom-cfgs logger_cfgs:use_wandb --custom-cfgs True "
    "--custom-cfgs algo_cfgs:steps_per_epoch --custom-cfgs 1000 "
    "--custom-cfgs lagrange_cfgs:adrc_kp --custom-cfgs {adrc_kp}"  # <-- 新增这一行
)

# 创建日志目录
log_dir = "log"
os.makedirs(log_dir, exist_ok=True)

# 生成任务列表
tasks = []
output_files = []

for algo in algos:
    for env_id in env_ids:
        for adrc_kp in adrc_kp_values:
            if not isinstance(adrc_kp, (float, int)):
                raise ValueError(f"Invalid adrc_kp value: {adrc_kp}")
            # 将命令中 {adrc_kp} 替换为对应值
            task = base_command.format(
                algo=algo, 
                env_id=env_id, 
                device="{device}", 
                adrc_kp=adrc_kp
            )
            output_file = f"{log_dir}/{algo}_{env_id}_adrc_kp_{adrc_kp}.out"
            tasks.append((task, output_file))

# 如果没有生成任何任务，直接退出
if len(tasks) == 0:
    print("Error: No tasks generated.")
    exit(1)

# 定义可用的 GPU 列表（排除 GPU1）
available_gpus = [2, 3, 4, 5]

# 循环调度任务
cnt = 0
for i, (task, output_file) in enumerate(tasks):
    # 使用可用 GPU 列表中的设备 ID
    device_id = available_gpus[cnt % len(available_gpus)]
    task_with_device = task.format(device=f'cuda:{device_id}')
    command = f"nohup {task_with_device} > {output_file} 2>&1 &"
    
    try:
        print(f"Running command: {command}")
        subprocess.run(command, shell=True, check=True)
        print(f"Task started: {task_with_device}")
    except subprocess.CalledProcessError as e:
        print(f"Error running command: {command}")
        print(f"Exception: {e}")
    cnt += 1

print("All tasks started.")
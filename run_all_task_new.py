import numpy as np
if not hasattr(np, 'float'):
    np.float = float
import os
import subprocess

# 定义算法列表（注意：需确保在 configs/on-policy/ 下存在对应的 YAML 配置文件）
algos = ["CPPOADRC", "CPPOPID", "TRPOADRC", "TRPOPID"]

# 定义环境列表
env_ids = ["ShadowHandOverSafeFinger"]

# 定义基本命令模板（train-config 命令，第一个参数是配置文件路径）
base_command = "omnisafe train-config configs/on-policy/{algo}.yaml --env-id {env_id} --device {device}"

# 创建日志目录（如果不存在）
log_dir = "log"
os.makedirs(log_dir, exist_ok=True)

# 根据算法和环境组合生成任务和对应的日志文件
tasks = []
output_files = []
for algo in algos:
    for env_id in env_ids:
        tasks.append(base_command.format(algo=algo, env_id=env_id, device="{device}"))
        output_files.append(f"{log_dir}/{algo}_{env_id}.out")

if len(tasks) != len(output_files):
    print("Error: The number of tasks does not match the number of output files.")
    exit(1)

# 循环执行任务（直接在命令行运行，不用 nohup）
cnt = 0
for i, task in enumerate(tasks):
    cnt += 1
    device_id = 3  # 指定使用 cuda:3
    # 替换 {device} 占位符
    task_with_device = task.format(device=f'cuda:{device_id}')
    output_file = output_files[i]
    command = f"{task_with_device} > {output_file} 2>&1"
    subprocess.run(command, shell=True)
    print(f"Running command: {command}")
    print(f"Started task: {task_with_device} with output: {output_file}")

print("All tasks started.")

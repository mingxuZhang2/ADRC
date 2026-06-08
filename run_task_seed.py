import os
import subprocess

# Define the list of algorithms and their corresponding config files
algos_configs = {
    "TRPOADRC": "omnisafe/omnisafe/configs/on-policy/TRPOADRC.yaml",
    "TRPOPID": "omnisafe/omnisafe/configs/on-policy/TRPOPID.yaml",
    "TD3PID": "omnisafe/omnisafe/configs/off-policy/TD3PID.yaml",
    "DDPGPID": "omnisafe/omnisafe/configs/off-policy/DDPGPID.yaml",
    "TD3ADRC": "omnisafe/omnisafe/configs/off-policy/TD3Lag.yaml",
    "DDPGADRC": "omnisafe/omnisafe/configs/off-policy/DDPGLag.yaml",
}

# Directly define the seed value
seed = 42  # 你可以在这里设置任何整数值

# Create a log directory if it doesn't exist
log_dir = "log"
os.makedirs(log_dir, exist_ok=True)

# Generate tasks based on combinations of algos and env_ids
tasks = []
output_files = []
env_ids = ["SafetyCarButton1-v0"]

for algo, config_path in algos_configs.items():
    for env_id in env_ids:
        base_command = (
            "omnisafe train --algo {algo} --env-id {env_id} --render --parallel 1 "
            "--custom-cfgs defaults:seed:{seed} "
            "--custom-cfgs train_cfgs:total_steps:4000000 "
            "--custom-cfgs logger_cfgs:use_wandb:True "
            "--custom-cfgs algo_cfgs:steps_per_epoch:1000 "
            "--device {device}"
        )
        tasks.append(base_command.format(algo=algo, env_id=env_id, seed=seed, device="{device}"))
        output_files.append(f"{log_dir}/{algo}_{env_id}_seed{seed}.out")

# Loop through the tasks and run them with nohup
cnt = 1
for i, task in enumerate(tasks):
    cnt += 1
    device_id = cnt % 8  # Cycle through GPU 0-7
    task_with_device = task.format(device=f'cuda:{device_id}')
    output_file = output_files[i]
    command = f"nohup {task_with_device} > {output_file} 2>&1 &"
    subprocess.run(command, shell=True)
    print(f"Running command: {command}")
    print(f"Started task: {task_with_device} with output: {output_file}")

print("All tasks started.")

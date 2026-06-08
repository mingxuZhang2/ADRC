import os
import subprocess

# Define the list of algorithms
algos = ["TRPOPID"]

# Define the list of environments
#env_ids = ["SafetyCarPush1-v0"]
env_ids = ["SafetyRacecarGoal1-v0"]
# Define the list of pid_kp values to test
pid_kp_values = [0.1, 0.01, 1.0, 0.001]

# Define the base command template
base_command = (
    "omnisafe train --algo {algo} --env-id {env_id} --render --parallel 1 "
    "--total-steps 4000000 --device {device} "
    "--custom-cfgs logger_cfgs:use_wandb --custom-cfgs True "
    "--custom-cfgs algo_cfgs:steps_per_epoch --custom-cfgs 1000 "
    "--custom-cfgs lagrange_cfgs:pid_kp --custom-cfgs {pid_kp}"
)

# Create a log directory if it doesn't exist
log_dir = "log"
os.makedirs(log_dir, exist_ok=True)

# Generate tasks
tasks = []

for algo in algos:
    for env_id in env_ids:
        for pid_kp in pid_kp_values:
            if not isinstance(pid_kp, (float, int)):
                raise ValueError(f"Invalid pid_kp value: {pid_kp}")
            task = base_command.format(algo=algo, env_id=env_id, device="{device}", pid_kp=pid_kp)
            output_file = f"{log_dir}/{algo}_{env_id}_pid_kp_{pid_kp}.out"
            tasks.append((task, output_file))

# Run tasks using nohup
cnt = 0
'''
for i, (task, output_file) in enumerate(tasks):
    device_id=3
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
'''
for i, (task, output_file) in enumerate(tasks):
    if cnt % 2 == 0:
        device_id = 2  # GPU cycling (cuda:2 to cuda:7)
    else :
        device_id = 3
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
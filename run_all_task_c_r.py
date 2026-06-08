import os
import subprocess

# Define the list of algorithms
algos = ["CPPOADRC"]

# Define the list of environments
env_ids = ["SafetyCarButton1-v0"]

# Define the list of c_r values
c_r_values = [0.05,0.1,0.15,0.2,0.25]

# Define the base command template
base_command = (
    "omnisafe train --algo {algo} --env-id {env_id} --render --parallel 1 "
    "--total-steps 4000000 --device {device} "
    "--custom-cfgs logger_cfgs:use_wandb --custom-cfgs True "
    "--custom-cfgs algo_cfgs:steps_per_epoch --custom-cfgs 1000 "
    "--custom-cfgs lagrange_cfgs:c_r --custom-cfgs {c_r}"
)

# Create a log directory if it doesn't exist
log_dir = "log"
os.makedirs(log_dir, exist_ok=True)

# Generate tasks based on combinations of algos, env_ids, and c_r values
tasks = []
output_files = []

for algo in algos:
    for env_id in env_ids:
        for c_r in c_r_values:
            if not isinstance(c_r, (float, int)):
                raise ValueError(f"Invalid c_r value: {c_r}")
            task = base_command.format(algo=algo, env_id=env_id, device="{device}", c_r=c_r)
            output_file = f"{log_dir}/{algo}_{env_id}_c_r_{c_r}.out"
            tasks.append((task, output_file))  # Store as tuple

# Ensure the number of tasks matches the number of output files
if len(tasks) == 0:
    print("Error: No tasks generated.")
    exit(1)

# Loop through the tasks and run them with nohup
cnt = 0
for i, (task, output_file) in enumerate(tasks):
    device_id = cnt % 6 + 2  # Cycle through GPU 0-7 (assuming 8 GPUs: 0-7)
    task_with_device = task.format(device=f'cuda:{device_id}')  # Replace {device} placeholder with actual device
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

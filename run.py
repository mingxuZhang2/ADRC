import os
import subprocess

# Define the list of algorithms and environments
algos = ["CPPOADRC"]
env_ids = ["SafetyRacecarPush1-v0"]

# Base command template
base_command = "omnisafe train --algo {algo} --env-id {env_id} --render --parallel 1 --total-steps 400000 --device {device} --custom-cfgs logger_cfgs:use_wandb --custom-cfgs True --custom-cfgs algo_cfgs:steps_per_epoch --custom-cfgs 1000"

# Log directory
log_dir = "log"
os.makedirs(log_dir, exist_ok=True)

# Generate tasks and output file paths
tasks = []
output_files = []

for algo in algos:
    for env_id in env_ids:
        tasks.append(base_command.format(algo=algo, env_id=env_id, device="{device}"))
        output_files.append(f"{log_dir}/{algo}_{env_id}.out")

# Ensure the number of tasks matches the number of output files
if len(tasks) != len(output_files):
    print("Error: The number of tasks does not match the number of output files.")
    exit(1)

# Loop through the tasks and run them with nohup
cnt = 0
for i, task in enumerate(tasks):
    cnt += 1
    device_id = cnt % 8 + 5  # Cycle through GPU 0-7
    task_with_device = task.format(device=f'cuda:{device_id}')
    output_file = output_files[i]
    
    # Open the output file with UTF-8 encoding
    with open(output_file, 'w', encoding='utf-8') as outfile:
        # Run the command with specified encoding
        subprocess.run(f"nohup {task_with_device}", shell=True, stdout=outfile, stderr=outfile)
    
    print(f"Running command: nohup {task_with_device} > {output_file}")
    print(f"Started task: {task_with_device} with output: {output_file}")

print("All tasks started.")

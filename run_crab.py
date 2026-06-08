import os
import subprocess

# Define the list of algorithms
algos = ["TRPOADRC", "TRPOPID", "TRPOLag", "TRPOESO"]  # Define the algorithms to test

# Define the list of environments (your custom CRABS environment)
env_ids = ["SafetyCarCircle1-v0"]  # Add your custom crab environment

# Define the base command template
base_command = (
    "omnisafe train --algo {algo} --env-id {env_id} --render --parallel 1 "
    "--total-steps 400000 --device {device} --custom-cfgs logger_cfgs:use_wandb --custom-cfgs True "
    "--custom-cfgs algo_cfgs:steps_per_epoch --custom-cfgs 1000 "
)

# Create a log directory if it doesn't exist
log_dir = "log"
os.makedirs(log_dir, exist_ok=True)

# Define common cost_limit and lagrangian_multiplier_init
common_cost_limit = 25.0
common_lagrangian_multiplier_init = 0.01

# Generate tasks based on combinations of algos and env_ids
tasks = []
output_files = []

# Adding custom parameters for ADRC, PID, and Lagrange algorithms
for algo in algos:
    custom_params = ""
    if algo == "TRPOADRC":
        # Custom parameters for ADRC, using lagrange_cfgs: prefix
        custom_params = (
            "--custom-cfgs lagrange_cfgs:adrc_kp --custom-cfgs 0.2 "
            "--custom-cfgs lagrange_cfgs:adrc_ki --custom-cfgs 0.02 "
            "--custom-cfgs lagrange_cfgs:adrc_kd --custom-cfgs 0.02 "
            "--custom-cfgs lagrange_cfgs:adrc_kc --custom-cfgs 0.02 "
            "--custom-cfgs lagrange_cfgs:alpha --custom-cfgs 0.7 "
            "--custom-cfgs lagrange_cfgs:delta --custom-cfgs 0.02 "
            "--custom-cfgs lagrange_cfgs:TD_cycle --custom-cfgs 30 "
            "--custom-cfgs lagrange_cfgs:adrc_d_delay --custom-cfgs 5 "
            "--custom-cfgs lagrange_cfgs:adrc_delta_p_ema_alpha --custom-cfgs 0.9 "
            "--custom-cfgs lagrange_cfgs:adrc_delta_d_ema_alpha --custom-cfgs 0.9 "
            "--custom-cfgs lagrange_cfgs:sum_norm --custom-cfgs True "
            "--custom-cfgs lagrange_cfgs:diff_norm --custom-cfgs True "
            "--custom-cfgs lagrange_cfgs:penalty_max --custom-cfgs 50.0 "
            "--custom-cfgs lagrange_cfgs:lagrangian_multiplier_init --custom-cfgs {:.2f} "
            "--custom-cfgs lagrange_cfgs:cost_limit --custom-cfgs {:.2f}".format(
                common_lagrangian_multiplier_init, common_cost_limit
            )
        )
    elif algo == "TRPOPID":
        # Custom parameters for PID, using correct prefixes for PID controller parameters
        custom_params = (
            "--custom-cfgs lagrange_cfgs:pid_kp --custom-cfgs 0.2 "
            "--custom-cfgs lagrange_cfgs:pid_ki --custom-cfgs 0.02 "
            "--custom-cfgs lagrange_cfgs:pid_kd --custom-cfgs 0.02 "
            "--custom-cfgs lagrange_cfgs:cost_limit --custom-cfgs {:.2f} ".format(common_cost_limit) +
            "--custom-cfgs lagrange_cfgs:lagrangian_multiplier_init --custom-cfgs {:.2f}".format(common_lagrangian_multiplier_init)
        )
    elif algo == "TRPOLag":
        # Custom parameters for Lagrange
        custom_params = (
            "--custom-cfgs lagrange_cfgs:lagrangian_multiplier_init --custom-cfgs {:.2f} ".format(common_lagrangian_multiplier_init) +
            "--custom-cfgs lagrange_cfgs:cost_limit --custom-cfgs {:.2f}".format(common_cost_limit)
        )
    
    for env_id in env_ids:
        task_command = base_command.format(algo=algo, env_id=env_id, device="{device}") + " " + custom_params
        tasks.append(task_command)
        output_files.append(f"{log_dir}/{algo}_{env_id}.out")

# Ensure the number of tasks matches the number of output files
if len(tasks) != len(output_files):
    print("Error: The number of tasks does not match the number of output files.")
    exit(1)

# Loop through the tasks and run them with nohup
cnt = 0
for i, task in enumerate(tasks):
    device_id = cnt % 8  # 根据实际GPU数量调整，如有4个GPU
    cnt = cnt + 1
    task_with_device = task.format(device=f'cuda:{device_id}')  # Replace {device} placeholder with actual device
    output_file = output_files[i]
    command = f"nohup {task_with_device} > {output_file} 2>&1 &"
    subprocess.run(command, shell=True)
    print(f"Running command: {command}")
    print(f"Started task: {task_with_device} with output: {output_file}")

print("All tasks started.")

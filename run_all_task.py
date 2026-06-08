import numpy as np
if not hasattr(np, 'float'):
    np.float = float
import os
import subprocess


# Define the list of algorithms
# "TD3ADRC", "DDPGADRC"
#algos = ["CPPOADRC_ESO","CPPOADRC","CPPOPID","PPOLag"]
# algos = ["TD3ADRC_ESO", "TD3ADRC", "TD3PID", "TD3Lag", "DDPGADRC_ESO", "DDPGADRC", "DDPGPID", "DDPGLag", "TRPOADRC", "TRPOPID", "TRPOLag", "TRPOADRC_ESO", "CPPOADRC", "CPPOPID", "CPPOADRC_ESO", "PPOLag"]
#algos = ["CPPOPID", "CPPOADRC", "TRPOPID", "TRPOADRC", "DDPGPID", "DDPGADRC", "TD3ADRC", "TD3PID"]
algos = ["RCPO", "IPO", "CUP", "PDO", "RCPOADRC"]
#algos = ["TRPOADRC_ESO"]  # Add more algorithms as needed
#algos = ["CPPOADRC","CPPOPID"]
# algos = ["CPPOPID", "CPPOADRC"]
#algos = ["CPPOPID","TD3PID","DDPGPID","TRPOPID"]
#algos = ["CPPOADRC_ESO"]
#algos = ["DDPGADRC","DDPGPID","DDPGLag"]
# algos = ["TD3ADRC", "DDPGADRC", "TD3PID", "TD3Lag", "DDPGPID","DDPGLag" ,"CPPOPID", "CPPOADRC", "PPOLag", "TRPOLag", "TRPOPID", "TRPOADRC"]
# algos = ["TD3PID", "TD3Lag", "DDPGPID","DDPGLag" ,"CPPOPID", "CPPOADRC", "PPOLag", "TRPOLag", "TRPOPID", "TRPOADRC"]  # Add more algorithms as needed

# Define the list of environments

# "SafetyAntPush1-v0", "SafetyAntButton1-v0", "SafetyCarPush1-v0", "SafetyCarButton1-v0"
# "SafetyPointGoal1-v0", "SafetyCarGoal1-v0", "SafetyPointCircle1-v0", "SafetyCarCircle1-v0"
# "SafetyPointButton1-v0", "SafetyCarPush1-v0", "SafetyCarButton1-v0"
# SafetyHopperVelocity-v1
env_ids = ["SafetySwimmerVelocity-v1", "SafetyHopperVelocity-v1", "SafetyHalfCheetahVelocity-v1"]  # Add more environments as needed
#env_ids = ["SafetyWalker2dVelocity-v1"]
#env_ids =["SafetyCarButton1-v0","SafetyCarPush1-v0"]

#env_ids=["SafetyAntPush1-v0", "SafetyAntButton1-v0", "SafetyAntGoal1-v0", "SafetyAntCircle1-v0"]
# Define the base command template
base_command = "omnisafe train --algo {algo} --env-id {env_id} --render --parallel 1 --total-steps 4000000 --device {device} --custom-cfgs logger_cfgs:use_wandb --custom-cfgs True --custom-cfgs algo_cfgs:steps_per_epoch --custom-cfgs 1000 --custom-cfgs lagrange_cfgs:cost_limit --custom-cfgs 25"




# Create a log directory if it doesn't exist
log_dir = "log"
os.makedirs(log_dir, exist_ok=True)

# Generate tasks based on combinations of algos and env_ids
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
cnt = 6
for i, task in enumerate(tasks):
    
    device_id = cnt % 8
    cnt += 1
    #device_id = cnt % 8   # Cycle through GPU 0-7
    task_with_device = task.format(device=f'cuda:{device_id}')  # Replace {device} placeholder with actual device
    output_file = output_files[i]
    command = f"nohup {task_with_device} > {output_file} 2>&1 &"
    subprocess.run(command, shell=True)
    print(f"Running command: {command}")
    print(f"Started task: {task_with_device} with output: {output_file}")

print("All tasks started.")
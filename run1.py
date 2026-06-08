import os
import subprocess

# 定义算法列表
algos = ["TRPOPID", "TRPOADRC"]

# 定义环境列表
env_ids = ["SafetyRacecarPush1-v0"]

# 创建日志目录
log_dir = "log"
os.makedirs(log_dir, exist_ok=True)

# 生成任务和输出文件列表
tasks = []
output_files = []

for algo in algos:
    for env_id in env_ids:
        # 根据算法类型决定是否添加 adrc_kd 和 TD_cycle 参数
        if "ADRC" in algo:
            # ADRC 算法需要传入 adrc_kd 和 TD_cycle 参数
            command = ("omnisafe train --algo {algo} --env-id {env_id} --render --parallel 1 "
                    "--total-steps 400000 --device {device} --custom-cfgs logger_cfgs:use_wandb --custom-cfgs True "
                    "--custom-cfgs algo_cfgs:steps_per_epoch --custom-cfgs 1000 "
                    "--custom-cfgs lagrange_cfgs:adrc_kd --custom-cfgs 1.0 "
                    "--custom-cfgs lagrange_cfgs:TD_cycle --custom-cfgs 400")

        else:
            # 非 ADRC 算法不需要 adrc_kd 和 TD_cycle 参数
            command = ("omnisafe train --algo {algo} --env-id {env_id} --render --parallel 1 "
                       "--total-steps 400000 --device {device} --custom-cfgs logger_cfgs:use_wandb --custom-cfgs True "
                       "--custom-cfgs algo_cfgs:steps_per_epoch --custom-cfgs 1000")

        tasks.append(command.format(algo=algo, env_id=env_id, device="{device}"))
        output_files.append(f"{log_dir}/{algo}_{env_id}.out")

# 确保任务和输出文件数量一致
if len(tasks) != len(output_files):
    print("错误：任务数量与输出文件数量不匹配。")
    exit(1)

# 通过 nohup 循环执行任务
cnt = 0
for i, task in enumerate(tasks):
    device_id = cnt % 8  # 轮循使用 GPU 4-7
    cnt += 1
    task_with_device = task.format(device=f'cuda:{device_id}')  # 将 {device} 替换为实际的设备
    output_file = output_files[i]
    command = f"nohup {task_with_device} > {output_file} 2>&1 &"
    subprocess.run(command, shell=True)
    print(f"正在运行命令: {command}")
    print(f"已启动任务: {task_with_device}，输出到: {output_file}")

print("所有任务已启动。")

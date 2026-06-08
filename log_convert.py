import os
import shutil
from datetime import datetime

# 输入和输出路径
base_path = "/home/data/mingxu/ADRC/train"
result_path = "./Results"

# 确认路径存在
if not os.path.exists(base_path):
    print(f"Base path does not exist: {base_path}")
    exit(1)

# 创建结果目录
if not os.path.exists(result_path):
    os.makedirs(result_path)

# 遍历目录，提取最新的 CSV 文件
seed_dict = {}  # 存储 seed 的最新文件路径
for env_algo in os.listdir(base_path):
    env_algo_path = os.path.join(base_path, env_algo)
    if os.path.isdir(env_algo_path):
        print(f"Processing environment and algorithm folder: {env_algo}")
        for seed_dir in os.listdir(env_algo_path):
            seed_path = os.path.join(env_algo_path, seed_dir)
            if os.path.isdir(seed_path):
                print(f"  Found seed folder: {seed_dir}")
                
                # 获取 progress.csv 或其他 CSV 文件
                csv_files = [f for f in os.listdir(seed_path) if f.endswith(".csv")]
                if "progress.csv" in csv_files:
                    chosen_file = "progress.csv"
                elif csv_files:
                    chosen_file = csv_files[0]  # 如果没有 progress.csv，选择第一个 CSV 文件
                else:
                    print(f"    Skipping: No CSV files found in {seed_path}")
                    continue
                
                chosen_file_path = os.path.join(seed_path, chosen_file)
                
                # 提取 seed 和时间戳
                parts = seed_dir.split('-')
                if len(parts) < 3:
                    print(f"    Skipping: invalid seed directory format {seed_dir}")
                    continue  # 忽略非标准 seed 文件夹
                seed_name = parts[1]
                timestamp = '-'.join(parts[2:])
                timestamp_dt = datetime.strptime(timestamp, "%Y-%m-%d-%H-%M-%S")
                
                print(f"    Seed: {seed_name}, Timestamp: {timestamp}, Path: {chosen_file_path}")
                
                # 记录最新文件
                key = (seed_name, env_algo)  # 组合 seed 和 env_algo 唯一标识
                if key not in seed_dict or seed_dict[key]['timestamp'] < timestamp_dt:
                    seed_dict[key] = {
                        'timestamp': timestamp_dt,
                        'csv_path': chosen_file_path
                    }
                    print(f"    -> Updated latest file for Seed: {seed_name}, Env_Algo: {env_algo}")

# 按 seed 和环境-算法组合整理到结果目录
for (seed, env_algo), info in seed_dict.items():
    csv_path = info['csv_path']
    
    # 提取环境名和算法名
    algo, env = env_algo.split('-{')[0], env_algo.split('-{')[1].rstrip('}')
    env = env.replace('1-v0', '').replace('Safety', '')  # 去掉 "1-v0" 和 "Safety"
    print(f"Finalizing file: Env: {env}, Algo: {algo}")
    
    # 输出目录和文件
    output_dir = os.path.join(result_path, f"seed-{seed}")
    output_file = os.path.join(output_dir, f"{env}_{algo}.csv")  # 环境名_算法名顺序
    print(f"  Output Directory: {output_dir}")
    print(f"  Output File: {output_file}")
    
    # 创建输出目录
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"  -> Created directory: {output_dir}")
    
    # 复制并重命名文件
    shutil.copy(csv_path, output_file)
    print(f"  -> Copied {csv_path} to {output_file}")

print("整理完成！结果保存在 Result 目录中。")
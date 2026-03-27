
import pandas as pd

def read_and_save_parquet(file_path, output_csv):
    try:
        df = pd.read_parquet(file_path)
        print(f"读取成功，大小: {df.shape}")
        df.to_csv(output_csv, index=False)
        print(f"已保存为 CSV 文件: {output_csv}")
    except Exception as e:
        print(f"读取或保存出错: {e}")

if __name__ == "__main__":
    parquet_file_path = "/media/ly/DATA1/nuplan/exp/exp/simulation/closed_loop_reactive_agents/pluto_planner/test14-hard-result-batch5-76.16/test14-hard-batch2_5/aggregator_metric/closed_loop_reactive_agents_weighted_average_metrics_2025.08.29.16.36.25.parquet"
    output_csv_path = "/media/ly/DATA1/nuplan/exp/exp/simulation/closed_loop_reactive_agents/pluto_planner/test14-hard-result-batch5-76.16/test14-hard-batch5.csv"

    read_and_save_parquet(parquet_file_path, output_csv_path)

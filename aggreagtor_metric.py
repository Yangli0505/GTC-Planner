import os
import glob
import pandas as pd
# ===================== 配置 =====================
# BASE_DIR = "/media/ly/DATA1/nuplan/exp/exp/simulation/closed_loop_nonreactive_agents/pluto_planner/test14-hard-resultCIL"
BASE_DIR = "/media/ly/DATA1/nuplan/exp/exp/simulation/closed_loop_reactive_agents/pluto_planner/test14-hardGNN12wan5wcil-64-12000-render"
FILE_PATTERN = os.path.join(BASE_DIR, "test14-hard-batch*/aggregator_metric/*.parquet")

# 14 个场景类型
SCENARIO_TYPES = [
    "behind_long_vehicle",
    "changing_lane",
    "following_lane_with_lead",
    "high_lateral_acceleration",
    "high_magnitude_speed",
    "low_magnitude_speed",
    "near_multiple_vehicles",
    "starting_left_turn",
    "starting_right_turn",
    "starting_straight_traffic_light_intersection_traversal",
    "stationary_in_traffic",
    "stopping_with_lead",
    "traversing_pickup_dropoff",
    "waiting_for_pedestrian_to_cross"
]

# 输出指标
METRIC_COLS = [
    "score",  # ⚡ 按场景数加权
    "no_ego_at_fault_collisions",
    "time_to_collision_within_bound",
    "drivable_area_compliance",
    "ego_is_comfortable",
    "ego_progress_along_expert_route",
    "speed_limit_compliance"
]
# ===================================================

# 获取所有 parquet 文件
all_files = glob.glob(FILE_PATTERN)
print(f"找到 {len(all_files)} 个 parquet 文件")

all_summaries = []

for f in all_files:
    df = pd.read_parquet(f)
    # 只保留 14 个场景类型
    summary_df = df[df["scenario_type"].isin(SCENARIO_TYPES)].copy()
    summary_df["source_file"] = f
    all_summaries.append(summary_df)

# 合并所有 batch 的 summary
merged_summary = pd.concat(all_summaries, ignore_index=True)

# 确保 num_scenarios 是数值
merged_summary["num_scenarios"] = pd.to_numeric(merged_summary["num_scenarios"], errors="coerce").fillna(0)

# ========== 对每个场景类型计算指标 ==========
weighted_results = []

for stype, group in merged_summary.groupby("scenario_type"):
    total_samples = group["num_scenarios"].sum()
    if total_samples == 0:
        continue
    row = {"scenario_type": stype, "total_scenarios": total_samples}

    # ⚡ score 按 num_scenarios 加权
    row["score"] = (group["score"] * group["num_scenarios"]).sum() / total_samples

    # ⚡ 其他指标直接累加后除以总样本数
    for col in METRIC_COLS[1:]:
        row[col] = group[col].sum() / total_samples

    weighted_results.append(row)

# 转换为 DataFrame
weighted_df = pd.DataFrame(weighted_results)

# ========== 计算全局 final_score ==========
total_scenarios = weighted_df["total_scenarios"].sum()
final_score_row = {"scenario_type": "final_score", "total_scenarios": total_scenarios}

# ⚡ score 按场景数加权
final_score_row["score"] = (weighted_df["score"] * weighted_df["total_scenarios"]).sum() / total_scenarios

# ⚡ 其他指标按累加逻辑
for col in METRIC_COLS[1:]:
    final_score_row[col] = (weighted_df[col] * weighted_df["total_scenarios"]).sum() / (total_scenarios*2)

# 添加 final_score 行
weighted_df = pd.concat([weighted_df, pd.DataFrame([final_score_row])], ignore_index=True)

# 保存结果
weighted_df.to_csv(os.path.join(BASE_DIR, "final_aggregated_metrics_corrected.csv"), index=False)
print("✅ 已保存 final_aggregated_metrics_corrected.csv (14类场景 + final_score)")

import yaml

# 原始配置
with open("config/scenario_filter/test14-hard.yaml", "r") as f:
    cfg = yaml.safe_load(f)

tokens = cfg["scenario_tokens"]
batch_size = 55   # 每批评估个，可以根据GPU情况调整

for i in range(0, len(tokens), batch_size):
    batch_cfg = cfg.copy()
    batch_cfg["scenario_tokens"] = tokens[i:i+batch_size]
    with open(f"test14-hard-batch{i//batch_size+1}.yaml", "w") as f:
        yaml.dump(batch_cfg, f)

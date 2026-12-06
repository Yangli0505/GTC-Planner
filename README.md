# GTC-Planner

<p align="center">
  <a href="https://github.com/wangdongzhuo/gtc-planner"><img src="https://img.shields.io/badge/Python-3.9-blue.svg" alt="Python 3.9"></a>
  <a href="https://github.com/wangdongzhuo/gtc-planner"><img src="https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=flat&logo=PyTorch&logoColor=white" alt="PyTorch"></a>
  <a href="https://github.com/wangdongzhuo/gtc-planner"><img src="https://img.shields.io/badge/nuPlan-Dataset-green.svg" alt="nuPlan"></a>
</p>

<p align="center">
  <strong>Geometry- and Type-Aware Interaction Modeling with Curvature-Aware Decoding for End-to-End Autonomous Planning</strong>
</p>

<p align="center">
  <a href="https://scholar.google.cz/citations?user=UOwKHNwAAAAJ&hl=zh-CN">Dongzhuo Wang</a> &nbsp;|&nbsp;
  <a href="https://scholar.google.cz/citations?user=jsO5m0UAAAAJ&hl=zh-CN">Yang Li</a>
</p>

<p align="center">
  <a href="#-overview">Overview</a> •
  <a href="#-key-features">Key Features</a> •
  <a href="#-installation">Installation</a> •
  <a href="#-dataset-preparation">Dataset</a> •
  <a href="#-training">Training</a> •
  <a href="#-evaluation">Evaluation</a> •
  <a href="#-results">Results</a> •
  <a href="#-citation">Citation</a>
</p>

---

## 📋 Overview

Motion planning in dense urban environments requires reasoning over heterogeneous traffic participants and complex road geometries. However, most learning-based planners lack explicit inductive biases for modeling spatial locality and asymmetric agent interactions. Consequently, distance attenuation, agent semantic heterogeneity, and geometry-aware reasoning are learned implicitly from data, which degrades sample efficiency and limits robustness in highly curved, safety-critical scenarios.

To address these limitations, we propose **GTC-Planner**, a unified learning-based motion planning framework that explicitly integrates geometry- and semantics-consistent interaction priors throughout the planning pipeline.

### 🎯 Key Features

- **🔄 Dual-Branch Attention Encoder**: Distance- and type-conditioned modulation with a zero-initialized residual graph branch, enabling spatially localized and role-specific interactions among dynamic agents while stabilizing training

- **📐 Curvature-Conditioned Multi-Modal Decoder**: Injects route-level geometric priors into trajectory queries, constraining trajectory hypotheses to curvature-consistent spaces

- **🏆 State-of-the-Art Performance**: Achieves the highest R-Score and NR-Score on nuPlan Test14-Hard benchmark in both reactive and non-reactive settings

### 🔍 Framework Overview

<p align="center">
  <img src="figure/Pipline.png" alt="GTC-Planner Pipeline" width="90%">
</p>

<p align="center">
  <img src="figure/compare1.png" alt="Comparison 1" width="45%">
  &nbsp;
  <img src="figure/compare2.png" alt="Comparison 2" width="45%">
</p>

<p align="center">
  <img src="figure/visualization1.png" alt="Visualization" width="90%">
</p>

<p align="center">
  <img src="figure/ablation.png" alt="Ablation Study" width="90%">
</p>

---

## 🚀 Installation

### Prerequisites

- Python 3.9
- CUDA 11.3+ (for GPU training)
- conda

### Setup Environment

```bash
# Create conda environment
conda create -n gtc python=3.9
conda activate gtc

# Install nuplan-devkit
git clone https://github.com/motional/nuplan-devkit.git && cd nuplan-devkit
pip install -e .
pip install -r ./requirements.txt

# Setup GTC-Planner
cd ..
git clone https://github.com/wangdongzhuo/gtc-planner.git && cd gtc-planner
sh ./script/setup_env.sh
```

---

## 📊 Dataset Preparation

### Setup nuPlan Dataset

Follow the [official documentation](https://nuplan-devkit.readthedocs.io/en/latest/dataset_setup.html) to set up the nuPlan dataset.

### Preprocess Features

Preprocess the dataset to accelerate training. First, run a small sanity check:

```bash
python run_training.py \
    py_func=cache +training=train_gtc \
    scenario_builder=nuplan_mini \
    cache.cache_path=/nuplan/exp/sanity_check \
    cache.cleanup_cache=true \
    scenario_filter=training_scenarios_tiny \
    worker=sequential
```

Then preprocess the full nuPlan training set:

```bash
export PYTHONPATH=$PYTHONPATH:$(pwd)

python run_training.py \
    py_func=cache +training=train_gtc \
    scenario_builder=nuplan \
    cache.cache_path=/nuplan/exp/cache_gtc_1M \
    cache.cleanup_cache=true \
    scenario_filter=training_scenarios_1M \
    worker.threads_per_node=40
```

> **Note:** Adjust `cache.cache_path` according to your storage setup. You may need substantial disk space for the cached features.

### Preprocessed Dataset

Our 100K-Split Scenarios Dataset is available on [Hugging Face](https://huggingface.co/datasets/AlniyatRui/CAFE-AD-100K-Split/tree/main) for faster experimentation.

---

## 🎓 Training

### Quick Sanity Check

Before full training, verify your setup:

```bash
CUDA_VISIBLE_DEVICES=0 python run_training.py \
  py_func=train +training=train_gtc \
  worker=single_machine_thread_pool worker.max_workers=4 \
  scenario_builder=nuplan cache.cache_path=/nuplan/exp/sanity_check cache.use_cache_without_dataset=true \
  data_loader.params.batch_size=4 data_loader.params.num_workers=1
```

### Full Training

Train on the complete dataset with multiple GPUs:

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 python run_training.py \
  py_func=train +training=train_gtc \
  worker=single_machine_thread_pool worker.max_workers=32 \
  scenario_builder=nuplan cache.cache_path=/nuplan/exp/cache_gtc_1M cache.use_cache_without_dataset=true \
  data_loader.params.batch_size=32 data_loader.params.num_workers=16 \
  lr=1e-3 epochs=25 warmup_epochs=3 weight_decay=0.0001 \
  wandb.mode=online wandb.project=nuplan wandb.name=gtc_planner
```

**Configuration Notes:**
- Remove `wandb.*` parameters if you prefer TensorBoard logging
- Adjust `worker.max_workers` and `data_loader.params.num_workers` based on your hardware
- Modify `cache.cache_path` to point to your preprocessed features

---

## 📈 Evaluation

### Simulation

Run simulation for a random scenario in the nuPlan-mini split:

```bash
sh ./script/run_gtc_planner.sh \
  gtc_planner \
  nuplan_mini \
  mini_demo_scenario \
  gtc_planner_1M.ckpt \
  /path/to/save/simulation_results
```

The rendered simulation video will be saved to the specified output directory.

### Checkpoints

Download pre-trained checkpoints and place them in the `gtc-planner/checkpoints` folder:

| Model | Training Data | Download |
|-------|---------------|----------|
| GTC-Planner-1M | nuPlan 1M scenarios | [OneDrive](https://hkustconnect-my.sharepoint.com/:u:/g/personal/jchengai_connect_ust_hk/EaFpLwwHFYVKsPVLH2nW5nEBNbPS7gqqu_Rv2V1dzODO-Q?e=LAZQcI) |

---

## 🏆 Results

Extensive closed-loop evaluations on the **nuPlan Test14-Hard benchmark** demonstrate that GTC-Planner consistently outperforms state-of-the-art learning-based planners:

| Metric | Improvement                                |
|--------|--------------------------------------------|
| **R-Score** | Highest on Test14-Hard (reactive)79.80     |
| **NR-Score** | Highest on Test14-Hard (non-reactive)77.37 |
| Interaction Modeling | +2.31 points over base model               |
| Geometric & Semantic Priors | +0.19 points over base model               |

---

## 📁 Project Structure

```
gtc-planner/
├── checkpoints/          # Model checkpoints
├── figure/              # Visualization figures
├── script/              # Utility scripts
├── training/            # Training configurations
├── gtc/                 # Source code
│   ├── models/          # Model architectures
│   ├── encoders/        # Attention encoders
│   ├── decoders/        # Trajectory decoders
│   └── utils/           # Utility functions
├── run_training.py      # Training entry point
└── README.md
```

---

## 🤝 Acknowledgments

This project is built upon the [nuPlan devkit](https://github.com/motional/nuplan-devkit). We thank the nuPlan team for providing the comprehensive autonomous driving planning benchmark and toolkit.

---

## 📄 Citation

If you find this repository useful for your research, please consider giving us a star ⭐ and citing our paper:

@ARTICLE{11796571,
  author={Wang, Dongzhuo and Li, Yang and Wang, Yuanfan and Bian, Yougang and Li, Guofa and Wang, Jianqiang},
  journal={IEEE Transactions on Intelligent Transportation Systems}, 
  title={GTC-Planner: Geometry- and Type-Aware Interaction Modeling With Curvature-Aware Decoding for End-to-End Autonomous Planning}, 
  year={2026},
  volume={},
  number={},
  pages={1-17},
  keywords={Modeling;Trajectory;Planning;Vehicles;Geometry;Pluto;Decoding;Learning (artificial intelligence);Roads;Distance measurement;End-to-end motion planning;interaction modeling;geometric priors;curvature-aware trajectory decoding},
  doi={10.1109/TITS.2026.3743356}}


---

## 📧 Contact

For questions or suggestions, please feel free to:

- Open an [issue](https://github.com/wangdongzhuo/gtc-planner/issues) on GitHub
- Contact the authors directly via email

---

<p align="center">
  <img src="https://img.shields.io/github/stars/wangdongzhuo/gtc-planner?style=social" alt="GitHub stars">
</p>

# Colonel Blotto MARL Training Guide

這份指南將幫助您選擇和使用最適合的 MAPPO 訓練方法。

## 🚀 快速開始

### 方法 1: Ray RLlib (推薦)

**最適合**: 大規模訓練、分散式計算、專業研究

```bash
# 安裝依賴
pip install ray[rllib] tensorboard

# 基本訓練
python src/train_rllib_mappo.py --shared-policy --training-iterations 1000

# 高級訓練 (多核心 + GPU)
python src/train_rllib_mappo.py \
  --shared-policy \
  --num-workers 8 \
  --training-iterations 5000 \
  --use-gpu \
  --train-batch-size 8000
```

### 方法 2: 簡單 PyTorch 實現

**最適合**: 學習理解、快速原型、教學

```bash
# 基本訓練
python src/train_mappo.py --method simple --iterations 200

# 查看訓練過程
python src/train_mappo.py --method simple --iterations 100
```

### 方法 3: Stable-Baselines3 + PettingZoo

**最適合**: 熟悉 SB3 的用戶、中等規模訓練

```bash
# 安裝依賴
pip install stable-baselines3 pettingzoo supersuit

# 查看整合範例
python src/train_mappo.py --method sb3
```

## 📊 訓練配置建議

### 初學者配置
```bash
python src/train_rllib_mappo.py \
  --num-fields 3 \
  --num-total-units 20 \
  --num-rounds 5 \
  --shared-policy \
  --training-iterations 500 \
  --num-workers 2
```

### 標準配置
```bash
python src/train_rllib_mappo.py \
  --num-fields 3 \
  --num-total-units 20 \
  --num-rounds 10 \
  --shared-policy \
  --training-iterations 2000 \
  --num-workers 4 \
  --train-batch-size 4000
```

### 高性能配置
```bash
python src/train_rllib_mappo.py \
  --num-fields 5 \
  --num-total-units 50 \
  --num-rounds 20 \
  --training-iterations 10000 \
  --num-workers 8 \
  --use-gpu \
  --train-batch-size 8000 \
  --sgd-minibatch-size 256
```

## 🎯 超參數調整指南

### 核心 MAPPO 參數

| 參數 | 預設值 | 建議範圍 | 說明 |
|------|--------|----------|------|
| `--lr` | 3e-4 | 1e-5 ~ 1e-3 | 學習率，太高不穩定，太低收斂慢 |
| `--gamma` | 0.99 | 0.95 ~ 0.999 | 折扣因子，長期遊戲用高值 |
| `--clip-param` | 0.2 | 0.1 ~ 0.3 | PPO 裁剪參數，控制更新幅度 |
| `--entropy-coeff` | 0.01 | 0.001 ~ 0.1 | 探索係數，太低易過擬合 |

### 訓練效率參數

| 參數 | 預設值 | 建議範圍 | 說明 |
|------|--------|----------|------|
| `--num-workers` | 4 | 2 ~ 16 | 並行工作者數量，根據 CPU 核心數調整 |
| `--train-batch-size` | 4000 | 2000 ~ 16000 | 訓練批次大小，GPU 記憶體允許下越大越好 |
| `--num-sgd-iter` | 10 | 5 ~ 20 | 每批次的更新次數 |

## 📈 監控訓練進度

### 使用 TensorBoard
```bash
# 啟動 TensorBoard
tensorboard --logdir ./checkpoints

# 在瀏覽器中查看 http://localhost:6006
```

### 關鍵指標
- **episode_reward_mean**: 平均回合獎勵，應該逐漸增加
- **episode_len_mean**: 平均回合長度，應該穩定
- **policy_loss**: 策略損失，應該逐漸下降
- **vf_loss**: 價值函數損失，應該逐漸下降

### 訓練成功的標誌
1. **收斂**: 獎勵曲線趨於穩定
2. **對稱**: 兩個玩家的勝率接近 50%（如果使用共享策略）
3. **策略多樣性**: 智能體使用不同的單位分配策略

## 🔧 常見問題解決

### 訓練不收斂
```bash
# 降低學習率
--lr 1e-4

# 增加探索
--entropy-coeff 0.05

# 使用更大的批次
--train-batch-size 8000
```

### 訓練太慢
```bash
# 增加並行工作者
--num-workers 8

# 使用 GPU
--use-gpu

# 減少 SGD 迭代次數
--num-sgd-iter 5
```

### 記憶體不足
```bash
# 減少批次大小
--train-batch-size 2000
--sgd-minibatch-size 64

# 減少工作者數量
--num-workers 2
```

## 🎮 評估和測試

### 評估訓練好的模型
```python
# 載入檢查點並評估
python src/evaluate_mappo.py --checkpoint ./checkpoints/checkpoint_001000

# 對戰不同策略
python src/evaluate_mappo.py --checkpoint ./checkpoints/checkpoint_001000 --opponent random
```

### 可視化策略
```python
# 查看智能體的分配模式
python src/visualize_strategies.py --checkpoint ./checkpoints/checkpoint_001000
```

## 📚 進階技巧

### 1. 課程學習 (Curriculum Learning)
```python
# 從簡單環境開始
--num-fields 2 --num-rounds 3

# 逐漸增加複雜度
--num-fields 5 --num-rounds 20
```

### 2. 自對戰演化
```python
# 定期更新對手模型
# 實現聯盟訓練 (League Training)
```

### 3. 多目標優化
```python
# 平衡勝率和策略多樣性
# 添加額外的獎勵信號
```

## 🔬 實驗建議

### 基礎實驗
1. **單一策略 vs 共享策略**: 比較個別策略和共享策略的效果
2. **不同場地數量**: 測試 2-10 個場地的策略差異
3. **單位數量影響**: 比較 10, 20, 50 單位的策略複雜度

### 進階實驗
1. **對抗訓練**: 一個智能體對抗固定策略
2. **遷移學習**: 在不同環境配置間遷移策略
3. **多智能體進化**: 實現種群演化算法

## 📝 訓練日誌範例

```
Iteration 100:
  Episode reward mean: -0.234
  Episode length mean: 8.5
  Training time: 12.3s
  player_0 win rate: 0.45
  player_1 win rate: 0.55

Iteration 500:
  Episode reward mean: 0.123
  Episode length mean: 9.2
  Training time: 11.8s
  player_0 win rate: 0.48
  player_1 win rate: 0.52

New best model saved: ./checkpoints/checkpoint_000500 (reward: 0.123)
```

成功的訓練應該顯示：
- 獎勵逐漸提升並穩定
- 勝率趨於平衡（約 50%-50%）
- 策略變得更加複雜和適應性強

開始您的 MAPPO 訓練之旅吧！🚀

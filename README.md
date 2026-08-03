# Beyond the Mean: Multi-Moment Policy Optimization for LLM Reasoning
This repository contains the official implementation of **Multi-Moment Policy Optimization (MMPO)**, a moment-based policy optimization framework for improving the reasoning capabilities of large language models. MMPO treats the failure probability across problems as a **random variable** and jointly minimizes multiple moments of its distribution, moving beyond conventional objectives that optimize only the expected reward or a single higher-order moment. This objective admits a practical interpretation as minimizing the expected truncated time to obtain the first successful response, and encourages more balanced improvements across problems while placing controlled emphasis on harder instances. We further introduce a **generalized moment-transformation framework** that provides a unified view of MMPO, REINFORCE-style methods, Pass@K training, and MaxRL.

## ✨ Overview
<table>
  <tr>
    <td width="50%" align="center" valign="middle">
      <img src="./figs/overview.png" width="90%" alt="MMPO Overview">
    </td>
    <td width="50%" align="center" valign="middle">
      <img src="./figs/comparison.png" width="95%" alt="Moment-based Objective Comparison">
    </td>
  </tr>
</table>

## 🌟 Highlights

- **Multi-moment view of policy optimization**  
  MMPO treats the failure probability across problems as a random variable and jointly optimizes multiple moments of its distribution, moving beyond objectives that characterize only the mean or a single higher-order moment.

- **Unified moment-based perspective**  
  The proposed moment-transformation framework provides a unified view of REINFORCE-style methods, Pass@K training, MaxRL, and MMPO, revealing how different objectives correspond to different moment profiles of the failure-probability distribution.

## 🧩 Main Results
<p align="center">
  <img src="./figs/main_results.png" width="95%" alt="results">
</p>

## 🚀 Installation
Our codebase is built upon [verl](https://github.com/volcengine/verl), and the installation process follows that of verl. For more accurate answer verification, we use [Math-Verify](https://github.com/huggingface/Math-Verify) as the verifier. Therefore, it needs to be installed additionally:
```bash
conda actiavte mmpo

pip install math-verify
```
> **Note:** Within the `verl/` directory, we only modify `verl/utils/reward_score/__init__.py`, specifically the `default_compute_score` function, to enable answer verification with Math-Verify. All other `verl` components remain unchanged.

## 🚀 Training
The training and validation datasets are already included in the `data/` directory (approximately 22 MB), so no additional download is required. After filling in the required configurations in the training script, launch training with:
```bash
conda activate mmpo

bash recipe/mmpo/run_qwen3_4b_fsdp.sh
```
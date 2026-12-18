<h1 align="center">
  <a name="tacforcing-streaming-action-generation-with-execution-time-tactile-feedback"></a>
  <img src="docs/wordmark.svg" alt="TacForcing" title="TacForcing: Streaming Action Generation with Execution-Time Tactile Feedback" width="760"><br>
  <sub>Streaming Action Generation with Execution-Time Tactile&nbsp;Feedback</sub>
</h1>

<p align="center">
  <strong>Jianbo&nbsp;Zhou</strong><sup>1,2,3</sup>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<strong>Boyuan&nbsp;Zhao</strong><sup>4</sup> &emsp;
  <strong>Yuzheng&nbsp;Zhang</strong><sup>5</sup>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<strong>Yiyang&nbsp;Chen</strong><sup>1,2</sup> &emsp;
  <strong>Wenxin&nbsp;Chen</strong><sup>1</sup>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<strong>Qiuyue&nbsp;Li</strong><sup>6</sup> &emsp;
  <strong>Xiangyang&nbsp;Gu</strong><sup>7</sup>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<strong>Yuhan&nbsp;Cao</strong><sup>8</sup> &emsp;
  <strong>Xiao&nbsp;Xia</strong><sup>1</sup>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<strong>Yi&nbsp;Yang</strong><sup>1,2,10</sup> &emsp;
  <strong>Yanzhe&nbsp;Hu</strong><sup>1,9</sup>&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;<strong>Zhijie&nbsp;Deng</strong><sup>1,‡</sup><br>
  <sub><sup>1</sup>&#8239;School&nbsp;of&nbsp;Computer&nbsp;Science,&nbsp;SJTU &thinsp; <sup>2</sup>&#8239;Sharpa &thinsp; <sup>3</sup>&#8239;SCUT &thinsp; <sup>4</sup>&#8239;ECUST &thinsp; <sup>5</sup>&#8239;ECNU &thinsp; <sup>6</sup>&#8239;PolyU &thinsp; <sup>7</sup>&#8239;CCUT &thinsp; <sup>8</sup>&#8239;UESTC &thinsp; <sup>9</sup>&#8239;HUST &thinsp; <sup>10</sup>&#8239;SII</sub><br>
  <sub><sup>‡</sup> Corresponding author &nbsp;·&nbsp; <a href="mailto:zhijied@sjtu.edu.cn">zhijied@sjtu.edu.cn</a></sub>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2608.25798"><img src="docs/buttons/arxiv.svg" alt="arXiv" width="134" height="46"></a>
  <a href="#-model-downloads"><img src="docs/buttons/model.svg" alt="Model" width="134" height="46"></a>
  <a href="tacforcing/"><img src="docs/buttons/code.svg" alt="Code" width="134" height="46"></a>
  <a href="https://88runaway.github.io/tacforcing/"><img src="docs/buttons/page.svg" alt="Page" width="134" height="46"></a>
</p>

<p align="center">
  <img src="docs/overview.png" width="80%" alt="TacForcing updates tactile feedback during execution. The overview shows the action stream, real-world tasks and UniVTAC results.">
</p>

## 📑 Table of Contents

- **[Introduction](#-introduction)**
- **[Model Downloads](#-model-downloads)**
- **[Installation](#-installation)**<br>
  [Simulation](#simulation-environment) · [Training and Inference](#training-and-inference-environment)
- **[Evaluation on UniVTAC](#-evaluation-on-univtac)**<br>
  [Checkpoint](#checkpoint-preparation) · [Activation](#environment-activation) · [Run a Task](#single-task-evaluation)
- **[Training](#-training)**<br>
  [Dataset](#dataset-preparation) · [Policy Training](#policy-training)
- **[Acknowledgements](#-acknowledgements)**

## 📖 Introduction

A robot’s grip can change before it finishes executing an action chunk. **TacForcing** lets a vision-language-action model adapt by reading the tactile sensors after each block of actions. The streaming action expert then resumes generation from the saved intermediate states of the unfinished blocks. **Execution-Aware Tactile Attention (EATA)** gives only the next block direct access to the latest tactile readings.

<p align="center">
  <img src="docs/architecture.png" width="80%" alt="The streaming action expert reuses vision and language features and receives new tactile feedback after each action block.">
</p>

## 🤗 Model Downloads

<table>
  <thead>
    <tr>
      <th align="left" width="300">Component</th>
      <th align="left" width="300">Used for</th>
      <th align="left" width="330">Download</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>TacForcing</strong></td>
      <td>Evaluation</td>
      <td><a href="https://huggingface.co/88runaway/TacForcing">Hugging Face</a> · <a href="https://www.modelscope.cn/models/JianboZhou/TacForcing">ModelScope</a></td>
    </tr>
    <tr>
      <td><strong>PaliGemma tokenizer</strong></td>
      <td>Training and evaluation</td>
      <td><a href="https://storage.googleapis.com/big_vision/paligemma_tokenizer.model">Google Cloud</a></td>
    </tr>
    <tr>
      <td><strong>π0.5 Base</strong></td>
      <td>Training</td>
      <td><a href="https://github.com/Physical-Intelligence/openpi#base-models">openpi</a></td>
    </tr>
    <tr>
      <td><strong>FTP-1 encoder</strong></td>
      <td>Training</td>
      <td><a href="https://huggingface.co/MJJJJ1064/ftp1_univtac_finetune">Hugging Face</a></td>
    </tr>
  </tbody>
</table>

Run the download commands from the repository root.

<details>
<summary><strong>Training and evaluation</strong> · PaliGemma tokenizer</summary>

```bash
mkdir -p ckpts
curl -fL https://storage.googleapis.com/big_vision/paligemma_tokenizer.model \
  -o ckpts/paligemma_tokenizer.model
```

</details>

<details>
<summary><strong>Evaluation</strong> · TacForcing checkpoints</summary>

Choose either mirror to download all six checkpoints (about 77 GB).

**Hugging Face**

```bash
huggingface-cli download 88runaway/TacForcing --local-dir ckpts/tacforcing
```

**ModelScope**

```bash
modelscope download JianboZhou/TacForcing --local-dir ckpts/tacforcing
```

For a single checkpoint, append `--include "<task>/*" "LICENSE*" "Notice" "licenses/*"` using a [UniVTAC task name](tacforcing/config.py).

</details>

<details>
<summary><strong>Training</strong> · π0.5 Base and FTP-1 encoder</summary>

Download π0.5 Base once with the [Google Cloud CLI](https://cloud.google.com/sdk/docs/install).

```bash
mkdir -p ckpts/pi05_base
gcloud storage cp --recursive gs://openpi-assets/checkpoints/pi05_base/params ckpts/pi05_base/
```

The [training instructions](#policy-training) cover FTP-1 encoder extraction.

</details>

> **[Checkpoint terms](licenses/MODEL_TERMS.txt)** · We fine-tune π0.5 Base for each UniVTAC task. The [Gemma Terms of Use](licenses/LICENSE_GEMMA.txt) and [use restrictions](https://gemma.ai/resources/prohibited-use/) apply to the PaliGemma-derived weights. See the [modification notice](licenses/Notice).

## 🔧 Installation

Use Linux with a CUDA 12–compatible NVIDIA driver. **Training** requires only the Python 3.11 environment. **Evaluation** uses both environments.

<table>
  <thead>
    <tr>
      <th align="left" width="300">Environment</th>
      <th align="left" width="300">Python</th>
      <th align="left" width="330">Used for</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><a href="#simulation-environment">Simulation</a></td>
      <td>3.10 · Conda</td>
      <td>UniVTAC and Isaac Sim</td>
    </tr>
    <tr>
      <td><a href="#training-and-inference-environment">Training and inference</a></td>
      <td>3.11 · venv</td>
      <td>Data preparation and the JAX policy</td>
    </tr>
  </tbody>
</table>

### Simulation Environment

Follow the [UniVTAC simulator installation guide](docs/simulation.md) to create the `UniVTAC` Conda environment and install Isaac Sim 4.5.0, Isaac Lab 2.1.1 and TacEx under `../tacforcing-sim`.

### Training and Inference Environment

Create the Python 3.11 environment from the repository root.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[train]'
```

## 📊 Evaluation on UniVTAC

### Checkpoint Preparation

Use `assets/norm_stats.json` and `params/` from the same checkpoint. The [download commands](#-model-downloads) place both under `ckpts/tacforcing/$TASK/`.

### Environment Activation

Open a fresh shell in the repository root. The evaluation script starts the policy worker automatically.

```bash
conda activate UniVTAC
source ../tacforcing-sim/isaacsim/setup_conda_env.sh
```

### Single-Task Evaluation

Evaluate `lift_can` or change `TASK` to match the downloaded checkpoint.

```bash
TASK=lift_can
python scripts/eval.py --task "$TASK" --gpu 0 \
  --univtac ../tacforcing-sim/UniVTAC --model-python .venv/bin/python \
  --checkpoint "ckpts/tacforcing/$TASK" \
  --output "results/$TASK"
```

Results are saved to `results/$TASK/results.json`.

## 🚀 Training

### Dataset Preparation

Download the Isaac Sim 4.5 split of the [UniVTAC dataset](https://huggingface.co/datasets/byml/UniVTAC). If you already have the numbered HDF5 episodes, skip the download and set `--source` to their directory.

```bash
source .venv/bin/activate
export TASK=lift_can

huggingface-cli download byml/UniVTAC --repo-type dataset \
  --include "isaac45/$TASK/hdf5/*.hdf5" --local-dir data/raw
python scripts/prepare_data.py --task "$TASK" \
  --source "data/raw/isaac45/$TASK/hdf5" --output "data/$TASK"
```

The converter writes a 60 Hz LeRobot v2.1 dataset. It pairs each frame’s visual observations, tactile images and robot state with the next action.

### Policy Training

Run this once per task to download the original FTP-1 weights and extract the tactile encoder.

```bash
python scripts/convert_tactile_encoder.py --task "$TASK"
```

The [default configuration](configs/train.yaml) trains a single-task policy on eight GPUs.

```bash
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
python scripts/train.py --task "$TASK" --config configs/train.yaml \
  --data data --output "runs/$TASK"
```

## 🙏 Acknowledgements

TacForcing builds on [openpi](https://github.com/Physical-Intelligence/openpi), [Diffusion Forcing](https://github.com/buoyancy99/diffusion-forcing), [FASTER](https://github.com/hku-sail/FASTER), [FTP-1](https://github.com/michaelyuancb/ftp1-policy) and [UniVTAC](https://github.com/univtac/UniVTAC). We thank the authors and contributors of all five projects for sharing their work.

The Gemma and SigLIP modules adapt code by the Big Vision Authors, copyright 2024. The code is licensed under [Apache 2.0](LICENSE). External datasets, simulator assets and pretrained weights retain their respective terms.

<p align="center"><a href="#-table-of-contents">Back to contents ↑</a></p>

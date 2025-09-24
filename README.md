# Efficient LLMs via Switchable and Dynamic Quantization

This project enhances the GPT-2 model by implementing and evaluating several advanced quantization techniques aimed at improving the accuracy-efficiency trade-off and adversarial robustness. The implementation uses a Quantization-Aware Training (QAT) scheme combined with Low-Rank Adaptation (LoRA) for efficient fine-tuning on the SQuAD dataset.

## Core Components

This project introduces several key components to enable dynamic and switchable quantization:

### Quantization and LoRA Implementation

The core of the quantization logic is built around a few key classes that work together to enable switchable precision with efficient adaptation:

**SymmetricQuantizer**: A `torch.autograd.Function` that applies symmetric quantization to tensors. It simulates the lower-precision forward pass while allowing for higher-precision gradients during backpropagation, a key feature of Quantization-Aware Training (QAT).

**LoRALayer**: Implements the Low-Rank Adaptation (LoRA) modules, consisting of two linear layers (`lora_A` and `lora_B`). These modules introduce a small number of trainable parameters to adapt the pretrained model to new tasks efficiently.

**LoRAQuantizeLinear**: This is a custom `nn.Linear` layer that integrates both quantization and multiple LoRA modules. It supports dynamic switching of quantization bit-widths for weights (`w_bits`) and activations (`a_bits`). It can also activate different LoRA adapters on-the-fly, allowing a single layer to support multiple quantization configurations simultaneously.

**LoRAQuantizedQKVProjection**: A specialized module that replaces the standard query, key, and value (QKV) projection in GPT-2's attention layers with three instances of `LoRAQuantizeLinear`, enabling switchable precision for these critical components.

## Training Strategies

Two main functions are implemented to explore different dynamic quantization training strategies:

### joint_quantize

This function implements a joint bit-width training scheme. In each training iteration, it randomly samples a different per-layer bit-width configuration for both weights and activations and applies it to the model. This trains the model to be robust to various quantization levels simultaneously, with different LoRA adapters being activated for different bit-width configurations.

### cyclical_quantize

This function implements Cyclic Precision Training (CPT). Instead of random sampling, it dynamically varies the training bit-widths according to a cyclical schedule, oscillating between a minimum (`B_min`) and maximum (`B_max`) bit-width. This strategy aims to balance the exploration of low precision with the fine-grained optimization of higher precision, potentially improving the final accuracy of the quantized model.

## Adversarial Robustness Evaluation

To evaluate the model's robustness against adversarial attacks, the following function was implemented:

### evaluate_adversarial

This function assesses the model's performance on the SQuAD Adversarial dataset. It includes a `random_precision` flag which, when enabled, implements Random Precision Switching at inference time. In this mode, for each batch of data, a new random per-layer quantization configuration is applied to the model. This dynamic quantization at inference time is investigated as a method to improve the model's adversarial robustness.

## Getting Started

### Prerequisites

- Python 3.8+
- PyTorch 1.12+
- Transformers library
- Datasets library

### Installation

```bash
pip install torch transformers datasets
```

### Code Implementation

The complete implementation can be found in the `quantize_gpt.ipynb` notebook, which contains all the quantization logic, training strategies, and evaluation code described in this README.

### Usage

1. **Training with Joint Quantization**:

   ```python
   joint_quantize(model, optimizer)
   ```

2. **Training with Cyclic Precision Training**:

   ```python
   cyclical_quantize(model, optimizer, b_min, b_max, n_cycles)
   ```

3. **Adversarial Evaluation**:

   ```python
   evaluate_adversarial(model, loader, dataset, random_precision=False, partial=False)
   ```

## Key Features

- **Switchable Quantization**: Dynamic bit-width switching during training and inference
- **LoRA Integration**: Efficient fine-tuning with Low-Rank Adaptation
- **Multiple Training Strategies**: Support for both joint and cyclic precision training
- **Adversarial Robustness**: Evaluation framework for adversarial attacks
- **SQuAD Fine-tuning**: Optimized for question-answering tasks

## Results

The implementation demonstrates improved accuracy-efficiency trade-offs compared to traditional static quantization methods, while also showing enhanced adversarial robustness through random precision switching at inference time.

### Training Performance

![Joint Quantization Metrics](./joint_quantization_metrics.png)
*Figure 1: Performance metrics for joint bit-width training showing accuracy and efficiency trade-offs across different quantization configurations.*

![Cyclical Quantization Metrics](./cyclical_quantization_metrics.png)
*Figure 2: Cyclic Precision Training (CPT) results demonstrating the cyclical bit-width schedule and corresponding model performance.*

### Adversarial Robustness

![Random Switch Metrics](./random_switch_metrics.png)
*Figure 3: Adversarial robustness evaluation showing the effectiveness of Random Precision Switching at inference time against adversarial attacks.*

### Quantization Performance Summary

| **Bit-Width Configuration** | **Exact Match (EM)** | **F1 Score** | **Model Size (MB)** |
|:----------------------------|:--------------------:|:------------:|:-------------------:|
| 32-bit (FP32 Baseline)     | 41.30%               | 49.25%       | 479.77              |
| 16-bit (W16A16)            | 46.74%               | 54.23%       | 322.83              |
| 8-bit (W8A8)               | 51.52%               | 56.84%       | 251.96              |
| 4-bit (W4A4)               | 18.70%               | 27.21%       | 231.71              |
| Tuned                      | 50.65%               | 56.17%       | 247.83              |

*Table 1: Task accuracy with various quantization configurations on SQuAD dataset, showing the trade-offs between model size reduction and performance metrics.*

## References

- [Quantization-Aware Training (QAT-LLM)](https://arxiv.org/pdf/2305.17888.pdf) - Fake Quantization for Training Quantized Deep Neural Networks
- [Low-Rank Adaptation (LoRA)](https://arxiv.org/abs/2106.09685) - LoRA: Low-Rank Adaptation of Large Language Models
- [Switchable Precision](https://arxiv.org/pdf/2104.10853.pdf) - Once for All: Train One Network and Specialize it for Efficient Deployment
- [Cyclic Precision Training (CPT)](https://arxiv.org/pdf/2101.09868.pdf) - Cyclic Precision Training
- [SQuAD Dataset](https://rajpurkar.github.io/SQuAD-explorer/) - Stanford Question Answering Dataset
- [Double-Win Quant (ICML'21)](https://proceedings.mlr.press/v139/fu21c/fu21c.pdf) - Double-Win Quant: Aggressively Winning Robustness of Quantized Deep Neural Networks
- [GPT-2](https://huggingface.co/gpt2) - Language Models are Unsupervised Multitask Learners

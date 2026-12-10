# CSC8614 - Language Models

## TP3 - Parameter-Efficient Fine-Tuning with LoRA

**Student:** Mohamed Rayen Jomaa

### Environment and reproducibility

I reused the Conda environment `csc8614` from TP2 since the required libraries were already installed.

I ran the notebook in VS Code using a Jupyter server on an Arcadia GPU node.

#### Software configuration

| Component | Version |
|---|---|
| OS | Linux 7.0.0-44-generic x86_64 |
| Python | 3.10.22 |
| PyTorch | 2.6.0+cu124 |
| Tiktoken | 0.12.0 |
| Tqdm | 4.70.1 |
| Pandas | 2.2.3 |
| Matplotlib | 3.10.8 |
| TensorFlow CPU | 2.20.0 |
| JupyterLab | 4.5.1 |
| IPyKernel | 7.3.0 |

#### Hardware configuration

| Component | Value |
|---|---|
| Cluster | Arcadia |
| Compute node | starfighter-slurm-node-07-1 |
| GPU | NVIDIA L4 |
| GPU memory | 23034 MiB |
| NVIDIA driver | 595.84 |
| CUDA version used by PyTorch | 12.4 |
| CPUs | 4 |
| Allocated RAM | 16 GB |

Some library versions differ from those in the provided requirements file. I kept the existing versions since all imports worked and `pip check` reported no broken requirements.

I also checked CUDA availability by performing a matrix multiplication on the GPU.

For reproducibility, I set the random seed before initializing the model:

```python
RANDOM_STATE = 123
torch.manual_seed(RANDOM_STATE)
```

This improves reproducibility, although some GPU operations may remain non-deterministic.

### Exercise 1 - LoRA layer

```python
class LoRALayer(nn.Module):
    def __init__(self, in_dim, out_dim, rank, alpha):
        super().__init__()
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        self.A = nn.Parameter(torch.empty(rank, in_dim))
        self.B = nn.Parameter(torch.zeros(out_dim, rank))

        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        nn.init.zeros_(self.B)

    def forward(self, x):
        result = self.scaling * (x @ self.A.T @ self.B.T)
        return result
```

I defined A with shape `(rank, in_dim)` and B with shape `(out_dim, rank)`.

A is initialized using Kaiming uniform initialization and B with zeros. Since B is initially zero, the LoRA contribution is also zero before training.

In the forward pass, A projects the input into a space of dimension `rank`, and B projects it back to the output dimension. The result is scaled by `alpha / rank`.

The number of trainable parameters introduced by LoRA is `rank * (in_dim + out_dim)`.

### Exercise 2 - LinearWithLoRA wrapper

```python
class LinearWithLoRA(nn.Module):
    def __init__(self, linear_layer, rank, alpha):
        super().__init__()
        self.linear = linear_layer

        self.lora = LoRALayer(
            in_dim=linear_layer.in_features,
            out_dim=linear_layer.out_features,
            rank=rank,
            alpha=alpha
        )

    def forward(self, x):
        return self.linear(x) + self.lora(x)
```

I kept the original linear layer and created a LoRA layer with the same input and output dimensions.

The forward pass adds the original output and the LoRA contribution.

The provided sanity check returned:

```text
Test Passed: Wrapper acts identically to original layer at initialization.
```

Since B is initialized to zero, adding LoRA does not change the original output at initialization. The original weights will be frozen in Exercise 4.

### Exercise 3 - Recursive model modification

```python
def replace_linear_with_lora(model, rank, alpha):
    for name, module in model.named_children():
        if isinstance(module, nn.Linear):
            if name == "out_head":
                continue

            new_layer = LinearWithLoRA(module, rank, alpha)
            setattr(model, name, new_layer)
        else:
            replace_linear_with_lora(module, rank, alpha)
```

I used `named_children()` to iterate through the model's submodules.

When a linear layer is found, I wrap it with `LinearWithLoRA` and replace it using `setattr()`. The `out_head` layer is skipped as requested.

For other modules, the function calls itself recursively to access nested layers.

This allows me to add LoRA to GPT-2 without modifying the original `GPTModel` implementation.

I noticed that running the replacement function twice on the same model adds LoRA layers again. To avoid this, I reinitialized GPT-2 and applied the function only once.

### Exercise 4 - Freezing and counting parameters

```python
def freeze_and_activate_lora(model):
    for param in model.parameters():
        param.requires_grad = False

    for module in model.modules():
        if isinstance(module, LinearWithLoRA):
            module.lora.A.requires_grad = True
            module.lora.B.requires_grad = True
```

I first froze all the model parameters. Then, I used `model.modules()` to find the `LinearWithLoRA` layers and unfreeze only their A and B matrices.

This allows the LoRA parameters to be updated during training while keeping the original model weights unchanged.

The provided `print_trainable_parameters()` function counts the total and trainable parameters using `numel()` and calculates their ratio as a percentage.

### Question 1 - Model structure before and after LoRA

Before applying LoRA, the Transformer block contains standard `nn.Linear` layers.

After applying `replace_linear_with_lora()`, these layers are replaced by `LinearWithLoRA` wrappers. Each wrapper contains the original linear layer and a `LoRALayer`.

I observed this change in the query, key, value, attention projection and feed-forward layers.

The normalization, dropout and activation layers remain unchanged. The final output head is also excluded from the replacement.

### Question 2 - Trainable parameters

I obtained the following results with a rank of 8 and an alpha of 16:

| Parameter | Value |
|---|---:|
| Total parameters | 164364288 |
| Trainable parameters | 1327104 |
| Frozen parameters | 163037184 |
| Trainable percentage | 0.81% |

Each Transformer block contains six linear layers. The four attention layers introduce `4 * 8 * (768 + 768)` LoRA parameters, while the two feed-forward layers introduce `2 * 8 * (768 + 3072)` parameters.

This gives 110592 trainable parameters per block and 1327104 across the 12 Transformer blocks, which matches the experimental result.

Only 0.81% of the model parameters are trainable. The original weights remain frozen, which reduces the number of parameters that need to be updated during fine-tuning.

The gradient verification returned 144 trainable tensors with gradients and 197 frozen tensors without gradients. This matches the expected 72 LoRA layers, with two trainable matrices per layer.

### Question 3 - Trainable parameters after adding the classification head

I used the balanced dataset provided by the notebook.

| Class | Training set | Test set |
|---|---:|---:|
| HAM | 597 | 150 |
| SPAM | 598 | 149 |
| Total | 1195 | 299 |

After replacing the original output head, I obtained:

```text
New Output Head: Linear(in_features=768, out_features=2, bias=True)
```

| Parameter | Before classification | After classification |
|---|---:|---:|
| Total parameters | 164364288 | 125768450 |
| Trainable parameters | 1327104 | 1328642 |
| Trainable percentage | 0.81% | 1.06% |

The new classification head contains `768 * 2 + 2 = 1538` trainable parameters.

These parameters are added to the 1327104 LoRA parameters, giving a total of 1328642 trainable parameters.

The total number of parameters decreases because the original vocabulary prediction head is replaced by a much smaller binary classification head.

Only 1.06% of the model parameters are trainable during classification fine-tuning.

### Question 4 - Training loss and accuracy

I trained the model for one epoch using the configuration provided in the notebook.

| Parameter | Value |
|---|---:|
| Learning rate | 0.0005 |
| Batch size | 8 |
| Number of epochs | 1 |
| LoRA rank | 8 |
| LoRA alpha | 16 |

I obtained the following results:

| Metric | Value |
|---|---:|
| Initial loss | 3.2171 |
| Average training loss | 0.2467 |
| Training accuracy | 92.03% |
| Training time | 29.05 s |

The loss decreases quickly during the first batches, reaching 0.0797 at batch 40 and 0.0020 at batch 70.

There are some fluctuations, particularly at batches 50 and 140, but the overall trend is decreasing.

An accuracy of 92.03% after only one epoch is reasonable for this binary classification task, especially since the dataset is balanced and only 1.06% of the model parameters are trainable.

The results suggest that the model is learning the classification task. However, the test set evaluation is needed to assess its generalization.

### Question 5 - Test set evaluation

| Metric | Accuracy |
|---|---:|
| Training accuracy | 92.03% |
| Test accuracy | 97.32% |

The model correctly classified 291 out of 299 test messages.

I obtained a higher accuracy on the test set than during training, with a difference of 5.29 percentage points.

This can be explained by the fact that training accuracy is computed while the model is still learning. During testing, the final trained model is used and dropout is disabled.

### Question 6 - Testing custom messages

I tested the fine-tuned model on two custom messages.

| Text | Expected label | Prediction | Confidence |
|---|---|---|---:|
| There is a big cash prize for you, call immediately. | SPAM | SPAM | 0.59 |
| Hey, are we still meeting for lunch tomorrow? | HAM | HAM | 0.99 |

Both messages were correctly classified.

However, I noticed that the model was less confident about the spam message, with a confidence score of 0.59 compared to 0.99 for the normal message.

This shows that a correct prediction does not necessarily mean that the model is highly confident.

Although both examples were correctly classified, two messages are not enough to assess the overall performance of the model.
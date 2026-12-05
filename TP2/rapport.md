# CSC8614 
## TP2 

**Student:** Mohamed Rayen Jomaa

### Question 1 – Environment and reproducibility

I worked on the TSP Arcadia cluster using Slurm. I reused the Conda environment from TP1 and installed only the missing libraries.

```bash
source ~/miniforge3/etc/profile.d/conda.sh
conda activate csc8614
python -m pip install tiktoken==0.12.0 matplotlib==3.10.8 \
    tensorflow-cpu==2.20.0 jupyterlab==4.5.1 ipykernel
```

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

I kept the existing versions of PyTorch, Pandas and Tqdm instead of the versions specified in `requirements.txt`. All imports worked and `pip check` reported no broken requirements.

I requested a GPU with the following command:

```bash
srun --partition=gpu \
     --account=csc_8614 \
     --qos=interactive \
     --gres=gpu:1 \
     --cpus-per-task=4 \
     --mem=16G \
     --time=02:00:00 \
     --job-name=tp2_CSC8614_jup \
     --pty bash
```

| Hardware | Value |
|---|---|
| Compute node | starfighter-slurm-node-02-1 |
| GPU | NVIDIA L4 |
| GPU memory | 22.04 GiB |
| NVIDIA driver | 595.84 |
| PyTorch CUDA version | 12.4 |
| CUDA available | True |

The notebook ran in VS Code through a Jupyter server on the GPU node. I used the corrected notebook released by the instructor on December 5, 2026.

The dataset was shuffled with `random_state=123`. No separate PyTorch seed was explicitly set in the training steps, so the exact training results may differ between runs.

The original GPT-2 124M checkpoint was downloaded and loaded successfully.

### Question 2 – Analysis of `settings`

`settings` is a Python dictionary with five keys:

| Key | Value | Meaning |
|---|---:|---|
| `n_vocab` | 50257 | Vocabulary size |
| `n_ctx` | 1024 | Maximum context length |
| `n_embd` | 768 | Embedding dimension |
| `n_head` | 12 | Number of attention heads |
| `n_layer` | 12 | Number of Transformer blocks |

These values describe the model architecture. The dimension of each attention head is 768 / 12 = 64.

### Question 3 – Analysis of `params`

`params` is also a dictionary, but it contains the actual pre-trained weights rather than the architecture settings.

| Key | Structure or shape | Meaning |
|---|---|---|
| `blocks` | List of 12 dictionaries | Transformer block parameters |
| `b` | (768,) | Final normalization bias |
| `g` | (768,) | Final normalization scale |
| `wpe` | (1024, 768) | Position embeddings |
| `wte` | (50257, 768) | Token embeddings |

Each block contains nested dictionaries for attention, normalization and the feed-forward network. In the first block, I observed the following weight shapes:

| Parameter | Shape |
|---|---|
| Attention input projection | (768, 2304) |
| Feed-forward expansion | (768, 3072) |
| Feed-forward output projection | (3072, 768) |

The attention projection combines queries, keys and values, which explains the dimension 2304 = 3 × 768. The feed-forward network expands the dimension by a factor of four before projecting it back to 768.

### Question 4 – Model configuration

The keys in `settings` do not directly match those expected by the `GPTModel` constructor. I mapped them as follows:

| Original key | GPTModel key | Value |
|---|---|---:|
| `n_vocab` | `vocab_size` | 50257 |
| `n_ctx` | `context_length` | 1024 |
| `n_embd` | `emb_dim` | 768 |
| `n_head` | `n_heads` | 12 |
| `n_layer` | `n_layers` | 12 |

I kept the two parameters provided in the notebook: `drop_rate=0.1` and `qkv_bias=True`. The first defines the dropout probability and the second enables bias terms in the query, key and value projections.

After creating the model and loading the weights, I obtained:

```text
GPT-2 Model Loaded and Configured successfully!
```

### Question 5.1 – Dataset shuffling

The dataset is shuffled before splitting it to avoid biases related to the original order of the messages. Using `random_state=123` makes the split reproducible.

| Dataset | Samples |
|---|---:|
| Full dataset | 5572 |
| Training set | 4457 |
| Test set | 1115 |

The split is approximately 80% for training and 20% for testing.

### Question 5.2 – Class distribution

| Class | Train count | Train percentage | Test count | Test percentage |
|---|---:|---:|---:|---:|
| HAM | 3860 | 86.61% | 965 | 86.55% |
| SPAM | 597 | 13.39% | 150 | 13.45% |

The dataset is clearly imbalanced. There are about 6.5 times more HAM messages than SPAM messages in the training set.

A model predicting HAM for every message would already reach 86.55% test accuracy, but its spam recall would be zero. This is why I also look at spam recall rather than relying only on global accuracy. The weighted loss used later helps account for this imbalance.

### Question 6 – Creating the DataLoaders

I used the GPT-2 tokenizer from Tiktoken and the `SpamDataset` class provided in the notebook.

| Parameter | Training | Test |
|---|---|---|
| Batch size | 16 | 16 |
| Shuffle | True | False |
| Sequence length | 120 | 120 |

I shuffled the training samples at each epoch. Shuffling is unnecessary for the test set because it is only used for evaluation.

```text
Input batch shape: torch.Size([16, 120])
Target batch shape: torch.Size([16])
```

Each full batch contains 16 sequences of 120 token IDs and one label per sequence. Shorter messages are padded and longer messages are truncated.

### Question 7 – Number of batches

The number of batches is the number of samples divided by 16, rounded up.

| Dataset | Samples | Batches | Last batch size |
|---|---:|---:|---:|
| Training | 4457 | 279 | 9 |
| Test | 1115 | 70 | 11 |

The values match the output of `len(train_loader)` and `len(test_loader)`. I kept the full dataset since training on the NVIDIA L4 was feasible.

### Question 8.1 – Number of output classes

There are two classes: HAM (0) and SPAM (1). Therefore, `num_classes` is set to 2.

### Question 8.2 – Replacing the output head

The original output head predicts the next token among 50257 possible tokens. For this task, we only need two output scores, one for each class.

```text
Original output head: Linear(in_features=768, out_features=50257, bias=False)
New output head: Linear(in_features=768, out_features=2, bias=True)
```

### Question 8.3 – Freezing the internal layers

Freezing the internal layers allows us to reuse the pre-trained weights without updating the entire model. This reduces the memory needed for parameter gradients and optimizer states.

Only the new classification head and `norm2` of the last Transformer block are trainable.

| Parameter | Count |
|---|---:|
| Total | 124441346 |
| Frozen | 124438272 |
| Trainable | 3074 |
| Trainable percentage | 0.00247% |

The classification head contains 768 × 2 + 2 = 1538 parameters. The `norm2` layer contains 768 scale parameters and 768 bias parameters, giving a total of 3074 trainable parameters.

### Question 9 – Training the model

| Parameter | Value |
|---|---|
| Optimizer | AdamW |
| Learning rate | 5e-5 |
| Weight decay | 0.1 |
| Epochs | 3 |
| Batch size | 16 |
| Loss | Weighted cross-entropy |

The weights used for the loss are:

```text
Using class weights: tensor([1.0000, 6.4657], device='cuda:0')
```

The SPAM weight is the ratio 3860 / 597, so errors on SPAM samples receive a higher weight.

#### Question 9.1 – Resetting gradients

I used `optimizer.zero_grad()` at the beginning of each batch to clear the gradients from the previous batch.

#### Question 9.2 – Computing the loss

I used weighted cross-entropy between the two predicted logits and the true labels. Following the corrected notebook, the logits are taken at the last non-padding token, rather than at the last position of the padded sequence.

#### Question 9.3 – Backpropagation

`loss.backward()` computes the gradients needed to update the trainable parameters.

#### Question 9.4 – Optimizer step

`optimizer.step()` updates the trainable parameters. There are 279 updates per epoch, giving 837 updates over the first three epochs.

#### Question 9.5 – Evaluating the model

At the end of each epoch, I evaluated the model on the training and test sets using global accuracy and spam recall. The results are presented in Question 10.

### Question 10 – Analysis of the training loss

| Epoch | First recorded loss | Last recorded loss |
|---|---:|---:|
| 1 | 2.5425 | 0.5080 |
| 2 | 0.5814 | 0.2981 |
| 3 | 0.2939 | 0.2002 |

The loss was printed every ten batches. It fluctuates, especially during the first epoch, but the overall trend is downward. This is expected because the batches contain different samples.

| Epoch | Train accuracy | Test accuracy | Train spam recall | Test spam recall |
|---:|---:|---:|---:|---:|
| 1 | 88.27% | 86.82% | 74.20% | 70.00% |
| 2 | 95.18% | 95.43% | 89.78% | 89.33% |
| 3 | 96.48% | 96.77% | 93.63% | 94.00% |

The largest improvement occurs between epochs 1 and 2. After three epochs, the test accuracy is 10.22 percentage points above the majority-class baseline. The model also detects 141 of the 150 spam messages in the test set.

Both the decreasing loss and the increasing accuracy show that the model is learning. The training and test results remain close, with no obvious sign of overfitting in these three epochs.

### Question 11 – Additional experiment (optional)

I continued training for two more epochs to see whether the model could still improve. I kept the same model, optimizer and hyperparameters, changing only the total number of epochs from three to five.

| Epoch | Train accuracy | Test accuracy | Train spam recall | Test spam recall |
|---:|---:|---:|---:|---:|
| 3 | 96.48% | 96.77% | 93.63% | 94.00% |
| 4 | 96.50% | 96.95% | 94.47% | 94.67% |
| 5 | 96.77% | 97.22% | 95.31% | 96.67% |

| Epoch | First recorded loss | Last recorded loss |
|---|---:|---:|
| 4 | 0.2976 | 0.1431 |
| 5 | 0.4951 | 0.1114 |

The loss remains generally low, although there are still occasional spikes. The test accuracy improves by 0.45 percentage points compared with epoch 3, while spam recall improves by 2.67 points. The model now detects 145 of the 150 spam messages.

The gain in accuracy is smaller than in the first three epochs. Training longer may therefore give diminishing returns. Ideally, a separate validation set should be used to choose the number of epochs, leaving the test set for final evaluation.

### Question 12 – Classification of custom text messages (optional)

I tested the model after five epochs on the following two messages:

| Message | Expected class | Prediction |
|---|---|---|
| Congratulations! You have won a free £1000 prize. Reply now to claim your reward. | SPAM | SPAM |
| Hi, are you available tomorrow to work on our university project? | NOT SPAM | NOT SPAM |

Both predictions match the expected classes. The first message is a typical prize scam, while the second is an ordinary conversation about a university project. These two examples are useful as a quick check, but they are not enough to assess generalization on their own.

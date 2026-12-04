# CSC8614
## TP1

## Exercise 1

### 1.a. Repository organization

The TP1 folder contains four Python scripts corresponding
to the different exercises in the lab:

- ex1_tokenizer.py : BPE tokenization.
- ex2_positions.py : positional embeddings and PCA.
- ex3_probs.py : probabilities and perplexity.
- ex4_generation.py : generation methods.
- requirements.txt : dependencies.
- img/ : screenshots.
- rapport.md : lab report.

### 1.b. Experimental environment

The experiments are conducted on the school's Arcadia
cluster using Slurm.


#### Software configuration

| Component | Version |
|---|---|
| OS | Linux x86_64 |
| Python | 3.10.22 |
| PyTorch | 2.6.0+cu124 |
| Transformers | 4.51.3 |
| Plotly | 6.0.1 |
| Scikit-learn | 1.6.1 |
| NumPy | 1.26.4 |
| Pandas | 2.2.3 |

#### Initial hardware configuration

| Parameter | Value |
|---|---|
| Cluster | Arcadia |
| Slurm partition | gpu |
| Account | csc_8614 |
| GPU | NVIDIA L4 |
| Available GPU memory | 22.04 GiB |
| NVIDIA driver | 595.84 |
| PyTorch CUDA | 12.4 |
| CUDA available | True |

#### Reproducibility

The reference seed is set to 42.
The sampling experiments will also use several
controlled random seeds.

## Exercise 2

### 2.a. Sentence tokenization

Sentence under study:

> Artificial intelligence is metamorphosing the world!

Execution result:

```text
Tokens: ['Art', 'ificial', 'Ġintelligence', 'Ġis', 'Ġmet', 'amorph', 'osing', 'Ġthe', 'Ġworld', '!']
Number of tokens: 10
Vocabulary size: 50257
```

The symbol Ġ represents a space preceding a text fragment
in the internal representation of the GPT-2 tokenizer.
It preserves whitespace information during tokenization
and allows the original text to be reconstructed during
decoding. It is not a standalone special token, unlike
an end-of-sequence token.

![GPT-2 tokenization output](img/tokenizer_2a.png)


### 2.b. Token IDs

The token IDs obtained after encoding are:

```text
[8001, 9542, 4430, 318, 1138, 37670, 2752, 262, 995, 0]
```

| Token | ID | Decoding | Comment |
|---|---:|---|---|
| Art | 8001 | 'Art' | Beginning of the word |
| ificial | 9542 | 'ificial' | Continuation of the word |
| Ġintelligence | 4430 | ' intelligence' | Leading space |
| Ġis | 318 | ' is' | Leading space |
| Ġmet | 1138 | ' met' | Beginning of the word with a leading space |
| amorph | 37670 | 'amorph' | Intermediate fragment |
| osing | 2752 | 'osing' | End of the word |
| Ġthe | 262 | ' the' | Article with a leading space |
| Ġworld | 995 | ' world' | Word with a leading space |
| ! | 0 | '!' | Punctuation |

A token is a unit of text produced by tokenization.
A token ID is the integer identifier associated with this
unit in the model's vocabulary. This identifier can be
used, in particular, to retrieve its embedding vector.

Decoding the complete sequence of token IDs reconstructs
the original sentence exactly.

```text
Reconstruction successful: True
```


### 2.c. Observations on BPE tokenization

- Frequent words such as intelligence, is, the, and world
  are represented by a single token in this sentence.

- The word Artificial is split into two fragments:
  Art and ificial.

- The word metamorphosing is split into three fragments:
  Ġmet, amorph, and osing. BPE can therefore represent
  complex words by reusing known subwords.

- The exclamation mark is treated as a standalone token
  with an ID of 0.

- Spaces are preserved through the Ġ prefix.
  They therefore contribute to the representation of text.

These observations illustrate the principle of BPE, which
relies on merging frequent fragments in the training corpus.
This approach provides a compromise between character-level
and word-level tokenization while limiting the vocabulary
size.


### 2.d. Tokenization of rare words

Sentence under study:

> GPT models use BPE tokenization to process unusual words like antidisestablishmentarianism.

Results:

```text
Tokens: ['G', 'PT', 'Ġmodels', 'Ġuse', 'ĠB', 'PE', 'Ġtoken',
'ization', 'Ġto', 'Ġprocess', 'Ġunusual', 'Ġwords', 'Ġlike',
'Ġant', 'idis', 'establishment', 'arian', 'ism', '.']

Number of tokens: 19

Sub-tokens: ['Ġant', 'idis', 'establishment', 'arian', 'ism']
Number of sub-tokens: 5
Reconstruction successful: True
```

| Sub-token | ID |
|---|---:|
| Ġant | 1885 |
| idis | 29207 |
| establishment | 44390 |
| arian | 3699 |
| ism | 1042 |

The word antidisestablishmentarianism is split into five
sub-tokens. BPE represents this rare word without requiring
it to appear as a whole in the vocabulary. It reuses fragments
learned during the construction of the tokenizer, such as
establishment and ism.

This approach limits the vocabulary size while retaining
the ability to represent rare or unknown words.
Decoding successfully reconstructs the original word.


## Exercise 3 

### 3.a. Extraction of positional embeddings

Execution results:

```text
Model: gpt2
Shape position embeddings: torch.Size([1024, 768])
n_embd: 768
n_positions: 1024
Vocabulary size: 50257
Number of layers: 12
Number of attention heads: 12
Position embedding parameters: 786432
Device: cpu
```

The positional embedding matrix has 1024 rows and
768 columns. Each row represents a position in the
sequence, and each column corresponds to a component
of the vector associated with that position.

These vectors are learned during model pre-training.
They are added to the token embeddings to incorporate
information about their positions.

The n_positions parameter specifies the maximum context
length of GPT-2, which is 1024 tokens. In standard
autoregressive generation, the prompt and newly generated
tokens must remain within this limit.

The matrix contains 1024 × 768 = 786432 learned parameters.

Extraction is performed on the CPU because this operation
does not require intensive computation.


### 3.b. Visualization of the first 50 positions

PCA is applied to the first 50 positional vectors
to reduce their dimensionality from 768 to 2.

Results:

| Metric | Value |
|---|---:|
| Original dimensions | (50, 768) |
| Dimensions after PCA | (50, 2) |
| Variance explained by PC1 | 51.2715 % |
| Variance explained by PC2 | 34.0806 % |
| Total explained variance | 85.3520 % |

![PCA of the first 50 positions](img/positions_50.png)

[Interactive visualization](positions_50.html)

Position 0 is clearly separated from the other points.
Positions 1 to 49 follow a curved and relatively continuous
trajectory. Consecutive positions are generally close
to one another in the projected space.
The final positions appear more closely spaced.

Position 0 may have a distinctive representation
associated with the beginning of the context.

PCA makes it possible to visualize vectors originally
composed of 768 values in two dimensions.
The first two components retain approximately
85.35% of the variance in the data under study.

### 3.c. Visualization of the first 200 positions

Results:

| Metric | Value |
|---|---:|
| Original dimensions | (200, 768) |
| Dimensions after PCA | (200, 2) |
| Variance explained by PC1 | 53.4850 % |
| Variance explained by PC2 | 29.0663 % |
| Total explained variance | 82.5513 % |

![PCA of the first 200 positions](img/positions_200.png)

[Interactive visualization](positions_200.html)

The 200 positions form a curved trajectory resembling
an open ellipse. The color progression follows the
order of the positions, highlighting a regular
organization of the embeddings.

Positions 0 and 1 exhibit distinctive behavior relative
to the main trajectory. Positions with higher indices
appear more closely spaced in the projection.

#### Comparison of the two visualizations

| Number of positions | PCA 1 | PCA 2 | Total variance |
|---|---:|---:|---:|
| 50 | 51.2715 % | 34.0806 % | 85.3520 % |
| 200 | 53.4850 % | 29.0663 % | 82.5513 % |

With 200 positions, the overall structure becomes
more visible. The total explained variance decreases
slightly by 2.80 percentage points.

These observations suggest that GPT-2 learns a structured
and gradual representation of positions. Neighboring
positions tend to have similar representations in the
projected space, which could help the model use token order.

However, the two PCA models are fitted independently.
Their coordinates are therefore not directly comparable.
This visualization is also insufficient to establish
periodicity or an exact relationship between geometric
distance and positional distance.


## Exercise 4

### 4.a. Conditional probabilities

Sentence under study:

> Artificial intelligence is fascinating.

Inference is performed on the NVIDIA L4 GPU.

```text
Tokens: ['Art', 'ificial', 'Ġintelligence', 'Ġis', 'Ġfascinating', '.']
Token IDs: [8001, 9542, 4430, 318, 13899, 13]
Number of tokens: 6
Logits shape: torch.Size([1, 6, 50257])
```

| Position | Decoded token | ID | Probability |
|---:|---|---:|---:|
| 1 | ificial | 9542 | 1.919736e-05 |
| 2 | intelligence | 4430 | 1.504510e-01 |
| 3 | is | 318 | 1.954550e-01 |
| 4 | fascinating | 13899 | 6.504257e-04 |
| 5 | . | 13 | 1.773296e-01 |

GPT-2 is an autoregressive model. The logits produced
at position t-1 represent the distribution of the next
token, conditioned on the preceding tokens.

To calculate the probability of the token at position t,
we therefore use the logits from position t-1 and select
the corresponding token ID.

The first token serves as the initial context, and its
probability is not calculated in this experiment.

The token ificial has a particularly low probability
because the initial context Art is ambiguous.
The token fascinating also has a low probability among
the many possible continuations.

The sum of the probabilities across the vocabulary is 1,
which confirms normalization by the softmax function.


### 4.b. Log-probability and perplexity

Execution results:

```text
Number of predicted tokens: 5
Total log-probability: -23.454909
Average negative log-probability: 4.690982
Perplexity: 108.960106
Model loss: 4.690982
Perplexity from model loss: 108.960111
Verification successful: True
```

The total log-probability is the sum of the natural
logarithms of the conditional probabilities of the
observed tokens. Using log_softmax avoids numerical
issues associated with multiplying very small probabilities.

Perplexity is obtained by taking the exponential
of the mean negative log-likelihood.

Low perplexity indicates that the tokens in the sequence
are relatively predictable for the model. High perplexity
indicates greater difficulty in predicting the tokens
actually observed.

The comparison with GPT-2's internal loss function
confirms the validity of our implementation.

### 4.c. Comparison of English sentences

| Phrase | Tokens | Log-probability | Perplexity |
|---|---:|---:|---:|
| Artificial intelligence is fascinating. | 6 | -23.454909 | 108.960106 |
| Artificial fascinating intelligence is. | 6 | -42.164625 | 4595.923682 |

The grammatically incorrect sentence has a perplexity
approximately 42.18 times that of the correct sentence.

Both sentences contain the same tokens, but in a different
order. GPT-2 assigns a higher probability to sequences
that follow the syntactic and linguistic patterns learned
during pre-training.

The model is therefore sensitive to token order and
context, not merely to the presence of individual tokens.

However, perplexity alone is not an absolute measure
of grammaticality.

### 4.d. Comparison with a French sentence

Sentence under study:

> L'intelligence artificielle est fascinante.

Results:

```text
Number of tokens: 11
Log-probability: -59.481446
Perplexity: 383.041984
```

The perplexity of the French sentence is approximately
3.52 times that of the correct English sentence, but
remains lower than that of the incorrect English sentence.

This difference may be explained, in particular, by
the predominance of English in the data used to train GPT-2.

The tokenizer also splits French words into more fragments.
The French sentence contains 11 tokens, compared with
6 for its English equivalent.

The results suggest that English is modeled more effectively.
However, comparisons between languages should be made
with caution because their tokenization differs.

### 4.e. Next-token prediction

Prefix used:

> Artificial intelligence is

| Rank | Decoded token | ID | Probability |
|---:|---|---:|---:|
| 1 | ' a' | 257 | 0.1204496 |
| 2 | ' the' | 262 | 0.05254029 |
| 3 | ' not' | 407 | 0.04323693 |
| 4 | ' an' | 281 | 0.03092221 |
| 5 | ' now' | 783 | 0.02061860 |
| 6 | ' one' | 530 | 0.01890468 |
| 7 | ' also' | 635 | 0.01880298 |
| 8 | ' already' | 1541 | 0.01716163 |
| 9 | ' becoming' | 5033 | 0.01606183 |
| 10 | ' just' | 655 | 0.01422098 |

The most probable candidate is the token ' a',
with a probability of approximately 12.04%.

The ten candidates are consistent with the context and
allow several grammatically plausible continuations.
All of these tokens contain a leading space.
None of the ten candidates consists solely of a space
or a punctuation mark.

The cumulative probability of the top ten tokens is
35.292%. The remaining probability mass is distributed
among the other tokens in the vocabulary.


## Exercise 5 

### 5.a. Initialization and reproducibility

The GPT-2 model is loaded onto the NVIDIA L4 GPU.
The reference seed is set to 42 using torch.manual_seed
and torch.cuda.manual_seed_all.

The seed controls random operations, particularly during
sampling-based generation, to improve the reproducibility
of the experiments.

Prompt used:

> The future of artificial intelligence is

The prompt contains 6 tokens.

### 5.b. Greedy Decoding

Parameters:

| Parameter | Value |
|---|---|
| max_length | 50 |
| do_sample | False |
| num_beams | 1 |

Generated text:

```text
The future of artificial intelligence is uncertain.

"We're not sure what the future will look like," said Dr. Michael S. Schoenfeld, a professor of computer science at the University of California, Berkeley. "But we're not
```

| Run | Time (s) | Total number of tokens |
|---|---:|---:|
| 1 | 2.9763 | 50 |
| 2 | 0.1940 | 50 |
| 3 | 0.1938 | 50 |

```text
All three generations identical: True
```

All three generations produce exactly the same text.
Greedy decoding consistently selects the most probable
token at each step, without random sampling.
This method is therefore deterministic in our experiment.

The first run is slower, probably due to the initialization
overhead of CUDA operations. The next two runs take
an average of 0.1939 seconds.

The text is grammatically coherent, but its final sentence
is incomplete because of the 50-token limit.
The generated information is not necessarily factually
accurate.

![Greedy decoding output](img/greedy_5b.png)


### 5.c. Generation using sampling

Experimental parameters:

| Parameter | Value |
|---|---|
| max_length | 50 |
| do_sample | True |
| temperature | 0.7 |
| top_k | 50 |
| top_p | 0.95 |
| Seeds | 1, 2, 3, 4, 5 |

#### Result with seed 1

```text
The future of artificial intelligence is uncertain and it's important to keep in mind that AI may not always be the best solution for the human race.

The question is, what happens when you have more and more of the "better" AI that
```

#### Result with seed 3

```text
The future of artificial intelligence is not certain until it becomes a reality. The problem is not that it is not possible to design AI that is highly intelligent, but that it is not possible to design AI that is highly intelligent. We will be moving toward
```

#### Result with seed 4

```text
The future of artificial intelligence is still in its early days, but AI has already figured out how to do the same thing to humans. For example, we can create intelligent robots that can read the human heart.

But there are still a lot
```

#### Generation summary

| Seed | Total number of tokens | Time (s) |
|---:|---:|---:|
| 1 | 50 | 0.9133 |
| 2 | 50 | 0.2008 |
| 3 | 50 | 0.2012 |
| 4 | 50 | 0.2011 |
| 5 | 50 | 0.2014 |

The five generations produce five distinct texts.
Unlike greedy decoding, sampling randomly selects tokens
according to a filtered probability distribution.

A temperature of 0.7 favors the most probable tokens
while retaining some diversity. Top-k limits the
candidates to the 50 most probable tokens. Top-p applies
additional filtering based on a cumulative probability
threshold of 0.95.

The generated texts feature different themes and
structures, with varying degrees of coherence.

The output for seed 3 contains a significant repetition:
"it is not possible to design AI that is highly intelligent".

Sampling therefore improves diversity but guarantees
neither the absence of repetition nor factual accuracy.


### 5.d. Effect of the repetition penalty

Both generations use the same parameters:
seed 3, temperature 0.7, top-k 50, top-p 0.95,
and a maximum length of 50 tokens.

#### Without penalty (repetition_penalty = 1.0)

```text
The future of artificial intelligence is not certain until it becomes a reality. The problem is not that it is not possible to design AI that is highly intelligent, but that it is not possible to design AI that is highly intelligent. We will be moving toward
```

#### With penalty (repetition_penalty = 2.0)

```text
The future of artificial intelligence is not certain until it becomes a reality. The problem lies in the ability to solve problems that cannot be solved by computers alone, as well - which means we need more and better machines on our hands for things like data processing
```

| Penalty | Time (s) | Tokens |
|---:|---:|---:|
| 1.0 | 0.2044 | 50 |
| 2.0 | 0.2405 | 50 |

Without a penalty, the model repeats an entire clause.
With a penalty of 2.0, this repetition disappears
and the text develops a new idea.

The penalty reduces the scores of tokens already present
in the sequence, thereby encouraging new continuations.

However, an excessively high penalty may also prevent
some repetitions required for grammatical coherence.
It therefore does not consistently guarantee higher
text quality.

### 5.e. Effect of temperature

The experiments use seed 3, top-k=50, top-p=0.95,
and a repetition penalty of 1.0.

#### Temperature = 0.1

```text
The future of artificial intelligence is uncertain, but it is a promising one.

"We're going to see a lot of new things coming out of the AI revolution," said Michael S. Schmidt, a professor of computer science at the University of
```

#### Temperature = 0.7

```text
The future of artificial intelligence is not certain until it becomes a reality. The problem is not that it is not possible to design AI that is highly intelligent, but that it is not possible to design AI that is highly intelligent. We will be moving toward
```

#### Temperature = 2.0

```text
The future of artificial intelligence is very real", says the mathematician. But, when it is combined with machine-learning machine interaction, that "will be much too much - it isn't the technology for which machines and intelligent robots come from; those tools
```

| Temperature | Time (s) | Observation |
|---:|---:|---|
| 0.1 | 0.2024 | Relatively coherent text |
| 0.7 | 0.2016 | Repetition of a clause |
| 2.0 | 0.2007 | Reduced syntactic coherence |

A low temperature concentrates the distribution around
the most probable tokens. Generation then approaches
the behavior of greedy decoding.

A high temperature makes the distribution less
concentrated and encourages the selection of less
probable tokens.

In our experiment, a temperature of 2.0 produces
less natural constructions and less consistent
punctuation.

These results illustrate the trade-off between diversity
and coherence. However, an intermediate temperature
does not guarantee the absence of repetition.

### 5.f. Generation using beam search

Parameters:

| Parameter | Value |
|---|---|
| max_length | 50 |
| num_beams | 5 |
| do_sample | False |
| early_stopping | True |

Generated text:

```text
The future of artificial intelligence is in the hands of the next generation of scientists and engineers.

The future of artificial intelligence is in the hands of the next generation of scientists and engineers.

The future of artificial intelligence is in the hands of
```

Beam search retains several candidate sequences at each
generation step to find a continuation with a better
overall score.

Unlike greedy decoding, it is not limited to the best
local choice. Unlike sampling, it does not rely on
random draws.

In our experiment, beam search produces substantial
repetition of an entire sentence.

This result shows that a high model score does not
necessarily guarantee better writing quality. Sampling
produces more varied continuations, whereas greedy
decoding is less repetitive in this example.

### 5.g. Effect of the number of beams on performance

The experiments are conducted on an NVIDIA L4 GPU.

For each configuration, a warm-up generation is performed
before three timed generations. The mean generation time
and standard deviation are then calculated.

All generations reach 50 tokens, including the 6 tokens
from the initial prompt.

| Beams | Mean time (s) | Standard deviation (s) | Slowdown |
|---:|---:|---:|---:|
| 1 | 0.1918 | 0.0014 | 1.00x |
| 5 | 0.2226 | 0.0001 | 1.16x |
| 10 | 0.2295 | 0.0002 | 1.20x |
| 20 | 0.2366 | 0.0003 | 1.23x |

Generation time increases with the number of beams
because more candidate sequences must be evaluated
and compared at each step.

With 20 beams, the mean generation time increases by
approximately 23.4% compared with greedy decoding.

This increase remains moderate, probably due to the
parallel processing of candidates on the GPU.

The configurations with 5, 10, and 20 beams produce
exactly the same text. In this experiment, increasing
the number of beams therefore does not improve the
quality of the generated text.

These measurements depend on the hardware, the model,
the sequence length, and the generation parameters.


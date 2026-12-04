import time
import torch

from transformers import GPT2LMHeadModel, GPT2Tokenizer

# Question 5.a - Initialization and reproducibility

SEED = 42

torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=== Question 5.a - Initialization ===")

model = GPT2LMHeadModel.from_pretrained("gpt2")
model = model.to(device)
model.eval()

tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

# GPT-2 does not define a padding token by default
tokenizer.pad_token = tokenizer.eos_token

prompt = "The future of artificial intelligence is"

inputs = tokenizer(
    prompt,
    return_tensors="pt"
).to(device)

print("Seed:", SEED)
print("Device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

print("Prompt:", prompt)
print("Prompt tokens:", inputs["input_ids"].shape[1])


# Question 5.b - Greedy decoding

print("\n=== Question 5.b - Greedy decoding ===")

greedy_results = []

for run in range(1, 4):

    if device.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()

    with torch.inference_mode():

        outputs = model.generate(
            **inputs,
            max_length=50,
            do_sample=False,
            num_beams=1,
            pad_token_id=tokenizer.eos_token_id
        )

    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    text = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    greedy_results.append(text)

    print(f"\nRun {run}")
    print("Generated text:", text)
    print("Total tokens:", outputs.shape[1])
    print(f"Generation time: {elapsed:.4f} s")
    print("-" * 60)

print(
    "\nAll three generations identical:",
    len(set(greedy_results)) == 1
)



# Question 5.c - Sampling

print("\n=== Question 5.c - Sampling ===")


def generate_sample(
    seed,
    temperature=0.7,
    top_k=50,
    top_p=0.95,
    repetition_penalty=1.0
):

    torch.manual_seed(seed)

    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.cuda.synchronize()

    start = time.perf_counter()

    with torch.inference_mode():

        outputs = model.generate(
            **inputs,
            max_length=50,
            do_sample=True,
            num_beams=1,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            pad_token_id=tokenizer.eos_token_id
        )

    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    text = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    return text, elapsed, outputs.shape[1]


sampling_results = {}

for seed in [1, 2, 3, 4, 5]:

    text, elapsed, n_tokens = generate_sample(seed)

    sampling_results[seed] = text

    print(f"\nSeed: {seed}")
    print("Temperature: 0.7")
    print("Top-k: 50")
    print("Top-p: 0.95")
    print("Generated text:", text)
    print("Total tokens:", n_tokens)
    print(f"Generation time: {elapsed:.4f} s")
    print("-" * 60)


print("\n=== Sampling summary ===")

print("Number of generations:", len(sampling_results))

print(
    "Number of distinct generations:",
    len(set(sampling_results.values()))
)



# Question 5.d - Repetition penalty

print("\n=== Question 5.d - Repetition penalty ===")

for penalty in [1.0, 2.0]:

    text, elapsed, n_tokens = generate_sample(
        seed=3,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
        repetition_penalty=penalty
    )

    print(f"\nSeed: 3")
    print(f"Repetition penalty: {penalty}")
    print("Generated text:", text)
    print("Total tokens:", n_tokens)
    print(f"Generation time: {elapsed:.4f} s")
    print("-" * 60)



# Question 5.e - Temperature comparison

print("\n=== Question 5.e - Temperature comparison ===")

for temp in [0.1, 0.7, 2.0]:

    text, elapsed, n_tokens = generate_sample(
        seed=3,
        temperature=temp,
        top_k=50,
        top_p=0.95,
        repetition_penalty=1.0
    )

    print(f"\nSeed: 3")
    print(f"Temperature: {temp}")
    print("Generated text:", text)
    print("Total tokens:", n_tokens)
    print(f"Generation time: {elapsed:.4f} s")
    print("-" * 60)



import statistics


# Questions 5.f and 5.g - Beam Search

print("\n=== Questions 5.f and 5.g - Beam Search ===")


def generate_beam(num_beams):

    parameters = {
        "max_length": 50,
        "do_sample": False,
        "num_beams": num_beams,
        "pad_token_id": tokenizer.eos_token_id
    }

    if num_beams > 1:
        parameters["early_stopping"] = True

    if device.type == "cuda":
        torch.cuda.synchronize()

    start = time.perf_counter()

    with torch.inference_mode():

        outputs = model.generate(
            **inputs,
            **parameters
        )

    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    text = tokenizer.decode(
        outputs[0],
        skip_special_tokens=True
    )

    return text, elapsed, outputs.shape[1]


beam_results = []

for num_beams in [1, 5, 10, 20]:

    print(f"\n=== Number of beams: {num_beams} ===")

    # Warm-up generation
    generate_beam(num_beams)

    times = []
    texts = []
    token_counts = []

    for run in range(1, 4):

        text, elapsed, n_tokens = generate_beam(num_beams)

        times.append(elapsed)
        texts.append(text)
        token_counts.append(n_tokens)

        print(f"Run {run}: {elapsed:.4f} s")

    mean_time = statistics.mean(times)
    std_time = statistics.stdev(times)

    print("\nGenerated text:", texts[0])
    print("Total tokens:", token_counts[0])
    print(f"Mean generation time: {mean_time:.4f} s")
    print(f"Standard deviation: {std_time:.4f} s")
    print("Identical generations:", len(set(texts)) == 1)

    beam_results.append({
        "num_beams": num_beams,
        "text": texts[0],
        "mean_time": mean_time,
        "std_time": std_time,
        "n_tokens": token_counts[0]
    })


# Performance comparison

print("\n=== Beam Search performance summary ===")

baseline_time = beam_results[0]["mean_time"]

print(
    f"{'Beams':>6} "
    f"{'Tokens':>8} "
    f"{'Mean time (s)':>16} "
    f"{'Std (s)':>12} "
    f"{'Slowdown':>12}"
)

print("-" * 62)

for result in beam_results:

    slowdown = result["mean_time"] / baseline_time

    print(
        f"{result['num_beams']:>6} "
        f"{result['n_tokens']:>8} "
        f"{result['mean_time']:>16.4f} "
        f"{result['std_time']:>12.4f} "
        f"{slowdown:>11.2f}x"
    )

print("\n=== End of Exercise 5 ===")


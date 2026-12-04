import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

SEED = 42
torch.manual_seed(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=== Question 4.a - Conditional probabilities ===")

# Load model and tokenizer
model = GPT2LMHeadModel.from_pretrained("gpt2")
model = model.to(device)
model.eval()

tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

print("Device:", device)

if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))

phrase = "Artificial intelligence is fascinating."

inputs = tokenizer(
    phrase,
    return_tensors="pt"
).to(device)

input_ids = inputs["input_ids"][0]

# Forward pass
with torch.inference_mode():
    outputs = model(**inputs)
    logits = outputs.logits

# Convert logits into probabilities
probs = torch.softmax(logits, dim=-1)

print("\nOriginal sentence:", phrase)
print("Tokens:", tokenizer.tokenize(phrase))
print("Token IDs:", input_ids.tolist())
print("Number of tokens:", len(input_ids))
print("Logits shape:", logits.shape)

print("\nConditional probabilities:")
print(f"{'Position':<10} {'Token':<20} {'ID':<10} {'Probability'}")
print("-" * 60)

for t in range(1, len(input_ids)):

    tok_id = input_ids[t].item()

    p = probs[0, t - 1, tok_id].item()

    tok_txt = tokenizer.decode([tok_id])

    print(
        f"{t:<10} "
        f"{repr(tok_txt):<20} "
        f"{tok_id:<10} "
        f"{p:.6e}"
    )

print("\nProbability distribution verification:")

print("Sum of probabilities:",
      probs[0, -1, :].sum().item())



import math


# Question 4.b - Log-probability and perplexity

print("\n=== Question 4.b - Log-probability and perplexity ===")

log_probs = torch.log_softmax(logits, dim=-1)

total_logp = 0.0
n = 0

for t in range(1, len(input_ids)):

    tok_id = input_ids[t].item()

    lp = log_probs[0, t - 1, tok_id].item()

    total_logp += lp
    n += 1

    print(
        f"Token: {repr(tokenizer.decode([tok_id])):<20} "
        f"Log-probability: {lp:.6f}"
    )

avg_neg_logp = -total_logp / n
ppl = math.exp(avg_neg_logp)

print("\nNumber of predicted tokens:", n)
print(f"Total log-probability: {total_logp:.6f}")
print(f"Average negative log-probability: {avg_neg_logp:.6f}")
print(f"Perplexity: {ppl:.6f}")

# Verify perplexity using the model's internal loss

with torch.inference_mode():
    loss = model(
        **inputs,
        labels=inputs["input_ids"]
    ).loss.item()

print(f"Model loss: {loss:.6f}")
print(f"Perplexity from model loss: {math.exp(loss):.6f}")

print(
    "Verification successful:",
    math.isclose(avg_neg_logp, loss, abs_tol=1e-5)
)


# Reusable function for questions 4.c and 4.d

def evaluate_sentence(sentence):

    encoded = tokenizer(
        sentence,
        return_tensors="pt"
    ).to(device)

    ids = encoded["input_ids"][0]

    with torch.inference_mode():
        sentence_logits = model(**encoded).logits

    sentence_log_probs = torch.log_softmax(
        sentence_logits,
        dim=-1
    )

    total = 0.0

    for t in range(1, len(ids)):

        token_id = ids[t].item()

        total += sentence_log_probs[
            0, t - 1, token_id
        ].item()

    n_tokens = len(ids) - 1
    mean_nll = -total / n_tokens
    perplexity = math.exp(mean_nll)

    return {
        "sentence": sentence,
        "tokens": tokenizer.tokenize(sentence),
        "n_tokens": len(ids),
        "n_predicted": n_tokens,
        "log_probability": total,
        "mean_nll": mean_nll,
        "perplexity": perplexity
    }


# Question 4.c - English sentence comparison

print("\n=== Question 4.c - English sentence comparison ===")

correct = evaluate_sentence(
    "Artificial intelligence is fascinating."
)

incorrect = evaluate_sentence(
    "Artificial fascinating intelligence is."
)

for result in [correct, incorrect]:

    print("\nSentence:", result["sentence"])
    print("Tokens:", result["tokens"])
    print("Number of tokens:", result["n_tokens"])
    print(f"Log-probability: {result['log_probability']:.6f}")
    print(f"Perplexity: {result['perplexity']:.6f}")


# Question 4.d - French sentence

print("\n=== Question 4.d - French sentence comparison ===")

french = evaluate_sentence(
    "L'intelligence artificielle est fascinante."
)

print("Sentence:", french["sentence"])
print("Tokens:", french["tokens"])
print("Number of tokens:", french["n_tokens"])
print(f"Log-probability: {french['log_probability']:.6f}")
print(f"Perplexity: {french['perplexity']:.6f}")


# Summary table

print("\n=== Sentence comparison summary ===")

print(
    f"{'Sentence':<22} "
    f"{'Tokens':>8} "
    f"{'Log-probability':>18} "
    f"{'Perplexity':>14}"
)

print("-" * 68)

for label, result in [
    ("Correct English", correct),
    ("Incorrect English", incorrect),
    ("French", french)
]:

    print(
        f"{label:<22} "
        f"{result['n_tokens']:>8} "
        f"{result['log_probability']:>18.6f} "
        f"{result['perplexity']:>14.6f}"
    )


# Question 4.e - Top 10 next-token predictions

print("\n=== Question 4.e - Next-token predictions ===")

prefix = "Artificial intelligence is"

prefix_inputs = tokenizer(
    prefix,
    return_tensors="pt"
).to(device)

with torch.inference_mode():
    prefix_logits = model(**prefix_inputs).logits

last_logits = prefix_logits[0, -1, :]

last_probs = torch.softmax(last_logits, dim=-1)

values, indices = torch.topk(last_probs, k=10)

print("Prefix:", prefix)

print(
    f"\n{'Rank':<6} "
    f"{'Token':<25} "
    f"{'ID':<8} "
    f"{'Probability':<15}"
)

print("-" * 60)

for rank, (p, tid) in enumerate(
    zip(values.tolist(), indices.tolist()),
    start=1
):

    token = tokenizer.decode([tid])

    print(
        f"{rank:<6} "
        f"{repr(token):<25} "
        f"{tid:<8} "
        f"{p:.6e}"
    )

print(f"\nTop-10 cumulative probability: {values.sum().item():.6f}")
print(f"Total vocabulary probability: {last_probs.sum().item():.6f}")


from transformers import GPT2Tokenizer

tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

phrase = "Artificial intelligence is metamorphosing the world!"

tokens = tokenizer.tokenize(phrase)

print("=== Question 2.a - Tokenization ===")
print("Original sentence:", phrase)
print("Tokens:", tokens)
print("Number of tokens:", len(tokens))
print("Vocabulary size:", tokenizer.vocab_size)


# Question 2.b - Token IDs

print("\n=== Question 2.b - Token IDs ===")

token_ids = tokenizer.encode(phrase)

print("Token IDs:", token_ids)

print("\nToken details:")

for token, tid in zip(tokens, token_ids):
    txt = tokenizer.decode([tid])
    print(f"Token: {token:<15} ID: {tid:<8} Decoded: {repr(txt)}")

print("\nReconstructed sentence:")
print(tokenizer.decode(token_ids))

print("\nReconstruction successful:",
      tokenizer.decode(token_ids) == phrase)


# Question 2.d - Tokenization of rare words

print("\n=== Question 2.d - Rare word tokenization ===")

phrase2 = "GPT models use BPE tokenization to process unusual words like antidisestablishmentarianism."

tokens2 = tokenizer.tokenize(phrase2)

print("Original sentence:", phrase2)
print("Tokens:", tokens2)
print("Number of tokens:", len(tokens2))

# Analysis of the long word with its preceding space

long_word = "antidisestablishmentarianism"

long_word_tokens = tokenizer.tokenize(" " + long_word)

print("\nLong word:", long_word)
print("Sub-tokens:", long_word_tokens)
print("Number of sub-tokens:", len(long_word_tokens))

long_word_ids = tokenizer.convert_tokens_to_ids(long_word_tokens)

print("\nSub-token details:")

for token, tid in zip(long_word_tokens, long_word_ids):
    print(f"Token: {token:<20} ID: {tid}")

print("\nReconstructed word:",
      tokenizer.decode(long_word_ids).strip())

print("Reconstruction successful:",
      tokenizer.decode(long_word_ids).strip() == long_word)

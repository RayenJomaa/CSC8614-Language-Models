import torch
from transformers import GPT2Model

# Reproducibility
SEED = 42
torch.manual_seed(SEED)

# Question 3.a - Positional embeddings

print("=== Question 3.a - Positional embeddings ===")

model = GPT2Model.from_pretrained("gpt2")
model.eval()

# Extract learned positional embeddings
position_embeddings = model.wpe.weight

print("\nModel configuration:")
print("Model:", model.config.model_type)
print("Shape position embeddings:", position_embeddings.shape)
print("n_embd:", model.config.n_embd)
print("n_positions:", model.config.n_positions)

# Additional information
print("Vocabulary size:", model.config.vocab_size)
print("Number of layers:", model.config.n_layer)
print("Number of attention heads:", model.config.n_head)

print("\nPosition embedding parameters:",
      position_embeddings.numel())

print("Device:", position_embeddings.device)

print("\nFirst position embedding (first 10 values):")
print(position_embeddings[0, :10].detach())



import plotly.express as px
from sklearn.decomposition import PCA
from pathlib import Path

OUTPUT_DIR = Path(__file__).resolve().parent


def visualize_positions(n_positions):

    print(f"\n=== PCA - First {n_positions} positions ===")

    # Extract positional embeddings
    positions = (
        position_embeddings[:n_positions]
        .detach()
        .cpu()
        .numpy()
    )

    # Reduce dimensionality
    pca = PCA(n_components=2, random_state=SEED)
    reduced = pca.fit_transform(positions)

    # Explained variance
    variance = pca.explained_variance_ratio_

    print("Original shape:", positions.shape)
    print("Reduced shape:", reduced.shape)
    print(f"PCA 1 variance: {variance[0]:.4%}")
    print(f"PCA 2 variance: {variance[1]:.4%}")
    print(f"Total explained variance: {variance.sum():.4%}")

    # Interactive visualization
    fig = px.scatter(
        x=reduced[:, 0],
        y=reduced[:, 1],
        text=[str(i) for i in range(n_positions)],
        color=list(range(n_positions)),
        color_continuous_scale="Viridis",
        title=f"GPT-2 Positional Embeddings - First {n_positions} Positions",
        labels={
            "x": f"PCA 1 ({variance[0]:.2%})",
            "y": f"PCA 2 ({variance[1]:.2%})",
            "color": "Position"
        },
        template="plotly_white"
    )

    fig.update_traces(
        marker=dict(size=8),
        textposition="top center",
        textfont=dict(size=9)
    )

    fig.update_layout(
        width=1100,
        height=750,
        title_x=0.5
    )

    output_file = OUTPUT_DIR / f"positions_{n_positions}.html"

    fig.write_html(str(output_file))

    print("Figure saved:", output_file)


# Question 3.b - First 50 positions
visualize_positions(50)

# Question 3.c - First 200 positions
visualize_positions(200)

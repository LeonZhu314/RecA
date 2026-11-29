"""Expand terminology for display while keeping model keys and link targets intact."""

import re


NAMES = {
    "EASE": "Embarrassingly Shallow Autoencoders",
    "Item-KNN": "Item-based K-Nearest Neighbours",
    "BGE": "Beijing Academy of Artificial Intelligence General Embedding",
    "ALS": "Alternating Least Squares",
    "RP³β": "Three-step Random Walk with a Popularity Penalty β",
    "LightGBM": "Light Gradient Boosting Machine",
    "LambdaMART": "Lambda Multiple Additive Regression Trees",
    "nDCG": "Normalized Discounted Cumulative Gain",
    "UMAP": "Uniform Manifold Approximation and Projection",
    "t-SNE": "t-distributed Stochastic Neighbor Embedding",
    "SVD": "Singular Value Decomposition",
    "MAL": "MyAnimeList",
    "SJTU": "Shanghai Jiao Tong University",
    "AI3602": "Data Mining course",
    "CC BY-NC-SA 4.0": "Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International",
    "API": "Application Programming Interface",
    "XML": "Extensible Markup Language",
    "HTTP": "Hypertext Transfer Protocol",
    "2D": "two-dimensional",
    "TV": "television",
    "OVA": "original video animation",
    "ONA": "original net animation",
}
PATTERN = re.compile(r"https?://[^\s)]+|`[^`\n]*`|(?<!\w)(?:nDCG@\d+|" +
                     "|".join(map(re.escape, NAMES)) + r")(?!\w)")


def expanded(text):
    def replace(match):
        term = match.group()
        name = NAMES.get(term.split("@")[0])
        if name is None or text.startswith(f" ({name})", match.end()):
            return term
        return f"{term} ({name})"

    # Avoid nested parentheses around a model name already followed by its expansion.
    text = re.sub(r" \((BGE|SVD|UMAP)\)", r" · \1", text)
    return PATTERN.sub(replace, text)

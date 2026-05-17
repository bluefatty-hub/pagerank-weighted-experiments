from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from pagerank_book_reproduction import LINKS, SITES, build_adjacency_matrix, category_color_map


ALPHA = 0.85
ETA = 1.0
TOL = 1e-12
MAX_ITER = 200
OUTPUT_DIR = Path("pagerank_similarity_comparison_outputs")


SITE_DESCRIPTIONS: dict[str, str] = {
    "Wikipedia": "online encyclopedia knowledge reference articles science history culture mathematics education open information",
    "Baidu": "search engine portal web services chinese information maps news encyclopedia community internet navigation",
    "YouTube": "video platform creators streaming channels tutorials entertainment music education media sharing",
    "GitHub": "software development code repository version control open source collaboration programming engineering",
    "StackOverflow": "programming questions answers developers debugging software engineering code knowledge community",
    "Reddit": "online community discussions forums social news memes technology culture sharing links",
    "X": "social media microblog news trends commentary public conversation breaking updates network",
    "LinkedIn": "professional network careers jobs resume business learning industry profiles recruiting",
    "Medium": "publishing platform blogs essays technology culture writing analysis articles newsletters",
    "NYTimes": "newspaper journalism politics world economy opinion investigations breaking news analysis media",
    "BBC": "global news broadcasting journalism world politics science culture reporting media international",
    "ArXiv": "research preprints mathematics computer science physics machine learning academic papers open archive",
    "Nature": "scientific journal research discoveries biology medicine physics peer review science publishing",
    "Coursera": "online courses certificates education learning university lectures skills training technology",
    "Amazon": "ecommerce shopping marketplace cloud services products logistics consumer technology retail",
    "Taobao": "ecommerce shopping marketplace chinese retail sellers products livestream consumer platform",
    "JD": "ecommerce shopping retail logistics electronics marketplace chinese products delivery platform",
    "Bilibili": "video platform anime games youth culture creators tutorials livestream community media",
    "Zhihu": "questions answers knowledge community chinese internet education science technology discussion",
    "Sina": "portal news finance sports entertainment chinese media web services information",
}


def configure_matplotlib() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["axes.unicode_minus"] = False


def build_equal_weight_matrix(link_matrix: np.ndarray) -> np.ndarray:
    out_degree = link_matrix.sum(axis=1)
    base = np.zeros_like(link_matrix, dtype=float)
    nonzero = out_degree > 0
    base[nonzero] = link_matrix[nonzero] / out_degree[nonzero, None]
    return base


def build_similarity_matrix(site_names: list[str]) -> np.ndarray:
    descriptions = [SITE_DESCRIPTIONS[name] for name in site_names]
    tfidf = TfidfVectorizer()
    matrix = tfidf.fit_transform(descriptions)
    return cosine_similarity(matrix)


def build_similarity_weight_matrix(link_matrix: np.ndarray, similarity: np.ndarray, eta: float) -> np.ndarray:
    n = link_matrix.shape[0]
    weighted = np.zeros((n, n), dtype=float)

    for i in range(n):
        targets = np.where(link_matrix[i] > 0)[0]
        if len(targets) == 0:
            continue
        target_weights = np.power(similarity[i, targets], eta)
        if np.allclose(target_weights.sum(), 0.0):
            target_weights = np.ones_like(target_weights)
        weighted[i, targets] = target_weights / target_weights.sum()

    return weighted


def build_google_matrix(base_matrix: np.ndarray, personalization: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    row_sum = base_matrix.sum(axis=1)
    dangling = (row_sum == 0).astype(float)
    base_tilde = base_matrix + np.outer(dangling, personalization)
    e = np.ones(base_matrix.shape[0])
    google_matrix = ALPHA * base_tilde + (1.0 - ALPHA) * np.outer(e, personalization)
    return base_tilde, google_matrix


def pagerank_power_iteration(google_matrix: np.ndarray) -> tuple[np.ndarray, list[float]]:
    n = google_matrix.shape[0]
    x = np.full(n, 1.0 / n)
    residuals: list[float] = []

    for _ in range(MAX_ITER):
        x_next = google_matrix.T @ x
        x_next = x_next / x_next.sum()
        residual = np.linalg.norm(x_next - x, ord=1)
        residuals.append(residual)
        x = x_next
        if residual < TOL:
            break

    return x, residuals


def build_result_frame(
    site_names: list[str],
    categories: list[str],
    adjacency: pd.DataFrame,
    equal_scores: np.ndarray,
    sim_scores: np.ndarray,
) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "site": site_names,
            "category": categories,
            "indegree": adjacency.sum(axis=0).to_numpy(),
            "outdegree": adjacency.sum(axis=1).to_numpy(),
            "equal_score": equal_scores,
            "sim_score": sim_scores,
        }
    )
    df["equal_rank"] = df["equal_score"].rank(ascending=False, method="min").astype(int)
    df["sim_rank"] = df["sim_score"].rank(ascending=False, method="min").astype(int)
    df["rank_change"] = df["equal_rank"] - df["sim_rank"]
    df["score_change"] = df["sim_score"] - df["equal_score"]
    return df.sort_values("sim_rank").reset_index(drop=True)


def plot_score_bar_comparison(df: pd.DataFrame, colors: dict[str, str], output_path: Path) -> None:
    ordered = df.sort_values("equal_rank")
    x = np.arange(len(ordered))
    width = 0.38

    fig, ax = plt.subplots(figsize=(14, 6.5))
    ax.bar(
        x - width / 2,
        ordered["equal_score"],
        width=width,
        label="Equal-weight PageRank",
        color="#9DBBD9",
        edgecolor="#333333",
        linewidth=0.7,
    )
    ax.bar(
        x + width / 2,
        ordered["sim_score"],
        width=width,
        label=f"Similarity-weighted PageRank (eta={ETA:g})",
        color=[colors[name] for name in ordered["site"]],
        edgecolor="#333333",
        linewidth=0.7,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(ordered["site"], rotation=45, ha="right")
    ax.set_ylabel("PageRank Score")
    ax.set_title("Equal-weight vs Similarity-weighted PageRank")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_rank_slopegraph(df: pd.DataFrame, output_path: Path) -> None:
    ordered = df.sort_values(["equal_rank", "site"])
    fig, ax = plt.subplots(figsize=(10, 8))

    for _, row in ordered.iterrows():
        color = "#C8553D" if row["sim_rank"] < row["equal_rank"] else "#2A6F97"
        if row["sim_rank"] == row["equal_rank"]:
            color = "#888888"
        ax.plot([0, 1], [row["equal_rank"], row["sim_rank"]], color=color, linewidth=2, alpha=0.85)
        ax.text(-0.03, row["equal_rank"], f"{row['site']} ({int(row['equal_rank'])})", ha="right", va="center", fontsize=8)
        ax.text(1.03, row["sim_rank"], f"{row['site']} ({int(row['sim_rank'])})", ha="left", va="center", fontsize=8)

    ax.set_xlim(-0.3, 1.3)
    ax.set_ylim(len(df) + 0.5, 0.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Equal-weight", "Similarity-weighted"])
    ax.set_ylabel("Rank")
    ax.set_title("Ranking Changes Under Similarity Weighting")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_score_change(df: pd.DataFrame, colors: dict[str, str], output_path: Path) -> None:
    ordered = df.sort_values("score_change", ascending=False)
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.bar(
        ordered["site"],
        ordered["score_change"],
        color=[colors[name] for name in ordered["site"]],
        edgecolor="#333333",
        linewidth=0.7,
    )
    ax.axhline(0, color="#222222", linewidth=1)
    ax.set_title("Score Difference: Similarity-weighted - Equal")
    ax.set_ylabel("PageRank Score Change")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_similarity_heatmap(site_names: list[str], similarity: np.ndarray, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(similarity, cmap="YlOrRd", vmin=0, vmax=1)
    ax.set_xticks(range(len(site_names)))
    ax.set_xticklabels(site_names, rotation=90, fontsize=8)
    ax.set_yticks(range(len(site_names)))
    ax.set_yticklabels(site_names, fontsize=8)
    ax.set_title("TF-IDF Cosine Similarity Heatmap")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Similarity")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_network_change_map(adjacency: pd.DataFrame, df: pd.DataFrame, output_path: Path) -> None:
    graph = nx.from_pandas_adjacency(adjacency, create_using=nx.DiGraph)
    pos = nx.spring_layout(graph, seed=42, k=1.25 / np.sqrt(graph.number_of_nodes()))
    score_change = df.set_index("site")["score_change"].to_dict()
    node_sizes = [2400 + 90000 * abs(score_change[node]) for node in graph.nodes]
    node_colors = ["#C8553D" if score_change[node] >= 0 else "#2A6F97" for node in graph.nodes]

    fig, ax = plt.subplots(figsize=(13, 9))
    nx.draw_networkx_edges(
        graph,
        pos,
        ax=ax,
        edge_color="#B0B0B0",
        arrows=True,
        arrowsize=11,
        width=1.0,
        alpha=0.45,
        connectionstyle="arc3,rad=0.08",
    )
    nx.draw_networkx_nodes(
        graph,
        pos,
        ax=ax,
        node_size=node_sizes,
        node_color=node_colors,
        edgecolors="#222222",
        linewidths=0.8,
    )
    nx.draw_networkx_labels(graph, pos, ax=ax, font_size=8, font_weight="bold")
    ax.set_title("Network View of Similarity Weighting Effect")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def write_summary(df: pd.DataFrame, residual_equal: list[float], residual_sim: list[float], output_path: Path) -> None:
    increased = df.sort_values("score_change", ascending=False).head(5)
    decreased = df.sort_values("score_change", ascending=True).head(5)
    lines = [
        "# 等权与相似度加权 PageRank 对比摘要",
        "",
        "## 模型说明",
        "",
        "- 模型 1：书上的等权 PageRank，每个节点将权重平均分给所有出链。",
        f"- 模型 2：相似度加权 PageRank，定义 `w_ij = sim(i,j)^{ETA:g}`，其中 `sim(i,j)` 来自 TF-IDF 余弦相似度。",
        f"- 阻尼系数 alpha = {ALPHA}",
        "",
        "## 收敛情况",
        "",
        f"- 等权模型迭代步数：{len(residual_equal)}，最后残差：{residual_equal[-1]:.3e}",
        f"- 相似度加权模型迭代步数：{len(residual_sim)}，最后残差：{residual_sim[-1]:.3e}",
        "",
        "## 分数提升最明显的 5 个节点",
        "",
    ]

    for _, row in increased.iterrows():
        lines.append(
            f"- {row['site']}：名次由 {int(row['equal_rank'])} 变为 {int(row['sim_rank'])}，分数变化 {row['score_change']:+.6f}"
        )

    lines.extend(["", "## 分数下降最明显的 5 个节点", ""])

    for _, row in decreased.iterrows():
        lines.append(
            f"- {row['site']}：名次由 {int(row['equal_rank'])} 变为 {int(row['sim_rank'])}，分数变化 {row['score_change']:+.6f}"
        )

    output_path.write_text("\n".join(lines), encoding="utf-8")


def save_top_similarity_pairs(site_names: list[str], similarity: np.ndarray, output_path: Path) -> None:
    rows: list[dict[str, float | str]] = []
    for i, src in enumerate(site_names):
        for j, dst in enumerate(site_names):
            if i >= j:
                continue
            rows.append({"site_a": src, "site_b": dst, "similarity": float(similarity[i, j])})
    pairs = pd.DataFrame(rows).sort_values("similarity", ascending=False).reset_index(drop=True)
    pairs.to_csv(output_path, index=False, encoding="utf-8-sig")


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    configure_matplotlib()

    adjacency = build_adjacency_matrix(SITES, LINKS)
    link_matrix = adjacency.to_numpy(dtype=float)
    site_names = adjacency.index.to_list()
    categories = [site.category for site in SITES]
    colors = category_color_map(SITES)
    personalization = np.full(len(site_names), 1.0 / len(site_names))

    equal_b = build_equal_weight_matrix(link_matrix)
    similarity = build_similarity_matrix(site_names)
    sim_b = build_similarity_weight_matrix(link_matrix, similarity, ETA)

    equal_b_tilde, equal_google = build_google_matrix(equal_b, personalization)
    sim_b_tilde, sim_google = build_google_matrix(sim_b, personalization)

    equal_scores, residual_equal = pagerank_power_iteration(equal_google)
    sim_scores, residual_sim = pagerank_power_iteration(sim_google)
    result_df = build_result_frame(site_names, categories, adjacency, equal_scores, sim_scores)

    plot_score_bar_comparison(result_df, colors, OUTPUT_DIR / "score_bar_comparison.png")
    plot_rank_slopegraph(result_df, OUTPUT_DIR / "rank_slopegraph.png")
    plot_score_change(result_df, colors, OUTPUT_DIR / "score_change_bar.png")
    plot_similarity_heatmap(site_names, similarity, OUTPUT_DIR / "similarity_heatmap.png")
    plot_network_change_map(adjacency, result_df, OUTPUT_DIR / "network_change_map.png")
    write_summary(result_df, residual_equal, residual_sim, OUTPUT_DIR / "comparison_summary.md")

    result_df.to_csv(OUTPUT_DIR / "pagerank_similarity_comparison.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(similarity, index=site_names, columns=site_names).to_csv(
        OUTPUT_DIR / "tfidf_cosine_similarity.csv", encoding="utf-8-sig"
    )
    pd.DataFrame(equal_b, index=site_names, columns=site_names).to_csv(
        OUTPUT_DIR / "equal_weight_matrix_B.csv", encoding="utf-8-sig"
    )
    pd.DataFrame(sim_b, index=site_names, columns=site_names).to_csv(
        OUTPUT_DIR / "similarity_weight_matrix_B.csv", encoding="utf-8-sig"
    )
    pd.DataFrame(equal_b_tilde, index=site_names, columns=site_names).to_csv(
        OUTPUT_DIR / "equal_weight_matrix_B_tilde.csv", encoding="utf-8-sig"
    )
    pd.DataFrame(sim_b_tilde, index=site_names, columns=site_names).to_csv(
        OUTPUT_DIR / "similarity_weight_matrix_B_tilde.csv", encoding="utf-8-sig"
    )
    save_top_similarity_pairs(site_names, similarity, OUTPUT_DIR / "top_similarity_pairs.csv")

    print(f"Generated outputs in: {OUTPUT_DIR.resolve()}")
    print(result_df[['site', 'equal_rank', 'sim_rank', 'equal_score', 'sim_score', 'score_change']].to_string(index=False))


if __name__ == "__main__":
    main()

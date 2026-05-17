from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from pagerank_book_reproduction import LINKS, SITES, build_adjacency_matrix, category_color_map
from pagerank_similarity_comparison import SITE_DESCRIPTIONS


ALPHA = 0.85
GAMMA = 1.0
ETA = 1.0
TOL = 1e-12
MAX_ITER = 200
OUTPUT_DIR = Path("pagerank_hybrid_comparison_outputs")


def configure_matplotlib() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["axes.unicode_minus"] = False


def build_equal_weight_matrix(link_matrix: np.ndarray) -> np.ndarray:
    outdegree = link_matrix.sum(axis=1)
    matrix = np.zeros_like(link_matrix, dtype=float)
    nonzero = outdegree > 0
    matrix[nonzero] = link_matrix[nonzero] / outdegree[nonzero, None]
    return matrix


def build_indegree_weight_matrix(link_matrix: np.ndarray, gamma: float) -> np.ndarray:
    indegree = link_matrix.sum(axis=0)
    n = link_matrix.shape[0]
    matrix = np.zeros((n, n), dtype=float)

    for i in range(n):
        targets = np.where(link_matrix[i] > 0)[0]
        if len(targets) == 0:
            continue
        weights = indegree[targets] ** gamma
        matrix[i, targets] = weights / weights.sum()

    return matrix


def build_similarity_matrix(site_names: list[str]) -> np.ndarray:
    descriptions = [SITE_DESCRIPTIONS[name] for name in site_names]
    tfidf = TfidfVectorizer()
    tfidf_matrix = tfidf.fit_transform(descriptions)
    return cosine_similarity(tfidf_matrix)


def build_similarity_weight_matrix(link_matrix: np.ndarray, similarity: np.ndarray, eta: float) -> np.ndarray:
    n = link_matrix.shape[0]
    matrix = np.zeros((n, n), dtype=float)

    for i in range(n):
        targets = np.where(link_matrix[i] > 0)[0]
        if len(targets) == 0:
            continue
        weights = similarity[i, targets] ** eta
        if np.allclose(weights.sum(), 0.0):
            weights = np.ones_like(weights)
        matrix[i, targets] = weights / weights.sum()

    return matrix


def build_hybrid_weight_matrix(link_matrix: np.ndarray, similarity: np.ndarray, gamma: float, eta: float) -> np.ndarray:
    indegree = link_matrix.sum(axis=0)
    n = link_matrix.shape[0]
    matrix = np.zeros((n, n), dtype=float)

    for i in range(n):
        targets = np.where(link_matrix[i] > 0)[0]
        if len(targets) == 0:
            continue
        indegree_part = indegree[targets] ** gamma
        similarity_part = similarity[i, targets] ** eta
        weights = indegree_part * similarity_part
        if np.allclose(weights.sum(), 0.0):
            weights = indegree_part
        matrix[i, targets] = weights / weights.sum()

    return matrix


def build_google_matrix(base_matrix: np.ndarray, personalization: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    row_sum = base_matrix.sum(axis=1)
    dangling = (row_sum == 0).astype(float)
    base_tilde = base_matrix + np.outer(dangling, personalization)
    e = np.ones(base_matrix.shape[0])
    google = ALPHA * base_tilde + (1.0 - ALPHA) * np.outer(e, personalization)
    return base_tilde, google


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
    indegree_scores: np.ndarray,
    sim_scores: np.ndarray,
    hybrid_scores: np.ndarray,
) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            "site": site_names,
            "category": categories,
            "indegree": adjacency.sum(axis=0).to_numpy(),
            "outdegree": adjacency.sum(axis=1).to_numpy(),
            "equal_score": equal_scores,
            "indegree_score": indegree_scores,
            "sim_score": sim_scores,
            "hybrid_score": hybrid_scores,
        }
    )
    for score_col, rank_col in [
        ("equal_score", "equal_rank"),
        ("indegree_score", "indegree_rank"),
        ("sim_score", "sim_rank"),
        ("hybrid_score", "hybrid_rank"),
    ]:
        df[rank_col] = df[score_col].rank(ascending=False, method="min").astype(int)

    df["hybrid_vs_equal_score_change"] = df["hybrid_score"] - df["equal_score"]
    df["hybrid_vs_equal_rank_change"] = df["equal_rank"] - df["hybrid_rank"]
    return df.sort_values("hybrid_rank").reset_index(drop=True)


def plot_four_model_bars(df: pd.DataFrame, output_path: Path) -> None:
    ordered = df.sort_values("equal_rank")
    x = np.arange(len(ordered))
    width = 0.2

    fig, ax = plt.subplots(figsize=(15, 7))
    ax.bar(x - 1.5 * width, ordered["equal_score"], width=width, label="Equal", color="#9DBBD9", edgecolor="#333333", linewidth=0.6)
    ax.bar(x - 0.5 * width, ordered["indegree_score"], width=width, label="In-degree", color="#E9C46A", edgecolor="#333333", linewidth=0.6)
    ax.bar(x + 0.5 * width, ordered["sim_score"], width=width, label="Similarity", color="#81B29A", edgecolor="#333333", linewidth=0.6)
    ax.bar(x + 1.5 * width, ordered["hybrid_score"], width=width, label="Hybrid", color="#C8553D", edgecolor="#333333", linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(ordered["site"], rotation=45, ha="right")
    ax.set_ylabel("PageRank Score")
    ax.set_title("Four PageRank Variants: Score Comparison")
    ax.legend(ncol=4)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_hybrid_rank_comparison(df: pd.DataFrame, output_path: Path) -> None:
    ordered = df.sort_values("hybrid_rank")
    x = np.arange(len(ordered))
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.plot(x, ordered["equal_rank"], marker="o", linewidth=2, color="#9DBBD9", label="Equal rank")
    ax.plot(x, ordered["indegree_rank"], marker="s", linewidth=2, color="#E9C46A", label="In-degree rank")
    ax.plot(x, ordered["sim_rank"], marker="^", linewidth=2, color="#81B29A", label="Similarity rank")
    ax.plot(x, ordered["hybrid_rank"], marker="D", linewidth=2, color="#C8553D", label="Hybrid rank")
    ax.set_xticks(x)
    ax.set_xticklabels(ordered["site"], rotation=45, ha="right")
    ax.set_ylabel("Rank")
    ax.set_title("Rank Positions Across Four Models")
    ax.invert_yaxis()
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_hybrid_score_change(df: pd.DataFrame, colors: dict[str, str], output_path: Path) -> None:
    ordered = df.sort_values("hybrid_vs_equal_score_change", ascending=False)
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.bar(
        ordered["site"],
        ordered["hybrid_vs_equal_score_change"],
        color=[colors[name] for name in ordered["site"]],
        edgecolor="#333333",
        linewidth=0.7,
    )
    ax.axhline(0, color="#222222", linewidth=1)
    ax.set_title("Hybrid Score Change Relative to Equal-weight Model")
    ax.set_ylabel("Hybrid - Equal")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_top10_hybrid(df: pd.DataFrame, output_path: Path) -> None:
    top10 = df.sort_values("hybrid_rank").head(10).copy()
    fig, ax = plt.subplots(figsize=(11, 6))
    ax.scatter(top10["equal_rank"], top10["site"], s=120, color="#9DBBD9", label="Equal")
    ax.scatter(top10["indegree_rank"], top10["site"], s=120, color="#E9C46A", label="In-degree")
    ax.scatter(top10["sim_rank"], top10["site"], s=120, color="#81B29A", label="Similarity")
    ax.scatter(top10["hybrid_rank"], top10["site"], s=120, color="#C8553D", label="Hybrid")
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("Rank Position")
    ax.set_ylabel("Site")
    ax.set_title("Top 10 Hybrid Sites: Rank Positions Under Four Models")
    ax.legend(ncol=4)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_similarity_vs_indegree(df: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(df["indegree_score"], df["sim_score"], s=80, color="#577590", edgecolors="#222222", linewidths=0.6)
    for _, row in df.iterrows():
        ax.text(row["indegree_score"] + 0.001, row["sim_score"] + 0.001, row["site"], fontsize=8)
    ax.set_xlabel("In-degree-weighted PageRank")
    ax.set_ylabel("Similarity-weighted PageRank")
    ax.set_title("In-degree vs Similarity PageRank")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def write_summary(df: pd.DataFrame, residual_map: dict[str, list[float]], output_path: Path) -> None:
    improved = df.sort_values("hybrid_vs_equal_score_change", ascending=False).head(5)
    decreased = df.sort_values("hybrid_vs_equal_score_change", ascending=True).head(5)
    top10 = df.sort_values("hybrid_rank").head(10)
    lines = [
        "# 混合权重 PageRank 对比摘要",
        "",
        "## 混合权重定义",
        "",
        f"- 使用边权 `w_ij = indegree(j)^{GAMMA:g} * sim(i,j)^{ETA:g}`。",
        "- 其中 `indegree(j)` 反映目标节点的结构受欢迎程度，`sim(i,j)` 反映源节点与目标节点的语义接近程度。",
        "- 在节点 i 的全部出链上对 `w_ij` 归一化，得到转移矩阵。",
        f"- Google 矩阵参数：alpha = {ALPHA}",
        "",
        "## 收敛情况",
        "",
    ]

    for model_name, residuals in residual_map.items():
        lines.append(f"- {model_name}：迭代 {len(residuals)} 步，最后残差 {residuals[-1]:.3e}")

    lines.extend(["", "## Hybrid 模型 Top 10", ""])
    for _, row in top10.iterrows():
        lines.append(
            f"- {row['site']}：Hybrid 第 {int(row['hybrid_rank'])} 名，得分 {row['hybrid_score']:.6f}，等权名次 {int(row['equal_rank'])}"
        )

    lines.extend(["", "## 相对等权模型提升最明显的 5 个节点", ""])
    for _, row in improved.iterrows():
        lines.append(
            f"- {row['site']}：名次由 {int(row['equal_rank'])} 变为 {int(row['hybrid_rank'])}，分数变化 {row['hybrid_vs_equal_score_change']:+.6f}"
        )

    lines.extend(["", "## 相对等权模型下降最明显的 5 个节点", ""])
    for _, row in decreased.iterrows():
        lines.append(
            f"- {row['site']}：名次由 {int(row['equal_rank'])} 变为 {int(row['hybrid_rank'])}，分数变化 {row['hybrid_vs_equal_score_change']:+.6f}"
        )

    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    configure_matplotlib()

    adjacency = build_adjacency_matrix(SITES, LINKS)
    link_matrix = adjacency.to_numpy(dtype=float)
    site_names = adjacency.index.to_list()
    categories = [site.category for site in SITES]
    colors = category_color_map(SITES)
    personalization = np.full(len(site_names), 1.0 / len(site_names))

    similarity = build_similarity_matrix(site_names)
    equal_b = build_equal_weight_matrix(link_matrix)
    indegree_b = build_indegree_weight_matrix(link_matrix, GAMMA)
    sim_b = build_similarity_weight_matrix(link_matrix, similarity, ETA)
    hybrid_b = build_hybrid_weight_matrix(link_matrix, similarity, GAMMA, ETA)

    _, equal_google = build_google_matrix(equal_b, personalization)
    _, indegree_google = build_google_matrix(indegree_b, personalization)
    _, sim_google = build_google_matrix(sim_b, personalization)
    hybrid_b_tilde, hybrid_google = build_google_matrix(hybrid_b, personalization)

    equal_scores, residual_equal = pagerank_power_iteration(equal_google)
    indegree_scores, residual_indegree = pagerank_power_iteration(indegree_google)
    sim_scores, residual_sim = pagerank_power_iteration(sim_google)
    hybrid_scores, residual_hybrid = pagerank_power_iteration(hybrid_google)

    result_df = build_result_frame(
        site_names,
        categories,
        adjacency,
        equal_scores,
        indegree_scores,
        sim_scores,
        hybrid_scores,
    )

    plot_four_model_bars(result_df, OUTPUT_DIR / "four_model_score_comparison.png")
    plot_hybrid_rank_comparison(result_df, OUTPUT_DIR / "four_model_rank_comparison.png")
    plot_hybrid_score_change(result_df, colors, OUTPUT_DIR / "hybrid_vs_equal_score_change.png")
    plot_top10_hybrid(result_df, OUTPUT_DIR / "top10_hybrid_rank_positions.png")
    plot_similarity_vs_indegree(result_df, OUTPUT_DIR / "indegree_vs_similarity_scatter.png")
    write_summary(
        result_df,
        {
            "Equal": residual_equal,
            "In-degree": residual_indegree,
            "Similarity": residual_sim,
            "Hybrid": residual_hybrid,
        },
        OUTPUT_DIR / "hybrid_summary.md",
    )

    result_df.to_csv(OUTPUT_DIR / "hybrid_pagerank_comparison.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(similarity, index=site_names, columns=site_names).to_csv(
        OUTPUT_DIR / "tfidf_cosine_similarity.csv", encoding="utf-8-sig"
    )
    pd.DataFrame(hybrid_b, index=site_names, columns=site_names).to_csv(
        OUTPUT_DIR / "hybrid_weight_matrix_B.csv", encoding="utf-8-sig"
    )
    pd.DataFrame(hybrid_b_tilde, index=site_names, columns=site_names).to_csv(
        OUTPUT_DIR / "hybrid_weight_matrix_B_tilde.csv", encoding="utf-8-sig"
    )

    print(f"Generated outputs in: {OUTPUT_DIR.resolve()}")
    print(
        result_df[
            [
                "site",
                "equal_rank",
                "indegree_rank",
                "sim_rank",
                "hybrid_rank",
                "equal_score",
                "hybrid_score",
                "hybrid_vs_equal_score_change",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()

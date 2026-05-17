from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

from pagerank_book_reproduction import LINKS, SITES, build_adjacency_matrix, category_color_map


ALPHA = 0.85
GAMMA = 1.0
TOL = 1e-12
MAX_ITER = 200
OUTPUT_DIR = Path("pagerank_weight_comparison_outputs")


def configure_matplotlib() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["axes.unicode_minus"] = False


def build_equal_weight_matrix(link_matrix: np.ndarray) -> np.ndarray:
    out_degree = link_matrix.sum(axis=1)
    b = np.zeros_like(link_matrix, dtype=float)
    nonzero = out_degree > 0
    b[nonzero] = link_matrix[nonzero] / out_degree[nonzero, None]
    return b


def build_indegree_weight_matrix(link_matrix: np.ndarray, gamma: float) -> np.ndarray:
    indegree = link_matrix.sum(axis=0)
    n = link_matrix.shape[0]
    weighted = np.zeros((n, n), dtype=float)

    for i in range(n):
        targets = np.where(link_matrix[i] > 0)[0]
        if len(targets) == 0:
            continue
        target_weights = indegree[targets] ** gamma
        weighted[i, targets] = target_weights / target_weights.sum()

    return weighted


def build_google_matrix(base_matrix: np.ndarray, personalization: np.ndarray, alpha: float) -> tuple[np.ndarray, np.ndarray]:
    row_sum = base_matrix.sum(axis=1)
    dangling = (row_sum == 0).astype(float)
    base_tilde = base_matrix + np.outer(dangling, personalization)
    e = np.ones(base_matrix.shape[0])
    google_matrix = alpha * base_tilde + (1.0 - alpha) * np.outer(e, personalization)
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
    weighted_scores: np.ndarray,
) -> pd.DataFrame:
    indegree = adjacency.sum(axis=0).to_numpy()
    outdegree = adjacency.sum(axis=1).to_numpy()
    df = pd.DataFrame(
        {
            "site": site_names,
            "category": categories,
            "indegree": indegree,
            "outdegree": outdegree,
            "equal_score": equal_scores,
            "weighted_score": weighted_scores,
        }
    )
    df["equal_rank"] = df["equal_score"].rank(ascending=False, method="min").astype(int)
    df["weighted_rank"] = df["weighted_score"].rank(ascending=False, method="min").astype(int)
    df["rank_change"] = df["equal_rank"] - df["weighted_rank"]
    df["score_change"] = df["weighted_score"] - df["equal_score"]
    return df.sort_values("weighted_rank").reset_index(drop=True)


def plot_side_by_side_bars(df: pd.DataFrame, colors: dict[str, str], output_path: Path) -> None:
    ordered = df.sort_values("equal_rank")
    x = np.arange(len(ordered))
    width = 0.38

    fig, ax = plt.subplots(figsize=(14, 6.5))
    ax.bar(
        x - width / 2,
        ordered["equal_score"],
        width=width,
        label="Equal-weight PageRank",
        color="#8FB8DE",
        edgecolor="#333333",
        linewidth=0.7,
    )
    ax.bar(
        x + width / 2,
        ordered["weighted_score"],
        width=width,
        label=f"In-degree-weighted PageRank (gamma={GAMMA:g})",
        color=[colors[name] for name in ordered["site"]],
        edgecolor="#333333",
        linewidth=0.7,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(ordered["site"], rotation=45, ha="right")
    ax.set_ylabel("PageRank Score")
    ax.set_title("Equal-weight vs In-degree-weighted PageRank Scores")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_rank_slopegraph(df: pd.DataFrame, output_path: Path) -> None:
    ordered = df.sort_values(["equal_rank", "site"])
    fig, ax = plt.subplots(figsize=(10, 8))

    for _, row in ordered.iterrows():
        x_values = [0, 1]
        y_values = [row["equal_rank"], row["weighted_rank"]]
        color = "#C8553D" if row["weighted_rank"] < row["equal_rank"] else "#2A6F97"
        if row["weighted_rank"] == row["equal_rank"]:
            color = "#888888"
        ax.plot(x_values, y_values, color=color, linewidth=2, alpha=0.85)
        ax.text(-0.03, row["equal_rank"], f"{row['site']} ({int(row['equal_rank'])})", ha="right", va="center", fontsize=8)
        ax.text(1.03, row["weighted_rank"], f"{row['site']} ({int(row['weighted_rank'])})", ha="left", va="center", fontsize=8)

    ax.set_xlim(-0.3, 1.3)
    ax.set_ylim(len(df) + 0.5, 0.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Equal-weight", "In-degree-weighted"])
    ax.set_ylabel("Rank")
    ax.set_title("Ranking Changes Between Two Weighting Schemes")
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
    ax.set_title("Score Difference: Weighted - Equal")
    ax.set_ylabel("PageRank Score Change")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_top10_rank_comparison(df: pd.DataFrame, output_path: Path) -> None:
    equal_top = (
        df.sort_values("equal_rank")[["site", "equal_rank", "weighted_rank"]]
        .head(10)
        .copy()
    )
    equal_top["weighted_rank_label"] = equal_top["weighted_rank"].astype(int).astype(str)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.scatter(equal_top["equal_rank"], equal_top["site"], s=120, color="#8FB8DE", label="Equal rank")
    ax.scatter(equal_top["weighted_rank"], equal_top["site"], s=120, color="#C8553D", label="Weighted rank")

    for _, row in equal_top.iterrows():
        ax.plot([row["equal_rank"], row["weighted_rank"]], [row["site"], row["site"]], color="#999999", linewidth=1.5)

    ax.set_title("Top 10 Sites: Rank Positions Under Two Models")
    ax.set_xlabel("Rank Position")
    ax.set_ylabel("Site")
    ax.set_xticks(range(1, 11))
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_network_focus(adjacency: pd.DataFrame, df: pd.DataFrame, output_path: Path) -> None:
    graph = nx.from_pandas_adjacency(adjacency, create_using=nx.DiGraph)
    pos = nx.spring_layout(graph, seed=42, k=1.25 / np.sqrt(graph.number_of_nodes()))
    score_change = df.set_index("site")["score_change"].to_dict()
    node_sizes = [2400 + 80000 * abs(score_change[node]) for node in graph.nodes]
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
    ax.set_title("Network View of Ranking Change (red: score up, blue: score down)")
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def write_summary(df: pd.DataFrame, residual_equal: list[float], residual_weighted: list[float], output_path: Path) -> None:
    increased = df.sort_values("score_change", ascending=False).head(5)
    decreased = df.sort_values("score_change", ascending=True).head(5)
    lines = [
        "# 两种权重下的 PageRank 对比摘要",
        "",
        "## 模型说明",
        "",
        "- 模型 1：书上的等权 PageRank，即每个节点把权重平均分给所有出链。",
        f"- 模型 2：入度加权 PageRank，定义 `w_ij = indegree(j)^{GAMMA:g}`，再在节点 i 的出链集合上归一化。",
        f"- Google 矩阵参数：alpha = {ALPHA}",
        "",
        "## 收敛情况",
        "",
        f"- 等权模型迭代步数：{len(residual_equal)}，最后残差：{residual_equal[-1]:.3e}",
        f"- 加权模型迭代步数：{len(residual_weighted)}，最后残差：{residual_weighted[-1]:.3e}",
        "",
        "## 排名上升最明显的 5 个节点",
        "",
    ]

    for _, row in increased.iterrows():
        lines.append(
            f"- {row['site']}：名次由 {int(row['equal_rank'])} 提升到 {int(row['weighted_rank'])}，分数变化 {row['score_change']:+.6f}"
        )

    lines.extend(["", "## 排名下降最明显的 5 个节点", ""])

    for _, row in decreased.iterrows():
        lines.append(
            f"- {row['site']}：名次由 {int(row['equal_rank'])} 下降到 {int(row['weighted_rank'])}，分数变化 {row['score_change']:+.6f}"
        )

    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    configure_matplotlib()

    adjacency = build_adjacency_matrix(SITES, LINKS)
    link_matrix = adjacency.to_numpy(dtype=float)
    site_names = adjacency.index.to_list()
    categories = [site.category for site in SITES]
    personalization = np.full(len(site_names), 1.0 / len(site_names))
    colors = category_color_map(SITES)

    equal_b = build_equal_weight_matrix(link_matrix)
    weighted_b = build_indegree_weight_matrix(link_matrix, GAMMA)

    equal_b_tilde, equal_google = build_google_matrix(equal_b, personalization, ALPHA)
    weighted_b_tilde, weighted_google = build_google_matrix(weighted_b, personalization, ALPHA)

    equal_scores, residual_equal = pagerank_power_iteration(equal_google)
    weighted_scores, residual_weighted = pagerank_power_iteration(weighted_google)

    result_df = build_result_frame(site_names, categories, adjacency, equal_scores, weighted_scores)

    plot_side_by_side_bars(result_df, colors, OUTPUT_DIR / "score_bar_comparison.png")
    plot_rank_slopegraph(result_df, OUTPUT_DIR / "rank_slopegraph.png")
    plot_score_change(result_df, colors, OUTPUT_DIR / "score_change_bar.png")
    plot_top10_rank_comparison(result_df, OUTPUT_DIR / "top10_rank_comparison.png")
    plot_network_focus(adjacency, result_df, OUTPUT_DIR / "network_change_map.png")
    write_summary(result_df, residual_equal, residual_weighted, OUTPUT_DIR / "comparison_summary.md")

    result_df.to_csv(OUTPUT_DIR / "pagerank_comparison.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(equal_b, index=site_names, columns=site_names).to_csv(
        OUTPUT_DIR / "equal_weight_matrix_B.csv", encoding="utf-8-sig"
    )
    pd.DataFrame(weighted_b, index=site_names, columns=site_names).to_csv(
        OUTPUT_DIR / "indegree_weight_matrix_B.csv", encoding="utf-8-sig"
    )
    pd.DataFrame(equal_b_tilde, index=site_names, columns=site_names).to_csv(
        OUTPUT_DIR / "equal_weight_matrix_B_tilde.csv", encoding="utf-8-sig"
    )
    pd.DataFrame(weighted_b_tilde, index=site_names, columns=site_names).to_csv(
        OUTPUT_DIR / "indegree_weight_matrix_B_tilde.csv", encoding="utf-8-sig"
    )

    print(f"Generated outputs in: {OUTPUT_DIR.resolve()}")
    print(result_df[["site", "equal_rank", "weighted_rank", "equal_score", "weighted_score", "score_change"]].to_string(index=False))


if __name__ == "__main__":
    main()

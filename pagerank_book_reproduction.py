from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd


ALPHA = 0.85
TOL = 1e-12
MAX_ITER = 200
OUTPUT_DIR = Path("pagerank_outputs")


@dataclass(frozen=True)
class Site:
    name: str
    category: str


SITES: list[Site] = [
    Site("Wikipedia", "Knowledge"),
    Site("Baidu", "Portal"),
    Site("YouTube", "Media"),
    Site("GitHub", "Tech"),
    Site("StackOverflow", "Tech"),
    Site("Reddit", "Community"),
    Site("X", "Social"),
    Site("LinkedIn", "Career"),
    Site("Medium", "Publishing"),
    Site("NYTimes", "News"),
    Site("BBC", "News"),
    Site("ArXiv", "Research"),
    Site("Nature", "Research"),
    Site("Coursera", "Learning"),
    Site("Amazon", "Commerce"),
    Site("Taobao", "Commerce"),
    Site("JD", "Commerce"),
    Site("Bilibili", "Media"),
    Site("Zhihu", "Community"),
    Site("Sina", "Portal"),
]


LINKS: dict[str, list[str]] = {
    "Wikipedia": ["Baidu", "YouTube", "GitHub", "BBC", "ArXiv", "Nature", "Zhihu"],
    "Baidu": ["Wikipedia", "YouTube", "BBC", "Amazon", "Taobao", "JD", "Sina", "Zhihu"],
    "YouTube": ["Wikipedia", "Reddit", "X", "Bilibili", "Amazon", "Coursera"],
    "GitHub": ["Wikipedia", "StackOverflow", "ArXiv", "Medium", "Reddit"],
    "StackOverflow": ["GitHub", "Wikipedia", "ArXiv", "Medium"],
    "Reddit": ["Wikipedia", "YouTube", "GitHub", "StackOverflow", "X", "BBC", "NYTimes", "Amazon"],
    "X": ["Wikipedia", "Reddit", "YouTube", "BBC", "NYTimes", "LinkedIn", "Zhihu"],
    "LinkedIn": ["GitHub", "Coursera", "Medium", "NYTimes"],
    "Medium": ["Wikipedia", "GitHub", "StackOverflow", "NYTimes", "BBC", "ArXiv", "Zhihu"],
    "NYTimes": ["Wikipedia", "BBC", "X", "Amazon", "Sina"],
    "BBC": ["Wikipedia", "NYTimes", "YouTube", "X", "Sina"],
    "ArXiv": ["Wikipedia", "GitHub", "Nature", "Coursera"],
    "Nature": ["Wikipedia", "ArXiv", "BBC"],
    "Coursera": ["Wikipedia", "GitHub", "ArXiv", "LinkedIn", "YouTube"],
    "Amazon": ["Wikipedia", "YouTube", "NYTimes", "Reddit", "Taobao", "JD"],
    "Taobao": ["Baidu", "Amazon", "JD", "Bilibili", "Sina"],
    "JD": ["Baidu", "Amazon", "Taobao", "Sina"],
    "Bilibili": ["Wikipedia", "YouTube", "Zhihu", "Baidu", "Taobao"],
    "Zhihu": ["Wikipedia", "Baidu", "GitHub", "Bilibili", "Sina", "ArXiv"],
    "Sina": [],
}


def build_adjacency_matrix(sites: Iterable[Site], links: dict[str, list[str]]) -> pd.DataFrame:
    names = [site.name for site in sites]
    matrix = pd.DataFrame(0, index=names, columns=names, dtype=int)
    for src, targets in links.items():
        for dst in targets:
            matrix.loc[src, dst] = 1
    return matrix


def build_book_matrices(link_matrix: np.ndarray, personalization: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    out_degree = link_matrix.sum(axis=1)
    n = link_matrix.shape[0]

    b = np.zeros_like(link_matrix, dtype=float)
    nonzero = out_degree > 0
    b[nonzero] = link_matrix[nonzero] / out_degree[nonzero, None]

    dangling = (~nonzero).astype(float)
    b_tilde = b + np.outer(dangling, personalization)
    e = np.ones(n)
    google_matrix = ALPHA * b_tilde + (1.0 - ALPHA) * np.outer(e, personalization)
    return b, dangling, b_tilde, google_matrix


def pagerank_power_iteration(google_matrix: np.ndarray, x0: np.ndarray | None = None) -> tuple[np.ndarray, list[float], list[np.ndarray]]:
    n = google_matrix.shape[0]
    x = np.full(n, 1.0 / n) if x0 is None else x0.astype(float)
    x = x / x.sum()
    history = [x.copy()]
    residuals: list[float] = []

    for _ in range(MAX_ITER):
        x_next = google_matrix.T @ x
        x_next = x_next / x_next.sum()
        residual = np.linalg.norm(x_next - x, ord=1)
        residuals.append(residual)
        history.append(x_next.copy())
        x = x_next
        if residual < TOL:
            break

    return x, residuals, history


def pagerank_direct_solve(b_tilde: np.ndarray, personalization: np.ndarray) -> np.ndarray:
    n = b_tilde.shape[0]
    lhs = np.eye(n) - ALPHA * b_tilde.T
    rhs = (1.0 - ALPHA) * personalization
    solution = np.linalg.solve(lhs, rhs)
    return solution / solution.sum()


def build_graph_dataframe(
    sites: list[Site],
    adjacency: pd.DataFrame,
    scores: np.ndarray,
) -> pd.DataFrame:
    names = adjacency.index.to_list()
    indegree = adjacency.sum(axis=0).to_numpy()
    outdegree = adjacency.sum(axis=1).to_numpy()
    categories = [site.category for site in sites]

    df = pd.DataFrame(
        {
            "site": names,
            "category": categories,
            "pagerank": scores,
            "indegree": indegree,
            "outdegree": outdegree,
        }
    )
    df["rank"] = df["pagerank"].rank(ascending=False, method="min").astype(int)
    return df.sort_values(["rank", "site"]).reset_index(drop=True)


def configure_matplotlib() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["axes.unicode_minus"] = False


def category_color_map(sites: list[Site]) -> dict[str, str]:
    palette = {
        "Knowledge": "#2A6F97",
        "Portal": "#E07A5F",
        "Media": "#3D405B",
        "Tech": "#81B29A",
        "Community": "#F2CC8F",
        "Social": "#C8553D",
        "Career": "#6D597A",
        "Publishing": "#577590",
        "News": "#B56576",
        "Research": "#6A994E",
        "Learning": "#8D99AE",
        "Commerce": "#BC6C25",
    }
    return {site.name: palette[site.category] for site in sites}


def plot_network(graph: nx.DiGraph, scores_df: pd.DataFrame, colors: dict[str, str], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(13, 9))
    pos = nx.spring_layout(graph, seed=42, k=1.25 / np.sqrt(graph.number_of_nodes()))
    score_lookup = scores_df.set_index("site")["pagerank"].to_dict()
    node_sizes = [2500 + 50000 * score_lookup[node] for node in graph.nodes]
    node_colors = [colors[node] for node in graph.nodes]

    nx.draw_networkx_edges(
        graph,
        pos,
        ax=ax,
        edge_color="#999999",
        arrows=True,
        arrowsize=12,
        width=1.0,
        alpha=0.5,
        connectionstyle="arc3,rad=0.08",
    )
    nx.draw_networkx_nodes(
        graph,
        pos,
        ax=ax,
        node_color=node_colors,
        node_size=node_sizes,
        edgecolors="#222222",
        linewidths=0.8,
    )
    nx.draw_networkx_labels(graph, pos, ax=ax, font_size=8, font_weight="bold")
    ax.set_title("20-Site Link Graph (node size scaled by PageRank)", fontsize=15)
    ax.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_rank_bar(scores_df: pd.DataFrame, colors: dict[str, str], output_path: Path) -> None:
    ordered = scores_df.sort_values("pagerank", ascending=False)
    fig, ax = plt.subplots(figsize=(13, 6))
    ax.bar(
        ordered["site"],
        ordered["pagerank"],
        color=[colors[name] for name in ordered["site"]],
        edgecolor="#333333",
        linewidth=0.7,
    )
    ax.set_title("PageRank Scores Sorted in Descending Order", fontsize=15)
    ax.set_ylabel("PageRank Score")
    ax.set_xlabel("Site")
    ax.tick_params(axis="x", rotation=45)
    for idx, value in enumerate(ordered["pagerank"]):
        ax.text(idx, value + 0.001, f"{value:.3f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_adjacency_heatmap(adjacency: pd.DataFrame, output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(adjacency.to_numpy(), cmap="YlGnBu", vmin=0, vmax=1)
    ax.set_xticks(range(len(adjacency.columns)))
    ax.set_xticklabels(adjacency.columns, rotation=90, fontsize=8)
    ax.set_yticks(range(len(adjacency.index)))
    ax.set_yticklabels(adjacency.index, fontsize=8)
    ax.set_title("Adjacency Matrix Heatmap")
    ax.set_xlabel("Target")
    ax.set_ylabel("Source")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Link")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_convergence(residuals: list[float], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.semilogy(range(1, len(residuals) + 1), residuals, marker="o", color="#2A6F97")
    ax.set_title("Power Iteration Convergence")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("L1 Distance Between Successive Iterates")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_degree_scatter(scores_df: pd.DataFrame, colors: dict[str, str], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    for _, row in scores_df.iterrows():
        ax.scatter(
            row["indegree"],
            row["pagerank"],
            s=80 + row["outdegree"] * 20,
            color=colors[row["site"]],
            edgecolors="#222222",
            linewidths=0.6,
            alpha=0.9,
        )
        ax.text(row["indegree"] + 0.05, row["pagerank"] + 0.0006, row["site"], fontsize=8)

    ax.set_title("In-Degree vs. PageRank (marker size = out-degree)")
    ax.set_xlabel("In-Degree")
    ax.set_ylabel("PageRank Score")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_alpha_sensitivity(link_matrix: np.ndarray, personalization: np.ndarray, output_path: Path) -> pd.DataFrame:
    names = [site.name for site in SITES]
    alphas = [0.60, 0.70, 0.75, 0.85, 0.90, 0.95]
    records: list[dict[str, float | str]] = []

    for alpha in alphas:
        out_degree = link_matrix.sum(axis=1)
        b = np.zeros_like(link_matrix, dtype=float)
        nonzero = out_degree > 0
        b[nonzero] = link_matrix[nonzero] / out_degree[nonzero, None]
        dangling = (~nonzero).astype(float)
        b_tilde = b + np.outer(dangling, personalization)
        lhs = np.eye(link_matrix.shape[0]) - alpha * b_tilde.T
        rhs = (1.0 - alpha) * personalization
        score = np.linalg.solve(lhs, rhs)
        score = score / score.sum()

        for name, value in zip(names, score):
            records.append({"alpha": alpha, "site": name, "pagerank": value})

    sensitivity = pd.DataFrame(records)
    top_sites = (
        sensitivity[sensitivity["alpha"] == 0.85]
        .sort_values("pagerank", ascending=False)
        .head(6)["site"]
        .tolist()
    )

    fig, ax = plt.subplots(figsize=(10, 6))
    for site in top_sites:
        subset = sensitivity[sensitivity["site"] == site]
        ax.plot(subset["alpha"], subset["pagerank"], marker="o", linewidth=2, label=site)

    ax.set_title("Sensitivity of Leading Sites to Damping Factor")
    ax.set_xlabel("alpha")
    ax.set_ylabel("PageRank Score")
    ax.legend(frameon=True, ncol=2)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)

    return sensitivity


def write_report(
    output_dir: Path,
    scores_df: pd.DataFrame,
    residuals: list[float],
    direct_error: float,
    dangling_sites: list[str],
) -> None:
    report = output_dir / "pagerank_summary.md"
    top5 = scores_df.nsmallest(5, "rank")
    lines = [
        "# PageRank 复现实验摘要",
        "",
        "## 书中算法对应关系",
        "",
        "- 依据书中第 139-141 页附近的定义，先由链接矩阵 `L` 构造行随机矩阵 `B`。",
        "- 对悬挂页（无外链页面）使用 `a` 标记，构造 `B_tilde = B + a v^T`。",
        "- 再构造 Google 矩阵 `P = alpha * B_tilde + (1 - alpha) * e v^T`。",
        "- 按书中的幂迭代格式计算 `x^(k) = P^T x^(k-1)`，直到收敛。",
        "",
        "## 实验设置",
        "",
        f"- 站点数量：{len(scores_df)}",
        f"- 阻尼系数 alpha：{ALPHA}",
        f"- 个性化向量 v：均匀分布 `e/n`",
        f"- 最大迭代次数：{MAX_ITER}",
        f"- 收敛阈值：{TOL}",
        f"- 悬挂页：{', '.join(dangling_sites)}",
        "",
        "## Top 5 排名",
        "",
    ]

    for _, row in top5.iterrows():
        lines.append(
            f"- 第 {int(row['rank'])} 名：{row['site']}，PageRank = {row['pagerank']:.6f}，入度 = {int(row['indegree'])}，出度 = {int(row['outdegree'])}"
        )

    lines.extend(
        [
            "",
            "## 数值结果",
            "",
            f"- 幂迭代收敛步数：{len(residuals)}",
            f"- 最后一步 L1 残差：{residuals[-1]:.3e}",
            f"- 直接求解与幂迭代的最大绝对误差：{direct_error:.3e}",
            "",
            "## 输出文件",
            "",
            "- `site_pagerank_scores.csv`：排名与节点统计",
            "- `network_edges.csv`：有向边列表",
            "- `network_graph.png`：网站链接网络图",
            "- `pagerank_bar.png`：PageRank 排序柱状图",
            "- `adjacency_heatmap.png`：邻接矩阵热力图",
            "- `convergence_curve.png`：幂迭代收敛曲线",
            "- `degree_vs_pagerank.png`：入度与 PageRank 关系图",
            "- `alpha_sensitivity.png`：阻尼系数敏感性图",
        ]
    )

    report.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    configure_matplotlib()

    adjacency = build_adjacency_matrix(SITES, LINKS)
    names = adjacency.index.to_list()
    personalization = np.full(len(names), 1.0 / len(names))

    b, dangling, b_tilde, google_matrix = build_book_matrices(adjacency.to_numpy(dtype=float), personalization)
    scores, residuals, _ = pagerank_power_iteration(google_matrix)
    direct_solution = pagerank_direct_solve(b_tilde, personalization)
    direct_error = float(np.max(np.abs(scores - direct_solution)))
    scores_df = build_graph_dataframe(SITES, adjacency, scores)

    graph = nx.from_pandas_adjacency(adjacency, create_using=nx.DiGraph)
    colors = category_color_map(SITES)

    plot_network(graph, scores_df, colors, OUTPUT_DIR / "network_graph.png")
    plot_rank_bar(scores_df, colors, OUTPUT_DIR / "pagerank_bar.png")
    plot_adjacency_heatmap(adjacency, OUTPUT_DIR / "adjacency_heatmap.png")
    plot_convergence(residuals, OUTPUT_DIR / "convergence_curve.png")
    plot_degree_scatter(scores_df, colors, OUTPUT_DIR / "degree_vs_pagerank.png")
    sensitivity_df = plot_alpha_sensitivity(adjacency.to_numpy(dtype=float), personalization, OUTPUT_DIR / "alpha_sensitivity.png")

    edges_df = (
        adjacency.stack()
        .rename("linked")
        .reset_index()
        .rename(columns={"level_0": "source", "level_1": "target"})
    )
    edges_df = edges_df[edges_df["linked"] == 1].drop(columns="linked").reset_index(drop=True)

    scores_df.to_csv(OUTPUT_DIR / "site_pagerank_scores.csv", index=False, encoding="utf-8-sig")
    edges_df.to_csv(OUTPUT_DIR / "network_edges.csv", index=False, encoding="utf-8-sig")
    sensitivity_df.to_csv(OUTPUT_DIR / "alpha_sensitivity.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(b, index=names, columns=names).to_csv(OUTPUT_DIR / "matrix_B.csv", encoding="utf-8-sig")
    pd.DataFrame(b_tilde, index=names, columns=names).to_csv(OUTPUT_DIR / "matrix_B_tilde.csv", encoding="utf-8-sig")
    pd.DataFrame(google_matrix, index=names, columns=names).to_csv(OUTPUT_DIR / "google_matrix_P.csv", encoding="utf-8-sig")

    dangling_sites = [name for name, value in zip(names, dangling) if value == 1]
    write_report(OUTPUT_DIR, scores_df, residuals, direct_error, dangling_sites)

    print(f"Generated outputs in: {OUTPUT_DIR.resolve()}")
    print(scores_df.to_string(index=False))


if __name__ == "__main__":
    main()

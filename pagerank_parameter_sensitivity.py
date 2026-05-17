from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pagerank_book_reproduction import LINKS, SITES, build_adjacency_matrix
from pagerank_hybrid_comparison import (
    ALPHA,
    build_equal_weight_matrix,
    build_google_matrix,
    build_hybrid_weight_matrix,
    build_indegree_weight_matrix,
    build_similarity_matrix,
    build_similarity_weight_matrix,
    pagerank_power_iteration,
)


OUTPUT_DIR = Path("pagerank_parameter_sensitivity_outputs")
PARAMETER_VALUES = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]


def configure_matplotlib() -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams["figure.dpi"] = 150
    plt.rcParams["axes.unicode_minus"] = False


def rank_vector(scores: np.ndarray) -> np.ndarray:
    return pd.Series(scores).rank(ascending=False, method="min").to_numpy(dtype=int)


def concentration(scores: np.ndarray) -> float:
    return float(np.sum(np.square(scores)))


def run_model(base_matrix: np.ndarray, personalization: np.ndarray) -> tuple[np.ndarray, int]:
    _, google_matrix = build_google_matrix(base_matrix, personalization)
    scores, residuals = pagerank_power_iteration(google_matrix)
    return scores, len(residuals)


def model_row(
    model: str,
    gamma: float | None,
    eta: float | None,
    site_names: list[str],
    scores: np.ndarray,
    iterations: int,
    equal_ranks: np.ndarray,
) -> dict[str, object]:
    ranks = rank_vector(scores)
    top_site = site_names[int(np.argmax(scores))]
    top5 = [site_names[index] for index in np.argsort(-scores)[:5]]
    rank_shift = int(np.max(np.abs(ranks - equal_ranks)))
    rank_corr = float(pd.Series(ranks).corr(pd.Series(equal_ranks), method="spearman"))

    row: dict[str, object] = {
        "model": model,
        "gamma": gamma,
        "eta": eta,
        "iterations": iterations,
        "top_site": top_site,
        "top5": ", ".join(top5),
        "max_rank_shift_vs_equal": rank_shift,
        "rank_spearman_vs_equal": rank_corr,
        "score_concentration_hhi": concentration(scores),
    }

    for site in ["Wikipedia", "GitHub", "ArXiv", "BBC", "Amazon", "Taobao", "JD"]:
        idx = site_names.index(site)
        row[f"{site}_score"] = float(scores[idx])
        row[f"{site}_rank"] = int(ranks[idx])

    return row


def plot_single_parameter_lines(
    df: pd.DataFrame,
    x_col: str,
    score_cols: list[str],
    title: str,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.8))
    for score_col in score_cols:
        site = score_col.removesuffix("_score")
        ax.plot(df[x_col], df[score_col], marker="o", linewidth=2, label=site)
    ax.set_xlabel(x_col)
    ax.set_ylabel("PageRank score")
    ax.set_title(title)
    ax.legend(ncol=3)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_rank_lines(
    df: pd.DataFrame,
    x_col: str,
    rank_cols: list[str],
    title: str,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.8))
    for rank_col in rank_cols:
        site = rank_col.removesuffix("_rank")
        ax.plot(df[x_col], df[rank_col], marker="o", linewidth=2, label=site)
    ax.set_xlabel(x_col)
    ax.set_ylabel("Rank")
    ax.set_title(title)
    ax.invert_yaxis()
    ax.legend(ncol=3)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_heatmap(
    df: pd.DataFrame,
    value_col: str,
    title: str,
    output_path: Path,
    cmap: str = "YlOrRd",
) -> None:
    pivot = df.pivot(index="eta", columns="gamma", values=value_col).sort_index(ascending=False)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    image = ax.imshow(pivot.to_numpy(), cmap=cmap, aspect="auto")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"{value:g}" for value in pivot.columns])
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([f"{value:g}" for value in pivot.index])
    ax.set_xlabel("gamma")
    ax.set_ylabel("eta")
    ax.set_title(title)

    for row_index, eta in enumerate(pivot.index):
        for col_index, gamma in enumerate(pivot.columns):
            value = pivot.loc[eta, gamma]
            ax.text(col_index, row_index, f"{value:.3f}", ha="center", va="center", fontsize=8)

    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def write_summary(
    equal_row: dict[str, object],
    gamma_df: pd.DataFrame,
    eta_df: pd.DataFrame,
    hybrid_df: pd.DataFrame,
    output_path: Path,
) -> None:
    gamma_last = gamma_df.sort_values("gamma").iloc[-1]
    eta_last = eta_df.sort_values("eta").iloc[-1]
    strongest_concentration = hybrid_df.sort_values("score_concentration_hhi", ascending=False).iloc[0]
    most_changed = hybrid_df.sort_values("rank_spearman_vs_equal").iloc[0]
    nontrivial_hybrid = hybrid_df[(hybrid_df["gamma"] > 0) | (hybrid_df["eta"] > 0)]
    balanced = nontrivial_hybrid.assign(
        balance_score=lambda data: data["rank_spearman_vs_equal"]
        - 4.0 * (data["score_concentration_hhi"] - float(equal_row["score_concentration_hhi"])).abs()
    ).sort_values("balance_score", ascending=False).iloc[0]

    lines = [
        "# PageRank 参数敏感性实验摘要",
        "",
        "## 实验设置",
        "",
        f"- 阻尼系数固定为 alpha = {ALPHA}。",
        "- 结构参数 gamma 和语义参数 eta 的扫描取值为 0、0.5、1、1.5、2、3。",
        "- gamma = 0 表示不放大入度因素；eta = 0 表示不放大语义相似度因素。",
        "- 每组参数都重新构造边权矩阵，再计算 PageRank、排名变化、分数集中度和相对等权模型的 Spearman 秩相关系数。",
        "",
        "## 单参数影响",
        "",
        (
            f"- 只增大 gamma 时，Wikipedia 的分数从 {float(equal_row['Wikipedia_score']):.6f} "
            f"升至 {gamma_last['Wikipedia_score']:.6f}，说明入度权重会明显放大结构中心节点。"
        ),
        (
            f"- 只增大 eta 时，Taobao 的排名从等权模型的第 {int(equal_row['Taobao_rank'])} 名 "
            f"升至第 {int(eta_last['Taobao_rank'])} 名，JD 的排名升至第 {int(eta_last['JD_rank'])} 名，"
            "说明语义相似度会强化同主题节点之间的相互支持。"
        ),
        (
            f"- 当 eta = {eta_last['eta']:g} 时，模型相对等权 PageRank 的秩相关系数降至 "
            f"{eta_last['rank_spearman_vs_equal']:.3f}，排名结构已经发生较大变化。"
        ),
        "",
        "## 双参数共同影响",
        "",
        (
            f"- 分数最集中的组合是 gamma = {strongest_concentration['gamma']:g}, "
            f"eta = {strongest_concentration['eta']:g}，HHI = {strongest_concentration['score_concentration_hhi']:.4f}。"
            "这类设置会让少数节点获得更强优势。"
        ),
        (
            f"- 排名变化最大的组合是 gamma = {most_changed['gamma']:g}, eta = {most_changed['eta']:g}，"
            f"相对等权模型的 Spearman 秩相关系数为 {most_changed['rank_spearman_vs_equal']:.3f}。"
        ),
        (
            f"- 从稳定性和区分度折中看，gamma = {balanced['gamma']:g}, eta = {balanced['eta']:g} "
            "是一组较温和的设置；它既引入了加权信息，又没有让排名完全偏离原始网络结构。"
        ),
        "",
        "## 结论",
        "",
        "gamma 主要控制结构中心性的放大程度，取值越大，Wikipedia、GitHub、ArXiv 等高入度节点越容易保持或扩大优势。eta 主要控制语义团块效应，取值越大，电商类和内容相近的节点越容易被抬升。混合模型中，两类参数不是简单相加，而是在边权归一化后共同决定每个源节点的权重分配，因此较大的 gamma 和 eta 会同时增强中心节点和同主题团块。实际报告中可采用 gamma = 1, eta = 1 作为基准，再用本实验说明参数增大后的趋势。",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    configure_matplotlib()

    adjacency = build_adjacency_matrix(SITES, LINKS)
    link_matrix = adjacency.to_numpy(dtype=float)
    site_names = adjacency.index.to_list()
    personalization = np.full(len(site_names), 1.0 / len(site_names))
    similarity = build_similarity_matrix(site_names)

    equal_scores, equal_iterations = run_model(build_equal_weight_matrix(link_matrix), personalization)
    equal_ranks = rank_vector(equal_scores)
    equal_row = model_row("equal", None, None, site_names, equal_scores, equal_iterations, equal_ranks)

    rows: list[dict[str, object]] = [equal_row]

    for gamma in PARAMETER_VALUES:
        scores, iterations = run_model(build_indegree_weight_matrix(link_matrix, gamma), personalization)
        rows.append(model_row("indegree", gamma, None, site_names, scores, iterations, equal_ranks))

    for eta in PARAMETER_VALUES:
        scores, iterations = run_model(build_similarity_weight_matrix(link_matrix, similarity, eta), personalization)
        rows.append(model_row("similarity", None, eta, site_names, scores, iterations, equal_ranks))

    for gamma in PARAMETER_VALUES:
        for eta in PARAMETER_VALUES:
            scores, iterations = run_model(build_hybrid_weight_matrix(link_matrix, similarity, gamma, eta), personalization)
            rows.append(model_row("hybrid", gamma, eta, site_names, scores, iterations, equal_ranks))

    result_df = pd.DataFrame(rows)
    result_df.to_csv(OUTPUT_DIR / "parameter_sensitivity_summary.csv", index=False, encoding="utf-8-sig")

    gamma_df = result_df[result_df["model"] == "indegree"].sort_values("gamma")
    eta_df = result_df[result_df["model"] == "similarity"].sort_values("eta")
    hybrid_df = result_df[result_df["model"] == "hybrid"].sort_values(["gamma", "eta"])
    hybrid_df.to_csv(OUTPUT_DIR / "hybrid_parameter_grid.csv", index=False, encoding="utf-8-sig")

    score_cols = ["Wikipedia_score", "GitHub_score", "ArXiv_score", "Amazon_score", "Taobao_score", "JD_score"]
    rank_cols = ["Wikipedia_rank", "GitHub_rank", "ArXiv_rank", "Amazon_rank", "Taobao_rank", "JD_rank"]
    plot_single_parameter_lines(
        gamma_df,
        "gamma",
        score_cols,
        "In-degree Parameter gamma: Score Sensitivity",
        OUTPUT_DIR / "gamma_score_sensitivity.png",
    )
    plot_rank_lines(
        gamma_df,
        "gamma",
        rank_cols,
        "In-degree Parameter gamma: Rank Sensitivity",
        OUTPUT_DIR / "gamma_rank_sensitivity.png",
    )
    plot_single_parameter_lines(
        eta_df,
        "eta",
        score_cols,
        "Similarity Parameter eta: Score Sensitivity",
        OUTPUT_DIR / "eta_score_sensitivity.png",
    )
    plot_rank_lines(
        eta_df,
        "eta",
        rank_cols,
        "Similarity Parameter eta: Rank Sensitivity",
        OUTPUT_DIR / "eta_rank_sensitivity.png",
    )
    plot_heatmap(
        hybrid_df,
        "score_concentration_hhi",
        "Hybrid Parameters: Score Concentration",
        OUTPUT_DIR / "hybrid_concentration_heatmap.png",
    )
    plot_heatmap(
        hybrid_df,
        "rank_spearman_vs_equal",
        "Hybrid Parameters: Rank Similarity to Equal-weight Model",
        OUTPUT_DIR / "hybrid_rank_correlation_heatmap.png",
        cmap="YlGnBu",
    )
    plot_heatmap(
        hybrid_df,
        "Taobao_rank",
        "Hybrid Parameters: Taobao Rank",
        OUTPUT_DIR / "hybrid_taobao_rank_heatmap.png",
        cmap="YlGnBu_r",
    )

    write_summary(
        equal_row,
        gamma_df,
        eta_df,
        hybrid_df,
        OUTPUT_DIR / "parameter_sensitivity_summary.md",
    )

    print(f"Wrote parameter sensitivity outputs to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

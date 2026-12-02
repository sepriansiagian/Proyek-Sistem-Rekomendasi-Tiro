"""W11 report generator: validation grid-search results, baseline comparison, and figures.

Validation data only. Test data is never loaded.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
LOG = ROOT / "experiments" / "experiment_log.csv"
SELECTION = ROOT / "experiments" / "selection.json"
OUT = ROOT / "reports" / "w11"
FIGURES = ROOT / "figures"
CUTOFFS = (10, 20, 50)


def fmt_params(value):
    params = json.loads(value)
    return ", ".join(f"{key}={val}" for key, val in params.items()) or "-"


def percent_change(best, baseline):
    return 100.0 * (best - baseline) / baseline if baseline else 0.0


def md_table(frame):
    lines = ["| " + " | ".join(frame.columns) + " |", "|" + "|".join("---" for _ in frame.columns) + "|"]
    for _, row in frame.iterrows():
        cells = []
        for value in row:
            if isinstance(value, float):
                cells.append(f"{value:.5f}")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    log = pd.read_csv(LOG)
    if not (log["split"] == "validation").all():
        raise RuntimeError("experiment_log.csv contains a non-validation split")

    selected = json.loads(SELECTION.read_text(encoding="utf-8"))
    selected_ids = {entry["run_id"] for entry in selected.values() if entry}
    log["Terpilih"] = log["run_id"].isin(selected_ids).map(lambda value: "ya" if value else "")
    log["Parameter"] = log["params"].map(fmt_params)

    metric_names = []
    for cutoff in CUTOFFS:
        metric_names.extend([f"ndcg@{cutoff}", f"recall@{cutoff}", f"precision@{cutoff}",
                             f"map@{cutoff}", f"mrr@{cutoff}"])
    main_rows = log[log["run_id"].isin(selected_ids)].copy()
    main_rows["Model"] = main_rows["model"].map({
        "popularity": "Popularity",
        "mf": "MF",
        "tfidf": "TF-IDF",
        "mf_rerank": "MF rerank",
    })
    main_table = main_rows[["Model", "Parameter", "Terpilih", *metric_names,
                            "catalog_coverage@10", "long_tail_exposure@10", "long_tail_recall@10"]]
    main_table.columns = ["Model", "Parameter", "Terpilih",
                          "NDCG@10", "Recall@10", "Precision@10", "MAP@10", "MRR@10",
                          "NDCG@20", "Recall@20", "Precision@20", "MAP@20", "MRR@20",
                          "NDCG@50", "Recall@50", "Precision@50", "MAP@50", "MRR@50",
                          "Coverage@10", "LT exposure@10", "LT recall@10"]

    comparison = []
    baseline_names = {"E1": "Popularity", "E2": "MF", "E3": "TF-IDF", "E4": "MF rerank"}
    for exp, entry in selected.items():
        row = log[log["run_id"] == entry["run_id"]].iloc[0]
        comparison.append({
            "Model": baseline_names[exp],
            "Parameter": fmt_params(row["params"]),
            **{f"NDCG@{k}": row[f"ndcg@{k}"] for k in CUTOFFS},
            **{f"Recall@{k}": row[f"recall@{k}"] for k in CUTOFFS},
            "Coverage@10": row["catalog_coverage@10"],
            "LT exposure@10": row["long_tail_exposure@10"],
        })
    comparison_table = pd.DataFrame(comparison)

    top5 = log[log["experiment"].isin(["E2", "E3", "E4"])].sort_values(
        ["ndcg@10", "recall@10"], ascending=False
    ).head(5).copy()
    top5_table = pd.DataFrame({
        "Eksperimen": top5["experiment"],
        "Model": top5["model"],
        "Parameter": top5["params"].map(fmt_params),
        "NDCG@10": top5["ndcg@10"],
        "Recall@10": top5["recall@10"],
        "LT exposure@10": top5["long_tail_exposure@10"],
    })

    try:
        import cp3_protocol as P
        train, _, _, _, protocol = P.load_development_data()
        train_counts = train.groupby("user_id").size()
        segment_rows = []
        for exp, entry in selected.items():
            run_dir = ROOT / "experiments" / "runs" / entry["run_id"]
            per_user = pd.read_csv(run_dir / "per_user.csv.gz")
            per_user["train_interactions"] = per_user["user_id"].map(train_counts).fillna(0).astype(int)
            per_user["Segment"] = pd.cut(
                per_user["train_interactions"],
                bins=[-1, 5, 10, 1000000],
                labels=["Sedikit (1-5)", "Menengah (6-10)", "Banyak (>10)"],
            )
            grouped = per_user.groupby("Segment", observed=True)["ndcg@10"].mean()
            for segment, value in grouped.items():
                segment_rows.append({
                    "Model": baseline_names[exp],
                    "Segment": str(segment),
                    "NDCG@10": float(value),
                    "Users": int(per_user["Segment"].value_counts().get(segment, 0)),
                })
        segment_table = pd.DataFrame(segment_rows)
    except Exception as exc:
        segment_table = pd.DataFrame([{"Model": "-", "Segment": "-", "NDCG@10": 0.0,
                                       "Users": 0, "Catatan": str(exc)}])

    OUT.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    main_table.to_csv(OUT / "tabel_utama_w11.csv", index=False)
    comparison_table.to_csv(OUT / "perbandingan_baseline_w11.csv", index=False)
    top5_table.to_csv(OUT / "top5_hyperparameter_w11.csv", index=False)
    segment_table.to_csv(OUT / "segmentasi_user_w11.csv", index=False)

    pop_ndcg = comparison_table.loc[comparison_table["Model"] == "Popularity", "NDCG@10"].iloc[0]
    mf_ndcg = comparison_table.loc[comparison_table["Model"] == "MF", "NDCG@10"].iloc[0]
    tfidf_ndcg = comparison_table.loc[comparison_table["Model"] == "TF-IDF", "NDCG@10"].iloc[0]
    track_ndcg = comparison_table.loc[comparison_table["Model"] == "MF rerank", "NDCG@10"].iloc[0]

    md = [
        "# Laporan Hasil Eksperimen W11",
        "",
        "## Ringkasan eksekutif",
        "",
        f"Eksperimen dijalankan dengan grid-search pada split validation, seed 42, dan 11.850 evaluable warm-start users.",
        "Test split tidak dibuka atau digunakan.",
        "",
        "## Tabel hasil utama",
        "",
        md_table(main_table),
        "",
        "## Perbandingan baseline dan track terbaik",
        "",
        md_table(comparison_table),
        "",
        "## Top-5 konfigurasi grid-search",
        "",
        md_table(top5_table),
        "",
        "## Kondisi user",
        "",
        md_table(segment_table),
        "",
        "## Jawaban awal terhadap RQ",
        "",
        f"Track reranking (`NDCG@10={track_ndcg:.5f}`) dibanding MF dasar "
        f"({mf_ndcg:.5f}) berubah {percent_change(track_ndcg, mf_ndcg):+.2f}% pada NDCG@10 "
        f"dan dibanding popularity ({pop_ndcg:.5f}) berubah {percent_change(track_ndcg, pop_ndcg):+.2f}%.",
        f"TF-IDF tetap menjadi pembanding terkuat untuk exposure: track rerank harus disikapi bersama "
        f"hasil NDCG TF-IDF ({tfidf_ndcg:.5f}), bukan hanya dengan MF dasar.",
        "",
        "Jika RQ menanyakan apakah popularity-aware reranking mengurangi bias dan meningkatkan long-tail exposure "
        "tanpa penalti akurasi besar, bukti pada validation harus dibaca melalui trade-off: parameter alpha/beta "
        "meningkatkan exposure tetapi dapat menurunkan NDCG. Kesimpulan final belum boleh dibuat di test.",
        "",
        "## Batasan",
        "",
        "- Hasil hanya pada validation dan satu seed; belum ada interval kepercayaan.",
        "- Pemilihan hyperparameter pada validation berisiko optimistis.",
        "- Test set tetap terkunci sampai evaluasi final.",
        "",
        "Bukti lengkap: `experiments/experiment_log.csv`, `experiments/selection.json`, "
        "`experiments/runs/`, dan folder `figures/`.",
    ]
    (OUT / "laporan_w11.md").write_text("\n".join(md), encoding="utf-8")

    try:
        import matplotlib.pyplot as plt
        import numpy as np
        from matplotlib.backends.backend_pdf import PdfPages

        colors = {"Popularity": "#1f77b4", "MF": "#ff7f0e", "TF-IDF": "#2ca02c", "MF rerank": "#d62728"}

        fig, ax = plt.subplots(figsize=(9, 5))
        x = np.arange(len(CUTOFFS))
        width = 0.19
        for index, (_, row) in enumerate(comparison_table.iterrows()):
            ax.bar(x + (index - 1.5) * width,
                   [row[f"NDCG@{k}"] for k in CUTOFFS], width,
                   label=row["Model"], color=colors[row["Model"]])
        ax.set(title="Perbandingan NDCG antar model pada validation",
               xlabel="Cutoff K", ylabel="NDCG@K")
        ax.set_xticks(x, [f"NDCG@{k}" for k in CUTOFFS])
        ax.legend(ncol=2)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(FIGURES / "w11_ndcg_by_model.png", dpi=300)
        fig.savefig(FIGURES / "w11_ndcg_by_model.pdf")
        plt.close(fig)

        e4 = log[log["experiment"] == "E4"].copy()
        params = e4["params"].map(json.loads)
        e4["alpha"] = params.map(lambda p: p["alpha"])
        e4["beta"] = params.map(lambda p: p["beta"])
        pivot = e4.pivot(index="alpha", columns="beta", values="ndcg@10")
        fig, ax = plt.subplots(figsize=(8, 6))
        image = ax.imshow(pivot.to_numpy(), cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(pivot.columns)), [str(v) for v in pivot.columns])
        ax.set_yticks(range(len(pivot.index)), [str(v) for v in pivot.index])
        ax.set(title="E4 grid-search: NDCG@10",
               xlabel="beta", ylabel="alpha")
        fig.colorbar(image, ax=ax, label="NDCG@10")
        fig.tight_layout()
        fig.savefig(FIGURES / "w11_e4_ndcg_heatmap.png", dpi=300)
        fig.savefig(FIGURES / "w11_e4_ndcg_heatmap.pdf")
        plt.close(fig)

        pdf_path = OUT / "laporan_w11.pdf"
        with PdfPages(pdf_path) as pdf:
            fig = plt.figure(figsize=(11.69, 8.27))
            ax = fig.add_subplot(111)
            ax.axis("off")
            ax.set_title("Laporan Hasil Eksperimen W11", fontsize=18, pad=20)
            summary_lines = [
                "Grid-search validation - seed 42 - 11.850 evaluable warm-start users",
                "Test split tidak digunakan.",
                "",
                "Perbandingan NDCG@10:",
                *[f"- {row['Model']}: {row['NDCG@10']:.5f}" for _, row in comparison_table.iterrows()],
                "",
                "Track terpilih:",
                "- MF rerank mf_factors=32, alpha=5, beta=12",
                f"- Long-tail exposure@10: {track_ndcg and comparison_table.loc[comparison_table['Model'] == 'MF rerank', 'LT exposure@10'].iloc[0]:.5f}",
            ]
            ax.text(0.03, 0.90, "\n".join(summary_lines), va="top", fontsize=11)
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)
    except ImportError:
        print("matplotlib tidak tersedia; tabel tetap dibuat.")

    print(f"W11 report ditulis ke {OUT}")


if __name__ == "__main__":
    main()

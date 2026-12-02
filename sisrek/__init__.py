"""sisrek — Sistem Rekomendasi package untuk Track C: Bias Popularitas & Long Tail.

Modul utama:
    config  — konstanta protokol (seed, cutoff, path file)
    data    — loader dataset dan Protocol dataclass
    metrics — Recall@K, NDCG@K, Coverage, Long-Tail metrics
    models  — Popularity, PureSVD MF, TF-IDF CBF, Hybrid
    rerank  — popularity-aware reranking
    runner  — eksekusi grid eksperimen dan pencatatan log
"""

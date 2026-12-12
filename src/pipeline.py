"""
Pipeline Analisis Data Mining & Visualisasi:
Segmentasi Nasabah Kartu Kredit Menggunakan PCA, K-Means, Agglomerative Clustering, dan GMM.
Dataset: Credit Card Dataset for Clustering (CC GENERAL.csv)
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_samples,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

# Konfigurasi gaya plot publikasi
sns.set_theme(style="whitegrid", context="notebook", palette="deep")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["axes.edgecolor"] = "#cccccc"

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "CC GENERAL.csv"
CLEAN_XLSX_PATH = BASE_DIR / "data" / "cc_clean.xlsx"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"

CLUSTER_NAMES = {
    0: "High-Balance Cash-Advance & Spenders",
    1: "Prime VIP Big Spenders",
    2: "Low-Activity / Dormant Users",
    3: "Pure Cash-Advance Seekers",
    4: "Moderate One-Off Shoppers",
    5: "Consistent Installment Shoppers",
}

CLUSTER_RECOMMENDATIONS = {
    0: "Tawarkan restrukturisasi cicilan tetap (balance conversion), edukasi manajemen kredit, serta batas cash advance terkontrol untuk menekan risiko gagal bayar.",
    1: "Berikan program loyalitas eksklusif, cashback premium, kenaikan limit kredit, dan reward perjalanan untuk mempertahankan transaksi tinggi.",
    2: "Luncurkan kampanye reaktivasi (welcome-back promo, bebas iuran tahunan bersyarat, atau cashback transaksi pertama) guna mendorong penggunaan kartu.",
    3: "Tawarkan produk pinjaman personal berbunga lebih rendah daripada cash advance serta promo transaksi ritel agar penggunaan beralih ke merchant.",
    4: "Berikan promo cicilan 0% untuk pembelian bernilai sedang-besar dan penawaran bundling merchant guna meningkatkan frekuensi transaksi.",
    5: "Perkuat kemitraan cicilan 0% di e-commerce/merchant favorit dan tawarkan cross-sell kartu tambahan atau asuransi tagihan.",
}


def ensure_dirs() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)


def load_and_preprocess(data_path: Path = DATA_PATH) -> dict:
    """Tahap 1: Memuat dataset, cek duplikat, imputasi median, deteksi outlier, log1p, dan StandardScaler."""
    df_raw = pd.read_csv(data_path)
    missing_before = df_raw.isnull().sum()
    n_duplicates = int(df_raw.duplicated().sum())

    cust_ids = df_raw["CUST_ID"].copy()
    df_clean = df_raw.drop(columns=["CUST_ID"]).copy()

    # Imputasi median karena distribusi CREDIT_LIMIT dan MINIMUM_PAYMENTS sangat skewed kanan
    medians = {}
    for col in ["CREDIT_LIMIT", "MINIMUM_PAYMENTS"]:
        med_val = float(df_clean[col].median())
        medians[col] = med_val
        df_clean[col] = df_clean[col].fillna(med_val)

    missing_after = df_clean.isnull().sum()

    # Deteksi outlier dengan metode IQR (dicatat, tidak dihapus agar segmen VIP/high-spender tetap terjaga)
    outlier_summary = []
    for col in df_clean.columns:
        q1 = df_clean[col].quantile(0.25)
        q3 = df_clean[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        n_out = int(((df_clean[col] < lower) | (df_clean[col] > upper)).sum())
        outlier_summary.append({
            "Feature": col,
            "Q1": round(float(q1), 4),
            "Median": round(float(df_clean[col].median()), 4),
            "Q3": round(float(q3), 4),
            "IQR": round(float(iqr), 4),
            "Outlier_Count": n_out,
            "Outlier_Pct": round(100.0 * n_out / len(df_clean), 2),
            "Skewness_Before": round(float(df_clean[col].skew()), 4),
        })
    outlier_df = pd.DataFrame(outlier_summary)

    # Transformasi log1p pada fitur non-negatif dengan |skewness| > 1 (kecuali TENURE)
    skewed_cols = [
        c for c in df_clean.columns
        if abs(df_clean[c].skew()) > 1.0 and df_clean[c].min() >= 0 and c != "TENURE"
    ]
    df_log = df_clean.copy()
    for col in skewed_cols:
        df_log[col] = np.log1p(df_log[col])

    for i, row in outlier_df.iterrows():
        col = row["Feature"]
        outlier_df.loc[i, "Skewness_After_Log1p"] = round(float(df_log[col].skew()), 4)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df_log)
    df_scaled = pd.DataFrame(X_scaled, columns=df_clean.columns)

    return {
        "df_raw": df_raw,
        "cust_ids": cust_ids,
        "df_clean": df_clean,
        "df_log": df_log,
        "df_scaled": df_scaled,
        "X_scaled": X_scaled,
        "scaler": scaler,
        "medians": medians,
        "skewed_cols": skewed_cols,
        "missing_before": missing_before,
        "missing_after": missing_after,
        "n_duplicates": n_duplicates,
        "outlier_df": outlier_df,
    }


def compute_summary_statistics_and_eda(prep: dict) -> pd.DataFrame:
    """Tahap 2: Statistik deskriptif dan visualisasi EDA."""
    df_clean = prep["df_clean"]
    df_log = prep["df_log"]
    outlier_df = prep["outlier_df"]

    desc = df_clean.describe(percentiles=[0.25, 0.5, 0.75]).T
    desc["skewness"] = df_clean.skew()
    desc["kurtosis"] = df_clean.kurtosis()
    desc = desc.merge(
        outlier_df[["Feature", "Outlier_Count", "Outlier_Pct", "Skewness_After_Log1p"]],
        left_index=True,
        right_on="Feature",
    ).set_index("Feature")
    desc.to_csv(OUTPUT_DIR / "summary_statistics.csv")

    # Plot 1: Perbandingan distribusi sebelum vs sesudah log1p pada 6 fitur utama
    key_feats = [
        "BALANCE", "PURCHASES", "ONEOFF_PURCHASES",
        "CASH_ADVANCE", "CREDIT_LIMIT", "PAYMENTS",
    ]
    fig, axes = plt.subplots(len(key_feats), 2, figsize=(12, 16))
    for idx, col in enumerate(key_feats):
        sns.histplot(df_clean[col], bins=40, kde=True, ax=axes[idx, 0], color="#2b5c8f")
        axes[idx, 0].set_title(f"{col} — Sebelum Transformasi (Skew={df_clean[col].skew():.2f})")
        axes[idx, 0].set_xlabel("")

        sns.histplot(df_log[col], bins=40, kde=True, ax=axes[idx, 1], color="#1f9e89")
        axes[idx, 1].set_title(f"{col} — Setelah log1p (Skew={df_log[col].skew():.2f})")
        axes[idx, 1].set_xlabel("")

    plt.suptitle("Perbandingan Distribusi Fitur Utama Sebelum & Sesudah Transformasi log1p", fontsize=14, fontweight="bold", y=1.005)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "01_distribusi_sebelum_sesudah_log1p.png", bbox_inches="tight")
    plt.close(fig)

    # Plot 2: Heatmap Korelasi Pearson
    corr = df_clean.corr()
    fig, ax = plt.subplots(figsize=(13, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        square=True,
        linewidths=0.5,
        annot_kws={"size": 7.5},
        ax=ax,
    )
    ax.set_title("Heatmap Korelasi Pearson Antar Fitur Nasabah Kartu Kredit", fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "02_correlation_heatmap.png", bbox_inches="tight")
    plt.close(fig)

    # Plot 3: Boxplot fitur moneter (skala log1p agar terbaca jelas)
    monetary_cols = [
        "BALANCE", "PURCHASES", "ONEOFF_PURCHASES",
        "INSTALLMENTS_PURCHASES", "CASH_ADVANCE",
        "CREDIT_LIMIT", "PAYMENTS", "MINIMUM_PAYMENTS",
    ]
    fig, ax = plt.subplots(figsize=(12, 6))
    sns.boxplot(data=df_log[monetary_cols], orient="h", palette="viridis", ax=ax)
    ax.set_title("Boxplot Sebaran Fitur Moneter (Skala log1p)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Nilai log1p")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "03_boxplot_fitur_moneter.png", bbox_inches="tight")
    plt.close(fig)

    return desc


def run_feature_extraction_and_selection(prep: dict, n_components: int = 6) -> dict:
    """Tahap 3: Feature Extraction menggunakan PCA & analisis varians / loadings."""
    X_scaled = prep["X_scaled"]
    feature_names = list(prep["df_clean"].columns)

    pca_full = PCA(random_state=42)
    pca_full.fit(X_scaled)

    var_df = pd.DataFrame({
        "Component": [f"PC{i}" for i in range(1, len(feature_names) + 1)],
        "Explained_Variance_Ratio": pca_full.explained_variance_ratio_,
        "Cumulative_Variance_Ratio": np.cumsum(pca_full.explained_variance_ratio_),
        "Eigenvalue": pca_full.explained_variance_,
    })
    var_df.to_csv(OUTPUT_DIR / "pca_variance.csv", index=False)

    pca_model = PCA(n_components=n_components, random_state=42)
    X_pca = pca_model.fit_transform(X_scaled)

    loadings = pd.DataFrame(
        pca_model.components_.T,
        index=feature_names,
        columns=[f"PC{i}" for i in range(1, n_components + 1)],
    )
    loadings.to_csv(OUTPUT_DIR / "pca_loadings.csv")

    # Plot 4: Scree Plot & Cumulative Explained Variance
    fig, ax1 = plt.subplots(figsize=(10, 5.5))
    x_idx = np.arange(1, len(feature_names) + 1)
    ax1.bar(x_idx, var_df["Explained_Variance_Ratio"] * 100, alpha=0.75, color="#3b75af", label="Varians Individual (%)")
    ax1.set_xlabel("Principal Component")
    ax1.set_ylabel("Varians Dijelaskan (%)", color="#3b75af")
    ax1.set_xticks(x_idx)

    ax2 = ax1.twinx()
    ax2.plot(x_idx, var_df["Cumulative_Variance_Ratio"] * 100, color="#d62728", marker="o", linewidth=2, label="Varians Kumulatif (%)")
    ax2.axhline(80, color="gray", linestyle="--", linewidth=1.2, label="Ambang Batas 80%")
    ax2.axvline(n_components, color="#2ca02c", linestyle=":", linewidth=1.8, label=f"Dipilih: {n_components} PC ({var_df.loc[n_components-1, 'Cumulative_Variance_Ratio']*100:.2f}%)")
    ax2.set_ylabel("Varians Kumulatif (%)", color="#d62728")
    ax2.set_ylim(0, 105)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="center right")
    plt.title("Scree Plot & Varians Kumulatif PCA (17 Fitur -> 6 Komponen Utama)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "04_pca_scree_plot.png", bbox_inches="tight")
    plt.close(fig)

    # Plot 5: Heatmap PCA Loadings
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(loadings, annot=True, fmt=".2f", cmap="coolwarm", center=0, linewidths=0.5, ax=ax)
    ax.set_title("Matriks PCA Loadings (Kontribusi Fitur ke 6 Komponen Utama)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "05_pca_loadings_heatmap.png", bbox_inches="tight")
    plt.close(fig)

    return {
        "pca_full": pca_full,
        "pca_model": pca_model,
        "X_pca": X_pca,
        "var_df": var_df,
        "loadings": loadings,
    }


def evaluate_k_range(X_pca: np.ndarray, k_min: int = 2, k_max: int = 10) -> pd.DataFrame:
    """Mencari jumlah cluster optimal k=2..10 pada K-Means, Agglomerative, dan GMM."""
    rows = []
    for k in range(k_min, k_max + 1):
        km = KMeans(n_clusters=k, random_state=42, n_init=20)
        km_labels = km.fit_predict(X_pca)

        agg = AgglomerativeClustering(n_clusters=k, linkage="ward")
        agg_labels = agg.fit_predict(X_pca)

        gmm = GaussianMixture(n_components=k, covariance_type="full", random_state=42, n_init=5)
        gmm_labels = gmm.fit_predict(X_pca)

        for name, labels, extra in [
            ("K-Means", km_labels, float(km.inertia_)),
            ("Agglomerative (Ward)", agg_labels, np.nan),
            ("Gaussian Mixture (GMM)", gmm_labels, float(gmm.bic(X_pca))),
        ]:
            rows.append({
                "Model": name,
                "k": k,
                "Inertia_or_BIC": extra,
                "Silhouette_Score": float(silhouette_score(X_pca, labels)),
                "Davies_Bouldin_Index": float(davies_bouldin_score(X_pca, labels)),
                "Calinski_Harabasz_Index": float(calinski_harabasz_score(X_pca, labels)),
            })

    eval_df = pd.DataFrame(rows)
    eval_df.to_csv(OUTPUT_DIR / "model_evaluation_k2_to_k10.csv", index=False)

    # Plot 6: Evaluasi k optimal (Elbow, Silhouette, DBI, CHI)
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    km_df = eval_df[eval_df["Model"] == "K-Means"]

    axes[0, 0].plot(km_df["k"], km_df["Inertia_or_BIC"], marker="o", linewidth=2, color="#1f77b4")
    axes[0, 0].axvline(6, color="red", linestyle="--", alpha=0.8, label="Optimal k=6")
    axes[0, 0].set_title("Elbow Method (K-Means Inertia / WCSS)")
    axes[0, 0].set_xlabel("Jumlah Cluster (k)")
    axes[0, 0].set_ylabel("Inertia")
    axes[0, 0].legend()

    for model_name, grp in eval_df.groupby("Model"):
        axes[0, 1].plot(grp["k"], grp["Silhouette_Score"], marker="o", linewidth=2, label=model_name)
        axes[1, 0].plot(grp["k"], grp["Davies_Bouldin_Index"], marker="s", linewidth=2, label=model_name)
        axes[1, 1].plot(grp["k"], grp["Calinski_Harabasz_Index"], marker="^", linewidth=2, label=model_name)

    axes[0, 1].axvline(6, color="red", linestyle="--", alpha=0.7)
    axes[0, 1].set_title("Silhouette Score (Lebih Tinggi = Lebih Baik)")
    axes[0, 1].set_xlabel("Jumlah Cluster (k)")
    axes[0, 1].set_ylabel("Silhouette Score")
    axes[0, 1].legend()

    axes[1, 0].axvline(6, color="red", linestyle="--", alpha=0.7)
    axes[1, 0].set_title("Davies-Bouldin Index (Lebih Rendah = Lebih Baik)")
    axes[1, 0].set_xlabel("Jumlah Cluster (k)")
    axes[1, 0].set_ylabel("DBI")
    axes[1, 0].legend()

    axes[1, 1].axvline(6, color="red", linestyle="--", alpha=0.7)
    axes[1, 1].set_title("Calinski-Harabasz Index (Lebih Tinggi = Lebih Baik)")
    axes[1, 1].set_xlabel("Jumlah Cluster (k)")
    axes[1, 1].set_ylabel("CHI")
    axes[1, 1].legend()

    plt.suptitle("Evaluasi Penentuan Jumlah Cluster Optimal & Perbandingan Algoritma (k = 2 s.d. 10)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "06_optimal_k_evaluation.png", bbox_inches="tight")
    plt.close(fig)

    return eval_df


def train_and_compare_models(prep: dict, pca_res: dict, optimal_k: int = 6) -> dict:
    """Tahap 4 & 5: Pelatihan 3 model pada k=6, dendrogram, visualisasi cluster, dan profiling segmen."""
    X_pca = pca_res["X_pca"]
    df_clean = prep["df_clean"]
    df_scaled = prep["df_scaled"]

    # Fit 3 model pada k = optimal_k
    kmeans_model = KMeans(n_clusters=optimal_k, random_state=42, n_init=20)
    km_labels = kmeans_model.fit_predict(X_pca)

    agg_model = AgglomerativeClustering(n_clusters=optimal_k, linkage="ward")
    agg_labels = agg_model.fit_predict(X_pca)

    gmm_model = GaussianMixture(n_components=optimal_k, covariance_type="full", random_state=42, n_init=5)
    gmm_labels = gmm_model.fit_predict(X_pca)

    # Tabel perbandingan final k=6
    comparison = pd.DataFrame([
        {
            "Model": "K-Means",
            "k": optimal_k,
            "Silhouette_Score": round(float(silhouette_score(X_pca, km_labels)), 4),
            "Davies_Bouldin_Index": round(float(davies_bouldin_score(X_pca, km_labels)), 4),
            "Calinski_Harabasz_Index": round(float(calinski_harabasz_score(X_pca, km_labels)), 2),
        },
        {
            "Model": "Agglomerative (Ward)",
            "k": optimal_k,
            "Silhouette_Score": round(float(silhouette_score(X_pca, agg_labels)), 4),
            "Davies_Bouldin_Index": round(float(davies_bouldin_score(X_pca, agg_labels)), 4),
            "Calinski_Harabasz_Index": round(float(calinski_harabasz_score(X_pca, agg_labels)), 2),
        },
        {
            "Model": "Gaussian Mixture (GMM)",
            "k": optimal_k,
            "Silhouette_Score": round(float(silhouette_score(X_pca, gmm_labels)), 4),
            "Davies_Bouldin_Index": round(float(davies_bouldin_score(X_pca, gmm_labels)), 4),
            "Calinski_Harabasz_Index": round(float(calinski_harabasz_score(X_pca, gmm_labels)), 2),
        },
    ])
    comparison.to_csv(OUTPUT_DIR / "model_comparison_k6.csv", index=False)

    # Plot 7: Dendrogram Agglomerative Hierarchical Clustering (sampel 1.500 teratas terstratifikasi/acak agar jelas)
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(X_pca), size=1500, replace=False)
    Z = linkage(X_pca[sample_idx], method="ward")
    fig, ax = plt.subplots(figsize=(12, 5.5))
    dendrogram(Z, truncate_mode="lastp", p=30, leaf_rotation=90, leaf_font_size=8, show_contracted=True, ax=ax)
    ax.set_title("Dendrogram Agglomerative Hierarchical Clustering (Ward Linkage, Sampel n=1.500)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Ukuran Cluster / Indeks Sampel")
    ax.set_ylabel("Jarak Ward (Euclidean)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "07_dendrogram_ward.png", bbox_inches="tight")
    plt.close(fig)

    # Plot 8: Perbandingan Visualisasi 3 Model di Ruang PCA 2D (PC1 vs PC2)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    for ax, (title, lbls) in zip(
        axes,
        [
            (f"K-Means (k={optimal_k}, Sil={comparison.loc[0, 'Silhouette_Score']:.3f})", km_labels),
            (f"Agglomerative Ward (k={optimal_k}, Sil={comparison.loc[1, 'Silhouette_Score']:.3f})", agg_labels),
            (f"GMM (k={optimal_k}, Sil={comparison.loc[2, 'Silhouette_Score']:.3f})", gmm_labels),
        ],
    ):
        scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=lbls, cmap="tab10", s=10, alpha=0.6)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xlabel("PC1 (Aktivitas Belanja & Transaksi)")
        ax.set_ylabel("PC2 (Saldo & Cash Advance)")
        ax.legend(*scatter.legend_elements(), title="Cluster", loc="best", fontsize=8)

    plt.suptitle("Perbandingan Sebaran Segmen Nasabah pada Proyeksi PCA 2D", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "08_cluster_pca_comparison.png", bbox_inches="tight")
    plt.close(fig)

    # Plot 9: Silhouette Plot detail untuk model terbaik (K-Means k=6)
    sil_vals = silhouette_samples(X_pca, km_labels)
    fig, ax = plt.subplots(figsize=(9, 6))
    y_lower = 10
    colors = plt.cm.tab10(np.linspace(0, 0.9, optimal_k))
    for i in range(optimal_k):
        ith_sil = np.sort(sil_vals[km_labels == i])
        size_i = ith_sil.shape[0]
        y_upper = y_lower + size_i
        ax.fill_betweenx(np.arange(y_lower, y_upper), 0, ith_sil, facecolor=colors[i], edgecolor=colors[i], alpha=0.75)
        ax.text(-0.08, y_lower + 0.5 * size_i, f"C{i} (n={size_i})", fontsize=9, fontweight="bold")
        y_lower = y_upper + 10

    avg_sil = float(silhouette_score(X_pca, km_labels))
    ax.axvline(x=avg_sil, color="red", linestyle="--", linewidth=1.5, label=f"Rata-rata Silhouette = {avg_sil:.4f}")
    ax.set_title("Silhouette Plot Detail — Model Terbaik K-Means (k = 6)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Koefisien Silhouette")
    ax.set_ylabel("Cluster")
    ax.set_yticks([])
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "09_silhouette_detail_kmeans.png", bbox_inches="tight")
    plt.close(fig)

    # Feature Importance Surrogate (Random Forest memprediksi cluster K-Means untuk melihat fitur pembeda terpenting)
    rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    rf.fit(df_clean, km_labels)
    feat_imp = pd.DataFrame({
        "Feature": df_clean.columns,
        "Importance": rf.feature_importances_,
    }).sort_values("Importance", ascending=False)
    feat_imp.to_csv(OUTPUT_DIR / "feature_importance_surrogate.csv", index=False)

    # Profiling Cluster (menggunakan nilai asli + z-score)
    df_clustered = df_clean.copy()
    df_clustered.insert(0, "CUST_ID", prep["cust_ids"])
    df_clustered["Cluster"] = km_labels
    df_clustered["Segment_Name"] = df_clustered["Cluster"].map(CLUSTER_NAMES)

    profile_mean = df_clustered.groupby(["Cluster", "Segment_Name"])[df_clean.columns].mean().round(3)
    profile_counts = df_clustered.groupby("Cluster").size().rename("Customer_Count")
    profile_pct = (profile_counts / len(df_clustered) * 100).round(2).rename("Percentage")
    profile_summary = profile_mean.reset_index().merge(profile_counts.reset_index(), on="Cluster").merge(profile_pct.reset_index(), on="Cluster")
    profile_summary.to_csv(OUTPUT_DIR / "cluster_profiles.csv", index=False)

    # Heatmap Z-Score Profil Cluster
    z_profile = df_scaled.assign(Cluster=km_labels).groupby("Cluster").mean()
    z_profile.index = [f"C{c}: {CLUSTER_NAMES[c]}" for c in z_profile.index]
    fig, ax = plt.subplots(figsize=(14, 6.5))
    sns.heatmap(z_profile, annot=True, fmt=".2f", cmap="RdYlGn", center=0, linewidths=0.5, annot_kws={"size": 8}, ax=ax)
    ax.set_title("Heatmap Profil Segmen Nasabah (Rata-Rata Z-Score per Fitur)", fontsize=13, fontweight="bold")
    plt.xticks(rotation=35, ha="right")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "10_cluster_profile_heatmap.png", bbox_inches="tight")
    plt.close(fig)

    # Radar Chart fitur kunci per cluster (normalisasi min-max antar rata-rata cluster)
    radar_cols = [
        "BALANCE", "PURCHASES", "ONEOFF_PURCHASES",
        "INSTALLMENTS_PURCHASES", "CASH_ADVANCE",
        "PURCHASES_FREQUENCY", "CREDIT_LIMIT", "PRC_FULL_PAYMENT",
    ]
    radar_raw = df_clustered.groupby("Cluster")[radar_cols].mean()
    radar_norm = (radar_raw - radar_raw.min()) / (radar_raw.max() - radar_raw.min() + 1e-9)

    angles = np.linspace(0, 2 * np.pi, len(radar_cols), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))
    for c in range(optimal_k):
        vals = radar_norm.loc[c].tolist()
        vals += vals[:1]
        ax.plot(angles, vals, linewidth=2, label=f"C{c}: {CLUSTER_NAMES[c]}")
        ax.fill(angles, vals, alpha=0.08)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(radar_cols, fontsize=9)
    ax.set_yticklabels([])
    ax.set_title("Radar Chart Perbandingan Karakteristik 6 Segmen Nasabah", fontsize=13, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=8.5)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "11_cluster_radar_chart.png", bbox_inches="tight")
    plt.close(fig)

    # Uji Stabilitas (Adjusted Rand Index antar 5 random seed berbeda untuk K-Means)
    ari_scores = []
    for seed in [0, 7, 21, 99, 123]:
        lbl_seed = KMeans(n_clusters=optimal_k, random_state=seed, n_init=20).fit_predict(X_pca)
        ari_scores.append(float(adjusted_rand_score(km_labels, lbl_seed)))

    return {
        "kmeans_model": kmeans_model,
        "agg_model": agg_model,
        "gmm_model": gmm_model,
        "km_labels": km_labels,
        "agg_labels": agg_labels,
        "gmm_labels": gmm_labels,
        "comparison": comparison,
        "feat_imp": feat_imp,
        "df_clustered": df_clustered,
        "profile_summary": profile_summary,
        "ari_mean": float(np.mean(ari_scores)),
        "ari_min": float(np.min(ari_scores)),
    }


def export_excel_and_artifacts(prep: dict, pca_res: dict, model_res: dict) -> None:
    """Menyimpan dataset bersih (.xlsx), model artifacts (.pkl), dan laporan teks ringkas."""
    df_clean_export = prep["df_clean"].copy()
    df_clean_export.insert(0, "CUST_ID", prep["cust_ids"])

    with pd.ExcelWriter(CLEAN_XLSX_PATH, engine="openpyxl") as writer:
        df_clean_export.to_excel(writer, sheet_name="Clean_Data", index=False)
        model_res["df_clustered"].to_excel(writer, sheet_name="Clustered_Data", index=False)
        model_res["profile_summary"].to_excel(writer, sheet_name="Cluster_Profiles", index=False)

    # Simpan artifacts untuk Streamlit app.py
    artifacts = {
        "medians": prep["medians"],
        "skewed_cols": prep["skewed_cols"],
        "feature_names": list(prep["df_clean"].columns),
        "scaler": prep["scaler"],
        "pca_model": pca_res["pca_model"],
        "kmeans_model": model_res["kmeans_model"],
        "gmm_model": model_res["gmm_model"],
        "cluster_names": CLUSTER_NAMES,
        "cluster_recommendations": CLUSTER_RECOMMENDATIONS,
    }
    with open(MODEL_DIR / "clustering_artifacts.pkl", "wb") as f:
        pickle.dump(artifacts, f)

    report = {
        "dataset_shape": list(prep["df_raw"].shape),
        "n_duplicates": prep["n_duplicates"],
        "missing_before": prep["missing_before"][prep["missing_before"] > 0].to_dict(),
        "medians_imputed": prep["medians"],
        "skewed_log1p_cols": prep["skewed_cols"],
        "pca_n_components": int(pca_res["pca_model"].n_components_),
        "pca_cumulative_variance": round(float(pca_res["var_df"].loc[pca_res["pca_model"].n_components_ - 1, "Cumulative_Variance_Ratio"]), 4),
        "model_comparison_k6": model_res["comparison"].to_dict(orient="records"),
        "kmeans_stability_ari_mean": round(model_res["ari_mean"], 4),
        "kmeans_stability_ari_min": round(model_res["ari_min"], 4),
        "top_5_discriminating_features": model_res["feat_imp"].head(5).to_dict(orient="records"),
    }
    with open(OUTPUT_DIR / "analysis_summary.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)


def main() -> None:
    ensure_dirs()
    print("[1/5] Memuat dan melakukan preprocessing data...")
    prep = load_and_preprocess()

    print("[2/5] Menghitung summary statistics dan membuat visualisasi EDA...")
    compute_summary_statistics_and_eda(prep)

    print("[3/5] Menjalankan Feature Extraction (PCA)...")
    pca_res = run_feature_extraction_and_selection(prep, n_components=6)

    print("[4/5] Mengevaluasi k=2..10 dan melatih 3 model clustering (k=6)...")
    evaluate_k_range(pca_res["X_pca"], k_min=2, k_max=10)
    model_res = train_and_compare_models(prep, pca_res, optimal_k=6)

    print("[5/5] Mengekspor dataset bersih (.xlsx), model (.pkl), dan laporan JSON...")
    export_excel_and_artifacts(prep, pca_res, model_res)
    print("Selesai! Semua output tersimpan di:", OUTPUT_DIR)


if __name__ == "__main__":
    main()

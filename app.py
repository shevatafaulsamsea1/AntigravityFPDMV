"""
Aplikasi Interaktif Streamlit — Segmentasi Nasabah Kartu Kredit
Final Project Data Mining & Visualisasi
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Segmentasi Nasabah Kartu Kredit | DMV",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "CC GENERAL.csv"
CLEAN_XLSX_PATH = BASE_DIR / "data" / "cc_clean.xlsx"
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_PATH = BASE_DIR / "models" / "clustering_artifacts.pkl"


@st.cache_resource
def load_artifacts() -> dict:
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_data() -> dict:
    df_raw = pd.read_csv(DATA_PATH)
    df_clustered = pd.read_excel(CLEAN_XLSX_PATH, sheet_name="Clustered_Data")
    df_profiles = pd.read_excel(CLEAN_XLSX_PATH, sheet_name="Cluster_Profiles")
    summary_stats = pd.read_csv(OUTPUT_DIR / "summary_statistics.csv", index_col=0)
    pca_var = pd.read_csv(OUTPUT_DIR / "pca_variance.csv")
    pca_loadings = pd.read_csv(OUTPUT_DIR / "pca_loadings.csv", index_col=0)
    eval_k = pd.read_csv(OUTPUT_DIR / "model_evaluation_k2_to_k10.csv")
    comp_k6 = pd.read_csv(OUTPUT_DIR / "model_comparison_k6.csv")
    feat_imp = pd.read_csv(OUTPUT_DIR / "feature_importance_surrogate.csv")
    with open(OUTPUT_DIR / "analysis_summary.json", encoding="utf-8") as f:
        analysis_json = json.load(f)

    return {
        "df_raw": df_raw,
        "df_clustered": df_clustered,
        "df_profiles": df_profiles,
        "summary_stats": summary_stats,
        "pca_var": pca_var,
        "pca_loadings": pca_loadings,
        "eval_k": eval_k,
        "comp_k6": comp_k6,
        "feat_imp": feat_imp,
        "analysis_json": analysis_json,
    }


def preprocess_single_input(user_row: dict, artifacts: dict) -> np.ndarray:
    df_in = pd.DataFrame([user_row])[artifacts["feature_names"]].copy()
    for col, med in artifacts["medians"].items():
        df_in[col] = df_in[col].fillna(med)
    for col in artifacts["skewed_cols"]:
        df_in[col] = np.log1p(df_in[col])
    X_scaled = artifacts["scaler"].transform(df_in)
    return artifacts["pca_model"].transform(X_scaled)


def main() -> None:
    if not MODEL_PATH.exists() or not CLEAN_XLSX_PATH.exists():
        st.error("Artifact model atau dataset bersih belum tersedia. Jalankan `python src/pipeline.py` terlebih dahulu.")
        st.stop()

    artifacts = load_artifacts()
    data = load_data()
    df_raw = data["df_raw"]
    df_clustered = data["df_clustered"]
    df_profiles = data["df_profiles"]
    analysis_json = data["analysis_json"]

    # Sidebar
    st.sidebar.title("💳 Credit Card Clustering")
    st.sidebar.markdown(
        "**Final Project Data Mining & Visualisasi**\n\n"
        "Segmentasi 8.950 nasabah kartu kredit menggunakan **PCA**, **K-Means**, "
        "**Agglomerative Clustering**, dan **Gaussian Mixture Model (GMM)**."
    )
    st.sidebar.divider()
    selected_segments = st.sidebar.multiselect(
        "Filter Segmen Nasabah:",
        options=sorted(df_clustered["Segment_Name"].unique()),
        default=sorted(df_clustered["Segment_Name"].unique()),
    )
    filtered_df = df_clustered[df_clustered["Segment_Name"].isin(selected_segments)]
    st.sidebar.info(f"Menampilkan **{len(filtered_df):,}** dari **{len(df_clustered):,}** nasabah.")

    st.title("💳 Dashboard Segmentasi Nasabah Kartu Kredit")
    st.caption("Analisis perilaku transaksi kartu kredit (6 bulan terakhir) untuk strategi pemasaran & manajemen risiko kredit.")

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📌 Ringkasan",
        "📊 EDA & Preprocessing",
        "🔬 PCA & Evaluasi Model",
        "👥 Profil Segmen & Strategi",
        "🎯 Simulasi Prediksi Segmen",
    ])

    # TAB 1: Ringkasan
    with tab1:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Nasabah", f"{len(df_raw):,}")
        c2.metric("Jumlah Fitur", "17 Numerik")
        c3.metric("Komponen PCA Dipilih", f"{analysis_json['pca_n_components']} PC ({analysis_json['pca_cumulative_variance']*100:.2f}% Var)")
        best_km = data["comp_k6"].loc[data["comp_k6"]["Model"] == "K-Means"].iloc[0]
        c4.metric("Optimal K-Means (k=6)", f"Sil: {best_km['Silhouette_Score']:.4f}", f"DBI: {best_km['Davies_Bouldin_Index']:.4f}")

        st.subheader("Latar Belakang & Alur Metodologi")
        st.markdown(
            r"""
            Perusahaan penerbit kartu kredit perlu memahami pola transaksi nasabah agar dapat merancang strategi
            retensi, *cross-selling*, dan mitigasi risiko kredit secara tepat sasaran.

            **Tahapan Pipeline Analisis:**
            1. **Preprocessing:** Penanganan *missing values* (`CREDIT_LIMIT` = 1, `MINIMUM_PAYMENTS` = 313) dengan **imputasi median**, transformasi **`log1p`** pada 14 fitur dengan *skewness* tinggi (`|skew| > 1`), dan standarisasi **Z-Score (`StandardScaler`)**.
            2. **Feature Extraction (PCA):** Reduksi 17 fitur menjadi **6 Principal Components** yang mempertahankan **84.78%** varians total.
            3. **Pemodelan Multi-Algoritma:** Komparasi **K-Means**, **Agglomerative Hierarchical Clustering (Ward)**, dan **Gaussian Mixture Model (GMM)** untuk $k = 2 \dots 10$.
            4. **Evaluasi:** Pemilihan $k = 6$ dan algoritma terbaik **K-Means** berdasarkan **Silhouette Score (0.2783)**, **Davies-Bouldin Index (1.1885)**, **Calinski-Harabasz Index (2949.0)**, serta uji stabilitas (**ARI rata-rata = {:.4f}**).
            """.format(analysis_json["kmeans_stability_ari_mean"])
        )

        st.subheader("Pratinjau Data Terklaster")
        st.dataframe(filtered_df.head(15), width="stretch")

    # TAB 2: EDA & Preprocessing
    with tab2:
        st.subheader("Statistik Deskriptif (Setelah Imputasi Median)")
        st.dataframe(data["summary_stats"].round(3), width="stretch")

        col_left, col_right = st.columns(2)
        with col_left:
            feat_choice = st.selectbox(
                "Pilih Fitur untuk Distribusi Sebelum vs Sesudah log1p:",
                options=artifacts["skewed_cols"],
                index=1,
            )
            scale_opt = st.radio("Skala Tampilan:", ["Asli", "Setelah log1p"], horizontal=True)
            vals = filtered_df[feat_choice] if scale_opt == "Asli" else np.log1p(filtered_df[feat_choice])
            fig_hist = px.histogram(
                x=vals,
                nbins=45,
                color=filtered_df["Segment_Name"],
                title=f"Distribusi {feat_choice} ({scale_opt})",
                labels={"x": feat_choice, "color": "Segmen"},
            )
            st.plotly_chart(fig_hist, width="stretch")

        with col_right:
            corr = filtered_df[artifacts["feature_names"]].corr()
            fig_corr = px.imshow(
                corr,
                text_auto=".2f",
                color_continuous_scale="RdBu_r",
                zmin=-1,
                zmax=1,
                title="Heatmap Korelasi Pearson",
                aspect="auto",
            )
            fig_corr.update_layout(height=550)
            st.plotly_chart(fig_corr, width="stretch")

    # TAB 3: PCA & Evaluasi Model
    with tab3:
        st.subheader("Perbandingan Evaluasi Model ($k = 2$ s.d. $10$)")
        metric_choice = st.selectbox(
            "Pilih Metrik Evaluasi:",
            ["Silhouette_Score", "Davies_Bouldin_Index", "Calinski_Harabasz_Index"],
        )
        fig_eval = px.line(
            data["eval_k"],
            x="k",
            y=metric_choice,
            color="Model",
            markers=True,
            title=f"{metric_choice.replace('_', ' ')} untuk k = 2 s.d. 10",
        )
        fig_eval.add_vline(x=6, line_dash="dash", line_color="red", annotation_text="Optimal k=6")
        st.plotly_chart(fig_eval, width="stretch")

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Tabel Perbandingan Final ($k = 6$)**")
            st.dataframe(data["comp_k6"], width="stretch", hide_index=True)

            st.markdown("**Varians Dijelaskan oleh PCA**")
            fig_pca = go.Figure()
            pca_v = data["pca_var"]
            fig_pca.add_bar(x=pca_v["Component"], y=pca_v["Explained_Variance_Ratio"] * 100, name="Individual (%)")
            fig_pca.add_scatter(x=pca_v["Component"], y=pca_v["Cumulative_Variance_Ratio"] * 100, name="Kumulatif (%)", mode="lines+markers")
            fig_pca.add_hline(y=80, line_dash="dash", line_color="gray")
            fig_pca.update_layout(title="Scree Plot & Varians Kumulatif PCA (%)", yaxis_title="Persentase (%)")
            st.plotly_chart(fig_pca, width="stretch")

        with c2:
            st.markdown("**Proyeksi Segmen pada Ruang PCA 2D**")
            # Hitung proyeksi PCA untuk data yang terfilter
            df_for_pca = filtered_df[artifacts["feature_names"]].copy()
            for col in artifacts["skewed_cols"]:
                df_for_pca[col] = np.log1p(df_for_pca[col])
            X_pca_vis = artifacts["pca_model"].transform(artifacts["scaler"].transform(df_for_pca))

            vis_df = pd.DataFrame({
                "PC1": X_pca_vis[:, 0],
                "PC2": X_pca_vis[:, 1],
                "PC3": X_pca_vis[:, 2],
                "Segmen": filtered_df["Segment_Name"].values,
                "BALANCE": filtered_df["BALANCE"].values,
                "PURCHASES": filtered_df["PURCHASES"].values,
                "CASH_ADVANCE": filtered_df["CASH_ADVANCE"].values,
            })
            view_3d = st.checkbox("Tampilkan dalam 3D (PC1, PC2, PC3)", value=False)
            if view_3d:
                fig_scatter = px.scatter_3d(
                    vis_df, x="PC1", y="PC2", z="PC3", color="Segmen",
                    hover_data=["BALANCE", "PURCHASES", "CASH_ADVANCE"],
                    opacity=0.65, title="Proyeksi 3D PCA Segmen Nasabah",
                )
            else:
                fig_scatter = px.scatter(
                    vis_df, x="PC1", y="PC2", color="Segmen",
                    hover_data=["BALANCE", "PURCHASES", "CASH_ADVANCE"],
                    opacity=0.6, title="Proyeksi 2D PCA Segmen Nasabah",
                )
            st.plotly_chart(fig_scatter, width="stretch")

    # TAB 4: Profil Segmen & Strategi Bisnis
    with tab4:
        st.subheader("Ringkasan Jumlah & Karakteristik Rata-Rata per Segmen")
        col_a, col_b = st.columns([1.1, 1.4])
        with col_a:
            fig_pie = px.pie(
                df_profiles,
                values="Customer_Count",
                names="Segment_Name",
                hole=0.4,
                title="Proporsi Nasabah per Segmen (Total = 8.950)",
            )
            st.plotly_chart(fig_pie, width="stretch")
        with col_b:
            fig_imp = px.bar(
                data["feat_imp"].head(10).sort_values("Importance"),
                x="Importance",
                y="Feature",
                orientation="h",
                title="Top 10 Fitur Paling Berpengaruh Membentuk Segmen (Surrogate RF)",
            )
            st.plotly_chart(fig_imp, width="stretch")

        st.dataframe(df_profiles.round(2), width="stretch", hide_index=True)

        st.subheader("Rekomendasi Strategi Bisnis per Segmen")
        for cid, name in artifacts["cluster_names"].items():
            cnt = int(df_profiles.loc[df_profiles["Cluster"] == cid, "Customer_Count"].values[0])
            pct = float(df_profiles.loc[df_profiles["Cluster"] == cid, "Percentage"].values[0])
            with st.expander(f"Cluster {cid}: {name} ({cnt:,} nasabah | {pct:.2f}%)", expanded=(cid in [1, 3])):
                st.write(artifacts["cluster_recommendations"][cid])

    # TAB 5: Simulasi Prediksi Segmen
    with tab5:
        st.subheader("Simulasi Penentuan Segmen Nasabah Baru")
        st.write("Masukkan karakteristik transaksi nasabah untuk memprediksi segmen menggunakan model PCA + K-Means (k=6).")

        with st.form("predict_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                balance = st.number_input("BALANCE ($)", min_value=0.0, value=1500.0, step=100.0)
                balance_freq = st.slider("BALANCE_FREQUENCY", 0.0, 1.0, 0.9, 0.05)
                purchases = st.number_input("PURCHASES ($)", min_value=0.0, value=2500.0, step=100.0)
                oneoff_purchases = st.number_input("ONEOFF_PURCHASES ($)", min_value=0.0, value=1600.0, step=100.0)
                installments = st.number_input("INSTALLMENTS_PURCHASES ($)", min_value=0.0, value=900.0, step=100.0)
                cash_advance = st.number_input("CASH_ADVANCE ($)", min_value=0.0, value=0.0, step=100.0)
            with c2:
                purchases_freq = st.slider("PURCHASES_FREQUENCY", 0.0, 1.0, 0.85, 0.05)
                oneoff_freq = st.slider("ONEOFF_PURCHASES_FREQUENCY", 0.0, 1.0, 0.5, 0.05)
                inst_freq = st.slider("PURCHASES_INSTALLMENTS_FREQUENCY", 0.0, 1.0, 0.6, 0.05)
                cash_freq = st.slider("CASH_ADVANCE_FREQUENCY", 0.0, 1.5, 0.0, 0.05)
                cash_trx = st.number_input("CASH_ADVANCE_TRX", min_value=0, value=0, step=1)
                purchases_trx = st.number_input("PURCHASES_TRX", min_value=0, value=25, step=1)
            with c3:
                credit_limit = st.number_input("CREDIT_LIMIT ($)", min_value=50.0, value=6500.0, step=250.0)
                payments = st.number_input("PAYMENTS ($)", min_value=0.0, value=2800.0, step=100.0)
                min_payments = st.number_input("MINIMUM_PAYMENTS ($)", min_value=0.0, value=400.0, step=50.0)
                prc_full = st.slider("PRC_FULL_PAYMENT", 0.0, 1.0, 0.3, 0.05)
                tenure = st.slider("TENURE (bulan)", 6, 12, 12, 1)

            submitted = st.form_submit_button("Prediksi Segmen Nasabah", type="primary")

        if submitted:
            user_row = {
                "BALANCE": balance,
                "BALANCE_FREQUENCY": balance_freq,
                "PURCHASES": purchases,
                "ONEOFF_PURCHASES": oneoff_purchases,
                "INSTALLMENTS_PURCHASES": installments,
                "CASH_ADVANCE": cash_advance,
                "PURCHASES_FREQUENCY": purchases_freq,
                "ONEOFF_PURCHASES_FREQUENCY": oneoff_freq,
                "PURCHASES_INSTALLMENTS_FREQUENCY": inst_freq,
                "CASH_ADVANCE_FREQUENCY": cash_freq,
                "CASH_ADVANCE_TRX": cash_trx,
                "PURCHASES_TRX": purchases_trx,
                "CREDIT_LIMIT": credit_limit,
                "PAYMENTS": payments,
                "MINIMUM_PAYMENTS": min_payments,
                "PRC_FULL_PAYMENT": prc_full,
                "TENURE": tenure,
            }
            X_new_pca = preprocess_single_input(user_row, artifacts)
            pred_cluster = int(artifacts["kmeans_model"].predict(X_new_pca)[0])
            seg_name = artifacts["cluster_names"][pred_cluster]
            rec_text = artifacts["cluster_recommendations"][pred_cluster]

            st.success(f"**Hasil Prediksi:** Cluster {pred_cluster} — **{seg_name}**")
            st.info(f"**Rekomendasi Strategi Bisnis:** {rec_text}")


if __name__ == "__main__":
    main()

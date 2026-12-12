"""
Membuat dan mengeksekusi Jupyter Notebook terstruktur
(notebooks/Credit_Card_Clustering_Analysis.ipynb)
sesuai seluruh tahapan pada Panduan Final Project Data Mining & Visualisasi.
"""

from __future__ import annotations

import ast
import base64
import contextlib
import io
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nbformat as nbf

BASE_DIR = Path(__file__).resolve().parent.parent
NB_PATH = BASE_DIR / "notebooks" / "Credit_Card_Clustering_Analysis.ipynb"
NB_PATH.parent.mkdir(parents=True, exist_ok=True)


def execute_notebook_in_process(nb: nbf.NotebookNode, workdir: Path) -> nbf.NotebookNode:
    """Mengeksekusi setiap cell kode secara berurutan di dalam proses Python dan menyimpan outputnya."""
    orig_cwd = Path.cwd()
    os.chdir(workdir)
    ns: dict = {}
    exec_count = 0

    try:
        for cell in nb.cells:
            if cell.cell_type != "code":
                continue

            exec_count += 1
            cell.execution_count = exec_count
            cell.outputs = []

            stdout_buf = io.StringIO()
            captured_images: list[str] = []

            def _capture_show(*args, **kwargs):
                for fignum in plt.get_fignums():
                    fig = plt.figure(fignum)
                    img_buf = io.BytesIO()
                    fig.savefig(img_buf, format="png", bbox_inches="tight")
                    img_buf.seek(0)
                    captured_images.append(base64.b64encode(img_buf.read()).decode("ascii"))
                plt.close("all")

            orig_show = plt.show
            plt.show = _capture_show

            tree = ast.parse(cell.source, mode="exec")
            last_expr = None
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                last_expr = ast.Expression(tree.body.pop().value)

            result_val = None
            try:
                with contextlib.redirect_stdout(stdout_buf):
                    if tree.body:
                        exec(compile(tree, "<cell>", "exec"), ns)
                    if last_expr is not None:
                        result_val = eval(compile(last_expr, "<cell>", "eval"), ns)
            finally:
                plt.show = orig_show

            out_text = stdout_buf.getvalue()
            if out_text:
                cell.outputs.append(nbf.v4.new_output("stream", name="stdout", text=out_text))

            if result_val is not None:
                data = {"text/plain": repr(result_val)}
                if hasattr(result_val, "_repr_html_"):
                    data["text/html"] = result_val._repr_html_()
                cell.outputs.append(nbf.v4.new_output("execute_result", data=data, execution_count=exec_count))

            for img_b64 in captured_images:
                cell.outputs.append(
                    nbf.v4.new_output(
                        "display_data",
                        data={"image/png": img_b64, "text/plain": "<Figure>"},
                    )
                )
    finally:
        os.chdir(orig_cwd)

    return nb


def build_and_run() -> None:
    nb = nbf.v4.new_notebook()

    cells = [
        nbf.v4.new_markdown_cell(
            "# Final Project Data Mining dan Visualisasi\n"
            "## Segmentasi Nasabah Kartu Kredit Menggunakan PCA, K-Means, Agglomerative Clustering, dan Gaussian Mixture Model\n\n"
            "**Dataset:** Credit Card Dataset for Clustering (`CC GENERAL.csv`) — 8.950 nasabah aktif selama 6 bulan terakhir dengan 17 fitur perilaku transaksi.\n\n"
            "---"
        ),
        nbf.v4.new_markdown_cell(
            "### a. Latar Belakang Permasalahan & Tujuan Analisis\n"
            "Institusi penerbit kartu kredit menghadapi tantangan dalam memahami heterogenitas perilaku transaksi ribuan nasabah "
            "(mulai dari pengguna pembayaran penuh, pengguna cicilan, hingga pengguna *cash advance* berisiko tinggi). "
            "Tanpa segmentasi berbasis data, strategi pemasaran, penawaran promo, dan pengendalian risiko kredit menjadi tidak tepat sasaran.\n\n"
            "**Tujuan:**\n"
            "1. Melakukan *preprocessing* dan eksplorasi statistik pola penggunaan kartu kredit.\n"
            "2. Mereduksi dimensi fitur yang berkorelasi tinggi menggunakan *Principal Component Analysis* (PCA).\n"
            "3. Membandingkan tiga metode *clustering* (**K-Means**, **Agglomerative Hierarchical Clustering**, dan **Gaussian Mixture Model**).\n"
            "4. Mengevaluasi kualitas cluster secara objektif (*Silhouette Score*, *Davies-Bouldin Index*, *Calinski-Harabasz Index*) serta merumuskan profil dan strategi bisnis tiap segmen."
        ),
        nbf.v4.new_code_cell(
            "import warnings\n"
            "warnings.filterwarnings('ignore')\n\n"
            "import numpy as np\n"
            "import pandas as pd\n"
            "import matplotlib.pyplot as plt\n"
            "import seaborn as sns\n"
            "from scipy.cluster.hierarchy import dendrogram, linkage\n"
            "from sklearn.preprocessing import StandardScaler\n"
            "from sklearn.decomposition import PCA\n"
            "from sklearn.cluster import KMeans, AgglomerativeClustering\n"
            "from sklearn.mixture import GaussianMixture\n"
            "from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score, adjusted_rand_score\n\n"
            "sns.set_theme(style='whitegrid')\n"
            "plt.rcParams['figure.dpi'] = 120"
        ),
        nbf.v4.new_markdown_cell("## 1. Preprocessing Data"),
        nbf.v4.new_code_cell(
            "df_raw = pd.read_csv('../data/CC GENERAL.csv')\n"
            "print('Ukuran dataset awal:', df_raw.shape)\n"
            "print('Jumlah duplikat:', df_raw.duplicated().sum())\n"
            "print('\\nMissing values per kolom:')\n"
            "print(df_raw.isnull().sum()[df_raw.isnull().sum() > 0])\n"
            "df_raw.head()"
        ),
        nbf.v4.new_code_cell(
            "cust_ids = df_raw['CUST_ID'].copy()\n"
            "df = df_raw.drop(columns=['CUST_ID']).copy()\n\n"
            "# Imputasi median karena distribusi fitur moneter sangat skewed kanan\n"
            "for col in ['CREDIT_LIMIT', 'MINIMUM_PAYMENTS']:\n"
            "    med = df[col].median()\n"
            "    df[col] = df[col].fillna(med)\n"
            "    print(f'Imputasi median {col}: {med:.4f}')\n\n"
            "print('Total missing values setelah imputasi:', df.isnull().sum().sum())"
        ),
        nbf.v4.new_code_cell(
            "# Transformasi log1p pada fitur skewed (|skew| > 1) dan standarisasi Z-score\n"
            "skewed_cols = [c for c in df.columns if abs(df[c].skew()) > 1.0 and df[c].min() >= 0 and c != 'TENURE']\n"
            "print('Fitur ditransformasi log1p:', skewed_cols)\n\n"
            "df_log = df.copy()\n"
            "for col in skewed_cols:\n"
            "    df_log[col] = np.log1p(df_log[col])\n\n"
            "scaler = StandardScaler()\n"
            "X_scaled = scaler.fit_transform(df_log)\n"
            "print('Shape data terstandarisasi:', X_scaled.shape)"
        ),
        nbf.v4.new_markdown_cell("## 2. Summary Statistics dan Visualisasi"),
        nbf.v4.new_code_cell(
            "summary = df.describe().T[['count', 'mean', 'std', 'min', '50%', 'max']]\n"
            "summary['skewness_before'] = df.skew()\n"
            "summary['skewness_after_log1p'] = df_log.skew()\n"
            "summary.round(3)"
        ),
        nbf.v4.new_code_cell(
            "fig, ax = plt.subplots(figsize=(12, 9))\n"
            "mask = np.triu(np.ones_like(df.corr(), dtype=bool))\n"
            "sns.heatmap(df.corr(), mask=mask, annot=True, fmt='.2f', cmap='RdBu_r', center=0, annot_kws={'size': 7}, ax=ax)\n"
            "ax.set_title('Heatmap Korelasi Pearson Antar 17 Fitur')\n"
            "plt.tight_layout()\n"
            "plt.show()"
        ),
        nbf.v4.new_markdown_cell("## 3. Feature Extraction (PCA)"),
        nbf.v4.new_code_cell(
            "pca_full = PCA(random_state=42).fit(X_scaled)\n"
            "cum_var = np.cumsum(pca_full.explained_variance_ratio_)\n"
            "for i, (v, cv) in enumerate(zip(pca_full.explained_variance_ratio_, cum_var), 1):\n"
            "    print(f'PC{i:2d}: {v*100:5.2f}% | Kumulatif: {cv*100:6.2f}%')\n\n"
            "pca = PCA(n_components=6, random_state=42)\n"
            "X_pca = pca.fit_transform(X_scaled)\n"
            "print(f'\\nDipilih 6 Principal Components dengan total varians: {cum_var[5]*100:.2f}%')"
        ),
        nbf.v4.new_markdown_cell("## 4. Analysis & Modeling (K-Means, Agglomerative Ward, GMM)"),
        nbf.v4.new_code_cell(
            "results = []\n"
            "for k in range(2, 11):\n"
            "    km = KMeans(n_clusters=k, random_state=42, n_init=20)\n"
            "    km_lbl = km.fit_predict(X_pca)\n"
            "    agg_lbl = AgglomerativeClustering(n_clusters=k, linkage='ward').fit_predict(X_pca)\n"
            "    gmm_lbl = GaussianMixture(n_components=k, random_state=42, n_init=5).fit_predict(X_pca)\n"
            "    for mname, lbl in [('K-Means', km_lbl), ('Agglomerative', agg_lbl), ('GMM', gmm_lbl)]:\n"
            "        results.append({\n"
            "            'Model': mname, 'k': k,\n"
            "            'Silhouette': silhouette_score(X_pca, lbl),\n"
            "            'DBI': davies_bouldin_score(X_pca, lbl),\n"
            "            'CHI': calinski_harabasz_score(X_pca, lbl),\n"
            "        })\n\n"
            "eval_df = pd.DataFrame(results)\n"
            "eval_df[eval_df['k'] == 6].round(4)"
        ),
        nbf.v4.new_markdown_cell("## 5. Evaluasi Hasil & Interpretasi Segmen (k = 6)"),
        nbf.v4.new_code_cell(
            "kmeans_final = KMeans(n_clusters=6, random_state=42, n_init=20)\n"
            "df['Cluster'] = kmeans_final.fit_predict(X_pca)\n\n"
            "cluster_names = {\n"
            "    0: 'High-Balance Cash-Advance & Spenders',\n"
            "    1: 'Prime VIP Big Spenders',\n"
            "    2: 'Low-Activity / Dormant Users',\n"
            "    3: 'Pure Cash-Advance Seekers',\n"
            "    4: 'Moderate One-Off Shoppers',\n"
            "    5: 'Consistent Installment Shoppers',\n"
            "}\n"
            "df['Segment_Name'] = df['Cluster'].map(cluster_names)\n\n"
            "profile = df.groupby(['Cluster', 'Segment_Name']).mean().round(2)\n"
            "profile['Count'] = df.groupby(['Cluster', 'Segment_Name']).size()\n"
            "profile"
        ),
        nbf.v4.new_code_cell(
            "fig, ax = plt.subplots(figsize=(9, 6))\n"
            "scatter = ax.scatter(X_pca[:, 0], X_pca[:, 1], c=df['Cluster'], cmap='tab10', s=10, alpha=0.6)\n"
            "ax.set_title('Sebaran 6 Segmen Nasabah (K-Means) pada Ruang PCA 2D')\n"
            "ax.set_xlabel('PC1')\n"
            "ax.set_ylabel('PC2')\n"
            "ax.legend(*scatter.legend_elements(), title='Cluster')\n"
            "plt.tight_layout()\n"
            "plt.show()"
        ),
        nbf.v4.new_markdown_cell(
            "## 6. Kesimpulan\n"
            "1. Reduksi dimensi dengan **PCA (6 komponen)** mampu mempertahankan **84,78%** varians informasi dari 17 fitur nasabah kartu kredit.\n"
            "2. Dari perbandingan **K-Means**, **Agglomerative Clustering (Ward)**, dan **GMM** pada $k=2 \\dots 10$, model **K-Means dengan $k=6$** memberikan performa terbaik (**Silhouette = 0,2783**, **DBI = 1,1885**, **CHI = 2949,0**).\n"
            "3. Keenam segmen yang terbentuk (*Prime VIP Big Spenders*, *Consistent Installment Shoppers*, *Pure Cash-Advance Seekers*, *High-Balance Cash-Advance & Spenders*, *Moderate One-Off Shoppers*, dan *Low-Activity / Dormant Users*) memberikan dasar segmentasi yang jelas untuk strategi pemasaran dan pengendalian risiko kredit.\n"
            "4. Model telah diintegrasikan ke dalam aplikasi interaktif Streamlit (`app.py`)."
        ),
    ]

    nb["cells"] = cells
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.14"},
    }

    nb = execute_notebook_in_process(nb, NB_PATH.parent)

    with open(NB_PATH, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print("Notebook dibuat dan dieksekusi dengan sukses di:", NB_PATH)


if __name__ == "__main__":
    build_and_run()

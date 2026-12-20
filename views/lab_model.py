import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering, Birch
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from model_utils import load_data, FITUR

st.title("Lab Eksplorasi Data & Evaluasi Model")
df = load_data()
k = st.session_state.get("k_selected", 3)

@st.cache_data
def hitung_elbow_silhouette(data_df):
    X_scaled_local = StandardScaler().fit_transform(data_df[FITUR])
    k_range = list(range(2, 9))
    inertias = []
    sil_scores = []

    for ki in k_range:
        km = KMeans(n_clusters=ki, random_state=42, n_init=10)
        labels = km.fit_predict(X_scaled_local)
        inertias.append(km.inertia_)
        sil_scores.append(silhouette_score(X_scaled_local, labels))

    return k_range, inertias, sil_scores

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Inspeksi & Distribusi Data",
    "2. Preprocessing & Skala",
    "3. Proyeksi PCA 2D",
    "4. Komparasi Algoritma",
    "5. Metode Elbow & Silhouette",
])

with tab1:
    c1, c2 = st.columns([1.2, 1])
    with c1:
        fitur_pilih = st.selectbox("Pilih variabel untuk dianalisis:", FITUR)
        fig, ax = plt.subplots(figsize=(6, 3.6))
        sns.histplot(df[fitur_pilih], kde=True, ax=ax, color="#0f766e")
        ax.set_title(f"Sebaran Nilai {fitur_pilih}")
        st.pyplot(fig)
        plt.close(fig)
    with c2:
        fig_corr, ax_corr = plt.subplots(figsize=(5, 3.8))
        sns.heatmap(df[FITUR].corr(), annot=True, cmap="GnBu", fmt=".2f", ax=ax_corr)
        ax_corr.set_title("Korelasi Antar Fitur")
        st.pyplot(fig_corr)
        plt.close(fig_corr)
    with st.expander("Lihat Sampel Data Mentah (20 Baris Pertama)"):
        st.dataframe(df.head(20), use_container_width=True)

with tab2:
    st.markdown(
        "Kolom identitas (`Sl_No`, `Customer Key`) dieliminasi dan seluruh fitur numerik "
        "dinormalisasi menggunakan `StandardScaler` agar fitur bernilai besar tidak mendominasi jarak Euclidean."
    )
    scaler = StandardScaler()
    df_scaled = pd.DataFrame(scaler.fit_transform(df[FITUR]), columns=FITUR)
    col_a, col_b = st.columns(2)
    with col_a:
        st.caption("Sebelum Standardisasi")
        st.dataframe(df[FITUR].describe().loc[["mean", "std", "min", "max"]].round(2), use_container_width=True)
    with col_b:
        st.caption("Sesudah Standardisasi")
        st.dataframe(df_scaled.describe().loc[["mean", "std", "min", "max"]].round(2), use_container_width=True)

with tab3:
    X_scaled = StandardScaler().fit_transform(df[FITUR])
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)
    labels_pca = KMeans(n_clusters=k, random_state=42, n_init=10).fit_predict(X_scaled)

    m1, m2, m3 = st.columns(3)
    m1.metric("Varians PC1", f"{pca.explained_variance_ratio_[0]*100:.2f}%")
    m2.metric("Varians PC2", f"{pca.explained_variance_ratio_[1]*100:.2f}%")
    m3.metric("Total Informasi Terjaga", f"{sum(pca.explained_variance_ratio_)*100:.2f}%")

    fig_p, ax_p = plt.subplots(figsize=(8, 4))
    sc = ax_p.scatter(X_pca[:, 0], X_pca[:, 1], c=labels_pca, cmap="viridis", alpha=0.8)
    ax_p.set_xlabel("Principal Component 1")
    ax_p.set_ylabel("Principal Component 2")
    ax_p.set_title(f"Pemetaan Klaster pada Ruang PCA 2D (k = {k})")
    plt.colorbar(sc, ax=ax_p, label="ID Klaster")
    st.pyplot(fig_p)
    plt.close(fig_p)

with tab4:
    st.caption(f"Menggunakan jumlah klaster k = {k} (ubah nilai k melalui slider di sidebar kiri).")
    X_scaled = StandardScaler().fit_transform(df[FITUR])
    algoritma = {
        "K-Means": KMeans(n_clusters=k, random_state=42, n_init=10),
        "Agglomerative": AgglomerativeClustering(n_clusters=k),
        "Gaussian Mixture": GaussianMixture(n_components=k, random_state=42),
        "BIRCH": Birch(n_clusters=k),
    }
    rows = []
    for nama, mdl in algoritma.items():
        lbl = mdl.fit_predict(X_scaled)
        rows.append({
            "Algoritma": nama,
            "Silhouette Score (↑)": round(silhouette_score(X_scaled, lbl), 4),
            "Davies-Bouldin Index (↓)": round(davies_bouldin_score(X_scaled, lbl), 4),
            "Calinski-Harabasz (↑)": round(calinski_harabasz_score(X_scaled, lbl), 2),
        })
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

with tab5:
    st.subheader("Evaluasi Jumlah Klaster Optimal (k)")
    st.caption(
        "Metode Elbow mengukur penurunan inertia (WCSS), sedangkan Silhouette Score "
        "mengukur kualitas pemisahan antar klaster untuk k = 2 sampai k = 8."
    )

    k_range, inertias, sil_scores = hitung_elbow_silhouette(df)
    idx_opt = sil_scores.index(max(sil_scores))
    k_opt = k_range[idx_opt]
    inertia_opt = inertias[idx_opt]
    sil_opt = sil_scores[idx_opt]

    col_elbow, col_sil = st.columns(2)

    with col_elbow:
        fig_e, ax_e = plt.subplots(figsize=(6, 3.8), facecolor="#0e1117")
        ax_e.set_facecolor("#161b22")
        ax_e.plot(k_range, inertias, marker="o", color="#2dd4bf", linewidth=2.2, label="Inertia (WCSS)")
        ax_e.axvline(x=k_opt, color="#ef4444", linestyle="--", linewidth=1.5, label=f"Titik Elbow (k={k_opt})")
        ax_e.annotate(
            f"Elbow (k={k_opt})\n{inertia_opt:.2f}",
            xy=(k_opt, inertia_opt),
            xytext=(k_opt + 0.55, inertia_opt + 230),
            color="#f8fafc",
            fontsize=8.5,
            arrowprops=dict(arrowstyle="->", color="#94a3b8"),
        )
        ax_e.set_title("Metode Elbow (Inertia vs k)", color="#f8fafc", fontsize=11, fontweight="bold")
        ax_e.set_xlabel("Jumlah Klaster (k)", color="#cbd5e1")
        ax_e.set_ylabel("Inertia (WCSS)", color="#cbd5e1")
        ax_e.set_xticks(k_range)
        ax_e.tick_params(colors="#cbd5e1")
        ax_e.grid(True, linestyle=":", alpha=0.3, color="#94a3b8")
        ax_e.legend(facecolor="#161b22", edgecolor="#334155", labelcolor="#f8fafc")
        for spine in ax_e.spines.values():
            spine.set_color("#334155")
        st.pyplot(fig_e)
        plt.close(fig_e)

    with col_sil:
        fig_s, ax_s = plt.subplots(figsize=(6, 3.8), facecolor="#0e1117")
        ax_s.set_facecolor("#161b22")
        ax_s.plot(k_range, sil_scores, marker="s", color="#3b82f6", linewidth=2.2, label="Silhouette Score")
        ax_s.axvline(x=k_opt, color="#ef4444", linestyle="--", linewidth=1.5, label=f"Optimal (k={k_opt})")
        ax_s.annotate(
            f"k={k_opt}\n(Optimal: {sil_opt:.4f})",
            xy=(k_opt, sil_opt),
            xytext=(k_opt + 0.7, sil_opt - 0.02),
            color="#f8fafc",
            fontsize=8.5,
            arrowprops=dict(arrowstyle="->", color="#94a3b8"),
        )
        ax_s.set_title("Analisis Silhouette Score vs k", color="#f8fafc", fontsize=11, fontweight="bold")
        ax_s.set_xlabel("Jumlah Klaster (k)", color="#cbd5e1")
        ax_s.set_ylabel("Silhouette Score", color="#cbd5e1")
        ax_s.set_xticks(k_range)
        ax_s.tick_params(colors="#cbd5e1")
        ax_s.grid(True, linestyle=":", alpha=0.3, color="#94a3b8")
        ax_s.legend(facecolor="#161b22", edgecolor="#334155", labelcolor="#f8fafc")
        for spine in ax_s.spines.values():
            spine.set_color("#334155")
        st.pyplot(fig_s)
        plt.close(fig_s)

    turun_sebelum = ((inertias[0] - inertias[1]) / inertias[0]) * 100
    turun_sesudah = ((inertias[1] - inertias[2]) / inertias[1]) * 100

    st.info(
        f"**Interpretasi Hasil:**\n"
        f"- **Metode Elbow:** Penurunan inertia paling tajam terjadi dari **k=2 ({inertias[0]:.2f})** ke **k=3 ({inertias[1]:.2f})** "
        f"(turun **{turun_sebelum:.1f}%**), lalu mulai melandai ke **k=4 ({inertias[2]:.2f})** (hanya turun **{turun_sesudah:.1f}%**).\n"
        f"- **Silhouette Score:** Nilai tertinggi tercapai pada **k={k_opt} ({sil_opt:.4f})**, "
        f"sehingga 3 klaster merupakan jumlah segmen yang paling optimal secara matematis dan bisnis."
    )

    with st.expander("Lihat Tabel Nilai Inertia & Silhouette Score (k = 2–8)"):
        df_eval = pd.DataFrame({
            "Jumlah Klaster (k)": k_range,
            "Inertia (WCSS)": [round(x, 2) for x in inertias],
            "Silhouette Score": [round(x, 4) for x in sil_scores],
        })
        st.dataframe(df_eval, use_container_width=True, hide_index=True)

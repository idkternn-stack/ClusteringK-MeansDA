import os
import pickle
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

st.set_page_config(
    page_title="Environmental Region Clustering — Kelompok 6",
    page_icon="🗺️",
    layout="wide",
)

def train_fallback_artifact():
    df = pd.read_csv("environmental_impact_data.csv")
    df["Recycling_Rate"] = df["Plastic_Recycled_Tons"] / df["Plastic_Waste_Tons"] * 100
    df["Recycling_Valid"] = df["Plastic_Recycled_Tons"] <= df["Plastic_Waste_Tons"]
    df_recycle = df[df["Recycling_Valid"]].copy()
    risk_components = ["Air_Quality_Index", "Water_Pollution_Index", "CO2_Emissions_Tons", "Deforestation_Area_Ha"]
    minmax_bounds = {}
    for c in risk_components:
        c_min, c_max = float(df[c].min()), float(df[c].max())
        minmax_bounds[c] = (c_min, c_max)
        df[f"S_{c}"] = (df[c] - c_min) / (c_max - c_min)
    df["Risk_Score"] = sum(0.25 * df[f"S_{c}"] for c in risk_components) * 100

    unit = (df.groupby(["Country", "Region"])
              .agg(n=("Risk_Score", "size"),
                   AQI=("Air_Quality_Index", "mean"), WPI=("Water_Pollution_Index", "mean"),
                   CO2=("CO2_Emissions_Tons", "mean"), Deforestation=("Deforestation_Area_Ha", "mean"),
                   Plastic_Waste=("Plastic_Waste_Tons", "mean"), Burned_Waste=("Burned_Waste_Tons", "mean"),
                   Illegal_Dumping=("Illegal_Dumping_Cases", "mean"), Risk_Score=("Risk_Score", "mean"))
              .reset_index())
    rec = df_recycle.groupby(["Country", "Region"])[["Plastic_Recycled_Tons", "Plastic_Waste_Tons"]].sum()
    unit = unit.merge((rec["Plastic_Recycled_Tons"] / rec["Plastic_Waste_Tons"] * 100).rename("Recycling_Rate").reset_index(), on=["Country", "Region"])
    clu_features = ["AQI", "WPI", "CO2", "Deforestation", "Plastic_Waste", "Burned_Waste", "Illegal_Dumping", "Recycling_Rate"]

    X_clu = StandardScaler().fit_transform(unit[clu_features])
    k_eval = []
    for k in range(2, 9):
        km_tmp = KMeans(n_clusters=k, n_init=50, random_state=42).fit(X_clu)
        k_eval.append({"k": k, "Inertia": km_tmp.inertia_, "Silhouette": silhouette_score(X_clu, km_tmp.labels_)})

    clu_pipe = Pipeline([("scaler", StandardScaler()), ("kmeans", KMeans(n_clusters=6, n_init=50, random_state=42))]).fit(unit[clu_features])
    raw_labels = clu_pipe.named_steps["kmeans"].labels_
    order = unit.assign(l=raw_labels).groupby("l")["Risk_Score"].mean().sort_values().index
    relabel = {int(old): f"C{i+1}" for i, old in enumerate(order)}
    unit["Cluster"] = pd.Series(raw_labels).map(relabel).values
    sil_km = float(silhouette_score(X_clu, raw_labels))
    db = DBSCAN(eps=2.9, min_samples=4).fit(X_clu)
    unit["DBSCAN"] = db.labels_
    ev = PCA(n_components=2, random_state=42).fit(X_clu).explained_variance_ratio_
    profile = unit.groupby("Cluster").agg(Unit=("Country", "size"), **{f: (f, "mean") for f in clu_features + ["Risk_Score"]})

    cluster_actions = {
        "C1": ("Risiko Terendah (CO2 & Burned Waste rendah)", "Pantau rutin dan pelajari praktik pengendalian emisi CO2 serta pembakaran rendah sebagai acuan awal."),
        "C2": ("Risiko Rendah-Menengah (Deforestation & Burned Waste rendah)", "Pertahankan pemantauan rutin dan jaga konsistensi pengendalian pembakaran serta tutupan hutan."),
        "C3": ("Recycling Rate Tertinggi & Plastic Waste Terendah", "Pertahankan program daur ulang; jadikan contoh pembanding awal untuk pengelolaan sampah plastik."),
        "C4": ("AQI Tertinggi, Illegal Dumping Terendah", "Prioritaskan pemantauan kualitas udara (AQI) dan verifikasi sumber polusi udara di lapangan."),
        "C5": ("Deforestation & Water Pollution Index (WPI) Tinggi", "Tingkatkan pengawasan deforestasi dan pengendalian pencemaran air limbah."),
        "C6": ("WPI & Illegal Dumping Tinggi (Risk Score Tertinggi)", "Prioritaskan penegakan aturan illegal dumping, pengolahan air limbah, dan verifikasi lapangan terlebih dahulu."),
    }
    return {
        "pipeline": clu_pipe, "relabel": relabel, "clu_features": clu_features,
        "risk_components": risk_components, "minmax_bounds": minmax_bounds,
        "k_eval": k_eval,
        "algo_cmp": [
            {"Algoritma": "K-Means", "Parameter": "k = 6", "Jumlah klaster": 6, "Unit noise": 0, "Silhouette": round(sil_km, 4)},
            {"Algoritma": "DBSCAN", "Parameter": "eps = 2.9, min_samples = 4", "Jumlah klaster": len(set(db.labels_) - {-1}), "Unit noise": int((db.labels_ == -1).sum()), "Silhouette": None},
        ],
        "profile": profile.reset_index().to_dict(orient="records"),
        "units_table": unit[["Country", "Region", "Cluster", "DBSCAN", "Risk_Score"] + clu_features].to_dict(orient="records"),
        "cluster_actions": cluster_actions, "silhouette": sil_km,
        "pca_ev": [float(ev[0]), float(ev[1])],
        "defaults": {f: float(unit[f].mean()) for f in clu_features},
    }

@st.cache_resource
def load_artifact():
    if os.path.exists("model.pkl"):
        try:
            with open("model.pkl", "rb") as f:
                return pickle.load(f)
        except Exception:
            pass
    return train_fallback_artifact()

art = load_artifact()

st.title("🗺️ Environmental Region Clustering Profiler (K-Means k=6)")
st.caption("Kelompok 6 — Environmental Indicators Analysis | Unsupervised Clustering & Region Screening (Week 13 Evaluation & Deployment)")

tab_pred, tab_eval = st.tabs(["🔎 Cek Klaster Profil Wilayah", "📊 Evaluasi Klaster & Model Fit"])

with tab_pred:
    st.subheader("Masukkan Rata-Rata 8 Indikator Wilayah")
    d = art["defaults"]

    c1, c2 = st.columns(2)
    with c1:
        aqi = st.slider("Rata-rata Air Quality Index (AQI)", 50.0, 200.0, float(round(d["AQI"], 2)))
        wpi = st.slider("Rata-rata Water Pollution Index (WPI)", 30.0, 90.0, float(round(d["WPI"], 2)))
        co2 = st.number_input("Rata-rata CO2 Emissions (Tons)", 1500.0, 8500.0, float(round(d["CO2"], 2)))
        deforest = st.slider("Rata-rata Deforestation Area (Ha)", 0.5, 20.0, float(round(d["Deforestation"], 2)))
    with c2:
        plastic_waste = st.number_input("Rata-rata Plastic Waste (Tons)", 100.0, 8000.0, float(round(d["Plastic_Waste"], 2)))
        burned_waste = st.number_input("Rata-rata Burned Waste (Tons)", 100.0, 5000.0, float(round(d["Burned_Waste"], 2)))
        illegal_dumping = st.slider("Rata-rata Illegal Dumping Cases", 0.0, 10.0, float(round(d["Illegal_Dumping"], 2)))
        recycling_rate = st.slider("Recycling Rate Agregat Valid (%)", 5.0, 80.0, float(round(d["Recycling_Rate"], 2)))

    if st.button("Identifikasi Klaster Wilayah", type="primary"):
        row = pd.DataFrame([{
            "AQI": aqi, "WPI": wpi, "CO2": co2, "Deforestation": deforest,
            "Plastic_Waste": plastic_waste, "Burned_Waste": burned_waste,
            "Illegal_Dumping": illegal_dumping, "Recycling_Rate": recycling_rate,
        }])[art["clu_features"]]

        raw_cid = int(art["pipeline"].predict(row)[0])
        cluster_label = art["relabel"][raw_cid]

        # Hitung Environmental Risk Score indikatif dari 4 komponen
        b = art["minmax_bounds"]
        rs_map = {"Air_Quality_Index": aqi, "Water_Pollution_Index": wpi, "CO2_Emissions_Tons": co2, "Deforestation_Area_Ha": deforest}
        est_risk = sum(0.25 * (rs_map[c] - b[c][0]) / (b[c][1] - b[c][0]) for c in art["risk_components"]) * 100
        ciri, aksi = art["cluster_actions"][cluster_label]

        m1, m2 = st.columns(2)
        m1.metric("Klaster Terdekat", cluster_label)
        m2.metric("Indikatif Environmental Risk Score", f"{est_risk:.2f} / 100")

        st.success(f"**Karakteristik {cluster_label}:** {ciri}")
        st.info(f"**Rekomendasi Awal:** {aksi}")

        units_df = pd.DataFrame(art["units_table"])
        same_members = units_df[units_df["Cluster"] == cluster_label].sort_values("Risk_Score", ascending=False)
        st.markdown(f"**Anggota Wilayah Serupa pada Klaster {cluster_label} ({len(same_members)} unit):**")
        st.dataframe(same_members[["Country", "Region", "Risk_Score", "AQI", "WPI", "Recycling_Rate"]].round(2), use_container_width=True)

with tab_eval:
    st.subheader("Evaluasi Jumlah Klaster (Elbow & Silhouette, k = 2–8)")
    ke = pd.DataFrame(art["k_eval"])
    c_l, c_r = st.columns(2)
    with c_l:
        st.markdown("**Inertia (Elbow Method)**")
        st.line_chart(ke.set_index("k")[["Inertia"]])
    with c_r:
        st.markdown("**Silhouette Score**")
        st.line_chart(ke.set_index("k")[["Silhouette"]])

    st.subheader("Perbandingan K-Means vs DBSCAN")
    st.dataframe(pd.DataFrame(art["algo_cmp"]), use_container_width=True)

    st.subheader("Profil Rata-Rata 6 Klaster (C1–C6)")
    st.dataframe(pd.DataFrame(art["profile"]).round(2), use_container_width=True)

    st.markdown("""
    ### Interpretasi Kualitas Klaster & Fit Model
    - **Struktur Klaster Lemah (Weak Separation / Low-Fit Unsupervised):** Nilai Silhouette Score tertinggi pada `k=6` hanya **0,1218** (jauh di bawah ambang 0,25), kurva Elbow turun landai tanpa siku tajam, proyeksi PCA 2D hanya menangkap 38,4% varians dengan klaster saling tumpang tindih, dan **DBSCAN** (`eps=2.9, min_samples=4`) hanya menemukan **1 klaster besar (54 unit) + 6 unit noise**.
    - **Kesimpulan Fit:** Tidak terjadi overfitting parameter secara teknis, melainkan dataset sendiri tidak memiliki klaster alami yang terpisah tegas (*weak fit* / *under-separated data*). Oleh karena itu, klaster `C1–C6` digunakan sebagai **segmentasi deskriptif awal (screening)** untuk memprioritaskan verifikasi lapangan, bukan dasar tunggal alokasi anggaran.
    """)

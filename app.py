from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Sistem Pakar Diagnosis Kesehatan",
    page_icon=":material/medical_services:",
    layout="centered",
)
BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "Basis_Data_Sistem_Pakar_Kesehatan.xlsx"

@st.cache_data
def load_data():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"File basis data tidak ditemukan: {DATA_FILE.name}")
    xls = pd.ExcelFile(DATA_FILE)
    required = {"Gejala", "Penyakit", "Aturan_IF_THEN", "Data_Gejala"}
    if not required.issubset(set(xls.sheet_names)):
        raise ValueError(f"Sheet wajib tidak lengkap. Ditemukan: {xls.sheet_names}")
    symptoms = pd.read_excel(DATA_FILE, sheet_name="Gejala").fillna("")
    diseases = pd.read_excel(DATA_FILE, sheet_name="Penyakit").fillna("")
    rules = pd.read_excel(DATA_FILE, sheet_name="Aturan_IF_THEN").fillna("")
    weights = pd.read_excel(DATA_FILE, sheet_name="Data_Gejala").fillna("")
    # Bobot gejala 1-7 dipakai sebagai estimasi CF pakar (bobot/7).
    weights["weight"] = pd.to_numeric(weights["weight"], errors="coerce").fillna(1)
    weights["Gejala"] = weights["Gejala"].astype(str).str.strip()
    weights["Disease"] = weights["Disease"].astype(str).str.strip()
    weight_map = weights.groupby(["Disease", "Gejala"])["weight"].max().to_dict()
    for col in ["nama_gejala", "nama_penyakit", "kode_gejala", "kode_penyakit"]:
        rules[col] = rules[col].astype(str).str.strip()
    rules["IF"] = rules["IF"].astype(str).str.strip()
    rules["THEN"] = rules["THEN"].astype(str).str.strip()
    rules["cf_pakar_estimasi"] = pd.to_numeric(rules["cf_pakar_estimasi"], errors="coerce").fillna(0)
    symptoms["nama_gejala"] = symptoms["nama_gejala"].astype(str).str.strip()
    diseases["nama_penyakit"] = diseases["nama_penyakit"].astype(str).str.strip()
    return symptoms, diseases, rules, weight_map

def combine_cf(values):
    """Kombinasi CF positif: CFbaru = CF1 + CF2*(1-CF1)."""
    result = 0.0
    for value in values:
        value = max(0.0, min(1.0, float(value)))
        result = result + value * (1.0 - result)
    return result

def forward_chaining(selected_symptoms, user_cf, rules, weight_map):
    facts = set(selected_symptoms)
    fired = []
    by_disease = {}
    # Iterasi aturan produksi: IF gejala diketahui THEN tambahkan fakta diagnosis.
    # Mesin terus memeriksa aturan sampai tidak ada fakta diagnosis baru.
    known_diagnoses = set()
    changed = True
    while changed:
        changed = False
        for _, rule in rules.iterrows():
            symptom = rule["nama_gejala"]
            disease = rule["nama_penyakit"]
            if symptom in facts:
                key = (str(rule.get("kode_aturan", "")), symptom, disease)
                if key in {(x["key"]) for x in fired}:
                    continue
                pakar_weight = weight_map.get((disease, symptom), 1.0)
                cf_expert = max(0.0, min(1.0, float(pakar_weight) / 7.0))
                cf_user = float(user_cf.get(symptom, 1.0))
                cf_rule = cf_expert * cf_user
                fired.append({"key": key, "aturan": rule.get("kode_aturan", ""), "gejala": symptom,
                              "penyakit": disease, "cf_pakar": cf_expert, "cf_user": cf_user,
                              "cf_rule": cf_rule, "cf_dataset": float(rule["cf_pakar_estimasi"])})
                by_disease.setdefault(disease, []).append(cf_rule)
                if disease not in known_diagnoses:
                    known_diagnoses.add(disease)
                    changed = True
    results = [{"Penyakit": name, "CF": combine_cf(values), "Jumlah aturan cocok": len(values)}
               for name, values in by_disease.items()]
    results.sort(key=lambda x: x["CF"], reverse=True)
    return results, fired

try:
    symptoms_df, diseases_df, rules_df, weight_map = load_data()
except Exception as exc:
    st.error(f"Gagal membaca basis pengetahuan: {exc}")
    st.stop()

st.title(
    "Sistem Pakar Diagnosis Kesehatan",
    icon=":material/medical_services:",
)
st.caption("Pilih gejala untuk mendapatkan daftar kemungkinan penyakit berdasarkan basis pengetahuan.")
st.warning(
    "Aplikasi ini adalah prototipe pembelajaran, bukan alat diagnosis medis. "
    "Hasil tidak menggantikan pemeriksaan dokter. Jika gejala berat atau darurat, "
    "segera cari pertolongan medis.",
    title="Peringatan penting",
    icon=":material/health_and_safety:",
)

with st.sidebar:
    st.header("Informasi basis pengetahuan", icon=":material/database:")
    st.metric("Gejala", len(symptoms_df))
    st.metric("Penyakit", len(diseases_df))
    st.metric("Aturan IF–THEN", len(rules_df))
    st.markdown("**Metode inferensi:** Forward Chaining")
    st.markdown("**Metode ketidakpastian:** Certainty Factor")
    st.markdown("**Sumber internal:** Basis_Data_Sistem_Pakar_Kesehatan.xlsx")

page = st.segmented_control(
    "Navigasi",
    ["Diagnosis", "Basis Pengetahuan", "Tentang Sistem"],
    default="Diagnosis",
    key="page",
    label_visibility="collapsed",
    width="stretch",
)

if page == "Diagnosis":
    st.header("Masukkan gejala", icon=":material/checklist:")
    st.caption("Pilih gejala yang Anda alami, lalu tentukan tingkat keyakinannya.")
    symptom_options = sorted(symptoms_df["nama_gejala"].dropna().astype(str).unique().tolist())
    with st.container(border=True):
        selected = st.multiselect(
            "Gejala",
            symptom_options,
            placeholder="Cari dan pilih gejala...",
            width="stretch",
        )
        user_cf = {}
        if selected:
            st.markdown("**Tingkat keyakinan terhadap gejala**")
            cols = st.columns(2)
            confidence_labels = {
                "Tidak yakin": 0.2,
                "Kurang yakin": 0.4,
                "Cukup yakin": 0.6,
                "Yakin": 0.8,
                "Sangat yakin": 1.0,
            }
            for i, symptom in enumerate(selected):
                with cols[i % 2]:
                    choice = st.select_slider(
                        symptom,
                        options=list(confidence_labels.keys()),
                        value="Yakin",
                        key=f"cf_{i}",
                    )
                    user_cf[symptom] = confidence_labels[choice]
    if st.button(
        "Proses diagnosis",
        type="primary",
        disabled=not selected,
        icon=":material/analytics:",
        width="stretch",
    ):
        results, trace = forward_chaining(selected, user_cf, rules_df, weight_map)
        st.session_state["diagnosis_results"] = results
        st.session_state["diagnosis_trace"] = trace
        st.session_state["selected_symptoms"] = selected
    if "diagnosis_results" in st.session_state:
        results = st.session_state["diagnosis_results"]
        trace = st.session_state["diagnosis_trace"]
        if not results:
            st.info("Tidak ditemukan aturan yang cocok. Coba periksa kembali gejala atau basis aturan.")
        else:
            st.header("Hasil diagnosis", icon=":material/analytics:")
            st.caption("Ditampilkan maksimal 8 kandidat dengan nilai keyakinan tertinggi.")
            disease_lookup = diseases_df.set_index("nama_penyakit").to_dict("index")
            for rank, item in enumerate(results[:8], start=1):
                disease = item["Penyakit"]
                info = disease_lookup.get(disease, {})
                pct = item["CF"] * 100
                with st.expander(f"{rank}. {disease} — tingkat keyakinan sistem {pct:.2f}%", expanded=(rank == 1)):
                    st.progress(min(1.0, max(0.0, item["CF"])))
                    st.write(info.get("deskripsi", "Deskripsi tidak tersedia."))
                    st.caption(f"Aturan gejala cocok: {item['Jumlah aturan cocok']}")
                    precautions = [str(info.get(f"Precaution_{i}", "")).strip() for i in range(1, 5)]
                    precautions = [p for p in precautions if p and p.lower() != "nan"]
                    if precautions:
                        st.markdown("**Informasi pencegahan/perawatan pada dataset:**")
                        for p in precautions:
                            st.write(f"- {p}")
            st.header("Jejak inferensi", icon=":material/account_tree:")
            st.caption("Aturan yang aktif berdasarkan gejala yang dipilih.")
            trace_df = pd.DataFrame([{ "Kode aturan": x["aturan"], "IF (gejala)": x["gejala"], "THEN (diagnosis)": x["penyakit"],
                                      "CF pakar*": round(x["cf_pakar"], 4), "CF pengguna": round(x["cf_user"], 2),
                                      "CF aturan": round(x["cf_rule"], 4), "CF dataset asli": round(x["cf_dataset"], 6)} for x in trace])
            st.dataframe(
                trace_df,
                width="stretch",
                hide_index=True,
                alt="Tabel aturan inferensi yang aktif beserta nilai certainty factor.",
            )
            st.caption("*CF pakar pada prototipe ini diestimasi dari bobot gejala pada workbook (bobot/7). Kolom CF dataset asli ditampilkan untuk transparansi; nilai tersebut tidak dipakai langsung karena skalanya sangat kecil. Nilai CF merupakan estimasi sistem, bukan probabilitas klinis.")
            out = pd.DataFrame(results[:8])
            with st.container(horizontal=True):
                st.download_button(
                    "Unduh hasil diagnosis",
                    out.to_csv(index=False).encode("utf-8-sig"),
                    "hasil_diagnosis.csv",
                    "text/csv",
                    icon=":material/download:",
                )
                st.download_button(
                    "Unduh jejak aturan",
                    trace_df.to_csv(index=False).encode("utf-8-sig"),
                    "rule_trace.csv",
                    "text/csv",
                    icon=":material/download:",
                )

elif page == "Basis Pengetahuan":
    st.header("Basis pengetahuan", icon=":material/database:")
    gejala_tab, penyakit_tab, aturan_tab = st.tabs(
        ["Gejala", "Penyakit", "Aturan"]
    )
    with gejala_tab:
        st.dataframe(
            symptoms_df,
            width="stretch",
            hide_index=True,
            alt="Daftar gejala dalam basis pengetahuan.",
        )
    with penyakit_tab:
        st.dataframe(
            diseases_df[
                [
                    c
                    for c in ["kode_penyakit", "nama_penyakit", "deskripsi"]
                    if c in diseases_df.columns
                ]
            ],
            width="stretch",
            hide_index=True,
            alt="Daftar penyakit beserta deskripsinya.",
        )
    with aturan_tab:
        st.dataframe(
            rules_df[
                [
                    c
                    for c in ["kode_aturan", "IF", "THEN", "cf_pakar_estimasi"]
                    if c in rules_df.columns
                ]
            ],
            width="stretch",
            hide_index=True,
            alt="Daftar aturan produksi IF-THEN.",
        )

else:
    st.header("Penjelasan sistem", icon=":material/info:")
    st.caption(
        "Penjelasan berikut menggunakan bahasa Indonesia agar cara kerja "
        "sistem lebih mudah dipahami."
    )

    cara_tab, kerja_tab, metode_tab = st.tabs(
        ["Cara menggunakan", "Cara kerja", "Metode dan batasan"]
    )

    with cara_tab:
        st.subheader("Langkah penggunaan")
        st.markdown("""
1. Buka halaman **Diagnosis**.
2. Pada kotak **Gejala**, cari dan pilih gejala yang Anda alami.
3. Untuk setiap gejala, tentukan tingkat keyakinan dari **Tidak yakin** sampai **Sangat yakin**.
4. Tekan tombol **Proses diagnosis**.
5. Baca daftar penyakit yang paling mungkin, beserta nilai keyakinan sistem.
6. Buka hasil untuk melihat deskripsi, informasi pencegahan, dan jejak aturan yang digunakan.
""")
        st.info(
            "Nilai keyakinan adalah perkiraan sistem, bukan kepastian penyakit.",
            title="Cara membaca hasil",
            icon=":material/lightbulb:",
        )

    with kerja_tab:
        st.subheader("Cara sistem menghasilkan hasil")
        st.markdown("""
1. Gejala yang dipilih menjadi **fakta awal**.
2. Sistem memeriksa aturan dalam basis pengetahuan. Setiap aturan mempunyai bentuk:
   **Jika gejala tertentu, maka kemungkinan penyakit tertentu**.
3. Jika gejala cocok dengan aturan, sistem memasukkan penyakit tersebut ke daftar kandidat.
4. Sistem menghitung nilai keyakinan dari bobot pakar dan tingkat keyakinan pengguna.
5. Jika beberapa gejala menunjuk ke penyakit yang sama, nilainya digabungkan menjadi satu nilai akhir.
6. Penyakit diurutkan dari nilai keyakinan terbesar ke terkecil dan ditampilkan maksimal delapan kandidat.
""")
        st.markdown(
            "**Forward Chaining** berarti sistem memulai dari gejala yang diketahui, "
            "kemudian mencari aturan yang cocok untuk menghasilkan kemungkinan penyakit."
        )

    with metode_tab:
        st.subheader("Metode perhitungan")
        st.markdown("""
**Nilai keyakinan aturan**

Nilai keyakinan aturan dihitung dengan mengalikan dua nilai:

- **Nilai pakar**: perkiraan dari bobot gejala pada workbook.
- **Nilai pengguna**: tingkat keyakinan yang dipilih pengguna.

Rumus:

`Nilai aturan = Nilai pakar × Nilai pengguna`

**Penggabungan beberapa gejala**

Jika beberapa gejala menunjuk ke penyakit yang sama, nilai digabungkan dengan rumus:

`Nilai baru = Nilai lama + Nilai gejala × (1 − Nilai lama)`

Metode ini digunakan agar beberapa gejala yang saling mendukung dapat meningkatkan nilai keyakinan penyakit.
""")
        st.subheader("Batasan penggunaan")
        st.warning(
            "Aplikasi ini hanya prototipe pembelajaran. Hasil tidak digunakan untuk "
            "menentukan obat atau menggantikan pemeriksaan dokter.",
            title="Penting untuk diketahui",
            icon=":material/health_and_safety:",
        )
        st.markdown("""
- Nilai pakar pada prototipe ini diperkirakan dari bobot gejala, sehingga perlu disahkan oleh pakar kesehatan.
- Workbook adalah sumber basis data utama, tetapi informasi rujukan medis eksternal belum tercantum lengkap.
- Untuk laporan akademik, cantumkan workbook sebagai sumber dan tambahkan rujukan medis resmi yang telah diverifikasi.
- Jika gejala berat atau darurat, segera cari pertolongan medis.
""")

    st.header("Ringkasan spesifikasi", icon=":material/fact_check:")
    st.table(
        pd.DataFrame([
            ["Basis pengetahuan", f"{len(rules_df)} aturan, {len(symptoms_df)} gejala, {len(diseases_df)} penyakit", "Memenuhi jumlah minimum"],
            ["Mesin inferensi", "Forward Chaining dengan pencocokan aturan dan rule trace", "Diimplementasikan"],
            ["Ketidakpastian", "Certainty Factor", "Diimplementasikan; bobot CF perlu validasi pakar"],
            ["Explanation Facility", "Daftar aturan aktif dan rincian CF pakar/pengguna/aturan", "Diimplementasikan"],
        ], columns=["Spesifikasi", "Implementasi", "Status"]),
        alt="Ringkasan pemenuhan spesifikasi sistem pakar.",
    )

st.caption("Proyek akademik UAS Sistem Pakar • Python + Streamlit")

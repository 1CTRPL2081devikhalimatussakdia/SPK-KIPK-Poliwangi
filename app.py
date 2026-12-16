import io

import numpy as np
import pandas as pd
import streamlit as st


class DataBeasiswa:

    def __init__(self, path):
        self.df = pd.read_csv(path)
        self.df['ipk_prodi'] = self.df.groupby('prodi')['ipk'].transform('mean')

    FITUR = ['ipk', 'semester', 'ipk_prodi']

    def matriks(self):
        return self.df[self.FITUR].values.astype(float)

    def ipk_rata_prodi(self, prodi):
        sub = self.df[self.df['prodi'] == prodi]
        if sub.empty:
            raise ValueError(f'Prodi tidak ditemukan: {prodi}')
        return sub['ipk'].mean()


class StandardScalerNative:

    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        return self

    def transform(self, X):
        return (X - self.mean_) / self.std_

    def fit_transform(self, X):
        return self.fit(X).transform(X)


class KMeansNative:

    def __init__(self, k=3, n_init=50, max_iter=300, tol=1e-6, random_state=42):
        self.k, self.n_init, self.max_iter = k, n_init, max_iter
        self.tol, self.random_state = tol, random_state

    @staticmethod
    def _jarak2(X, C):
        return ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)

    def _init_pp(self, X, rng):
        n = len(X)
        C = [X[rng.randint(n)]]
        for _ in range(1, self.k):
            d2 = self._jarak2(X, np.array(C)).min(axis=1)
            C.append(X[rng.choice(n, p=d2 / d2.sum())])
        return np.array(C)

    def _satu_kali(self, X, rng):
        C = self._init_pp(X, rng)
        for _ in range(self.max_iter):
            label = self._jarak2(X, C).argmin(axis=1)
            C_baru = C.copy()
            for j in range(self.k):
                if np.any(label == j):
                    C_baru[j] = X[label == j].mean(axis=0)
            geser = np.sum((C_baru - C) ** 2)
            C = C_baru
            if geser <= self.tol:
                break
        d2 = self._jarak2(X, C)
        label = d2.argmin(axis=1)
        return label, C, d2.min(axis=1).sum()

    def fit(self, X):
        rng = np.random.RandomState(self.random_state)
        terbaik = None
        for _ in range(self.n_init):
            hasil = self._satu_kali(X, rng)
            if terbaik is None or hasil[2] < terbaik[2]:
                terbaik = hasil
        self.labels_, self.centroids_, self.inertia_ = terbaik
        return self

    def predict(self, X):
        return self._jarak2(X, self.centroids_).argmin(axis=1)


class EvaluatorKlaster:

    @staticmethod
    def _jarak(X):
        return np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))

    def silhouette(self, X, label):
        ul = np.unique(label)
        if len(ul) < 2:
            return 0.0
        D = self._jarak(X)
        n = len(X)
        s = np.zeros(n)
        for i in range(n):
            sama = (label == label[i])
            sama[i] = False
            a = D[i, sama].mean() if sama.any() else 0.0
            b = min(D[i, label == l].mean() for l in ul if l != label[i])
            s[i] = 0.0 if a == 0 else (b - a) / max(a, b)
        return s.mean()

    def calinski_harabasz(self, X, label):
        ul = np.unique(label)
        k, n = len(ul), len(X)
        if k < 2 or k >= n:
            return 0.0
        gm = X.mean(axis=0)
        B = W = 0.0
        for l in ul:
            P = X[label == l]
            c = P.mean(axis=0)
            B += len(P) * np.sum((c - gm) ** 2)
            W += np.sum((P - c) ** 2)
        return (B / (k - 1)) / (W / (n - k))

    def davies_bouldin(self, X, label):
        ul = np.unique(label)
        if len(ul) < 2:
            return 0.0
        C = np.array([X[label == l].mean(axis=0) for l in ul])
        S = np.array([np.sqrt(((X[label == l] - C[i]) ** 2).sum(axis=1)).mean()
                      for i, l in enumerate(ul)])
        R = []
        for i in range(len(ul)):
            R.append(max((S[i] + S[j]) / np.linalg.norm(C[i] - C[j])
                         for j in range(len(ul)) if j != i))
        return float(np.mean(R))

    def evaluasi(self, X, label):
        return {'Silhouette': self.silhouette(X, label),
                'CHI': self.calinski_harabasz(X, label),
                'DBI': self.davies_bouldin(X, label)}


class SistemKlasterisasi:

    def __init__(self, data, k=3, random_state=42):
        self.data, self.k = data, k
        self.scaler = StandardScalerNative()
        self.model = KMeansNative(k, random_state=random_state)
        self.evaluator = EvaluatorKlaster()

    def latih(self):
        self.X = self.scaler.fit_transform(self.data.matriks())
        self.model.fit(self.X)
        # nomor klaster diurutkan, 1 = IPK paling rendah
        ipk = self.data.df['ipk'].values
        urut = np.argsort([ipk[self.model.labels_ == j].mean() for j in range(self.k)])
        self._peta = {int(lama): baru + 1 for baru, lama in enumerate(urut)}
        self.labels = np.array([self._peta[l] for l in self.model.labels_])
        self.data.df['klaster'] = self.labels
        return self

    def evaluasi(self):
        return self.evaluator.evaluasi(self.X, self.labels)

    def ringkasan(self):
        return (self.data.df.groupby('klaster')
                .agg(jumlah=('id', 'size'), rata_ipk=('ipk', 'mean'),
                     rata_semester=('semester', 'mean')).round(2))

    def keterangan(self, klaster):
        return ('Perlu pendampingan (IPK terendah)' if klaster == 1
                else 'Tidak prioritas, cukup dipantau')

    def perlu_pendampingan(self):
        d = self.data.df
        return (d[d['klaster'] == 1]
                [['id', 'sumber', 'angkatan', 'semester', 'prodi', 'ipk']]
                .sort_values('ipk').reset_index(drop=True))

    def prediksi(self, ipk, semester, prodi):
        if not (0 < ipk <= 4):
            raise ValueError('IPK harus di antara 0 dan 4')
        x = np.array([[ipk, semester, self.data.ipk_rata_prodi(prodi)]], float)
        j = int(self.model.predict(self.scaler.transform(x))[0])
        klaster = self._peta[j]
        return klaster, self.keterangan(klaster)

WAJIB = ['id', 'sumber', 'angkatan', 'semester', 'prodi', 'ipk']


@st.cache_resource(show_spinner='Mengelompokkan data...')
def proses(isi):
    data = DataBeasiswa(io.BytesIO(isi))
    sistem = SistemKlasterisasi(data, k=3).latih()
    return sistem, sistem.evaluasi()


st.title('Pendampingan Mahasiswa Penerima Beasiswa')
st.write('Pengelompokan IPK dengan K-Means (3 klaster).')

file = st.file_uploader('Upload data_ipk_beasiswa.csv', type='csv')
if file is None:
    st.info('Upload file CSV untuk mulai.')
    st.stop()

try:
    sistem, nilai = proses(file.getvalue())
except Exception:
    st.error('File tidak bisa diproses. Pastikan isinya CSV dengan kolom: ' + ', '.join(WAJIB))
    st.stop()

tab1, tab2, tab3 = st.tabs(['Daftar pendampingan', 'Cek mahasiswa', 'Hasil klaster'])

with tab1:
    daftar = sistem.perlu_pendampingan()
    st.write(f'{len(daftar)} dari {len(sistem.data.df)} mahasiswa perlu pendampingan.')
    st.dataframe(daftar, hide_index=True)
    st.download_button('Unduh daftar', daftar.to_csv(index=False), 'perlu_pendampingan.csv')

with tab2:
    ipk = st.number_input('IPK', 0.01, 4.00, 3.10, 0.01)
    semester = st.number_input('Semester', 1, 14, 4)
    prodi = st.selectbox('Prodi', sorted(sistem.data.df['prodi'].unique()))
    if st.button('Cek klaster'):
        klaster, ket = sistem.prediksi(ipk, semester, prodi)
        tampil = st.warning if klaster == 1 else st.success
        tampil(f'Klaster {klaster}: {ket}')

with tab3:
    st.dataframe(sistem.ringkasan())
    st.write(f"Silhouette: {nilai['Silhouette']:.4f}")
    st.write(f"Calinski-Harabasz: {nilai['CHI']:.2f}")
    st.write(f"Davies-Bouldin: {nilai['DBI']:.4f}")

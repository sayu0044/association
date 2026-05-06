import sys

import pandas as pd
from apyori import apriori


# Nama file dataset yang digunakan.
NAMA_FILE_DATASET = "online retail (1).xlsx"
NAMA_FILE_HASIL = "hasil_association_rules.csv"


def tampilkan_pembatas(judul):
    """Menampilkan judul bagian agar output terminal lebih rapi."""
    print("\n" + "=" * 50)
    print(judul)
    print("=" * 50)


def format_itemset(itemset):
    """Mengubah kumpulan item menjadi teks yang mudah dibaca."""
    return ", ".join(sorted(itemset))


def main():
    # 1. LOAD DATA
    tampilkan_pembatas("1. LOAD DATA")

    try:
        # Membaca file Excel. Secara default, pandas membaca sheet pertama.
        df = pd.read_excel(NAMA_FILE_DATASET)
        print("Dataset berhasil dibaca.")
        print(f"Nama file: {NAMA_FILE_DATASET}")
    except FileNotFoundError:
        print(
            "File dataset tidak ditemukan. Pastikan file online retail (1).xlsx "
            "berada dalam folder yang sama dengan file Python."
        )
        sys.exit()

    # 2. INFO DATA
    tampilkan_pembatas("2. INFO DATA")

    print("5 data pertama:")
    print(df.head())

    print("\nNama kolom:")
    print(df.columns.tolist())

    print("\nInformasi data:")
    df.info()

    print("\nJumlah missing value per kolom:")
    print(df.isnull().sum())

    # Memastikan kolom utama tersedia sebelum proses dilanjutkan.
    kolom_wajib = ["Invoice", "Description"]
    kolom_tidak_ada = [kolom for kolom in kolom_wajib if kolom not in df.columns]
    if kolom_tidak_ada:
        print("\nError: Kolom wajib tidak ditemukan.")
        print(f"Kolom yang tidak ditemukan: {kolom_tidak_ada}")
        print("Pastikan dataset memiliki kolom Invoice dan Description.")
        sys.exit()

    # 3. UKURAN DATA
    tampilkan_pembatas("3. UKURAN DATA")

    print(f"Jumlah baris dan kolom: {df.shape}")
    print(f"Jumlah baris: {df.shape[0]}")
    print(f"Jumlah kolom: {df.shape[1]}")

    # 4. PREPROCESSING DATA
    tampilkan_pembatas("4. PREPROCESSING DATA")

    jumlah_data_awal = len(df)

    # Menghapus baris yang Invoice atau Description-nya kosong.
    df = df.dropna(subset=["Invoice", "Description"])

    # Mengubah Description menjadi string dan menghapus spasi berlebih.
    df["Description"] = df["Description"].astype(str)
    df["Description"] = df["Description"].str.strip()
    df["Description"] = df["Description"].str.replace(r"\s+", " ", regex=True)

    # Menghapus baris dengan Description kosong setelah dibersihkan.
    df = df[df["Description"] != ""]

    # Menghapus item duplikat pada invoice yang sama.
    df = df.drop_duplicates(subset=["Invoice", "Description"])

    jumlah_data_setelah = len(df)

    print(f"Jumlah data awal: {jumlah_data_awal}")
    print(f"Jumlah data setelah preprocessing: {jumlah_data_setelah}")
    print(f"Jumlah data yang dihapus: {jumlah_data_awal - jumlah_data_setelah}")

    # 5. GROUPING BERDASARKAN INVOICE
    tampilkan_pembatas("5. GROUPING BERDASARKAN INVOICE")

    # Mengelompokkan item berdasarkan nomor invoice.
    transaksi = df.groupby("Invoice")["Description"].apply(list).tolist()

    print(f"Jumlah transaksi/invoice: {len(transaksi)}")
    print("\nContoh hasil grouping invoice:")
    for nomor, daftar_item in enumerate(transaksi[:5], start=1):
        print(f"Transaksi {nomor}: {daftar_item}")

    # 6. FREQUENT ITEMSET DAN ASSOCIATION RULE
    tampilkan_pembatas("6. FREQUENT ITEMSET DAN ASSOCIATION RULE")

    min_support = 0.05
    min_confidence = 0.4
    min_lift = 1.0
    min_length = 2
    max_length = 2

    print("Parameter Apriori:")
    print(f"min_support: {min_support}")
    print(f"min_confidence: {min_confidence}")
    print(f"min_lift: {min_lift}")
    print(f"min_length: {min_length}")
    print(f"max_length: {max_length}")

    # Menjalankan algoritma Apriori menggunakan library apyori.
    hasil_apriori = list(
        apriori(
            transaksi,
            min_support=min_support,
            min_confidence=min_confidence,
            min_lift=min_lift,
            min_length=min_length,
            max_length=max_length,
        )
    )

    print(f"\nJumlah frequent itemset/rule dari Apriori: {len(hasil_apriori)}")

    # Mengambil association rule dari hasil Apriori.
    rules = []
    for hasil in hasil_apriori:
        for ordered_statistic in hasil.ordered_statistics:
            antecedent = list(ordered_statistic.items_base)
            consequent = list(ordered_statistic.items_add)

            # Rule harus memiliki antecedent dan consequent.
            if antecedent and consequent:
                rules.append(
                    {
                        "antecedent": antecedent,
                        "consequent": consequent,
                        "support": hasil.support,
                        "confidence": ordered_statistic.confidence,
                        "lift": ordered_statistic.lift,
                    }
                )

    print(f"Jumlah association rule yang terbentuk: {len(rules)}")

    # Menyimpan association rule ke file CSV agar hasil tidak hanya tampil di terminal.
    if rules:
        rules_terurut = sorted(rules, key=lambda rule: rule["confidence"], reverse=True)
        data_hasil = []

        for nomor, rule in enumerate(rules_terurut, start=1):
            data_hasil.append(
                {
                    "Rule": nomor,
                    "Jika Membeli": format_itemset(rule["antecedent"]),
                    "Maka Kemungkinan Membeli": format_itemset(rule["consequent"]),
                    "Support": round(rule["support"], 4),
                    "Confidence": round(rule["confidence"], 4),
                    "Lift": round(rule["lift"], 4),
                }
            )

        df_hasil = pd.DataFrame(data_hasil)
        df_hasil.to_csv(NAMA_FILE_HASIL, index=False)
        print(f"Hasil association rule juga disimpan ke file: {NAMA_FILE_HASIL}")
    else:
        print(f"File {NAMA_FILE_HASIL} tidak dibuat karena tidak ada rule yang terbentuk.")

    # 7. ANALISIS SEMUA RULE
    tampilkan_pembatas("7. ANALISIS SEMUA RULE")

    if not rules:
        print("Tidak ada rule yang terbentuk.")
        print("Parameter min_support atau min_confidence perlu diturunkan.")
    else:
        for nomor, rule in enumerate(rules, start=1):
            print(f"Rule {nomor}:")
            print(f"Jika membeli: {format_itemset(rule['antecedent'])}")
            print(f"Maka kemungkinan membeli: {format_itemset(rule['consequent'])}")
            print(f"Support: {rule['support']:.4f}")
            print(f"Confidence: {rule['confidence']:.4f}")
            print(f"Lift: {rule['lift']:.4f}")
            print("-" * 50)

    # 8. EVALUASI BERDASARKAN CONFIDENCE TERTINGGI
    tampilkan_pembatas("8. EVALUASI BERDASARKAN CONFIDENCE TERTINGGI")

    if not rules:
        print("Tidak ada rule yang dapat dievaluasi.")
        print("Silakan turunkan nilai min_support atau min_confidence.")
    else:
        jumlah_rule_ditampilkan = min(10, len(rules_terurut))

        print(f"Menampilkan {jumlah_rule_ditampilkan} rule terbaik berdasarkan confidence:")
        print()

        for nomor, rule in enumerate(rules_terurut[:jumlah_rule_ditampilkan], start=1):
            print(f"Rule Terbaik {nomor}:")
            print(f"Jika membeli: {format_itemset(rule['antecedent'])}")
            print(f"Maka kemungkinan membeli: {format_itemset(rule['consequent'])}")
            print(f"Support: {rule['support']:.4f}")
            print(f"Confidence: {rule['confidence']:.4f}")
            print(f"Lift: {rule['lift']:.4f}")
            print("-" * 50)


if __name__ == "__main__":
    main()

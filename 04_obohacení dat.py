import os
import glob
import pandas as pd
import numpy as np

RUIAN_FOLDER = "RUIAN"
DATA_FILE = "data.xlsx"
POPULATION_FILE = "1300722503.xlsx"

ZIP_COL = "CODE_ZIP"
RUIAN_PSC_COL = "PSČ"
RUIAN_KOD_OBCE_COL = "Kód obce"
RUIAN_NAZEV_OBCE_COL = "Název obce"

def normalize_psc(series: pd.Series) -> pd.Series:
    return (
        series.astype(str)
              .str.replace(r"\D", "", regex=True)
              .str.pad(5, side='left', fillchar='0')
    )

# 1. ZPRACOVÁNÍ RÚIAN (Číselník PSČ -> Obec) 
ruian_files = glob.glob(os.path.join(RUIAN_FOLDER, "*.csv"))
print(f"Načítám {len(ruian_files)} RÚIAN souborů...")

def load_ruian_part(path):
    return pd.read_csv(
        path, sep=";", encoding="cp1250", dtype=str, low_memory=False,
        usecols=[RUIAN_PSC_COL, RUIAN_KOD_OBCE_COL, RUIAN_NAZEV_OBCE_COL]
    )

ruian = pd.concat((load_ruian_part(f) for f in ruian_files), ignore_index=True)
ruian[RUIAN_PSC_COL] = normalize_psc(ruian[RUIAN_PSC_COL])

lookup_psc = (
    ruian.groupby(RUIAN_PSC_COL)
    .agg(lambda x: x.value_counts().index[0])
    .reset_index()
    .rename(columns={
        RUIAN_PSC_COL: ZIP_COL,
        RUIAN_KOD_OBCE_COL: "KOD_OBCE",
        RUIAN_NAZEV_OBCE_COL: "OBEC_Z_PSC"
    })
)

# 2. NAČTENÍ POPULACE (Číselník Obec -> Počet obyvatel)
print("Načítám data o populaci...")
pop = pd.read_excel(POPULATION_FILE, skiprows=4)
pop = pop[["municipality", "Total"]].dropna(subset=["municipality"])

pop["KOD_OBCE"] = pop["municipality"].astype(float).astype(int).astype(str)
pop = pop.rename(columns={"Total": "POCET_OBYVATEL"}).drop(columns=["municipality"])

# 3. SPOJENÍ S HLAVNÍMI DATY 
print("Propojení hlavních dat s číselníky...")
df = pd.read_excel(DATA_FILE)
df[ZIP_COL] = normalize_psc(df[ZIP_COL])

# Merge 1: Připojení kódu obce podle PSČ
df = df.merge(lookup_psc, on=ZIP_COL, how="left")

# Merge 2: Připojení počtu obyvatel podle kódu obce
df = df.merge(pop, on="KOD_OBCE", how="left")

# NÁHLED NAPOJENÍ (Vizuální kontrola pro terminál) 
print("\n" + "="*60)
print("Náhled napojených dat:")
nahled_sloupce = [ZIP_COL, "OBEC_Z_PSC", "KOD_OBCE", "POCET_OBYVATEL"]
print(df[nahled_sloupce].head(10))
print("="*60 + "\n")

# 4. KATEGORIZACE A ANALÝZA - vesnice, malomesto, město, velkoměsto
bins_pop = [0, 1000, 10000, 100000, float('inf')]
labels_pop = ["do 1 000", "1 000–9 999", "10 000–99 999", "100 000+"]

df["VELIKOST_OBCE"] = pd.cut(
    df["POCET_OBYVATEL"],
    bins=bins_pop,
    labels=labels_pop
)

target_rate_size = (
    df.groupby("VELIKOST_OBCE", observed=False)["TARGET"]
    .agg(["mean", "count"])
    .reset_index()
)

target_rate_size.columns = ["VELIKOST_OBCE", "RIZIKO_%", "POCET_KLIENTU"]
target_rate_size["RIZIKO_%"] = (target_rate_size["RIZIKO_%"] * 100).round(2)

print("Výsledná analýza dle velikosti obce:")
print(target_rate_size)
print(f"\nÚspěšnost napárování obce: {(1 - df['KOD_OBCE'].isna().mean())*100:.1f} %")

df.to_excel("data_obohacena.xlsx", index=False)

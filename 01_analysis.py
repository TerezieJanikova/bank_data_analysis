import pandas as pd

file_path= "data.xlsx"   
age = "NUM_AGE" 
income = "AMT_NET_INCOME" 
avg_hruba_mzda = 48295   # Průměrná hrubá mzda v České republice ve Q3 2025 (zdroj: Český statistický úřad)
avg_odhad_cista_mzda = avg_hruba_mzda*0.78  # Odhad čisté mzdy (předpoklad: čistá mzda je přibližně 78% hrubé mzdy)
pohlaví = "TEXT_GENDER"  

bins = [18, 29, 39, 49, 59, 69, 79, 89, 100]
labels = ["18-28", "29-38", "39-48", "49-58", "59-68", "69-78", "79-88", "89-99"]

df = pd.read_excel(file_path)

df[age] = pd.to_numeric(df[age], errors="coerce")
df = df.dropna(subset=[age])

df[income] = pd.to_numeric(df[income], errors="coerce")
df = df.dropna(subset=[income])


max_vek = int(df[age].max())
modus = df[age].mode()
prumer_prijem = df[income].mean()
rozdil_prijem = prumer_prijem - avg_odhad_cista_mzda
rozdil_prijem_procenta = (rozdil_prijem / avg_odhad_cista_mzda) * 100

df["age_group"] = pd.cut(df["NUM_AGE"], bins=bins, right=False, labels=labels)
gender_counts = pd.crosstab(df["age_group"], df["TEXT_GENDER"])


print("Nejvyšší věk:", max_vek)
print("Modus věku:", modus.tolist())
print(f"Průměrný příjem: {round(prumer_prijem, 2)} Kč")
print(f"Odhad průměrné čisté mzdy v ČR: {round(avg_odhad_cista_mzda, 2)} Kč")
print(f"Rozdíl příjmu v korunách: {round(rozdil_prijem, 2)} Kč")
print(f"Rozdíl příjmu v procentech: {round(rozdil_prijem_procenta, 2)} %")


print("\nPočet mužů a žen podle věkových skupin:")
print(gender_counts)

vice_muzu = gender_counts[gender_counts["Muž"] > gender_counts["Žena"]]

print("\nVěkové skupiny, kde je více mužů než žen:")
print(vice_muzu.index.tolist())
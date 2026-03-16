import pandas as pd

file_path = "data.xlsx"
age = "NUM_AGE"
bank = "TEXT_BANK"
target = "TARGET"

df = pd.read_excel(file_path)


df[age] = pd.to_numeric(df[age], errors="coerce")
df[target] = pd.to_numeric(df[target], errors="coerce")
df = df.dropna(subset=[age, bank, target])


bins_age = [18, 26, 36, 46, 56, 101]
labels_age = ["18-25", "26-35", "36-45", "46-55", "56+"]
df["age_group"] = pd.cut(df[age], bins=bins_age, right=False, labels=labels_age)

# 8. ŘEŠENÍ ZAMÍTACÍHO KRITÉRIA 

segmenty = df.groupby([bank, "age_group"], observed=False)[target].agg(['mean', 'count']).reset_index()
segmenty.columns = [bank, "age_group", "rate", "pocet"]

segmenty = segmenty.sort_values(by="rate", ascending=False)

limit_min = len(df) * 0.04  # 4 % z celku
limit_max = len(df) * 0.06  # 6 % z celku

vybrani_klienti_list = []
aktualni_pocet_zaznamu = 0


for _, radek in segmenty.iterrows():
    if aktualni_pocet_zaznamu + radek['pocet'] <= limit_max:
        podminka = (df[bank] == radek[bank]) & (df["age_group"] == radek["age_group"])
        vybrani_klienti_list.append(df[podminka])
        aktualni_pocet_zaznamu += radek['pocet']
    
    
    if aktualni_pocet_zaznamu >= limit_min:
        break


finalni_vyber = pd.concat(vybrani_klienti_list)

print("VÝSLEDEK NÁVRHU :")
print(f"Celkový počet záznamů v databázi: {len(df)}")
print(f"Počet vybraných záznamů: {len(finalni_vyber)}")
print(f"Podíl na celkovém vzorku: {(len(finalni_vyber) / len(df) * 100):.2f} % (Cíl: 4-6 %)")
print(f"Dosažený Target Rate ve výběru: {(finalni_vyber[target].mean() * 100):.2f} %")

print("\nSeznam vybraných pravidel (segmentů):")
print(segmenty[segmenty.apply(lambda r: any((finalni_vyber[bank] == r[bank]) & (finalni_vyber['age_group'] == r['age_group'])), axis=1)])


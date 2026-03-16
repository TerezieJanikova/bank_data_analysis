import pandas as pd


file_path = "data.xlsx"     
age = "NUM_AGE"
bank = "TEXT_BANK"
target = "TARGET"

df = pd.read_excel(file_path)

df[age] = pd.to_numeric(df[age], errors="coerce")
df[target] = pd.to_numeric(df[target], errors="coerce")

df = df.dropna(subset=[age, bank, target])

df = df[(df[age] >= 18) & (df[age] <= 100)]

# 5) Nejvyšší target rate podle bank 
target_rate_bank = df.groupby(bank)[target].mean().sort_values(ascending=False)

print("\n5) Target rate podle bank (v %):")
print((target_rate_bank * 100).round(2))

nej_banka = target_rate_bank.idxmax()
nej_hodnota = target_rate_bank.max()
print(f"\nNejvyšší target rate má banka: {nej_banka} ({nej_hodnota*100:.2f} %)")

# 6) Věkové kategorie pro zkoumání target rate 
# - kopíruji fáze života (studenti/začínající pracovníci, mladé rodiny, lidé v produktivním věku, senioři) a +- desetileté intervaly
bins_age = [18, 26, 36, 46, 56, 101]
labels_age = ["18-25", "26-35", "36-45", "46-55", "56+"]

df["age_group"] = pd.cut(df[age], bins=bins_age, right=False, labels=labels_age)

target_rate_age = df.groupby("age_group", observed=False)[target].mean()

print("\n6) Target rate podle věkových skupin (v %):")
print((target_rate_age * 100).round(2))

# 7) Target rate podle bank v závislosti na věku 
target_rate_bank_age = df.groupby([bank, "age_group"], observed=False)[target].mean().unstack().fillna(0)

print("\n7) Target rate podle bank a věku (v %):")
print((target_rate_bank_age * 100).round(2))


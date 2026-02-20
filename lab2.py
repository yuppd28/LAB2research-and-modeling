import re
import os
import pandas as pd
import matplotlib.pyplot as plt

grp_path = r"C:\Users\Yuppd_\Documents\14-valovii-regionalnii-produkt-u-faktichnikh-tsinakh-mln-grn.xlsx"
capinv_path = r"C:\Users\Yuppd_\Documents\67-kapitalni-investitsiyi-za-regionami-u-faktichnikh-tsinakh-mln-grn.xlsx"
income_path = r"C:\Users\Yuppd_\Documents\96-naiavnii-dokhid-u-rozrakhunku-na-odnu-osobu-po-regionakh-grn.xlsx"
unemp_path = r"C:\Users\Yuppd_\Documents\178-riven-bezrobittia-naselennia-u-vitsi-15-70-rokiv-za-mop-po-regionakh-richni-dani.xlsx"
pop_path = r"C:\Users\Yuppd_\Documents\135-chiselnist-naiavnogo-naselennia-na-pochatok-periodu.xlsx"  # може бути не регіональний

OUT_DIR = r"C:\Users\Yuppd_\Documents"

ALLOWED_REGIONS = {
    "Вінницька", "Волинська", "Дніпропетровська", "Донецька", "Житомирська",
    "Закарпатська", "Запорізька", "Івано-Франківська", "Київська", "Кіровоградська",
    "Луганська", "Львівська", "Миколаївська", "Одеська", "Полтавська", "Рівненська",
    "Сумська", "Тернопільська", "Харківська", "Херсонська", "Хмельницька",
    "Черкаська", "Чернівецька", "Чернігівська",
    "Київ", "Севастополь", "Автономна Республіка Крим"
}


def normalize_year(x):
    if pd.isna(x):
        return None
    m = re.search(r"(19\d{2}|20\d{2})", str(x))
    return int(m.group(1)) if m else None


def normalize_region(raw: str) -> str:
    s = str(raw)
    s = s.replace("\xa0", " ")
    s = re.sub(r"\s+", " ", s).strip()
    s = s.replace(".", "")

    s = re.sub(r"\(.*?\)", "", s).strip()
    s = re.sub(r"\b(усього|всього|разом)\b", "", s, flags=re.IGNORECASE).strip()
    s = re.sub(r"\bобласть\b", "", s, flags=re.IGNORECASE).strip()

    low = s.lower()

    if low in ("м київ", "місто київ", "м. київ", "мкиїв"):
        return "Київ"
    if low in ("м севастополь", "місто севастополь", "м. севастополь", "мсевастополь"):
        return "Севастополь"
    if "крим" in low:
        return "Автономна Республіка Крим"
    if low.startswith("україна") or low == "украина":
        return "DROP"

    s = s.strip(" -–—")
    return s


def pick_data_sheet(path: str) -> str:
    xl = pd.ExcelFile(path)
    for s in xl.sheet_names:
        if "опис" not in s.lower() and "description" not in s.lower():
            return s
    return xl.sheet_names[0]


def load_indicator(path: str, value_name: str) -> pd.DataFrame:
    sheet = pick_data_sheet(path)
    df = pd.read_excel(path, sheet_name=sheet)

    if "code" in df.columns:
        first = str(df.iloc[0]["code"]).strip().lower()
        if first in ("коди", "code"):
            df = df.iloc[1:].copy()

    need = {"attributes", "period", "data"}
    if not need.issubset(df.columns):
        raise ValueError(f"У файлі {os.path.basename(path)} інші колонки: {list(df.columns)}")

    out = df[["attributes", "period", "data"]].copy()
    out.columns = ["region_raw", "year_raw", value_name]

    out["year"] = out["year_raw"].apply(normalize_year)
    out.drop(columns=["year_raw"], inplace=True)

    out["region"] = out["region_raw"].apply(normalize_region)
    out.drop(columns=["region_raw"], inplace=True)

    out[value_name] = pd.to_numeric(out[value_name], errors="coerce")

    out = out.dropna(subset=["year"])
    out = out[out["region"] != "DROP"]
    out = out[out["region"].isin(ALLOWED_REGIONS)]

    out = out.groupby(["region", "year"], as_index=False)[value_name].mean()
    return out


def zscore_safe(s: pd.Series) -> pd.Series:
    s = pd.to_numeric(s, errors="coerce")
    mu = s.mean(skipna=True)
    sd = s.std(skipna=True)
    if pd.isna(sd) or sd == 0:
        return s * 0
    return (s - mu) / sd

# Main
def main():
    grp = load_indicator(grp_path, "grp_mln_uah")
    capinv = load_indicator(capinv_path, "capinv_mln_uah")
    income = load_indicator(income_path, "income_per_capita_uah")
    unemp = load_indicator(unemp_path, "unemployment_rate_pct")

    df = grp.merge(capinv, on=["region", "year"], how="outer") \
        .merge(income, on=["region", "year"], how="outer") \
        .merge(unemp, on=["region", "year"], how="outer")

    # Індекс (більше = гірше)
    df["income_z_bad"] = -zscore_safe(df["income_per_capita_uah"])
    df["grp_z_bad"] = -zscore_safe(df["grp_mln_uah"])
    df["capinv_z_bad"] = -zscore_safe(df["capinv_mln_uah"])
    df["unemp_z_bad"] = zscore_safe(df["unemployment_rate_pct"])

    df["depression_index"] = df[["income_z_bad", "grp_z_bad", "capinv_z_bad", "unemp_z_bad"]].mean(axis=1, skipna=True)

    # Рік з найбільшим покриттям
    year_counts = df.groupby("year")["depression_index"].apply(lambda x: x.notna().sum())
    best_year = int(year_counts.idxmax())
    print("Рік з максимальним покриттям:", best_year)

    rank = df[df["year"] == best_year].dropna(subset=["depression_index"]).copy()
    rank = rank.sort_values("depression_index", ascending=False)

    # ТОП-10 гірших і кращих
    worst10 = rank.head(10)
    best10 = rank.tail(10).sort_values("depression_index", ascending=True)

    print("\nТОП-10 НАЙГІРШИХ (більше індекс = гірше):")
    print(worst10[["region", "depression_index"]].to_string(index=False))

    print("\nТОП-10 НАЙКРАЩИХ (менше індекс = краще):")
    print(best10[["region", "depression_index"]].to_string(index=False))

    # Графік ТОП-10 гірших
    plt.figure()
    plt.barh(worst10["region"][::-1], worst10["depression_index"][::-1])
    plt.title(f"ТОП-10 НАЙГІРШИХ регіонів ({best_year})")
    plt.xlabel("Індекс депресивності (більше = гірше)")
    plt.tight_layout()
    plt.show()

    # Графік ТОП-10 кращих
    plt.figure()
    plt.barh(best10["region"][::-1], best10["depression_index"][::-1])
    plt.title(f"ТОП-10 НАЙКРАЩИХ регіонів ({best_year})")
    plt.xlabel("Індекс депресивності (менше = краще)")
    plt.tight_layout()
    plt.show()

    # Динаміка (ТОП-5 гірших)
    top_for_trend = worst10["region"].head(5).tolist()

    plt.figure()
    for r in top_for_trend:
        part = df[df["region"] == r].dropna(subset=["depression_index"])
        plt.plot(part["year"], part["depression_index"], label=r)
    plt.title("Динаміка індексу депресивності (ТОП-5 гірших у вибраному році)")
    plt.xlabel("Рік")
    plt.ylabel("Індекс (більше = гірше)")
    plt.legend()
    plt.tight_layout()
    plt.show()

    # Порівняння безробіття (ТОП-5 гірших)
    plt.figure()
    for r in top_for_trend:
        part = df[df["region"] == r].dropna(subset=["unemployment_rate_pct"])
        plt.plot(part["year"], part["unemployment_rate_pct"], label=r)
    plt.title("Безробіття (МОП) – ТОП-5 гірших регіонів")
    plt.xlabel("Рік")
    plt.ylabel("Безробіття, %")
    plt.legend()
    plt.tight_layout()
    plt.show()

    out_all = os.path.join(OUT_DIR, "regions_merged_indicators_clean.csv")
    out_rank = os.path.join(OUT_DIR, f"regions_rank_{best_year}_clean.csv")

    df.to_csv(out_all, index=False, encoding="utf-8-sig")
    rank.to_csv(out_rank, index=False, encoding="utf-8-sig")

    print("\n Збережено:")
    print(" -", out_all)
    print(" -", out_rank)


if __name__ == "__main__":
    main()
import GEOparse
import pandas as pd

gse = GEOparse.get_GEO(
    filepath="/Users/lyubovsharaborina/PycharmProjects/InterpretNN/data/raw/GSE53441_family.soft"
)

print('Looking what is inside')
print(gse)
print(len(gse.gsms))
print(list(gse.gsms.keys())[:5])

print('Study 1 sample')
first_key = list(gse.gsms.keys())[0]
gsm = gse.gsms[first_key]

print(first_key)
print(gsm.metadata.keys())
print(gsm.table.head())

print('Study metadata')
for key, value in gsm.metadata.items():
    print(key, ":", value)

print('Create sample expression table')
sample_tables = []

for gsm_id, gsm in gse.gsms.items():
    df = gsm.table.copy()
    df = df[["ID_REF", "VALUE"]]
    df = df.rename(columns={"VALUE": gsm_id})
    df = df.set_index("ID_REF")
    sample_tables.append(df)

expression_df = pd.concat(sample_tables, axis=1)
print(expression_df.shape)
print(expression_df.head())

print('Transponing table for ML')
expression_df = expression_df.T
print(expression_df.shape)
print(expression_df.head())

print('Collecting metadata')
metadata_rows = []

for gsm_id, gsm in gse.gsms.items():
    metadata_rows.append({
        "sample_id": gsm_id,
        "title": gsm.metadata.get("title", [""])[0],
        "source_name_ch1": gsm.metadata.get("source_name_ch1", [""])[0],
        "characteristics_ch1": " | ".join(gsm.metadata.get("characteristics_ch1", [])),
    })

metadata_df = pd.DataFrame(metadata_rows)
print(metadata_df.head())

print('Saving prepared data')
expression_df.to_csv("/Users/lyubovsharaborina/PycharmProjects/InterpretNN/data/processed/expression_matrix_GSE53441.csv")
metadata_df.to_csv("/Users/lyubovsharaborina/PycharmProjects/InterpretNN/data/processed/metadata_GSE53441.csv", index=False)

print('Checking data types')
# 1. Посмотреть типы данных
print("Типы данных:")
print(expression_df.dtypes.value_counts())

# 2. Проверить, есть ли object-колонки
object_cols = expression_df.select_dtypes(include=["object"]).columns

print(f"\nКоличество object-колонок: {len(object_cols)}")

# 3. Если есть object → приводим к числам
if len(object_cols) > 0:
    print("\nПреобразуем object → numeric...")

    expression_df[object_cols] = expression_df[object_cols].apply(
        pd.to_numeric, errors="coerce"
    )

    # проверить, сколько появилось NaN
    nan_count = expression_df.isna().sum().sum()
    print(f"Количество NaN после преобразования: {nan_count}")

    # удалить строки/колонки с NaN (вариант 1 — жёсткий)
    expression_df = expression_df.dropna()

    print("После удаления NaN:")
    print(expression_df.shape)

else:
    print("\nВсе колонки уже числовые — преобразование не требуется")

print('Work with NaNs')
expression_df = expression_df.fillna(expression_df.mean())
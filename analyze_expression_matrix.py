import pandas as pd
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from scipy.stats import ttest_ind
import GEOparse


print('Посмотреть все метаданные целиком')
expression_df = pd.read_csv("/Users/lyubovsharaborina/PycharmProjects/InterpretNN/data/processed/expression_matrix_GSE53441.csv", index_col=0)
metadata_df = pd.read_csv("/Users/lyubovsharaborina/PycharmProjects/InterpretNN/data/processed/metadata_GSE53441.csv")
print(metadata_df.to_string(index=False))

print('Проверить, какие реально есть группы')
print(metadata_df["title"].tolist())
print(metadata_df["source_name_ch1"].tolist())
print(metadata_df["characteristics_ch1"].tolist())

print('Создать колонку с меткой класса')
metadata_df["label"] = metadata_df["characteristics_ch1"].apply(
    lambda x: "SCD" if "sickle" in x.lower() else "control"
)

print(metadata_df["label"].value_counts())

print(metadata_df[["sample_id", "title", "label"]])
print(metadata_df["label"].value_counts())

print('Синхронизировать порядок sample_id с expression matrix')
# Проверяем порядок
expr_order = list(expression_df.index)
meta_order = list(metadata_df["sample_id"])

if expr_order != meta_order:
    print("Порядок НЕ совпадает — синхронизируем metadata")

    metadata_df = (
        metadata_df
        .set_index("sample_id")
        .loc[expression_df.index]
        .reset_index()
    )

    print("Синхронизация выполнена")
else:
    print("Порядок уже совпадает — ничего делать не нужно")


print('Уменьшить число признаков')
variance = expression_df.var(axis=0)
top_genes = variance.sort_values(ascending=False).head(2000).index
expression_filtered = expression_df[top_genes]

print(expression_filtered.shape)

print('Делаем PCA')


X = expression_filtered.values
y = metadata_df["label"].values

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

plt.figure(figsize=(8, 6))

for label in sorted(set(y)):
    idx = [i for i, v in enumerate(y) if v == label]
    plt.scatter(X_pca[idx, 0], X_pca[idx, 1], label=label)

for i, sample in enumerate(expression_filtered.index):
    plt.annotate(sample, (X_pca[i, 0], X_pca[i, 1]), fontsize=8)

plt.xlabel("PC1")
plt.ylabel("PC2")
plt.title("PCA")
plt.legend()
plt.tight_layout()
plt.show()


print('Делаем differential expression')

# синхронизация
metadata_df = metadata_df.set_index("sample_id")
metadata_df = metadata_df.loc[expression_filtered.index]

# разделение групп
group_scd = expression_filtered[metadata_df["label"] == "SCD"]
group_ctrl = expression_filtered[metadata_df["label"] == "control"]

print(group_scd.shape)
print(group_ctrl.shape)

results = []

for gene in expression_filtered.columns:
    stat, p = ttest_ind(group_scd[gene], group_ctrl[gene])
    results.append((gene, p))

df_results = pd.DataFrame(results, columns=["gene", "p_value"])
df_results = df_results.sort_values("p_value")

print(df_results.head(20))

print('Делаем маппинг!')

gpl = GEOparse.get_GEO("GPL570")

pd.set_option("display.max_columns", None)
# выбираем нужные колонки аннотации
annotation = gpl.table[["ID", "Gene Symbol", "Gene Title"]].copy()

# переименовываем под merge
annotation = annotation.rename(columns={
    "ID": "gene",
    "Gene Symbol": "gene_symbol",
    "Gene Title": "gene_title"
})

# мержим с результатами differential expression
df_results = df_results.merge(annotation, on="gene", how="left")

# смотрим топ
print(df_results[["gene", "gene_symbol", "gene_title", "p_value"]].head(20).to_string(index=False))
df_results["gene_symbol_clean"] = df_results["gene_symbol"].apply(
    lambda x: None if pd.isna(x) else str(x).split(" /// ")[0]
)

print(df_results[["gene", "gene_symbol", "gene_symbol_clean", "gene_title", "p_value"]].head(20).to_string(index=False))



hbb_rows = df_results[
    df_results["gene_symbol"].astype(str).str.contains("HBB", case=False, na=False)
]

print(hbb_rows[["gene", "gene_symbol", "gene_title", "p_value"]].to_string(index=False))

df_results.to_csv(
    "/Users/lyubovsharaborina/PycharmProjects/InterpretNN/data/processed/differential_expression_annotated.csv",
    index=False
)



"""
Work-preference analysis (Office/Hybrid/Remote)
Data : Cisco Global Hybrid Work Study 2022 (26 countries)

Input : data.xlsx (sheet 'Feuil1', header on row 2, colonnes B:M)
Output : figures_v3/*.png and result_v3.xlsx

Quick Walkthrough
"""

import os
import numpy as np
import pandas as pd
from scipy import stats
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
from sklearn.metrics import silhouette_score
import matplotlib

# Saves graph as PNG without opening outside graphics window
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# General configuration (Output pathways)
INPUT_EXCEL = "Spreadsheet_w_Ind.xlsx"
OUTPUT_EXCEL = "result_v3.xlsx"
FIGURES_DIR = "figures_v3"

# Creation of output file if not already existing
os.makedirs(FIGURES_DIR, exist_ok=True)

# Graphics visuals
sns.set_theme(style="whitegrid", font="DejaVu Sans")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"

# Python dictionary storing all tables before final Excel export
tables_to_export = {}


###
# Useful functions (VIF and Linear Regression OLS)
###


def compute_vif(predictors_df):
    """
    Computes VIF (Variance Inflation Factor) for every indicator.
    Principle : Regression of each variable X_j on all others X variables,
    we get R², and compute VIF = 1 / (1 - R²).
    """
    vif_results = {}

    for col_name in predictors_df.columns:
        y = predictors_df[col_name].to_numpy(dtype=float)
        other_columns = [c for c in predictors_df.columns if c != col_name]
        X_others = predictors_df[other_columns].to_numpy(dtype=float)

        ones_column = np.ones(len(y))
        X_design = np.column_stack([ones_column, X_others])

        beta, _, _, _ = np.linalg.lstsq(X_design, y, rcond=None)
        y_predicted = X_design @ beta

        ss_residual = np.sum((y - y_predicted) ** 2)
        ss_total = np.sum((y - np.mean(y)) ** 2)
        r_squared = 1.0 - (ss_residual / ss_total)

        vif_results[col_name] = 1.0 / (1.0 - r_squared)

    return pd.Series(vif_results, name="VIF")


def fit_ols(y_values, X_values, predictor_names):
    """
    Estimates linear regression with Ordinary Least Squares (OLS) method :
        y = b0 + b1*X1 + b2*X2 + ... + error term
    """
    y = np.asarray(y_values, dtype=float)
    X_raw = np.asarray(X_values, dtype=float)

    if X_raw.ndim == 1:
        X_raw = X_raw.reshape(-1, 1)

    n_obs = len(y)
    ones_column = np.ones(n_obs)
    X = np.column_stack([ones_column, X_raw])

    n_params = X.shape[1]
    df_resid = n_obs - n_params

    # Coefficients estimate : beta = (X'X)^(-1) X'y
    xtx = X.T @ X
    xtx_inv = np.linalg.inv(xtx)
    beta = xtx_inv @ (X.T @ y)

    # Ajusted values, residuals et estimated residuals variance (s²)
    fitted_values = X @ beta
    residuals = y - fitted_values
    sse = np.sum(residuals ** 2)
    s2 = sse / df_resid

    # Co-variance matrix and standard errors
    cov_beta = s2 * xtx_inv
    std_errors = np.sqrt(np.diag(cov_beta))

    # T statistics and bilateral p-values
    t_stats = beta / std_errors
    p_values = 2.0 * stats.t.sf(np.abs(t_stats), df=df_resid)

    # Confidence intervals (95%)
    t_critical = stats.t.ppf(0.975, df=df_resid)
    ci_low = beta - t_critical * std_errors
    ci_high = beta + t_critical * std_errors

    coef_table = pd.DataFrame(
        {
            "coef": beta,
            "se": std_errors,
            "t": t_stats,
            "p": p_values,
            "ci_low": ci_low,
            "ci_high": ci_high,
        },
        index=["const"] + list(predictor_names),
    ).round(4)

    # R², adjusted R² et global F test 
    sst = np.sum((y - np.mean(y)) ** 2)
    r2 = 1.0 - (sse / sst)
    adj_r2 = 1.0 - (1.0 - r2) * (n_obs - 1) / df_resid

    n_predictors = n_params - 1
    f_stat = (r2 / n_predictors) / ((1.0 - r2) / df_resid)
    f_pvalue = stats.f.sf(f_stat, dfn=n_predictors, dfd=df_resid)

    fit_info = {
        "n": n_obs,
        "R2": r2,
        "adjR2": adj_r2,
        "F": f_stat,
        "pF": f_pvalue,
        "resid": residuals,
        "fitted": fitted_values,
        "s": np.sqrt(s2),
    }

    return coef_table, fit_info


def run_and_store_regression(data_df, dep_var, pred_vars, sheet_tag):
    """
    OLS Regression and stores results in tables_to_export.
    """
    y = data_df[dep_var].to_numpy()
    X = data_df[pred_vars].to_numpy()

    coef_df, fit_dict = fit_ols(y, X, pred_vars)

    summary_keys = ["n", "R2", "adjR2", "F", "pF"]
    summary_dict = {}
    for key in summary_keys:
        summary_dict[key] = fit_dict[key]

    summary_series = pd.Series(summary_dict).round(4)

    tables_to_export[f"09_{sheet_tag}_coef"] = coef_df.reset_index().rename(columns={"index": "term"})
    tables_to_export[f"09_{sheet_tag}_fit"] = summary_series.rename("value").reset_index()

    return coef_df, fit_dict, summary_series


###
# STEP 1 : Data Loading
###

raw = pd.read_excel(INPUT_EXCEL, sheet_name="Feuil1", header=1, usecols="B:M")
raw = raw.dropna(subset=["ISO3 Code"]).copy()
raw.columns = [
    "ISO3", "Country", "Office", "Hybrid", "Remote", "Other_x",
    "Region", "GDP_pc", "lnGDP_x", "Pop", "UrbanPop", "UrbanPct_x",
]

columns_to_keep = ["ISO3", "Country", "Region", "Office", "Hybrid", "Remote", "GDP_pc", "Pop", "UrbanPop"]
df = raw[columns_to_keep].copy()

df["Country"] = df["Country"].replace({
    "South Korea (Korea, Republic of.)": "South Korea",
    "Viet Nam": "Vietnam",
})

df["Other"] = 100.0 - (df["Office"] + df["Hybrid"] + df["Remote"])
df["lnGDP"] = np.log(df["GDP_pc"])
df["Urban"] = (df["UrbanPop"] / df["Pop"]) * 100.0
df = df.reset_index(drop=True)


###
# STEP 2 : Data quality checks
###

row_sums = df["Office"] + df["Hybrid"] + df["Remote"]

checks = pd.DataFrame({
    "n_countries": [len(df)],
    "missing_values": [int(df.isna().sum().sum())],
    "duplicate_countries": [int(df["Country"].duplicated().sum())],
    "min_row_sum": [row_sums.min()],
    "max_row_sum": [row_sums.max()],
    "urban_pct_min": [df["Urban"].min()],
    "urban_pct_max": [df["Urban"].max()],
})

tables_to_export["01_checks"] = checks
print("[01_checks]")
print(checks.T, "\n")


###
# STEP 3 : Descriptive Statistics (Figures 1 and 2)
###

desc_variables = ["Office", "Hybrid", "Remote", "Other", "GDP_pc", "lnGDP", "Urban"]
desc_table = df[desc_variables].agg(["count", "mean", "std", "min", "median", "max"]).T
desc_table["skew"] = df[desc_variables].skew()

tables_to_export["02_descriptives"] = desc_table.round(2).reset_index().rename(columns={"index": "variable"})
print("[02_descriptives]")
print(desc_table.round(2), "\n")

region_vars = ["Office", "Hybrid", "Remote", "GDP_pc", "Urban"]
by_region = df.groupby("Region")[region_vars].agg(["count", "mean"]).round(1)
by_region.columns = [f"{var}_{stat}" for var, stat in by_region.columns]
tables_to_export["03_by_region"] = by_region.reset_index()

# Figure 1 : GDP per capita and ln(GDP per capita) distribution
fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))

sns.histplot(df["GDP_pc"], bins=10, ax=axes[0], color="#4C72B0")
axes[0].set_xlabel("GDP per capita, PPP 2021 (int. $)")
axes[0].set_ylabel("Countries")
axes[0].set_title(f"Raw (skew = {df['GDP_pc'].skew():.2f})")

# 4-item scale on x axis for clean visual
raw_ticks = [20000, 60000, 100000, 140000]
axes[0].set_xticks(raw_ticks)
axes[0].set_xticklabels(["20k", "60k", "100k", "140k"])

sns.histplot(df["lnGDP"], bins=10, ax=axes[1], color="#4C72B0")
axes[1].set_xlabel("ln(GDP per capita)")
axes[1].set_ylabel("Countries")
axes[1].set_title(f"Logged (skew = {df['lnGDP'].skew():.2f})")

fig.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "fig1_gdp_log.png"))
plt.close(fig)

# Figure 2 : Boxplot of the 3 preferences
fig, ax = plt.subplots(figsize=(5.5, 3.2))
preferences_df = df[["Office", "Hybrid", "Remote"]]

sns.boxplot(data=preferences_df, orient="h", ax=ax, color="#9ecae1")
sns.stripplot(data=preferences_df, orient="h", ax=ax, color="#08519c", size=3)
ax.set_xlabel("Share of employees (%)")

fig.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "fig2_preferences_box.png"))
plt.close(fig)


###
# STEP 4 : Correlation and VIF 
###

corr_variables = ["Office", "Remote", "lnGDP", "Urban"]
pearson_matrix = df[corr_variables].corr(method="pearson")
spearman_matrix = df[corr_variables].corr(method="spearman")

tables_to_export["04_pearson"] = pearson_matrix.round(2).reset_index()
tables_to_export["04_spearman"] = spearman_matrix.round(2).reset_index()

pearson_pairs = []
for i in range(len(corr_variables)):
    for j in range(i + 1, len(corr_variables)):
        var_a = corr_variables[i]
        var_b = corr_variables[j]
        r_val, p_val = stats.pearsonr(df[var_a], df[var_b])
        pearson_pairs.append({
            "var_1": var_a,
            "var_2": var_b,
            "r": round(r_val, 3),
            "p": round(p_val, 3),
        })

pearson_p_df = pd.DataFrame(pearson_pairs)
tables_to_export["04_pearson_p"] = pearson_p_df


vif_series = compute_vif(df[["lnGDP", "Urban"]])
tables_to_export["05_vif"] = vif_series.round(2).reset_index().rename(columns={"index": "variable"})

print("[04_pearson_p]")
print(pearson_p_df.to_string(index=False), "\n")
print("[05_vif]")
print(vif_series.round(2).to_string(), "\n")


###
# STEP 5 : Hierarchical clustering (ward, k=3) (Figures 3 and 4)
###

cluster_inputs = df[["Office", "Remote"]]
Z_df = (cluster_inputs - cluster_inputs.mean()) / cluster_inputs.std()
Z = Z_df.to_numpy()

silhouette_rows = []
for k in range(2, 7):
    row_data = {"k": k}
    for method_name in ["single", "average", "ward"]:
        linkage_mat = linkage(Z, method=method_name, metric="euclidean")
        labels = fcluster(linkage_mat, t=k, criterion="maxclust")
        row_data[method_name] = round(silhouette_score(Z, labels), 3)
    silhouette_rows.append(row_data)

silhouette_table = pd.DataFrame(silhouette_rows)
tables_to_export["06_silhouette"] = silhouette_table

K = 3
L_ward = linkage(Z, method="ward", metric="euclidean")
df["Cluster_raw"] = fcluster(L_ward, t=K, criterion="maxclust")

ordered_clusters = df.groupby("Cluster_raw")["Office"].mean().sort_values().index
cluster_mapping = {}
for new_id, old_id in enumerate(ordered_clusters, start=1):
    cluster_mapping[old_id] = new_id

df["Cluster"] = df["Cluster_raw"].map(cluster_mapping)

cluster_profile = df.groupby("Cluster").agg(
    n=("Country", "size"),
    Office=("Office", "mean"),
    Hybrid=("Hybrid", "mean"),
    Remote=("Remote", "mean"),
    GDP_pc=("GDP_pc", "mean"),
    Urban=("Urban", "mean"),
).round(1)

cluster_profile["Countries"] = df.groupby("Cluster")["Country"].apply(lambda s: ", ".join(s))
tables_to_export["07_cluster_profile"] = cluster_profile.reset_index()

cluster_members = df[["Country", "Region", "Cluster", "Office", "Hybrid", "Remote"]].sort_values(["Cluster", "Country"])
tables_to_export["07_cluster_members"] = cluster_members

print("[06_silhouette]")
print(silhouette_table.to_string(index=False), "\n")
print("[07_cluster_profile]")
print(cluster_profile.to_string(), "\n")

# Figure 3 : Dendrogramme
fig, ax = plt.subplots(figsize=(7, 4.2))
cut_threshold = L_ward[-K + 1, 2] - 1e-9
dendrogram(
    L_ward,
    labels=df["Country"].to_numpy(),
    leaf_rotation=90,
    leaf_font_size=8,
    ax=ax,
    color_threshold=cut_threshold,
)
ax.set_ylabel("Ward distance")
fig.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "fig3_dendrogram.png"))
plt.close(fig)

# Figure 4 : Scatter plot Office vs Remote colored by cluster
fig, ax = plt.subplots(figsize=(6, 4.2))
sns.scatterplot(data=df, x="Office", y="Remote", hue="Cluster", palette="Set2", s=60, ax=ax)

for _, row in df.iterrows():
    ax.annotate(
        row["ISO3"],
        (row["Office"], row["Remote"]),
        fontsize=6.5,
        xytext=(3, 3),
        textcoords="offset points",
    )

ax.set_xlabel("Prefer office (%)")
ax.set_ylabel("Prefer fully remote (%)")
fig.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "fig4_cluster_scatter.png"))
plt.close(fig)


###
# STEP 6 : Clusters comparison (Anova)
###

test_rows = []
test_variables = ["Office", "Remote", "Hybrid", "lnGDP", "Urban"]

for var in test_variables:
    groups = []
    for c in range(1, K + 1):
        groups.append(df.loc[df["Cluster"] == c, var])

    f_stat, p_anova = stats.f_oneway(*groups)
    

    overall_mean = df[var].mean()
    ss_between = sum(len(g) * ((g.mean() - overall_mean) ** 2) for g in groups)
    ss_total = np.sum((df[var] - overall_mean) ** 2)
    eta_squared = ss_between / ss_total

    test_rows.append({
        "variable": var,
        "ANOVA_F": round(f_stat, 4),
        "ANOVA_p": round(p_anova, 4),
        "eta_sq": round(eta_squared, 4),
    })

cluster_tests_df = pd.DataFrame(test_rows)
tables_to_export["08_cluster_tests"] = cluster_tests_df
print("[08_cluster_tests]")
print(cluster_tests_df.to_string(index=False), "\n")


###
# STEP 7 : Multiple linear regression (OLS) (Figures 6 and 7)
###

main_models = {}

for dep_var in ["Office", "Remote"]:
    coef_df, fit_dict, summary_s = run_and_store_regression(
        data_df=df,
        dep_var=dep_var,
        pred_vars=["lnGDP", "Urban"],
        sheet_tag=f"{dep_var}_main",
    )
    main_models[dep_var] = (coef_df, fit_dict, summary_s)

    print(f"[09_{dep_var}_main - coefficients]")
    print(coef_df.to_string())
    print(f"[09_{dep_var}_main - fit & diagnostics]")
    print(summary_s.to_string(), "\n")

for dep_var in ["Office", "Remote"]:
    for pred_var in ["lnGDP", "Urban"]:
        run_and_store_regression(
            data_df=df,
            dep_var=dep_var,
            pred_vars=[pred_var],
            sheet_tag=f"{dep_var}_{pred_var}_only",
        )

# Figure 5 : Diagnostics graph of main 2 models
fig, axes = plt.subplots(2, 2, figsize=(7, 6))

for row_idx, dep_var in enumerate(["Office", "Remote"]):
    fit_dict = main_models[dep_var][1]
    residuals = fit_dict["resid"]
    fitted = fit_dict["fitted"]
    std_residuals = (residuals - residuals.mean()) / residuals.std(ddof=1)

    axes[row_idx, 0].scatter(fitted, residuals, s=18)
    axes[row_idx, 0].axhline(0, color="black", lw=0.8)
    axes[row_idx, 0].set_xlabel("Fitted")
    axes[row_idx, 0].set_ylabel(f"Residuals ({dep_var})")
    axes[row_idx, 0].set_title("Residuals vs fitted")

    stats.probplot(std_residuals, dist="norm", plot=axes[row_idx, 1])
    axes[row_idx, 1].set_title("Normal Q-Q")
    axes[row_idx, 1].get_lines()[0].set_markersize(4)
    

fig.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "fig5_regression_diagnostics.png"))
plt.close(fig)

# Figure 6 : Scatter plot of preference for each predictive indicator
fig, axes = plt.subplots(2, 2, figsize=(8, 6))

for row_idx, dep_var in enumerate(["Office", "Remote"]):
    for col_idx, pred_var in enumerate(["lnGDP", "Urban"]):
        sns.regplot(
            data=df,
            x=pred_var,
            y=dep_var,
            ax=axes[row_idx, col_idx],
            scatter_kws={"s": 18},
            line_kws={"lw": 1},
            ci=95,
        )
        x_label = "ln(GDP per capita)" if pred_var == "lnGDP" else "Urban population (%)"
        axes[row_idx, col_idx].set_xlabel(x_label)
        axes[row_idx, col_idx].set_ylabel(f"{dep_var} (%)")

fig.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "fig6_scatter_predictors.png"))
plt.close(fig)


###
# STEP 8 : Robustness Check
###

robustness_rows = []

sample_variants = {
    "Full sample (n=26)": df,
    "Excluding Hong Kong": df[df["ISO3"] != "HKG"],
    "Excluding Singapore": df[df["ISO3"] != "SGP"],
    "Excluding HK + Singapore (100% urban)": df[~df["ISO3"].isin(["HKG", "SGP"])],
    "Excluding Netherlands (highest office)": df[df["ISO3"] != "NLD"],
    "Excluding Indonesia (lowest remote)": df[df["ISO3"] != "IDN"],
}

for variant_name, subset_df in sample_variants.items():
    for dep_var in ["Office", "Remote"]:
        coef_df, fit_dict = fit_ols(
            y_values=subset_df[dep_var].to_numpy(),
            X_values=subset_df[["lnGDP", "Urban"]].to_numpy(),
            predictor_names=["lnGDP", "Urban"],
        )
        robustness_rows.append({
            "variant": variant_name,
            "dep": dep_var,
            "n": fit_dict["n"],
            "b_GDP": coef_df.loc["lnGDP", "coef"],
            "p_GDP": coef_df.loc["lnGDP", "p"],
            "b_Urban": coef_df.loc["Urban", "coef"],
            "p_Urban": coef_df.loc["Urban", "p"],
            "adjR2": fit_dict["adjR2"],
            "p_F": fit_dict["pF"],
        })

df_raw_gdp = df.copy()
df_raw_gdp["GDPk"] = df_raw_gdp["GDP_pc"] / 1000.0

for dep_var in ["Office", "Remote"]:
    coef_df, fit_dict = fit_ols(
        y_values=df_raw_gdp[dep_var].to_numpy(),
        X_values=df_raw_gdp[["GDPk", "Urban"]].to_numpy(),
        predictor_names=["GDPk", "Urban"],
    )
    robustness_rows.append({
        "variant": "Raw GDP ($000) instead of log",
        "dep": dep_var,
        "n": fit_dict["n"],
        "b_GDP": coef_df.loc["GDPk", "coef"],
        "p_GDP": coef_df.loc["GDPk", "p"],
        "b_Urban": coef_df.loc["Urban", "coef"],
        "p_Urban": coef_df.loc["Urban", "p"],
        "adjR2": fit_dict["adjR2"],
        "p_F": fit_dict["pF"],
    })

robustness_df = pd.DataFrame(robustness_rows).round(3)
tables_to_export["10_robustness"] = robustness_df
print("[10_robustness]")
print(robustness_df.to_string(index=False), "\n")





###
# STEP 9 : Excel Export
###

with pd.ExcelWriter(OUTPUT_EXCEL) as writer:
    for sheet_name, table_df in tables_to_export.items():
        table_df.to_excel(writer, sheet_name=sheet_name[:31], index=False)

    df.to_excel(writer, sheet_name="clean_data", index=False)
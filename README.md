# Work-preference analysis — Cisco Global Hybrid Work Study 2022

This project analyzes employee preferences regarding office, hybrid, and remote work across 26 international markets, cross-referencing them with GDP per capita (PPP) and urbanization rates (World Bank).

## 1. Installation (Windows)

Follow these steps in **Command Prompt** or **PowerShell** from the folder containing `analysis_v3.py`, `requirements.txt`, and `Spreadsheet_w_Ind.xlsx`:

1. **Check that Python is installed:**

   ```
   python --version
   
   ```

   *(If `python` is not recognized, install Python 3 from python.org and make sure to check **"Add python.exe to PATH"** during installation.)*

2. **Create and activate a virtual environment (recommended):**

   ```
   python -m venv .venv
   .venv\Scripts\activate
   
   ```

3. **Upgrade `pip` and install the required libraries from `requirements.txt`:**

   ```
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   
   ```

4. **Run the script:**

   ```
   python analysis_v3.py
   
   ```

   This generates `result_v3.xlsx` and the chart images inside the `figures_v3\` folder.

## 2. Walkthrough (`analysis_v3.py`)

### Prerequisites

* Having the source data file Spreadsheet_w_Ind in the same folder

### Set-up and useful functions

* **General parameters** : defines the paths `INPUT_EXCEL = "data.xlsx"`, `OUTPUT_EXCEL = "result_v3.xlsx"`, and `FIGURES_DIR = "figures_v3"`, automatically creates the output directory for the charts, and initializes the `tables_to_export` dictionary.

* **`compute_vif`** : computes VIF ($\text{VIF} = \frac{1}{1 - R^2}$) to check for the absence of excessive multicollinearity among explanatory variables.

* **`fit_ols` & `run_and_store_regression`** : estimate the linear regression using ordinary least squares via $\hat{\beta} = (X^\top X)^{-1} X^\top y$, and then compute standard errors, $t$-statistics, 95% confidence intervals, $R^2$, adjusted $R^2$ and the overall $F$-test

### 9-Step Analysis 

1. **STEP 1 — Data loading and reconstruction:** reads the `Feuil1` tab from `data.xlsx` (header on row 2, columns `B:M`), filters for valid rows, standardizes country names (*South Korea*, *Vietnam*), and performs direct recalculations in Python for `Other`, `lnGDP` ($\ln(\text{GDP per capita})$), and `Urban` ($\text{Urban population} / \text{Total population} \times 100$).

2. **STEP 2 — Quality checks (`01_checks`)** : Checks the number of countries ($n = 26$), the absence of missing values ​​or duplicates, as well as the range of the sums of shares (`Office + Hybrid + Remote`) and of the urbanization rates.

3. **STEP 3 — Descriptive Statistics (`02_descriptives`, `03_by_region`)** : Computes the count, mean, standard deviation, minimum, median, maximum, and skewness, as well as the means by region. Generates **`fig1_gdp_log.png`** (comparison of raw GDP vs. $\ln(\text{GDP})$) and **`fig2_preferences_box.png`** (distribution of the three work modes).

4. **STEP 4 — VIF and correlation (`04_pearson`, `04_spearman`, `04_pearson_p`, `05_vif`)** : evaluates linear and rank correlations between preferences and macroeconomic variables, and checks the VIF between `lnGDP` and `Urban`.

5. **STEP 5 — Hierarchical clustering (`06_silhouette`, `07_cluster_profile`, `07_cluster_members`)** : Standardizes `Office` and `Remote` into $z$-scores, compares the `single`, `average`, and `ward` methods for $k \in [2..6]$ using the silhouette score, selects the **Ward** method with $K = 3$ **clusters** (re-indexed by the increasing proportion of `Office`), and generates **`fig3_dendrogram.png`** and **`fig4_cluster_scatter.png`**.

6. **STEP 6 — Cluster comparison (`08_cluster_tests`)** : Test the differences between the 3 groups using ANOVA ($F$, $\eta^2$) and Kruskal-Wallis ($H$) for preferences, as well as for `lnGDP` and `Urban`.

7. **STEP 7 — Multiple Regression (`09_*_coef`, `09_*_fit`)** : estimates the main models (`Office ~ lnGDP + Urban` and `Remote ~ lnGDP + Urban`) as well as simple models with a single predictor, and produces **`fig5_regression_diagnostics.png`** (residuals, Q-Q plot) and **`fig6_scatter_predictors.png`**.

8. **STEP 8 — Robustness checks (`10_robustness`, `11_spearman_tests`)** : re-estimates the regressions by successively removing outliers (Hong Kong, Singapore, the Netherlands, Indonesia), using raw GDP in thousands of dollars instead of the logarithm, and checking Spearman’s rank correlations.

9. **STEP 9 — Export to Excel** : saves each table in a dedicated tab of `result_v3.xlsx` as well as all the cleaned data in the `clean_data` tab.

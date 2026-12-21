# ChemSim フィッティング用 CSV 列名/単位ルール & データパック仕様

このリファレンスは、`backend/chemsim/fitting/parsers.py` が認識する表形式（CSV / TSV / セミコロン区切り / 空白区切り、`#` コメント行対応）と、`datapacks/schema.json` のデータパック仕様をまとめたガイドです。

---

## 1. CSV/TSV 自動単位変換ルール

列見出しの大文字小文字・記号は正規化され、以下の別名（エイリアス）から SI 単位へ自動変換されます。

| データ種別 | 認識される列名の例（一部） | 自動変換後の内部単位・注意点 |
| :--- | :--- | :--- |
| **温度** | `T_C`, `temp_c`, `temperature_c`, `t_degc` / `T_K`, `temp_k` / `T`, `temp` | 内部的に `T_K` / `T_C` の両方を保持。`T` のみの場合は値 `< 200` を °C、`>= 200` を K として自動判定 |
| **分圧・蒸気圧** | `P_CO2_kPa`, `Psat_kPa`, `P_kPa`, `P_CO2`, `P` / `*_Pa` / `*_bar` / `*_mmHg` / `*_atm` | kPa / Pa / bar / mmHg / atm を自動換算。単位なしの `P_CO2` / `Psat` / `P` は **kPa** 扱い |
| **アミン濃度** | `wt_frac`, `w_amine`, `wt` / `wt_pct`, `wt_percent`, `%` 含む列名 | 値 `> 1.0` の場合は `val / 100` として質量分率（0〜1）に自動変換。列がなければ `--wt-frac` 既定値を使用 |
| **CO₂ ローディング** | `alpha`, `loading`, `co2_loading`, `alpha_co2` | mol CO₂ / mol 活性アミン（無次元） |
| **微分吸収熱** | `dH_abs_kJ_mol`, `dH_abs`, `heat_of_absorption` / `dH_abs_J_mol`, `dH_J_mol` | 内部で kJ/mol（符号は `--exothermic-positive auto` により平均値が正なら発熱を負 `-|dH|` へ自動反転） |
| **液密度** | `rho_kg_m3`, `rho`, `density` / `rho_g_cm3`, `rho_g_ml` | `kg/m³`。`rho` 列で値 `< 5.0` の場合は g/cm³ とみなし ×1000 自動換算 |
| **液比熱** | `Cp_J_mol_K`, `cp_liq`, `cp` / `Cp_kJ_kg_K`, `Cp_J_g_K`, `cp_mass` | 質量比熱（`kJ/(kg·K)` 等）を与える場合は `--mw`（g/mol）が必須（自動モル換算） |
| **DFT / pKa 平衡** | `pKa` / `lnK` / `log10K` / `dG_kJ_mol`, `delta_g` / `dH_kJ_mol` | 多温度表では各行に `T_C`（または `T_K`）と `pKa` / `lnK` / `dG_kJ_mol` のいずれかが必要 |
| **塔内プロファイル** | `stage`（1始まり段番号）, `T_C`, `y_CO2`, `y_CO2_pct`, `y_H2O`, `y_H2O_pct` | `y_CO2` で値 `> 1.0` または `*_pct` 列は `val / 100` としてモル分率へ自動変換 |

---

## 2. サブコマンド別 CSV 最小テンプレート（合成数値例）

### `fit-vle` 用 CSV（最低 2 点・2 温度以上推奨）

```csv
T_C,wt_pct,alpha,P_CO2_kPa
40,30,0.15,0.005
40,30,0.45,1.250
80,30,0.15,0.170
80,30,0.45,26.50
```

- **ポイント**: 単一温度のみだと `ln K = A + B/T` の温度勾配（`B` 係数）が同定できません。吸収帯（例: 40 °C）〜再生帯（例: 100〜120 °C）を含む複数温度データを与えてください。

### `fit-heat` 用 CSV（最低 2 点）

```csv
T_C,wt_pct,alpha,dH_abs_kJ_mol
40,30,0.20,80.0
40,30,0.50,45.0
80,30,0.20,78.0
```

- 発熱を正値（`+80.0`）で記述しても負値（`-80.0`）で記述しても、既定の `exothermic_positive=auto` が正しく判定します。

### `fit-pure` 用 CSV（蒸気圧 / 密度 / 液比熱）

- 蒸気圧（`--psat-csv`）:
  ```csv
  T_C,Psat_kPa
  80,0.25
  100,0.65
  120,1.40
  140,2.90
  160,5.50
  ```
  - 5点以上かつ温度幅 `>= 35 K` で正則化 DIPPR 101（`A, B, C`）、それ未満では 2 定数 Antoine（`A, B`）にフォールバックします。
- 液密度（`--density-csv`）: `T_C,rho_kg_m3`（温度幅 `< 1 K` なら定数 + 既定勾配）。
- 液比熱（`--cp-csv`）: `T_C,Cp_J_mol_K` または `T_C,Cp_kJ_kg_K`（質量基準時は `--mw` 必須）。

### `fit-dft` 用 CSV または単一点指定

- 多温度表（`--csv`）:
  ```csv
  T_C,pKa
  20,8.80
  40,8.40
  80,7.70
  ```
- 単一点指定（`--pka` または `--dg` ＋任意 `--dh`）:
  - 基準定義は `BH+ <-> B + H+`（解離方向 `deprotonation`、モル濃度基準 `molarity`）。
  - プロトン化反応方向 `B + H+ -> BH+` の自由エネルギー・エンタルピーを入力する場合は `--direction protonation` を指定。
  - モル分率基準の値を使う場合は `--basis mole_fraction` を指定（水の標準モル濃度 $C_{w0}$ で自動換算）。

### `fit-column` 用 CSV（吸収塔段別プロファイル）

```csv
stage,T_C,y_CO2_pct
1,54.0,1.0
5,70.0,3.4
10,53.5,10.2
```

- 目標回収率 `--target-capture`（例: `90.0`）のみ、プロファイル CSV のみ、または両方同時の指定が可能です。

---

## 3. 外部 JSON データパック構造（`datapacks/schema.json`）

ChemSim の計算コアはデータを持たず、`datapacks/*.json` から動的に以下を読み込みます。

| トップレベルキー | 必須 | 主な内容 |
| :--- | :---: | :--- |
| `meta` | 必須 | `id`, `name`, `license`, `is_literature_free`, `description` |
| `aqueous_equilibria` | 任意 | 背景水系平衡定数 `K_w`, `K_CO2_1`, `K_CO2_2`, `H_CO2`, `K_H2S_1`, `K_H2S_2`, `H_H2S` と反応エンタルピー |
| `components` | 必須 | 成分物性（`name`, `mw` [kg/mol], `role`, `volatile`, `cp_ig_coeffs`, `cp_liq_coeffs`, `dh_vap_ref`, `psat_model`/`psat_params`, `density_model`/`density_params`, 必要に応じ `henry_inert_params`） |
| `systems` | 必須 | 吸収化学系（`id`, `name`, `components`, `amines` [`protonation_lnK_coeffs`, `forms_carbamate`, `carbamate_lnK_coeffs`, `dh_abs_*`], `acid_gases`, `strong_electrolytes`, `default_solvent_wt_frac`, `equilibria_id`） |
| `presets` | 任意 | フローシート JSON 辞書（`units`, `connections`, `chemical_system_id` 等） |
| `fitting_samples` | 任意 | `fit-*` サブコマンドや UI から呼び出せるサンプル CSV 辞書 |

### 環境変数によるデータパック / カスタム DB 制御

- `CHEMSIM_DATAPACKS`:
  - 未設定時: `datapacks/` 直下および `datapacks/local/` の全 JSON パックをロード（`synthetic_demo` が先にロードされ、存在する他パックで拡張）。
  - 例 `CHEMSIM_DATAPACKS=synthetic_demo`: 合成デモパックのみを読み込む **純粋 OSS モード**。
  - CLI では `--datapacks <spec>` オプションで同じ指定ができます。
- `CHEMSIM_CUSTOM_DB`:
  - カスタム溶媒登録先（既定: `datapacks/local/custom_databank.json`）。
  - テスト・検証や一時実験では `--custom-db /tmp/test_custom.json` を指定し、リポジトリの `datapacks/local/` を汚さないようにします。

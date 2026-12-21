---
name: chemsim
description: >-
  化学吸収プロセスシミュレータ ChemSim の計算実行・VLE解析・物性フィッティング・カスタム溶媒登録・データパック運用を行うコアスキル。
  CO2/H2S 化学吸収のフローシート計算（吸収塔・再生塔・平衡段/Rate-Based 物質移動段・閉ループKPI/水力プロファイル）、
  Kent-Eisenberg / Electrolyte-NRTL（e-NRTL）電解質熱力学・VLE等温線・活量係数・イオン種スペシエーション、
  実験CSV/DFT/パイロット出力からの物性・e-NRTL・Murphree効率フィッティング、データパック切替・純OSSモード運用を Python コア（numpy + scipy のみ、REST API / React 不要）で実行するときに使用する。
---

# ChemSim コア利用ガイド（CLI / Python 計算エンジン）

## 概要（Overview）

**ChemSim** は、データ非依存の化学吸収（CO₂ / H₂S 回収）プロセス計算エンジンと外部 JSON データパックを分離したプロセスシミュレータです。
このスキル `chemsim` は **Python コア計算機能・Textual TUI・統合 CLI**（`./scripts/chemsim_cli.py`）を扱い、**純 Python 環境だけで完結動作します**（Web サーバやブラウザに依存しません）。

### できること
1. **フローシート計算**: `FlowsheetSolver`（Tarjan SCC 分解 + bounded Wegstein 法）と Naphtali-Sandholm 多段 MESH 塔（`Absorber` / `Stripper`）を実行。平衡段（`EquilibriumStageModel`）に加え、充填塔（規則/不規則充填の物質移動・圧力損失・フラッディング推算）と棚段塔（シーブ/バルブトレイの流体力学・ウィーピング判定）に二重境膜反応速度促進（Hatta 数・DeCoursey 促進係数）を組み合わせた **`RateBasedStageModel`** に対応。
2. **VLE・スペシエーション・e-NRTL 熱力学**: 既定の一般化 Kent-Eisenberg モデルに加え、長距離 Pitzer-Debye-Hückel + 短距離局所組成 NRTL（複素ステップ微分化）+ 活量補正真平衡スペシエーション + Gibbs-Helmholtz 過剰エンタルピーを備える **`ElectrolyteNRTLPackage`**（`--thermo enrtl`）を選択可能。
3. **実験表 / DFT / パイロット結果からのフィッティング**: Kent-Eisenberg VLE（`fit-vle`）・e-NRTL 二成分相互作用/平衡パラメータ（`fit-enrtl`）・カロリメトリー微分吸収熱（`fit-heat`）・純成分物性 DIPPR 101（`fit-pure`）・DFT/pKa 換算（`fit-dft`）・吸収塔 Murphree 効率 $E_{MV}$ 逆算（`fit-column`）。
4. **カスタム溶媒永続化・データパック切替**: フィッティング結果や充填物/棚段仕様を外部 JSON データパックで管理し、純粋 OSS モード（`synthetic_demo` のみ）でも完全動作。

> **塔効率・物質移動モデルの切替**: 理論段数＋固定 $E_{MV}$ を使う既定の `stage_model: "equilibrium"` のほか、塔パラメータで `"stage_model": "rate_based"` と `"internals": {"type": "packing"|"tray", "spec_id": "...", "diameter_m": ..., "height_m": ...}` を指定すると、液ホールドアップ・有効気液接触面積 $a_e$・$k_L$/$k_G$・反応促進係数 $E$・フラッディング率（%）・段差圧・有効 HETP を算出します。

> **TUI 起動**: `uv run chemsim-tui`（または `chemsim_cli.py tui`）で日本語 IME 対応の Textual TUI が起動します。

---

## 人間と AI の役割分担プロトコル（Human-in-the-Loop）

本スキルで溶媒登録・フィッティング・プロセス計算を進める際、**人間に CSV の手打ちや単位換算作業を求めない**ことを原則とします。各工程で「人間に依頼すること」と「AI が自律実行すること」を以下の通り分離してください。

| 工程 | 🧑 人間に求めること（判断・素材渡し・承認のみ） | 🤖 AI が自律実行すること（実作業） |
| :--- | :--- | :--- |
| **1. 方針・素材渡し** | 再現したい溶媒・配合・温度範囲を伝える。<br>社内実験 Excel や有料論文 PDF があれば渡す（公開論文は溶媒名だけで可）。 | オープンアクセス論文の検索・表抽出、単位統一（`bar`/`mmHg`→`kPa`, `mol/L`→`wt%`）、標準 CSV 整形、異常値チェック。 |
| **2. VLE / e-NRTL 確認** | カルバメート形成有無の妥当性と、AI が出した誤差・等温線に単位ズレがないか目視承認する。 | `fit-vle` / `fit-enrtl` を実行し、温度別誤差・外れ点・パリティ結果を簡潔に提示する。 |
| **3. 物性・吸収熱・DFT（任意）** | 追加データ（密度・吸収熱・pKa/DFT）の有無と、欠損をデフォルト近似でスキップしてよいか判断する。 | `fit-pure` / `fit-heat` / `fit-dft` を実行して物性係数を更新する。 |
| **4. 溶媒登録（イオン自動）** | `system_id` と出典メモ（DOI/実験番号）を確認して登録を承認する。<br>※イオン種（`AmH+`, `AmCOO-`, `HCO3-` 等）の手動登録は不要（`speciate()` が自動生成）。 | `register-system` でローカル DB へ保存し、`vle` コマンドで pH・イオン種・密度を検証する。 |
| **5. 閉ループ計算・検証** | 目標回収率（例: 90%）や比較したい基準溶媒を指定し、SRD・最高温度が妥当か確認する。 | `design-spec` / `sweep` / `fit-column` を実行し、基準溶媒や実測パイロットとの KPI 比較表を提示する。 |

> **AI 行動ルール（必須）**:
> - ユーザーに「CSV を作ってください」と丸投げせず、PDF / Excel / 公開論文から AI が標準 CSV を生成し、**抽出表と単位チェック結果を見せて確認を取る**。
> - ローカル DB への永続登録（`register-system`）や前提の大きな変更（例: ジアミンの単座近似など）を行う前後で、必ず **🧑 人間確認ポイント（単位・誤差・出典・近似の前提）** を短く提示する。
> - TUI 画面（`chemsim-tui` / `chemsim_cli.py tui`）の **`Guide (人間用)`** ボタンにも同一の 5 工程インストラクションが組み込まれています。

---

## 依存関係・環境構築（Dependencies: `uv` / `pip` 両対応）

### 機能別の必須ライブラリ対応表

| 機能 / レイヤ | 対象 | 必須ライブラリ | 備考 |
| :--- | :--- | :--- | :--- |
| **基本データ構造・データパック読込・永続化** | `chemsim.core`, `chemsim.databank` | **なし**（Python 3.11+ 標準ライブラリのみ） | 外部ライブラリ不要 |
| **電解質熱力学・VLE・フラッシュ計算** | `chemsim.thermo` | `scipy>=1.13.0` | `scipy.optimize` による平衡・フラッシュ求根 |
| **塔 MESH・ユニット・フローシート計算** | `chemsim.units`, `chemsim.flowsheet` | `numpy>=1.26.0`, `scipy>=1.13.0` | 疎行列ヤコビアン求解（`spsolve`）・数値配列処理 |
| **物性・VLE・DFT・塔効率フィッティング** | `chemsim.fitting` | `numpy>=1.26.0`, `scipy>=1.13.0` | 非線形最小二乗（`least_squares` `soft_l1`）・`brentq` |
| **本スキルの統合 CLI** | [chemsim_cli.py](./scripts/chemsim_cli.py) | `numpy>=1.26.0`, `scipy>=1.13.0` | コア計算・フィッティング・Obsidian 出力 |
| **日本語 IME 対応 TUI** | `chemsim-tui` (`chemsim.tui_entry`) | 上記 + `rich>=13.0.0`, `textual>=1.0.0` | 標準依存に同梱 |
| **コア単体テスト（`dev` extra）** | `pytest` 実行 | 上記 + `pytest>=8.0.0` | 純 OSS / TUI / Obsidian テスト |

### 環境構築コマンド（リポジトリルートで実行）

**`uv` を使う場合（推奨）:**
```bash
# コア計算・TUI・CLI を導入
uv sync

# コア用テスト（pytest）も含める場合
uv sync --extra dev
```

**`pip` を使う場合:**
```bash
python3 -m venv .venv
source .venv/bin/activate

# パッケージとして編集可能インストール（コアのみ: numpy + scipy）
pip install -e .
# テストも使う場合: pip install -e ".[dev]"

# または pip で計算必須ライブラリだけ直接入れる最小構成（chemsim_cli.py が backend/ を自動解決）
pip install "numpy>=1.26.0" "scipy>=1.13.0"
```

### 任意連携スキル（前処理）

- **`uv`**: `uv` が未導入・PATH 未設定の場合の環境確認に利用可能。
- **`literature-search-openalex` / `pubchem-database` / `cheminformatics-doc2mol`**: フィッティング用の実測 VLE・物性表・分子量・DFT 文献データを論文や PubChem から事前収集したい場合に併用します（ChemSim 自体の実行には不要）。

---

## クイックスタート（Quick Start）

以下のコマンドは **`uv` 版** と **`pip`（`.venv/bin/python` / 素の `python3`）版** の両方で動作します。出力は必ず `--output` でファイルに保存してください。

```bash
# 1. 利用可能なデータパック・溶媒系・プリセット・サンプル一覧を確認（純OSSデモモード）
uv run python .agents/skills/chemsim/scripts/chemsim_cli.py inspect \
  --datapacks synthetic_demo \
  --output /tmp/chemsim_inspect.json

# (pip / venv 環境の例)
.venv/bin/python .agents/skills/chemsim/scripts/chemsim_cli.py inspect \
  --datapacks synthetic_demo \
  --output /tmp/chemsim_inspect.json

# 2. 合成デモプリセット（吸収塔＋再生塔閉ループ）を実行
uv run python .agents/skills/chemsim/scripts/chemsim_cli.py simulate \
  --datapacks synthetic_demo \
  --preset toy_closed_loop \
  --output /tmp/chemsim_sim.json
```

全データパック（手元に配置した `datapacks/*.json` を含む既定構成）を使う場合は `--datapacks synthetic_demo` を外します。まず `inspect` で現在ロードされている `systems` / `presets` / `fitting_samples` の ID を確認してください。

---

## 主要ワークフロー（Workflows & Utility Scripts）

全コマンドの共通オプション:
- `--output <path>` (**必須**): 結果 JSON の出力パス。標準出力には 1〜2 行のサマリーのみ表示されます。
- `--datapacks <spec>` (任意): 読み込むデータパック名/パス（例: `synthetic_demo`）。
- `--custom-db <path>` (任意): カスタム溶媒保存先 JSON（`CHEMSIM_CUSTOM_DB` 相当）。検証・一時作業では `/tmp/...` を指定すると安全です。

### Workflow A: フローシート計算・感度解析（`inspect` → `simulate`）

1. `inspect` で有効な `preset`、`packings` / `trays`、およびユニット名（例: `Absorber`, `Stripper`, `LeanSolvent`）を確認する。
2. `simulate` に `--preset <id>` またはカスタム JSON `--flowsheet <path>` を渡して実行する（e-NRTL 熱力学を使う場合は `--thermo enrtl` を指定）。
3. 条件変更・Rate-Based 化を行う場合は `--override`（JSON 文字列または JSON ファイルパス）で `units.<UnitName>.<param>` や `property_package` を上書きする。

```bash
# 例: e-NRTL + Rate-Based 規則充填塔への切替シミュレーション
uv run python .agents/skills/chemsim/scripts/chemsim_cli.py simulate \
  --datapacks synthetic_demo \
  --preset toy_closed_loop \
  --thermo enrtl \
  --override '{"units":{"Absorber":{"stage_model":"rate_based","internals":{"type":"packing","spec_id":"TOY_STRUCTURED_250","diameter_m":1.5,"height_m":10.0}}}}' \
  --output /tmp/sim_sensitivity.json
```

結果 JSON の `converged`, `property_package`, `kpis`（`co2_capture_rate_pct`, `specific_reboiler_duty_MJ_per_kgCO2`, `absorber_max_T_C`, `intercooling_duty_MW`, `mass_balance_rel_error`, `energy_balance_rel_error`）, `streams`, `unit_results.<Column>.hydraulics`, `unit_results.<Column>.profiles` を確認します。

目標回収率・リーンローディングを満たす操作変数を自動逆算する **`design-spec`** と、パラメータスイープ（および内側の Design Spec 保持付き L/G 最適化）を行う **`sweep`** も利用できます：

```bash
# 例: 目標 90% CO2 回収率を満たす Stripper リボイラ熱負荷を探索 (design-spec)
uv run python .agents/skills/chemsim/scripts/chemsim_cli.py design-spec \
  --datapacks synthetic_demo \
  --preset toy_closed_loop \
  --unit Stripper --param reboiler_duty \
  --min 1200000 --max 2400000 \
  --target-metric co2_capture_rate_pct --target-value 90.0 \
  --output /tmp/design_spec.json

# 例: 90% 回収率を保ったままアミン循環流量をスイープして最小 SRD 点を探索 (sweep)
uv run python .agents/skills/chemsim/scripts/chemsim_cli.py sweep \
  --datapacks synthetic_demo \
  --preset toy_closed_loop \
  --unit SolventMakeup --param target_amine_mol_s \
  --min 35 --max 60 --n-points 5 \
  --design-spec-json '{"unit_name":"Stripper","param_path":"reboiler_duty","min_value":1200000,"max_value":2600000,"target_metric":"co2_capture_rate_pct","target_value":90.0}' \
  --output /tmp/lg_sweep.json

# 例: フローシートと KPI・全ストリーム表を Obsidian Canvas (.canvas, JSON Canvas 1.0) へ出力
uv run python .agents/skills/chemsim/scripts/chemsim_cli.py export-canvas \
  --datapacks synthetic_demo \
  --preset toy_advanced_capture \
  --include-stream-table \
  --output /tmp/toy_advanced_capture.canvas

# 例: 軽量画像生成向けに D2 ソース (.d2) または d2 CLI 経由で SVG/PNG 出力
uv run python .agents/skills/chemsim/scripts/chemsim_cli.py export-d2 \
  --datapacks synthetic_demo \
  --preset toy_advanced_capture \
  --output /tmp/toy_advanced_capture.d2
# （d2 CLI 導入済み環境なら --output /tmp/toy_advanced_capture.svg で直接 SVG 生成）

# 例: ユニット・ストリーム接続状態の確認＆対話編集（追加/接続/削除/JSON保存）を軽量 TUI で実行
uv run python .agents/skills/chemsim/scripts/chemsim_cli.py tui \
  --datapacks synthetic_demo \
  --preset toy_advanced_capture \
  --output /tmp/toy_edited.json

# 空フローシートから TUI 上で新規作成する場合は --new を指定（静的表示のみなら --static）
uv run python .agents/skills/chemsim/scripts/chemsim_cli.py tui \
  --datapacks synthetic_demo \
  --new --name "My Flowsheet" \
  --output /tmp/my_flowsheet.json
```

### Workflow B: VLE 等温線・活量係数・イオン種スペシエーション解析（`vle`）

```bash
uv run python .agents/skills/chemsim/scripts/chemsim_cli.py vle \
  --datapacks synthetic_demo \
  --system TOY_AMINE_A_CO2 \
  --thermo enrtl \
  --wt-frac 0.30 \
  --temps 40,80,120 \
  --spec-temp 40 \
  --output /tmp/vle_curve.json
```

出力 JSON の `isotherms`（温度ごとの $\alpha$ vs $P_{\mathrm{CO2}}$ [kPa], $P_{\mathrm{H2S}}$, $P_{\mathrm{H2O}}$, pH）と `speciation_curve`（イオン種濃度・イオン強度・`--thermo enrtl` 時の `activity_coefficients`）を参照します。

### Workflow C: 物性・e-NRTL フィッティング＆カスタム溶媒登録

CSV/TSV 形式と列名の詳細は [references/csv_and_datapack_guide.md](./references/csv_and_datapack_guide.md) を参照してください。
**人間に求めるのは「素材（PDF/Excel/溶媒名）の提示」と「フィット誤差・出典の目視承認」のみ**とし、以下の 1〜5 のコマンド実行と CSV 整形は AI が担当します。

0. **（前段・AI 自動）素材からの CSV 生成＆人間チェック**:
   - ユーザーから渡された PDF / Excel、またはオープンアクセス論文から数値を抽出し、単位（温度 `°C`/`K`、圧力 `kPa`、濃度 `wt%`）を統一した CSV を生成する。
   - **🧑 人間確認ゲート**: 抽出した行数・温度範囲・単位にズレがないか 3 行以内で確認を取る。

1. **（任意）純成分物性・DFT からの事前変換**:
   ```bash
   # 純成分 Psat / 液密度 / 液比熱の当てはめ
   uv run python .agents/skills/chemsim/scripts/chemsim_cli.py fit-pure \
     --datapacks synthetic_demo --sample toy_pure_props --output /tmp/fit_pure.json

   # DFT 計算値 (dG, dH) または pKa(T) 表から ln K = A + B/T を算出
   uv run python .agents/skills/chemsim/scripts/chemsim_cli.py fit-dft \
     --datapacks synthetic_demo --sample toy_dft_pka --output /tmp/fit_dft.json
   ```
2. **VLE フィッティング（`fit-vle` / `fit-enrtl`）**:
   - カルバメート生成型（1級/2級アミン等）は `--forms-carbamate`、重炭酸生成主体（3級/立体障害アミン等）は `--no-carbamate` を指定します。
   - 1温度データや真の $\mathrm{p}K_a(T)$ を固定する場合は `--fixed-protonation <A,B>`（`fit-vle`）または `--true-protonation <A,B>`（`fit-enrtl`）を渡せます。
   ```bash
   # Kent-Eisenberg 平衡定数フィッティング
   uv run python .agents/skills/chemsim/scripts/chemsim_cli.py fit-vle \
     --datapacks synthetic_demo --sample toy_vle_carbamate --output /tmp/fit_vle.json

   # e-NRTL 相互作用パラメータ τ & 真平衡定数フィッティング
   uv run python .agents/skills/chemsim/scripts/chemsim_cli.py fit-enrtl \
     --datapacks synthetic_demo --sample toy_vle_carbamate --output /tmp/fit_enrtl.json
   ```
3. **（任意）吸収熱フィッティング（`fit-heat`）**:
   ```bash
   uv run python .agents/skills/chemsim/scripts/chemsim_cli.py fit-heat \
     --datapacks synthetic_demo --sample toy_heat_of_absorption \
     --vle-json /tmp/fit_vle.json --output /tmp/fit_heat.json
   ```
4. **カスタム溶媒登録（`register-system`）＆削除（`delete-system`）**:
   ```bash
   uv run python .agents/skills/chemsim/scripts/chemsim_cli.py register-system \
     --datapacks synthetic_demo \
     --custom-db /tmp/my_custom_db.json \
     --system-id CUSTOM_AMINE_CO2 \
     --vle-json /tmp/fit_vle.json \
     --enrtl-json /tmp/fit_enrtl.json \
     --heat-json /tmp/fit_heat.json \
     --pure-json /tmp/fit_pure.json \
     --output /tmp/registered_system.json
   ```
   登録した溶媒はそのまま `vle --system CUSTOM_AMINE_CO2` や `simulate --override '{"chemical_system_id":"CUSTOM_AMINE_CO2"}'` で計算できます。不要になったら `delete-system --system-id CUSTOM_AMINE_CO2 --output ...` で削除します。
5. **（任意）実測/他シミュレータ出力からの塔効率 $E_{MV}$ 逆算（`fit-column`）**:
   ```bash
   uv run python .agents/skills/chemsim/scripts/chemsim_cli.py fit-column \
     --datapacks synthetic_demo --sample toy_pilot_absorber --output /tmp/fit_col.json
   ```

### Workflow D: データパック切替・純 OSS モード運用・コアテスト検証

- **外部 JSON データパックの検証・取込**:
  ```bash
  uv run python .agents/skills/chemsim/scripts/chemsim_cli.py import-datapack \
    --file /path/to/my_datapack.json --persist-local --output /tmp/import_summary.json
  ```
- **コア機能テスト（API/React なし環境でも実行可）**:
  ```bash
  # 純粋 OSS コアテスト（文献データゼロで動作することを検証）
  CHEMSIM_DATAPACKS=synthetic_demo uv run pytest backend/tests/test_oss_core.py -v
  # 全体テスト（API 未導入時は API テストが自動スキップされる）
  uv run pytest -v
  ```

---

## エラー処理・品質チェック方針（自動リトライ＋警告）

1. **`simulate` の未収束時（自動リトライ＋警告）**:
   - 未収束時は CLI 内部で **最大 1 回だけ `--max-iter` を拡張（最低 100 回）して自動再計算** します（`--no-auto-retry` で無効化可）。
   - それでも未収束なら、終了前に `quality_warnings` へ原因診断メッセージを格納し、標準出力に `WARNING:` を出力します。エージェントは出力 JSON の `max_rel_error` / `unit_warnings` / [references/troubleshooting.md](./references/troubleshooting.md) を確認した上で、条件調整案をユーザーへ提示してください。
2. **フィッティング精度の自動警告**:
   - `fit-vle` で `AARD% > 10%` または `R2_log < 0.95`、`fit-heat` で `RMSE > 10 kJ/mol`、`fit-column` で `E_MV` が境界（`0.05` または `1.0`）張り付き等の場合、出力 JSON の `quality_warnings` に警告が入ります。自動で勝手にデータを削除したりせず、警告内容と確認項目（反応機構フラグ、単位、外れ値候補）をユーザーに報告してください。

---

## よくある間違い（Common Mistakes）

- `--output` を指定し忘れる（または巨大 JSON を stdout に出そうとする）→ 必ず `--output` に保存し、必要な数値だけ読み取ってユーザーに報告する。
- `register-system` でデータパック側の既存 `system_id` を上書きしようとする → 保護された系はエラーになるため新しい `system_id` を付ける。
- カルバメート生成型か重炭酸生成型かを確認せず `--forms-carbamate` を誤る → VLE フィット AARD% が大幅に悪化する主因。
- 実験用・テスト用のカスタム登録で `--custom-db` を指定せず `datapacks/local/custom_databank.json` を汚す → 一時実験時は必ず `--custom-db /tmp/...` を指定する。
- リポジトリ内のコードやスキル文書に文献由来の定数を直書きする → 文献パラメータは必ず外部 JSON データパックに分離する。

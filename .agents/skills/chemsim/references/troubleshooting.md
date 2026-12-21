# ChemSim トラブルシューティング＆品質診断ガイド

## 1. フローシート計算（`simulate`）の未収束対処

`chemsim_cli.py simulate` は未収束を検知すると、既定で **1 回だけ `--max-iter` を拡張（`max(max_iter * 2, 100)`）して自動再試行** します。再試行後も `converged: false` となった場合は、出力 JSON の以下の項目を確認します。

1. `convergence_history` と `max_rel_error`:
   - 振動している（誤差が上がったり下がったりする）場合: ティアストリーム（通常 `LeanToCooler` などの閉ループ戻り流れ）の循環流量またはリボイラ条件が不整合の可能性があります。
   - 単調に減少しているが許容誤差に届かない場合: `--max-iter 150` を指定するか、`--tol 1e-5` へ緩和して再試行します。
2. `unit_warnings` と各ユニットの `converged` 状態（`unit_results.<UnitName>`）:
   - `Absorber` / `Stripper` で残差が残る場合:
     - **再生塔リボイラ熱量過大・過小**: `reboiler_spec="duty"` で `reboiler_duty` が大きすぎると液枯渇・温度張り付き、小さすぎると CO₂ が再生されず吸収塔で負荷過剰になります。まず `reboiler_spec="bottoms_temp"`（`reboiler_temp` [K] 指定）や `reboiler_spec="lean_loading"`（`target_lean_loading` 指定）で安定条件を確認するのが有効です。
     - **溶媒循環量（L/G）不足**: 排ガス CO₂ モル流量に対してアミン流量が不足しているとリッチローディング限界付近で勾配が急峻になります。
     - **Murphree 効率の下限**: `EquilibriumStageModel` では各成分の $E_{MV} \in [0.05, 1.0]$ が強制されます。極端に低い値では反応発熱・物質移動が段間で不連続になりやすくなります。
3. 物質・熱収支エラー（`mass_balance` / `energy_balance`）:
   - 正常収束時は質量相対誤差 `< 1e-6`、熱収支相対誤差 `< 1e-4` 程度が目安です。これを超える場合はユニット内の未収束警告を確認してください。

---

## 2. 物性・塔フィッティングの精度警告（`quality_warnings`）と対策

CLI は精度基準を外れた場合に出力 JSON の `quality_warnings` に警告を記録します。

| サブコマンド | 警告が出る目安 | 主な原因と推奨アクション |
| :--- | :--- | :--- |
| `fit-vle` / `fit-enrtl` | `aard_pct > 10%` または `r2_log < 0.95` | 1) 一級・二級アミン（`--forms-carbamate`）と三級・立体障害アミン（`--no-carbamate`）の選択誤りがないか切替確認<br>2) CSV の圧力単位（kPa/bar/Pa）と温度単位（°C/K）を再確認<br>3) 外れ値行や極低ローディング点（`< 0.05`）の測定誤差を確認<br>4) 単一温度データの場合は `--fixed-protonation` / `--true-protonation`（`fit-dft` から取得）を固定して当てはめを実施 |
| `fit-heat` | `rmse_kJ_mol > 10` または `aard_pct > 15%` | 1) `--vle-json` の平衡定数と対象アミンが一致しているか確認<br>2) 発熱符号（`--exothermic-positive auto` で混在符号がないか確認） |
| `fit-pure` | `psat.metrics.aard_pct > 10%` / `density.rmse > 20` | 1) `Psat` の単位（Pa/kPa/mmHg/bar）を確認<br>2) 密度で `g/cm³` と `kg/m³` が混在していないか確認 |
| `fit-dft` | `mode == "table"` かつ `r2 < 0.95` | `reaction_direction`（`deprotonation` vs `protonation`）と濃度基準 `basis`（`molarity` vs `mole_fraction`）を確認 |
| `fit-column` | `abs(capture_err_pct) > 2%`, `rmse_T_C > 5 C`, または `E_MV` が `0.05` / `1.0` に張り付く | 1) **平衡段 vs Rate-Based 塔モデル**: 既定の `stage_model="equilibrium"` では理論段数＋固定 $E_{MV}$ で近似しますが、充填物/棚段の幾何・物質移動・反応速度に基づく推算が必要な場合は `"stage_model": "rate_based"` と `"internals"` を指定してください。<br>2) `E_MV` が `1.0` に張り付く場合は段数 `n_stages` や液ガス比（L/G）を増やし、`0.05` に張り付く場合は `n_stages` を減らしてください。 |

---

## 3. Rate-Based 塔流体力学警告（フラッディング / ウィーピング / `e-NRTL` 収束）

1. **フラッディング警告 (`peak flooding is XX% (> 80%)`)**:
   - 充填塔・棚段塔の内径 `diameter_m` に対してガス・液流速が大きすぎます。`internals.diameter_m` を拡大するか、圧力損失の低い充填物（高空隙率の規則充填）を選択してください。
   - `"update_pressure_drop": true` を指定している場合は、過度な圧損上昇が下段フラッディングやリボイラ負荷へ波及していないかも確認します。
2. **シーブトレイのウィーピング警告 (`tray weeping detected`)**:
   - 開口率 `open_area_fraction` に対してガス流束が低く、孔通過速度が低下しています。`diameter_m` を絞るかバルブトレイ仕様を確認します。
3. **`e-NRTL` 外側ループが緩やかな場合**:
   - 高イオン強度や低・高ロード遷移帯では活量係数更新がダンピングされるため、単塔初期値に収束しやすい閉ループ条件（`--max-iter 80` など）を与えると安定します。

---

## 4. 純粋 OSS モード＆最小構成（React / REST API なし）検証チェックリスト

OSS 公開前や最小計算環境（Python + `numpy` + `scipy` のみ）の動作確認では以下を実施します。

1. **コア・TUI・Obsidian 単独テスト**:
   ```bash
   CHEMSIM_DATAPACKS=synthetic_demo uv run pytest backend/tests/test_oss_core.py backend/tests/test_topology_tui.py backend/tests/test_obsidian_canvas.py -v
   ```
2. **ローカル拡張ストアのクリーン確認**:
   - 一時実験では `--custom-db /tmp/my_custom.json` を使用し、`datapacks/local/` に意図しないファイルが残っていないこと（`.gitkeep` のみ）を確認します。
   - ローカル開発メモや一時ファイルは `.local/` に配置してください（`.gitignore` 対象）。

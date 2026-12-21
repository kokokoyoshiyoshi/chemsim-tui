# 01. 起動・基本操作ガイド（TUI / Obsidian / CLI / Python）

← [README へ戻る](../../README.md) ｜ [ビジュアルツアーを見る](./07_Visual_Infographic_Tour.md)

---

## 1. 4 つの起動・利用方法

| 使い方 | 起動コマンド | 向いている用途 |
| :--- | :--- | :--- |
| **日本語 IME 対応 TUI** | `uv run chemsim-tui --preset toy_advanced_capture` | ターミナル専有環境・SSH。矢印キー + Enter / マウス操作のみで完結（英字ショートカット不要） |
| **Obsidian 出力（Canvas / Bundle）** | `uv run chemsim-tui --preset toy_lvc_capture --bundle-dir /tmp/out_bundle` | Obsidian での PFD 可視化（`.canvas`）、前提付き `report.md` / `streams.csv` の閲覧・記録 |
| **CLI（バッチ・自動化）** | `uv run python .agents/skills/chemsim/scripts/chemsim_cli.py <subcommand> ...` | AI 連携、スクリプト一括計算、CSV パラメトリック、溶媒フィッティング |
| **Python コア直接呼び出し** | `from chemsim.flowsheet import FlowsheetSolver, get_preset` | 研究ノートブック、カスタム探索 |

### 純 OSS モード（文献データなし）での起動
```bash
uv run chemsim-tui --datapacks synthetic_demo --preset toy_closed_loop
```

### Numba 高速化の制御
- `[fast]`（Numba）を導入すると自動で有効化されます（閉ループ KE 約 5×、e-NRTL 約 8× 高速化）。
- 純 Python 動作を確認したい場合: `CHEMSIM_DISABLE_NUMBA=1 uv run pytest -q`

---

## 2. 内部単位ポリシー（重要）

- **エンジン内部は 100% SI 単位系**: `K`, `Pa`, `mol/s`, `kg/mol`, `J/mol`, `W`, `kg/m³`, `m³/(mol·s)`（Kent-Eisenberg 内部濃度のみ `mol/L`）。
- **入口（CSV パーサ・パラメトリック CSV）で自動正規化**: `°C`, `bar`, `kPa`, `MW`, `kW`, `wt%` を自動変換。
- **出口（レポート・TUI・KPI）で実用単位へ整形**: `°C`, `bar`, `MW`, `GJ/tCO₂`, `kW`, `kWh/tCO₂`。

---

## 3. Human vs AI の役割分担（推奨運用）

> [!tip] 人間に CSV 手打ちや単位換算は不要です
> - **🧑 人間がやること**: 目的・制約の決定、論文 PDF / カタログ / 実験表の提示、フィット結果・収束状態の目視承認。
> - **🤖 AI がやること**: 論文・カタログからの数値抽出、CSV 整形、単位換算、フィット実行、ローカル DB 登録、前提付きレポート生成。
>
> TUI の `Guide (人間用)` ボタンから、そのまま AI に渡せる指示例を確認できます。

---

次のガイド: [ビジュアルツアー（構成図＋TUI 実画面）](./07_Visual_Infographic_Tour.md)

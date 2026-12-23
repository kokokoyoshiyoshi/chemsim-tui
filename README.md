# ChemSim TUI — Terminal & Obsidian Chemical Absorption Process Simulator

Node.js・ブラウザ・Web サーバを一切使わず、**「純 Python 計算エンジン＋日本語 IME 対応 Textual TUI＋Obsidian（Canvas / Markdown / D2）連携」**に特化した軽量プロセスシミュレータです。

---

## 主な特徴

| 機能 | 内容 |
| :--- | :--- |
| **軽量 TUI（Textual + Rich）** | 矢印キー（↑↓←→）と Enter / マウスだけで配線編集・閉ループ計算・目標探索（Design Spec / 最適化 / パレート / ベイズ最適化）を完結。80×24〜大画面に対応 |
| **Obsidian 連携出力** | JSON Canvas 1.0（`.canvas`）、前提付き監査バンドル（`report.md`, `assumptions.json`, `streams.csv`, `flowsheet.d2`, `flowsheet.canvas`, `manifest.json`）、Obsidian マニュアル一式を同梱 |
| **純 Python 計算コア** | Kent-Eisenberg / Electrolyte-NRTL・ジアミン 5 反応・Rate-Based 充填塔/棚段・全 20 単位操作・Anderson/Wegstein 閉ループ収束・溶媒フィッティング（オプション Numba `[fast]` 高速化） |
| **純 OSS データ分離** | コアコード内の文献定数はゼロ。同梱の `datapacks/synthetic_demo.json` だけでクローン直後から全機能を検証可能（任意の文献・実験データパックは `datapacks/local/` へ外出し） |

---

## インストール（Python 3.11+ のみ）

```bash
# uv（推奨）
uv sync

# Numba 高速化やテストも含める場合
uv sync --extra fast --extra dev

# pip の場合
pip install -e .
```

---

## 使い方

### 1. TUI を起動する
```bash
# 合成デモ（toy_closed_loop）で TUI を起動
uv run chemsim-tui

# プリセットや JSON ファイルを指定して起動
uv run chemsim-tui --preset toy_advanced_capture
uv run chemsim-tui --file my_flowsheet.json --save my_flowsheet_edited.json

# 利用可能なプリセット一覧
uv run chemsim-tui --list-presets
```

### 2. Obsidian Canvas / 監査バンドルを出力する
```bash
# 計算結果入り Obsidian Canvas (.canvas) を出力
uv run chemsim-tui --preset toy_advanced_capture --export-canvas /tmp/toy_advanced.canvas

# Obsidian 閲覧用の前提付きバンドル一式（report.md + .canvas + .d2 + CSV + JSON）を出力
uv run chemsim-tui --preset toy_lvc_capture --bundle-dir /tmp/toy_lvc_bundle
```

### 3. 統合 CLI（VLE・フィッティング・最適化・パラメトリック）
```bash
uv run python .agents/skills/chemsim/scripts/chemsim_cli.py simulate \
  --datapacks synthetic_demo \
  --preset toy_closed_loop \
  --output /tmp/sim_out.json
```

### 4. テストの実行
```bash
CHEMSIM_DATAPACKS=synthetic_demo uv run pytest \
  backend/tests/test_oss_core.py \
  backend/tests/test_topology_tui.py \
  backend/tests/test_obsidian_canvas.py \
  backend/tests/test_d2_export.py -v
```

---

## ドキュメント（Obsidian Vault 対応）

- **起動・基本操作ガイド**: [`docs/obsidian_manual/01_QuickStart_and_UI.md`](docs/obsidian_manual/01_QuickStart_and_UI.md)
- **熱交換器の概略設計・性能計算** [Python API と計算例](docs/heat_exchanger_design.md)
- **ビジュアルツアー（構成図＋TUI 実画面）**: [`docs/obsidian_manual/07_Visual_Infographic_Tour.md`](docs/obsidian_manual/07_Visual_Infographic_Tour.md)
- **30 秒全体マップ**: [`docs/chemsim_overview.svg`](docs/chemsim_overview.svg) / [`docs/chemsim_overview.canvas`](docs/chemsim_overview.canvas)
- **エージェントスキル**: [`.agents/skills/chemsim/SKILL.md`](.agents/skills/chemsim/SKILL.md)

## ライセンスと外部データ

ChemSim のソースコードは [MIT License](LICENSE) です。熱交換器の圧損フィッティングに使う外部測定データと、実測から得た係数はローカルで管理し、公開版から除外します。同梱のデータパックは合成デモです。

---

## ローカル開発ファイルの運用

- 開発用メモ・一時実験ファイルは `.local/` に配置してください（[`.gitignore`](.gitignore) で自動除外されます）。
- カスタム溶媒・独自データパックは `datapacks/local/*.json` に保存されます（Git 除外対象）。
- 本リポジトリは既定で `datapacks/reference_literature.json` を `.gitignore` 対象とし、文献定数ゼロの純 OSS コア＋`synthetic_demo.json` のみを収録しています。

# 07. ビジュアル・インフォグラフィックツアー（構成図＋TUI 実画面）

← [起動・基本操作ガイド](./01_QuickStart_and_UI.md) ｜ [README](../../README.md)

ChemSim TUI の全体アーキテクチャと、ターミナル操作画面（Textual TUI）のビジュアルガイドです。

---

## 1. 全体アーキテクチャ ＆ 処理の流れ（左 → 右）

![ChemSim Architecture & Workflow Infographic](./chemsim_architecture_flow.svg)

---

## 2. 日本語 IME 完全対応 Textual TUI（80×24〜大画面レスポンシブ）

**Flow** では装置間の接続を矢印で表示します。**Streams** で同じ番号の行を選ぶと、ストリーム名と接続元・接続先のポートを確認できます。

```text
[Absorber] -- #1 --> [Stripper]
[Stripper] -- #2 --> [Absorber] [TEAR ↺]
```

高さが26行未満の端末では、Streams を表示したまま Flow を自動で隠します。ツールバーの **Flow** で表示を切り替えられます。

---

## 3. Obsidian 連携ワークフロー

1. `uv run chemsim-tui --preset toy_advanced_capture --bundle-dir ./runs/run01` を実行
2. 出力された `report.md` と `flowsheet.canvas` を Obsidian Vault 内で開いて前提・KPI・ストリーム表を確認
3. 必要に応じて `flowsheet.json` を `uv run chemsim-tui --file ./runs/run01/flowsheet.json` で再編集

---

← [起動・基本操作ガイド](./01_QuickStart_and_UI.md) ｜ [README](../../README.md)

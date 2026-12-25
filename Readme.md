# Illustrious 語彙辞書

SDXL / Illustrious 系画像生成モデルで\*\*実際に効くトークン（プロンプト表現）\*\*を、テーマ別に整理・検証するための語彙辞書リポジトリです。
現在、スクリプトの構築中です。

## 語彙辞書を見る

* **[語彙辞書一覧 (`vocab.md`)](./vocab.md)**\
  テーマ（`topics`）ごとに分類されたトークン一覧表です。まずはこのファイルを参照してください。
* **[語彙辞書生データ (`vocab.jsonl`)](./vocab.jsonl)**\
  整形前のjsonlリストです。
---

## この語彙辞書の趣旨

公開記事やメモから集めたプロンプト表現の中には、モデルによって**ほとんど反応しない語**や**別表記と重複する語**が混ざります。\
このリポジトリでは、以下のサイクルで「使える辞書」を育てていくことを目的としています。

1. **テーマ別に整理して蓄積する**: `topics` ごとに `vocab.jsonl` へ登録し、`vocab.md` で一覧化する。
2. **効き目の検証結果と分離して管理する**: 効き目の判定は `cli_eval.py`（DAAMによる効果測定）の実測結果に委ねる。
3. **無効語・非推奨語を再検証しない**: `ineffective` / `deprecated` の履歴を残し、重複や無駄なジョブ実行を防ぐ。

---

## ステータスの見方

`vocab.md` の各エントリには、以下のステータスを付与しています。

| ステータス | 意味 |
| --- | --- |
| 🟡 候補 (`candidate`) | 記事などから抽出した未検証のトークン |
| 🟢 有効 (`active`) | DAAM 等の評価で意図した反応が確認されたトークン |
| ⚪ 無効・低反応 (`ineffective`) | 対象モデルではほぼ反応しなかったトークン（再検証抑制） |
| 🔴 非推奨 (`deprecated`) | 別表記へ統合済み、または使用非推奨のトークン |

---

## 主なファイル構成

```text
.
├── README.md                 # このファイル
├── vocab.md                  # 閲覧用の語彙辞書（自動生成）
├── vocab.jsonl               # 語彙辞書マスター（1行=1エントリ）
└── vocab_ops/
    ├── topic_labels.yml      # topics の日本語ラベル・表示順設定
    └── vocab_to_markdown.py  # vocab.jsonl -> vocab.md 変換スクリプト
```

---

## `vocab.md` の更新方法

`vocab.jsonl` や `topic_labels.yml` を更新したら、以下のコマンドで `vocab.md` を再生成します。

```bash
python vocab_to_markdown.py \
  --input vocab.jsonl \
  --topic-labels topic_labels.yml \
  --output vocab.md
```

---

## 運用ルール

* **`vocab.md` は直接編集しない**: 必ずマスタである `vocab.jsonl`（または `topic_labels.yml`）を修正して再生成してください。
* **`topics` の表示名を変更したい場合**: `topic_labels.yml` に日本語ラベルや表示順を追記してください（未登録のトピックは英語キーがそのまま出力されます）。
# RAG Prompt Optimizer 

RAG向けに、**ファイル選択・文章選択・プロンプト圧縮**の3機能を、1つのONNXモデルで扱う試作モデルです。
学習を行い、ONNXに出力します。推論はCPUで動き、TypeScript（onnxruntime-web）から使えます。

> **状態: 試作（合成データ）**
> 付属のノートブックは合成データでパイプラインを検証するためのものです。実運用の性能は示していません。
> 実データ（例: SharePoint文書由来）で再学習・評価してから使ってください。

## 構成

```
質問 + 情報単位  →  [CLS] 質問 [SEP] 情報単位 [SEP]  →  共通Transformer Encoder
                                                          ├─ Source Router   ヘッド → router_logit
                                                          ├─ Context Selector ヘッド → selector_logit
                                                          └─ Prompt Compressor ヘッド → compressor_logit
```

- 質問と情報単位を連結して入力します（クロスエンコーダ型）。年度・項目の一致をAttentionで直接比較できます。
- 先頭`[CLS]`と平均プーリングを結合し、タスクごとに独立した3つのヘッドへ渡します。
- ONNXの出力は3つとも常に返ります。**入力した情報単位の種類に合う出力だけを使ってください。**

| 機能 | 判定単位 | 入力する情報単位の書式 | 使う出力 | 正解ラベルの意味 |
|---|---|---|---|---|
| Source Router | ファイル | `[file] ファイル名 \| 対象期間: ... \| 内容: ...` | `router_logit` | そのファイルに回答根拠がある |
| Context Selector | 文章 | `[sentence] 本文` | `selector_logit` | その文が質問の根拠になりうる |
| Prompt Compressor | プロンプト情報 | `[role] 本文` | `compressor_logit` | 最終プロンプトに残す必要がある |

`role` は `system` / `instruction` / `user` / `history` / `retrieved_context` です。
書式が学習時と違うと精度が落ちます。TypeScript側の `fileUnit` / `sentenceUnit` / `promptUnit` を使ってください。

## 3つのラベルを別の意味にしている理由

V2は3ラベルがほぼ同じ意味でした（ファイルが正例なら文も正例、文が正例なら保持も正例）。
V3では判定単位と正解の定義を分けています。

- ファイルは正例でも、その中の背景文・定型文は文章ラベル0です。
- 根拠文でも、質問が求めていない観点（数値・変更理由・今後の対応）は保持ラベル0です。
- system・指示・質問は常に保持します（`protected`）。損失の重みは0です。

ノートブックにはラベル独立性の検査があります。不一致パターンが5%未満だと失敗します。

## 学習

損失は次の重み付き和です。

```
L = λ_router · L_router + λ_selector · L_selector + λ_compressor · L_compressor
```

- `TRAIN_MODE="joint"`（既定）: 3つのλがすべて有効です。
- `TRAIN_MODE="router" | "selector" | "compressor"`: そのタスクだけを追加学習します。他のλは0になります。`INIT_CKPT` に学習済み重みを指定してください。追加学習のあとは、3タスクすべてを再評価してください（共通Encoderが変わるため）。

## 評価

3つの単位を別々に評価します。ランキングは質問（`qid`）ごとです。

| 単位 | 指標 |
|---|---|
| ファイル | Recall@k、Precision@k、nDCG@k、MRR、AUC |
| 文章 | Recall@k、Precision@k、nDCG@k、MRR、AUC |
| プロンプト情報 | AUC、予算ごとの必要情報の保持率（ランダム選択との比較付き）、トークン削減率、保護対象の保持率 |

## 使い方（Colab）

1. `rag_prompt_optimizer_v3_cross_colab.ipynb` をColabで開きます。GPUランタイムを推奨します。
2. 上から順に実行します。最後に成果物のZIPがダウンロードされます。
3. 実データを使う場合は `USE_REAL_CSV=True` にして、3つのCSVを用意します。

### 実データCSVの形式

3つのCSV（Router用・Selector用・Compressor用）を、同じ質問でも別の行・別のラベルで作ります。

| 共通の必須列 | 説明 |
|---|---|
| `qid` | 質問ID。学習・検証・評価の分割単位です |
| `query` | 質問文 |
| `text` | 情報単位（上の書式。ファイルカード・文・プロンプト情報） |
| `label` | 0 / 1 |

Compressor用CSVは、さらに `role` と `protected`（0 / 1）が必要です。
分割は `qid` 単位で自動的に行います。同じ文書が学習と評価にまたがらないように、`qid` を設計してください。
- 1 は、圧縮で削ってはいけない情報です。通常は system・instruction・user（質問文）の行です。
- 0 は、削ってよい情報です。通常は history と retrieved_context の行です。
- protected=1 の行は、学習の損失の重みが0になります。学習で「残すかどうか」を判定させず、常に残すルールで扱うためです。評価でも、保護対象は対象外です。

## 成果物（ZIP）

| ファイル | 内容 |
|---|---|
| `rag_optimizer_v3_fp32.onnx` / `rag_optimizer_v3_int8.onnx` | ONNXモデル（INT8は任意） |
| `rag_optimizer_v3.pt` | PyTorchの重み |
| `tokenizer.json` | 学習済みByte-Level BPE（OpenAI/Claudeの公式Tokenizerとは別物です） |
| `config.json` | 入出力・各出力の用途・学習時のλ |
| `tokenizer.ts` / `ragOptimizer.ts` | TypeScript実装 |
| `tokenizer_parity.json` | Pythonのtoken ids（TS側の照合用） |
| `models/rag_optimizer_v3/` | Transformers.js用のTokenizer設定一式 |

### ONNXの入出力

- 入力: `input_ids`, `attention_mask`（int64、形状 `[batch, MAX_LEN]`）
- 出力: `router_logit`, `selector_logit`, `compressor_logit`（形状 `[batch]`）
- バッチ長は可変です。**系列長は `MAX_LEN` 固定**です（短い入力はPADで埋めます）。可変系列長でのエクスポートはAttentionのreshapeで実行時エラーになりました。
- `MAX_LEN` は既定で192です。実データの長さに合わせて調整してください。大きすぎるとCPU推論が遅くなります。

## TypeScriptでの使い方

```bash
npm install @huggingface/transformers onnxruntime-web
```

```ts
import { RagOptimizer, fileUnit } from "./ragOptimizer";

const opt = await RagOptimizer.load("/models/rag_optimizer_v3_int8.onnx", "rag_optimizer_v3");

// 起動時にTokenizerがPythonと一致するか確認する
// opt.tokenizer.verifyParity(await (await fetch("/tokenizer_parity.json")).json());

const query = "契約について、2026年度の契約期間の数値を確認したい。";

// ファイル単位
const files = await opt.rankFiles(query, [
  { card: fileUnit("契約_報告書_03", ["2026年度"], ["契約期間", "解約条件"]) },
]);

// 文章単位
const sentences = await opt.rankSentences(query, ["2026年度の契約期間の数値は1,200である。"]);

// プロンプト情報単位（system・指示・質問は保護、重複は除去、トークン予算内で採用）
const result = await opt.compressPrompt(query, [
  { role: "system", text: "あなたは社内文書を根拠に回答する。" },
  { role: "user", text: query },
  { role: "retrieved_context", text: "2026年度の契約期間の数値は1,200である。" },
], 200);
```

`compressPrompt` の既定の閾値は0.5です。削りすぎる場合は下げてください。

## 検証状況

**確認済み**
- データ生成・ラベル独立性の検査・Tokenizer・評価関数が動作します。
- 縮小設定で、学習 → 評価 → ONNX出力 → INT8化 → 成果物出力まで通ります。
- ONNXとPyTorchの出力差は約1e-6です。バッチ長1・5でも動作します。
- `tokenizer.ts` / `ragOptimizer.ts` はstrictの型チェックを通ります。
- Transformers.jsのペア符号化が、Pythonのtoken idsと一致します（3例）。

**未確認**
- 実サイズ（D=512、4層）・全データでの学習結果は確認していません。
- 小規模なCPU実行では、Routerのみ良好でした（AUC約1.0）。Selector（AUC約0.77）とCompressor（AUC約0.80）は学習不足の水準です。
- クロスエンコーダ型が2塔型より良いかは、同条件で比較できていません。
- `ragOptimizer.ts` を実際のブラウザ・Nodeで実行した確認はしていません。
- INT8量子化後の精度への影響は、実モデルで確認してください。

## 実用化に向けた次工程

1. SharePointのWord/Excel/PowerPoint/PDFを、ファイル・段落・表・シート・スライド・ページ単位に分割します。
2. 質問ごとに、根拠ファイル（Router用）、根拠文（Selector用）、最終プロンプトに必要な情報（Compressor用）を別々に付与します。同じ値をコピーしないでください。
3. Routerは候補ファイル群を比較するランキング損失（pairwise / listwise）も検討します。
4. 回答品質維持率と実トークン削減率を、実際のLLM回答で測ります。
5. 実ログは、利用条件・プライバシー・匿名化を確認してから学習に反映します。

## ライセンス

未設定です。公開前に追記してください。

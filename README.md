# RAG Prompt Optimizer V3
1つのONNX（共通Encoder＋3ヘッド）。出力: router_logit, selector_logit, compressor_logit, matcher_logit。
- router_logit: ファイルカード `[file] ...` のランキング
- selector_logit: 文 `[sentence] ...` のランキング
- compressor_logit: プロンプト情報 `[role] ...` の保持判定（system・指示・質問は保護して必ず残す）
- matcher_logit: 過去プロンプト `[prompt] ...` の再利用判定（質問側に新しいプロンプト。しきい値は高めに設定する）
入力: input_ids, attention_mask（int64、形状[batch, 192]。192未満はPADで埋める。maskは実トークン=1、PAD=0）。系列は `[CLS] 質問 [SEP] 情報単位 [SEP]`。
TypeScript: `npm install @huggingface/transformers onnxruntime-web`。tokenizer.ts と ragOptimizer.ts を使う。
`tokenizer_parity.json` を読み、`RagTokenizer.verifyParity()` が通ることを確認してから使う。
合成データで学習した試作モデル。実データで再学習・評価すること。

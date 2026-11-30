
import { AutoTokenizer } from "@huggingface/transformers";

export const MAX_LEN = 192;

export type Encoded = { ids: number[]; mask: number[]; length: number };
export type ParityCase = { query: string; unit: string; input_ids: number[] };

export class RagTokenizer {
  private constructor(private tokenizer: any, readonly padId: number) {}

  static async load(modelPath = "rag_optimizer_v3"): Promise<RagTokenizer> {
    const tokenizer = await AutoTokenizer.from_pretrained(modelPath);
    const padId = Number(tokenizer.pad_token_id);
    if (!Number.isInteger(padId)) throw new Error("Invalid PAD token ID");
    return new RagTokenizer(tokenizer, padId);
  }

  private toIds(enc: any): number[] {
    return Array.from(enc.input_ids.data as ArrayLike<bigint | number>, (x) => Number(x));
  }

  // 情報単位だけのトークン数（圧縮の予算計算用）
  countTokens(text: string): number {
    return this.toIds(this.tokenizer(text, { add_special_tokens: true })).length;
  }

  // [CLS] 質問 [SEP] 情報単位 [SEP] を作り、MAX_LENを超えた分は末尾を切る。PADは付けない。
  encodePair(query: string, unit: string): Encoded {
    const ids = this.toIds(this.tokenizer(query, { text_pair: unit, add_special_tokens: true })).slice(0, MAX_LEN);
    return { ids, mask: new Array<number>(ids.length).fill(1), length: ids.length };
  }

  // Python側のtoken idsと一致するかを確認する。不一致なら例外。
  verifyParity(cases: ParityCase[]): void {
    for (const c of cases) {
      const got = this.encodePair(c.query, c.unit).ids;
      if (got.length !== c.input_ids.length || got.some((v, i) => v !== c.input_ids[i])) {
        throw new Error(`Tokenizer parity mismatch: ${c.unit.slice(0, 30)}`);
      }
    }
  }
}

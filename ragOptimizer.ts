
import * as ort from "onnxruntime-web";
import { RagTokenizer, MAX_LEN } from "./tokenizer";

export type Role = "system" | "instruction" | "user" | "history" | "retrieved_context";
export type Scores = { router: number; selector: number; compressor: number; matcher: number };
export type PromptUnit = { role: Role; text: string; protected?: boolean };

const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));
const PROTECTED_ROLES: Role[] = ["system", "instruction", "user"];

// 学習時と同じ書式で情報単位を作る。書式が違うと精度が落ちる。
export const fileUnit = (name: string, periods: string[], terms: string[]) =>
  `[file] ${name} | 対象期間: ${periods.join("・")} | 内容: ${terms.join("・")}`;
export const sentenceUnit = (text: string) => `[sentence] ${text}`;
export const promptUnit = (role: Role, text: string) => `[${role}] ${text}`;
export const pastPromptUnit = (text: string) => `[prompt] ${text}`;

export class RagOptimizer {
  private constructor(private session: ort.InferenceSession, private tok: RagTokenizer) {}

  static async load(modelUrl: string, tokenizerPath = "rag_optimizer_v3"): Promise<RagOptimizer> {
    const [session, tok] = await Promise.all([ort.InferenceSession.create(modelUrl), RagTokenizer.load(tokenizerPath)]);
    return new RagOptimizer(session, tok);
  }

  get tokenizer(): RagTokenizer { return this.tok; }

  // 1回の推論で4出力を取得する。入力した情報単位の種類に合う出力だけを使うこと。
  async scoreAll(query: string, units: string[], batchSize = 32): Promise<Scores[]> {
    const result: Scores[] = [];
    for (let i = 0; i < units.length; i += batchSize) {
      const encoded = units.slice(i, i + batchSize).map((u) => this.tok.encodePair(query, u));
      const n = encoded.length;
      const L = MAX_LEN;   // ONNXの系列長はMAX_LEN固定
      const ids = new BigInt64Array(n * L).fill(BigInt(this.tok.padId));
      const mask = new BigInt64Array(n * L);
      encoded.forEach((e, r) => e.ids.forEach((v, c) => { ids[r * L + c] = BigInt(v); mask[r * L + c] = 1n; }));
      const out = await this.session.run({
        input_ids: new ort.Tensor("int64", ids, [n, L]),
        attention_mask: new ort.Tensor("int64", mask, [n, L]),
      });
      const r = out["router_logit"].data as Float32Array;
      const s = out["selector_logit"].data as Float32Array;
      const c = out["compressor_logit"].data as Float32Array;
      const m = out["matcher_logit"].data as Float32Array;
      for (let k = 0; k < n; k++) result.push({ router: sigmoid(r[k]), selector: sigmoid(s[k]), compressor: sigmoid(c[k]), matcher: sigmoid(m[k]) });
    }
    return result;
  }

  // ファイル単位: router出力でランキング（cardはfileUnitで作る）
  async rankFiles<T extends { card: string }>(query: string, files: T[]): Promise<(T & { score: number })[]> {
    const s = await this.scoreAll(query, files.map((f) => f.card));
    return files.map((f, i) => ({ ...f, score: s[i].router })).sort((a, b) => b.score - a.score);
  }

  // 文章単位: selector出力でランキング
  async rankSentences(query: string, sentences: string[]): Promise<{ text: string; score: number }[]> {
    const s = await this.scoreAll(query, sentences.map(sentenceUnit));
    return sentences.map((text, i) => ({ text, score: s[i].selector })).sort((a, b) => b.score - a.score);
  }

  // プロンプト照合: matcher出力で、過去プロンプトの答えを再利用してよいかを判定する。
  // しきい値は高めにする（誤って再利用するほうが、再利用しないより損失が大きい）。
  // 権限・文書の更新による無効化は、呼び出し側で別に確認すること。
  async matchPrompts<T extends { text: string }>(newPrompt: string, past: T[], threshold = 0.9): Promise<(T & { score: number; reusable: boolean })[]> {
    const s = await this.scoreAll(newPrompt, past.map((p) => pastPromptUnit(p.text)));
    return past.map((p, i) => ({ ...p, score: s[i].matcher, reusable: s[i].matcher >= threshold })).sort((a, b) => b.score - a.score);
  }

  // プロンプト情報単位: compressor出力で保持判定。protected・重複除去・トークン予算を適用
  async compressPrompt(query: string, units: PromptUnit[], tokenBudget: number, threshold = 0.5) {
    const seen = new Set<string>();
    const uniq = units.filter((u) => { const k = u.text.replace(/\s+/g, ""); if (seen.has(k)) return false; seen.add(k); return true; });
    const texts = uniq.map((u) => promptUnit(u.role, u.text));
    const scores = (await this.scoreAll(query, texts)).map((s) => s.compressor);
    const costs = texts.map((t) => this.tok.countTokens(t));
    const prot = uniq.map((u) => u.protected ?? PROTECTED_ROLES.includes(u.role));
    const chosen = new Set<number>(); let used = 0;
    prot.forEach((p, i) => { if (p) { chosen.add(i); used += costs[i]; } });
    const optional = uniq.map((_, i) => i).filter((i) => !prot[i]).sort((a, b) => scores[b] - scores[a]);
    for (const i of optional) {
      if (scores[i] < threshold) break;
      if (used + costs[i] <= tokenBudget) { chosen.add(i); used += costs[i]; }
    }
    const idx = [...chosen].sort((a, b) => a - b);
    return { kept: idx.map((i) => uniq[i]), dropped: uniq.filter((_, i) => !chosen.has(i)), scores, usedTokens: used, overBudget: used > tokenBudget };
  }
}

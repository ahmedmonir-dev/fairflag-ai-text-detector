// model.js
// The detector's inference in plain JavaScript, so it runs on Cloudflare Workers.
//
// It reproduces, step by step, what the Python code does with scikit-learn:
//   clean_text -> TfidfVectorizer.transform -> chi-squared column selection
//   -> 7 stylistic features (StandardScaler, x 0.3) -> LinearSVC margin
//   -> Platt calibration.
// The weights come from model.json, written by training/export_for_worker.py
// from the same versioned bundle the Python API serves. test/parity.test.mjs
// checks that both give the same scores.

// ---------- Python-compatible character classes ----------
// Python's str.isspace() set (JavaScript's \s differs: it includes U+FEFF and
// misses U+001C-U+001F and U+0085).
const WS = "\\t\\n\\v\\f\\r\\x1c-\\x1f \\x85\\xa0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000";
// Python's \w for str patterns: letters, numbers, underscore.
const W = "\\p{L}\\p{N}_";

const RE_HTML = /<[^>]+>/gu;
const RE_URL = new RegExp(`http[^${WS}]+|www[^${WS}]+`, "gu");
const RE_EMAIL = new RegExp(`[^${WS}]+@[^${WS}]+\\.[^${WS}]+`, "gu");
const RE_CTRL = /[\r\n\t]+/gu;
const RE_SPACES = new RegExp(`[${WS}]+`, "gu");
const RE_TRIM = new RegExp(`^[${WS}]+|[${WS}]+$`, "gu");
const RE_SENT_SPLIT = /[.!?]+/u;
const RE_PUNCT = new RegExp(`[^${W}${WS}]`, "gu");
// sklearn token_pattern (?u)\b\w\w+\b == maximal runs of 2+ word characters
const RE_TOKEN = new RegExp(`[${W}]{2,}`, "gu");

export const pyStrip = (s) => s.replace(RE_TRIM, "");
const pySplit = (s) => {
  const t = pyStrip(s);
  return t === "" ? [] : t.split(RE_SPACES);
};
const pyLen = (s) => {
  let n = 0;
  for (const _ of s) n++; // count code points, like Python's len()
  return n;
};

// preprocess_utils.clean_text
export function cleanText(t) {
  t = String(t).toLowerCase();
  t = t.replace(RE_HTML, " ");
  t = t.replace(RE_URL, " ");
  t = t.replace(RE_EMAIL, " ");
  t = t.replace(RE_CTRL, " ");
  t = t.replace(RE_SPACES, " ");
  return pyStrip(t);
}

// The 7 stylistic features the model uses, computed like
// preprocess_utils.compute_numeric_features (in NUMERIC_KEEP order).
export function numericFeatures(raw, stopWords) {
  const cleaned = cleanText(raw);
  const textLength = pyLen(cleaned);
  const words = pySplit(cleaned);
  const wordCount = words.length;
  const div = (a, b) => (b ? a / b : 0);

  const sentenceCount = cleaned
    .split(RE_SENT_SPLIT)
    .filter((p) => pyStrip(p) !== "").length;
  const punctCount = (cleaned.match(RE_PUNCT) || []).length;
  const uniqueWords = new Set(words).size;
  let stopwordCount = 0;
  for (const w of words) if (stopWords.has(w)) stopwordCount++;

  const byName = {
    stopword_ratio: div(stopwordCount, wordCount),
    stopword_count: stopwordCount,
    sentence_count: sentenceCount,
    unique_words: uniqueWords,
    punct_ratio: div(punctCount, textLength),
    type_token_ratio: div(uniqueWords, wordCount),
    avg_word_len: div(textLength, wordCount),
  };
  return { cleaned, byName };
}

export class Detector {
  constructor(m) {
    this.version = m.version;
    this.stopWords = new Set(m.stop_words);
    this.vocab = new Map(m.vocab.map((t, i) => [t, i]));
    this.idf = Float64Array.from(m.idf);
    this.coef = new Float64Array(m.vocab.length); // 0 for terms dropped by chi-squared
    m.coef_tfidf.idx.forEach((i, k) => {
      this.coef[i] = m.coef_tfidf.w[k];
    });
    this.numeric = m.numeric;
    this.intercept = m.intercept;
    this.calibration = m.calibration;
  }

  // TfidfVectorizer.transform: tokens -> stop words removed -> unigrams + bigrams
  // -> counts -> sublinear tf (1 + ln tf) x idf -> l2 normalisation.
  tfidf(cleaned) {
    const tokens = (cleaned.match(RE_TOKEN) || []).filter((t) => !this.stopWords.has(t));
    const counts = new Map();
    const add = (term) => {
      const j = this.vocab.get(term);
      if (j !== undefined) counts.set(j, (counts.get(j) || 0) + 1);
    };
    for (let i = 0; i < tokens.length; i++) {
      add(tokens[i]);
      if (i + 1 < tokens.length) add(tokens[i] + " " + tokens[i + 1]);
    }
    const cols = [...counts.keys()].sort((a, b) => a - b);
    const vals = cols.map((j) => (1 + Math.log(counts.get(j))) * this.idf[j]);
    const norm = Math.sqrt(vals.reduce((s, v) => s + v * v, 0));
    return { cols, vals: norm > 0 ? vals.map((v) => v / norm) : vals };
  }

  score(raw) {
    const { cleaned, byName } = numericFeatures(raw, this.stopWords);
    const { cols, vals } = this.tfidf(cleaned);
    let s = 0;
    for (let k = 0; k < cols.length; k++) s += vals[k] * this.coef[cols[k]];
    const n = this.numeric;
    n.keep.forEach((name, i) => {
      s += ((byName[name] - n.mean[i]) / n.scale[i]) * n.weight * n.coef[i];
    });
    return s + this.intercept;
  }

  probAi(score) {
    const c = this.calibration;
    return c ? 1 / (1 + Math.exp(c.a * score + c.b)) : 1 / (1 + Math.exp(-score));
  }

  predict(raw) {
    const score = this.score(raw);
    const p = this.probAi(score);
    const label = this.calibration ? (p >= 0.5 ? 1 : 0) : score > 0 ? 1 : 0;
    return {
      prediction: label === 1 ? "AI-generated" : "Human-written",
      label_raw: label,
      score,
      prob_ai: p,
      confidence: label === 1 ? p : 1 - p,
      calibrated: Boolean(this.calibration),
      model_version: this.version,
    };
  }
}

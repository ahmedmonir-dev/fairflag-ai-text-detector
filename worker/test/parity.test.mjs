// Checks that the JavaScript model gives the same scores as Python/scikit-learn
// on real essays and on tricky inputs (HTML, URLs, Unicode, odd whitespace).
// parity_cases.json is written by training/export_for_worker.py.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { Detector, cleanText } from "../src/model.js";

const model = JSON.parse(readFileSync(new URL("../model/model.json", import.meta.url)));
const parity = JSON.parse(readFileSync(new URL("./parity_cases.json", import.meta.url)));
const detector = new Detector(model);

test("parity file matches the exported model version", () => {
  assert.equal(parity.version, model.version);
});

test("scores match Python on every parity case", () => {
  let worst = 0;
  for (const c of parity.cases) {
    const s = detector.score(c.text);
    const diff = Math.abs(s - c.score);
    worst = Math.max(worst, diff);
    assert.ok(diff < 1e-9, `score differs by ${diff} for: ${c.text.slice(0, 80)}`);
    assert.ok(Math.abs(detector.probAi(s) - c.prob_ai) < 1e-9);
  }
  console.log(`${parity.cases.length} cases, largest score difference ${worst.toExponential(2)}`);
});

test("cleanText follows Python's rules", () => {
  assert.equal(
    cleanText("Hello <b>World</b>!\nVisit https://x.com or mail a@b.com\t now"),
    "hello world ! visit or mail now",
  );
  // U+FEFF is not whitespace in Python, U+0085 is.
  assert.equal(cleanText("a\ufeffb\x85c"), "a\ufeffb c");
});

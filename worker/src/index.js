// index.js: Cloudflare Worker serving the AI vs Human text detector.
//
// Same endpoints and responses as api_server.py (the Flask version):
//   GET  /                   web page (static/index.html, served as a static asset)
//   GET  /health             status + model version
//   POST /predict            { text }            -> prediction
//   POST /feedback           { text, true_label } -> stored in D1
//   GET  /download-feedback  header X-Admin-Key  -> CSV of all feedback
//
// Configuration (wrangler.toml / dashboard):
//   DB         D1 database binding (persistent feedback storage)
//   ADMIN_KEY  secret: `npx wrangler secret put ADMIN_KEY`

import modelJson from "../model/model.json";
import { Detector, pyStrip } from "./model.js";

const detector = new Detector(modelJson); // built once per isolate, reused by every request

const MIN_TEXT_CHARS = 250;
const MAX_TEXT_CHARS = 20_000;
const MAX_BODY_BYTES = 256 * 1024;

const json = (body, status, requestId) =>
  new Response(JSON.stringify(body), {
    status,
    headers: { "content-type": "application/json", "x-request-id": requestId },
  });

const error = (message, status, requestId) =>
  json({ error: message, request_id: requestId }, status, requestId);

function log(level, message, fields) {
  // One JSON object per line; Workers Logs indexes the fields.
  console.log(JSON.stringify({ time: new Date().toISOString(), level, message, ...fields }));
}

// Python-style length (code points), so the limits match the Flask API.
const charLength = (s) => {
  let n = 0;
  for (const _ of s) n++;
  return n;
};

async function readJson(request, requestId) {
  if (!(request.headers.get("content-type") || "").includes("application/json")) {
    return [null, error("Invalid request: expected JSON body.", 400, requestId)];
  }
  const declared = Number(request.headers.get("content-length") || 0);
  if (declared > MAX_BODY_BYTES) {
    return [null, error("Request body too large.", 413, requestId)];
  }
  const raw = await request.text();
  if (new TextEncoder().encode(raw).length > MAX_BODY_BYTES) {
    return [null, error("Request body too large.", 413, requestId)];
  }
  try {
    const data = JSON.parse(raw);
    if (data === null || typeof data !== "object" || Array.isArray(data)) throw new Error();
    return [data, null];
  } catch {
    return [null, error("Invalid JSON: expected an object.", 400, requestId)];
  }
}

function readText(data, requestId) {
  const text = data.text;
  if (text === undefined || text === null) {
    return [null, error("Invalid input: 'text' field is required.", 400, requestId)];
  }
  if (typeof text !== "string") {
    return [null, error("Invalid input: 'text' must be a string.", 400, requestId)];
  }
  const t = pyStrip(text); // same whitespace rules as Python's str.strip()
  if (!t) return [null, error("Invalid input: 'text' cannot be empty.", 400, requestId)];
  if (charLength(t) > MAX_TEXT_CHARS) {
    return [null, error(`Input too long: please provide at most ${MAX_TEXT_CHARS} characters.`, 400, requestId)];
  }
  return [t, null];
}

function normalizeLabel(raw) {
  if (raw === 0 || raw === 1) return raw;
  if (typeof raw === "string") {
    const s = raw.trim().toLowerCase();
    if (["0", "human", "human-written"].includes(s)) return 0;
    if (["1", "ai", "ai-generated"].includes(s)) return 1;
  }
  return null;
}

// Constant-time comparison: hash both sides to equal length, then timingSafeEqual.
async function keysMatch(given, expected) {
  const enc = new TextEncoder();
  const [a, b] = await Promise.all([
    crypto.subtle.digest("SHA-256", enc.encode(given)),
    crypto.subtle.digest("SHA-256", enc.encode(expected)),
  ]);
  return crypto.subtle.timingSafeEqual(a, b);
}

const csvCell = (v) => {
  const s = String(v ?? "");
  return /[",\r\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
};

// ---------- route handlers ----------

async function predict(request, env, rid) {
  const [data, err] = await readJson(request, rid);
  if (err) return err;
  const [text, err2] = readText(data, rid);
  if (err2) return err2;
  if (charLength(text) < MIN_TEXT_CHARS) {
    return error(`Input too short: please provide at least ${MIN_TEXT_CHARS} characters.`, 400, rid);
  }
  const r = detector.predict(text);
  log("INFO", "prediction", { request_id: rid, prediction: r.label_raw, model_version: r.model_version });
  return json(
    {
      prediction: r.prediction,
      label_raw: r.label_raw,
      score: r.score,
      confidence: r.confidence,
      prob_ai: r.prob_ai,
      calibrated: r.calibrated,
      model_version: r.model_version,
    },
    200,
    rid,
  );
}

async function feedback(request, env, rid) {
  const [data, err] = await readJson(request, rid);
  if (err) return err;
  const [text, err2] = readText(data, rid);
  if (err2) return err2;
  if (data.true_label === undefined || data.true_label === null) {
    return error("Field 'true_label' is required.", 400, rid);
  }
  const label = normalizeLabel(data.true_label);
  if (label === null) return error(`Invalid true_label: ${JSON.stringify(data.true_label)}`, 400, rid);

  await env.DB.prepare(
    "INSERT INTO feedback (created_at, true_label, model_version, text) VALUES (?, ?, ?, ?)",
  )
    .bind(new Date().toISOString().slice(0, 19), label, detector.version, text)
    .run();
  return json({ status: "ok", message: "Feedback stored." }, 200, rid);
}

async function downloadFeedback(request, env, rid) {
  if (!env.ADMIN_KEY) {
    return error("Admin download is disabled: ADMIN_KEY is not configured.", 503, rid);
  }
  const given = request.headers.get("x-admin-key") || "";
  if (!(await keysMatch(given, env.ADMIN_KEY))) {
    log("WARNING", "rejected admin key", { request_id: rid });
    return error("Unauthorized: invalid admin key.", 403, rid);
  }
  const { results } = await env.DB.prepare(
    "SELECT created_at, true_label, model_version, text FROM feedback ORDER BY id",
  ).all();
  if (!results.length) return error("No feedback file found.", 404, rid);

  // Same columns as the Flask CSV, so training/train.py --feedback reads either.
  const lines = ["timestamp,true_label,model_version,text"];
  for (const r of results) {
    lines.push([r.created_at, r.true_label, r.model_version, r.text].map(csvCell).join(","));
  }
  return new Response(lines.join("\r\n") + "\r\n", {
    headers: {
      "content-type": "text/csv; charset=utf-8",
      "content-disposition": 'attachment; filename="feedback_store.csv"',
      "x-request-id": rid,
    },
  });
}

const ROUTES = {
  "GET /health": async (req, env, rid) =>
    json({ status: "ok", model: "linear_svm_combo", model_version: detector.version, message: "Backend is running." }, 200, rid),
  "POST /predict": predict,
  "POST /feedback": feedback,
  "GET /download-feedback": downloadFeedback,
};
const KNOWN_PATHS = new Set(Object.keys(ROUTES).map((k) => k.split(" ")[1]));

export default {
  async fetch(request, env) {
    const start = Date.now();
    const rid = request.headers.get("x-request-id") || crypto.randomUUID().replaceAll("-", "");
    const { pathname } = new URL(request.url);
    let response;
    try {
      const handler = ROUTES[`${request.method} ${pathname}`];
      if (handler) {
        response = await handler(request, env, rid);
      } else if (KNOWN_PATHS.has(pathname)) {
        response = error("The method is not allowed for the requested URL.", 405, rid);
      } else {
        // The web page (static/index.html) is served by Cloudflare before the
        // Worker runs, so anything reaching here is unknown.
        response = error("Not found.", 404, rid);
      }
    } catch (e) {
      // Details to the log, only the request ID to the client.
      log("ERROR", "unhandled error", { request_id: rid, exception: String(e && e.stack || e) });
      response = error("Internal server error.", 500, rid);
    }
    // Never log the submitted text: it can contain personal data.
    log("INFO", "request", {
      request_id: rid,
      method: request.method,
      path: pathname,
      status: response.status,
      duration_ms: Date.now() - start,
    });
    return response;
  },
};

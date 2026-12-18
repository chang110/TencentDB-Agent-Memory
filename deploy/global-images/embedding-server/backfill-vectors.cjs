#!/usr/bin/env node
'use strict';
/**
 * backfill-vectors.cjs — 为记忆核心的历史 L1/L0 数据回填 NPU 向量（可重复运行、断点续跑）。
 *
 * 背景：memory-core 切换 embedding provider 后只会给新写入的数据生成向量；旧的
 * l1_records / l0_conversations 没有对应 l1_vec / l0_vec 行。本脚本只挑选缺失向量
 * 的行，分批调用 tdai-embed 的 OpenAI 兼容 /v1/embeddings，再以 Float32 BLOB 写入
 * sqlite-vec 虚表。已在向量表中的行不会被重算。
 *
 * 运行位置：tdai-memory-core 容器内（自带 node:sqlite 与 /app/node_modules/sqlite-vec）。
 *   docker cp backfill-vectors.cjs tdai-memory-core:/tmp/
 *   docker exec -e EMBED_API_KEY=... tdai-memory-core node --no-warnings /tmp/backfill-vectors.cjs
 * 仅统计：追加 --status。
 *
 * 环境变量：
 *   EMBED_DB          默认 /data/tdai-memory/vectors.db
 *   EMBED_URL         默认 http://127.0.0.1:18099/v1/embeddings（host 网络容器直达 Windows tdai-embed）
 *   EMBED_HEALTH_URL  默认取 EMBED_URL 同源的 /health
 *   EMBED_API_KEY     必填（Bearer），缺失时服务会返回 401
 *   EMBED_MODEL       默认 bge-large-zh-v1.5-openvino（服务端实际模型固定，仅随请求回显）
 *   EMBED_BATCH       默认 16（每批条数）
 *   EMBED_DIMENSIONS  默认 1024
 *   EMBED_MAX_RETRIES 默认 5（网络/5xx/429/响应校验失败时的重试次数）
 *   EMBED_TIMEOUT_MS  默认 300000（单批 HTTP 超时）
 *   EMBED_ONLY        默认 all；可选 l1 | l0
 */
const { createRequire } = require('node:module');
const { DatabaseSync } = require('node:sqlite');
const appRequire = createRequire('/app/package.json');
const sqliteVec = appRequire('sqlite-vec');

const env = process.env;
function intEnv(name, def) {
  const v = env[name];
  if (v === undefined || v === '') return def;
  const n = Number(v);
  if (!Number.isInteger(n) || n <= 0) throw new Error('Invalid integer in ' + name + ': ' + v);
  return n;
}
const DEFAULT_URL = 'http://127.0.0.1:18099/v1/embeddings';
function deriveHealth(url) {
  try { return new URL('/health', new URL(url).origin).toString(); } catch { return 'http://127.0.0.1:18099/health'; }
}
const CFG = {
  dbPath: env.EMBED_DB || '/data/tdai-memory/vectors.db',
  url: env.EMBED_URL || DEFAULT_URL,
  healthUrl: env.EMBED_HEALTH_URL || deriveHealth(env.EMBED_URL || DEFAULT_URL),
  apiKey: env.EMBED_API_KEY || '',
  model: env.EMBED_MODEL || 'bge-large-zh-v1.5-openvino',
  batch: intEnv('EMBED_BATCH', 16),
  dims: intEnv('EMBED_DIMENSIONS', 1024),
  maxRetries: Number.isFinite(Number(env.EMBED_MAX_RETRIES)) && env.EMBED_MAX_RETRIES !== '' ? Math.max(0, Number(env.EMBED_MAX_RETRIES)) : 5,
  timeoutMs: intEnv('EMBED_TIMEOUT_MS', 300000),
  only: String(env.EMBED_ONLY || 'all').toLowerCase(),
  statusOnly: process.argv.includes('--status'),
};

const SPECS = {
  l1: { label: 'L1', table: 'l1_records', keyCol: 'record_id', textCol: 'content', timeCol: 'updated_time', vec: 'l1_vec', vecRows: 'l1_vec_rowids' },
  l0: { label: 'L0', table: 'l0_conversations', keyCol: 'record_id', textCol: 'message_text', timeCol: 'recorded_at', vec: 'l0_vec', vecRows: 'l0_vec_rowids' },
};

let stopping = false;
function log(msg) { console.log('[' + new Date().toISOString() + '] ' + msg); }
function sleep(ms) { return new Promise(function (r) { setTimeout(r, ms); }); }
function fmtSec(s) { if (!Number.isFinite(s) || s < 0) return '?'; if (s < 60) return s.toFixed(0) + 's'; return Math.floor(s / 60) + 'm' + String(Math.round(s % 60)).padStart(2, '0') + 's'; }

function openDb() {
  const db = new DatabaseSync(CFG.dbPath, { timeout: 15000, allowExtension: true });
  try { db.exec('PRAGMA busy_timeout = 15000'); } catch (e) { /* older builds */ }
  db.enableLoadExtension(true);
  sqliteVec.load(db);
  return db;
}

function tableNames(db) {
  return new Set(db.prepare("SELECT name FROM sqlite_master WHERE type IN ('table','view')").all().map(function (r) { return r.name; }));
}

function validateSchema(db, keys) {
  const names = tableNames(db);
  for (const k of keys) {
    const s = SPECS[k];
    for (const n of [s.table, s.vec, s.vecRows]) {
      if (!names.has(n)) throw new Error('缺少表 ' + n + '（请先用 start-memory-core.sh 重建 tdai-memory-core 以初始化向量表）');
    }
  }
}

function tableStats(db, s) {
  const base = ' FROM ' + s.table + ' r WHERE length(trim(coalesce(r.' + s.textCol + ",''))) > 0";
  const total = Number(db.prepare('SELECT count(*) AS c' + base).get().c);
  const done = Number(db.prepare('SELECT count(*) AS c' + base + ' AND EXISTS (SELECT 1 FROM ' + s.vecRows + ' v WHERE v.id = r.' + s.keyCol + ')').get().c);
  return { total: total, done: done, missing: total - done };
}

function printStats(db, keys) {
  for (const k of keys) {
    const s = SPECS[k];
    const st = tableStats(db, s);
    log(s.label + ' 文本行=' + st.total + ' 已有向量=' + st.done + ' 缺向量=' + st.missing);
  }
}

function makeFatal(msg) { const e = new Error(msg); e.retryable = false; return e; }

async function embedBatch(texts) {
  let lastErr;
  for (let attempt = 0; attempt <= CFG.maxRetries; attempt++) {
    try {
      const headers = { 'Content-Type': 'application/json' };
      if (CFG.apiKey) headers.Authorization = 'Bearer ' + CFG.apiKey;
      const res = await fetch(CFG.url, {
        method: 'POST',
        headers: headers,
        body: JSON.stringify({ input: texts, model: CFG.model, encoding_format: 'float' }),
        signal: AbortSignal.timeout(CFG.timeoutMs),
      });
      if (!res.ok) {
        const body = (await res.text().catch(function () { return ''; })).slice(0, 500);
        const e = new Error('embedding HTTP ' + res.status + ': ' + body);
        e.retryable = res.status === 429 || res.status >= 500;
        throw e;
      }
      const json = await res.json();
      if (!json || !Array.isArray(json.data) || json.data.length !== texts.length) {
        const e = new Error('embedding response count mismatch: expected ' + texts.length + ', got ' + (json && json.data ? json.data.length : typeof json));
        e.retryable = true;
        throw e;
      }
      const out = new Array(texts.length);
      for (const item of json.data) {
        if (!item || !Number.isInteger(item.index) || item.index < 0 || item.index >= texts.length || !Array.isArray(item.embedding)) throw makeFatal('malformed embedding item');
        if (out[item.index]) throw makeFatal('duplicate embedding index ' + item.index);
        if (item.embedding.length !== CFG.dims) throw makeFatal('embedding dim mismatch: expected ' + CFG.dims + ', got ' + item.embedding.length);
        const f = new Float32Array(item.embedding.length);
        for (let i = 0; i < f.length; i++) { const v = item.embedding[i]; if (typeof v !== 'number' || !Number.isFinite(v)) throw makeFatal('non-finite embedding value at index ' + item.index); f[i] = v; }
        out[item.index] = f;
      }
      for (let i = 0; i < out.length; i++) if (!out[i]) throw makeFatal('missing embedding index ' + i);
      return out;
    } catch (e) {
      lastErr = e;
      const retryable = !e || e.retryable !== false; // 网络错误/超时/响应异常默认可重试；仅显式 fatal（4xx、维度不符等）不重试
      if (!retryable || attempt === CFG.maxRetries) throw e;
      const delay = Math.min(10000, 1000 * Math.pow(2, attempt));
      log('WARN embed 第 ' + (attempt + 1) + ' 次尝试失败: ' + (e && e.message ? e.message : String(e)) + '；' + delay + 'ms 后重试');
      await sleep(delay);
    }
  }
  throw lastErr;
}

function isBusy(e) { const m = String(e && e.message ? e.message : e); return /database is locked|SQLITE_BUSY|database table is locked|SQLITE_LOCKED/i.test(m); }

async function insertBatch(db, s, rows, embeddings) {
  const del = db.prepare('DELETE FROM ' + s.vec + ' WHERE ' + s.keyCol + ' = ?');
  const ins = db.prepare('INSERT INTO ' + s.vec + ' (' + s.keyCol + ', embedding, ' + s.timeCol + ') VALUES (?, ?, ?)');
  const maxAttempts = 12;
  for (let attempt = 0; attempt < maxAttempts; attempt++) {
    let began = false;
    try {
      db.exec('BEGIN IMMEDIATE');
      began = true;
      for (let i = 0; i < rows.length; i++) {
        const f = embeddings[i];
        const buf = Buffer.from(f.buffer, f.byteOffset, f.byteLength);
        del.run(rows[i].id);
        ins.run(rows[i].id, buf, rows[i].ts);
      }
      db.exec('COMMIT');
      return;
    } catch (e) {
      if (began) { try { db.exec('ROLLBACK'); } catch (_) {} }
      if (!isBusy(e) || attempt === maxAttempts - 1) throw e;
      const delay = 300 * (attempt + 1);
      log('WARN 数据库忙，' + delay + 'ms 后重试写入（第 ' + (attempt + 1) + ' 次）');
      await sleep(delay);
    }
  }
}

async function backfillTable(db, s) {
  const st = tableStats(db, s);
  if (st.missing === 0) { log(s.label + ' 无需回填（' + st.done + '/' + st.total + ' 已有向量）'); return 0; }
  log(s.label + ' 开始回填: 缺 ' + st.missing + ' / 共 ' + st.total + ' 条，batch=' + CFG.batch);
  const selectSql = 'SELECT r.' + s.keyCol + ' AS id, r.' + s.textCol + ' AS text, r.' + s.timeCol + ' AS ts FROM ' + s.table + ' r'
    + ' WHERE length(trim(coalesce(r.' + s.textCol + ",''))) > 0"
    + ' AND NOT EXISTS (SELECT 1 FROM ' + s.vecRows + ' v WHERE v.id = r.' + s.keyCol + ')'
    + ' ORDER BY r.rowid LIMIT ?';
  const sel = db.prepare(selectSql);
  let processed = 0;
  const startedAt = Date.now();
  while (!stopping) {
    const raw = sel.all(CFG.batch);
    if (raw.length === 0) break;
    const rows = raw.map(function (r) { return { id: String(r.id), text: String(r.text), ts: r.ts === null || r.ts === undefined ? '' : String(r.ts) }; });
    const vectors = await embedBatch(rows.map(function (r) { return r.text; }));
    await insertBatch(db, s, rows, vectors);
    processed += rows.length;
    const elapsed = (Date.now() - startedAt) / 1000;
    const speed = processed / Math.max(elapsed, 0.001);
    const remain = Math.max(0, st.missing - processed);
    log(s.label + ' 进度 ' + processed + '/' + st.missing + ' (' + ((processed / st.missing) * 100).toFixed(1) + '%) 速率 ' + speed.toFixed(2) + ' 条/s 已用时 ' + fmtSec(elapsed) + ' 预计剩余 ' + fmtSec(remain / Math.max(speed, 0.0001)));
  }
  if (stopping) log(s.label + ' 收到停止信号，已保存 ' + processed + ' 条，剩余可下次续跑');
  return processed;
}

async function main() {
  let db;
  try {
    db = openDb();
    if (CFG.statusOnly) {
      const keys = CFG.only === 'l1' ? ['l1'] : CFG.only === 'l0' ? ['l0'] : ['l1', 'l0'];
      validateSchema(db, keys);
      printStats(db, keys);
      return 0;
    }
    const keys = CFG.only === 'l1' ? ['l1'] : CFG.only === 'l0' ? ['l0'] : CFG.only === 'all' ? ['l1', 'l0'] : null;
    if (!keys) throw new Error('EMBED_ONLY 只能是 all / l1 / l0');
    validateSchema(db, keys);
    log('tdai-embed 回填开始: db=' + CFG.dbPath + ' url=' + CFG.url + ' model=' + CFG.model + ' dims=' + CFG.dims + ' batch=' + CFG.batch + ' only=' + CFG.only + ' apiKey=' + (CFG.apiKey ? 'set' : 'EMPTY'));
    // 预检 embedding 服务
    try {
      const hr = await fetch(CFG.healthUrl, { signal: AbortSignal.timeout(5000) });
      const hj = await hr.json().catch(function () { return null; });
      if (!hr.ok || !hj || hj.ready !== true) { console.error('[ERROR] tdai-embed 未就绪: ' + CFG.healthUrl + ' HTTP ' + hr.status + ' ' + JSON.stringify(hj)); return 1; }
      log('tdai-embed 就绪: model=' + hj.model + ' dims=' + hj.dimensions + ' device=' + hj.device + ' buckets=' + JSON.stringify(hj.buckets));
      if (Number(hj.dimensions) !== CFG.dims) { console.error('[ERROR] 服务维度 ' + hj.dimensions + ' 与期望 ' + CFG.dims + ' 不一致'); return 1; }
    } catch (e) { console.error('[ERROR] 无法访问 tdai-embed 健康检查 ' + CFG.healthUrl + ': ' + (e && e.message ? e.message : String(e))); return 1; }
    printStats(db, keys);
    let totalProcessed = 0;
    for (const k of keys) {
      if (stopping) break;
      totalProcessed += await backfillTable(db, SPECS[k]);
    }
    log('本次回填完成: 新写入向量 ' + totalProcessed + ' 条');
    printStats(db, keys);
    let incomplete = false;
    for (const k of keys) if (tableStats(db, SPECS[k]).missing > 0) incomplete = true;
    return incomplete ? 1 : 0;
  } catch (e) {
    console.error('[ERROR] ' + (e && e.stack ? e.stack : String(e)));
    return 1;
  } finally {
    try { if (db) db.close(); } catch (_) {}
  }
}

process.on('SIGINT', function () { if (stopping) process.exit(130); stopping = true; log('收到 SIGINT，完成当前批次后停止…'); });
process.on('SIGTERM', function () { if (stopping) process.exit(143); stopping = true; log('收到 SIGTERM，完成当前批次后停止…'); });

main().then(function (code) { process.exitCode = code; }, function (e) { console.error('[ERROR] ' + (e && e.stack ? e.stack : String(e))); process.exitCode = 1; });

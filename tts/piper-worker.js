// Piper speech synthesis inside a Web Worker, so the page stays responsive while a sentence is prepared.
// Pipeline: text → eSpeak NG phonemes (piper_phonemize, WebAssembly) → the voice's phoneme ids → Piper (VITS) ONNX model → audio.
// Voices are downloaded once from the rhasspy/piper-voices repository on Hugging Face and kept in the browser's Cache Storage,
// so after the first time they work without the internet.
import * as ort from './ort/ort.wasm.min.mjs';

ort.env.wasm.wasmPaths = new URL('./ort/', import.meta.url).href;
// Several threads need a cross-origin-isolated page; on GitHub Pages the app's service worker adds those headers.
// The page opens the worker with ?single=1 if a threaded start ever failed on this device.
const SINGLE = new URL(import.meta.url).searchParams.get('single') === '1';
ort.env.wasm.numThreads = (!SINGLE && self.crossOriginIsolated) ? Math.max(1, Math.min(4, navigator.hardwareConcurrency || 2)) : 1;

const VOICE_CACHE = 'piper-voices-v1';
const PH = new URL('./piper/', import.meta.url).href;
const PH_DATA_SIZE = 18077249;

/* ---------- downloads ---------- */
async function readAll(r, onBytes) {
  if (!r.body || !r.body.getReader) { const b = new Uint8Array(await r.arrayBuffer()); onBytes(b.length); return b; }
  const rd = r.body.getReader(), chunks = []; let n = 0;
  for (;;) { const { done, value } = await rd.read(); if (done) break; chunks.push(value); n += value.length; onBytes(value.length); }
  const out = new Uint8Array(n); let o = 0; for (const c of chunks) { out.set(c, o); o += c.length; }
  return out;
}
async function getFile(url, onBytes) {
  const r = await fetch(url);
  if (!r.ok) throw new Error('fetch ' + r.status + ' ' + url);
  return readAll(r, onBytes);
}
// Voice files: from the cache if they were downloaded before, otherwise from the network and then into the cache.
async function getVoiceFile(url, onBytes) {
  let cache = null;
  try { cache = await caches.open(VOICE_CACHE); const hit = await cache.match(url); if (hit) return readAll(hit, onBytes); } catch (e) { cache = null; }
  const b = await getFile(url, onBytes);
  if (cache) { try { await cache.put(url, new Response(b, { headers: { 'Content-Type': 'application/octet-stream' } })); } catch (e) { /* storage full: works this time, downloads again next time */ } }
  return b;
}

/* ---------- phonemizer ----------
   One copy of the eSpeak module is reused for many sentences. Its memory is fixed, and switching languages inside a
   sentence (a Russian voice reading English words loads a second dictionary) can use it up; then the copy stops with an
   error, and a fresh copy is made and the sentence tried again. The WebAssembly code is compiled once, so a fresh copy
   takes a few milliseconds. A copy is also renewed after a number of sentences, before memory runs short. */
let phoneme = null;
function loadPhonemizer(onBytes) {
  if (phoneme) return phoneme;
  phoneme = (async () => {
    const [src, wasm, data] = await Promise.all([
      getFile(PH + 'piper_phonemize.js', () => {}).then(b => new TextDecoder().decode(b)),
      getFile(PH + 'piper_phonemize.wasm', () => {}),
      getFile(PH + 'piper_phonemize.data', onBytes)
    ]);
    // The Emscripten build is a classic script; a module worker cannot importScripts it, so it is evaluated here.
    if (typeof self.importScripts !== 'function') self.importScripts = () => {};
    const factory = new Function(src + '\n;return createPiperPhonemize;')();
    const code = await WebAssembly.compile(wasm);
    let inst = null, uses = 0, got = null;
    const fresh = () => factory({
      getPreloadedPackage: () => data.buffer,
      instantiateWasm: (imports, ok) => { WebAssembly.instantiate(code, imports).then(i => ok(i)); return {}; },
      print: s => { got = s; }, printErr: () => {},
      locateFile: u => PH + u
    });
    return async (text, voice) => {
      for (let attempt = 0; ; attempt++) {
        if (!inst || uses >= 24) { inst = await fresh(); uses = 0; }
        uses++; got = null;
        try { inst.callMain(['-l', voice, '--input', JSON.stringify([{ text }]), '--espeak_data', '/espeak-ng-data']); }
        catch (e) { inst = null; if (attempt) throw e; continue; }
        if (!got) { inst = null; if (attempt) throw new Error('phonemes'); continue; }
        const j = JSON.parse(got);
        return bySentence(j.phonemes || [], j.phoneme_ids || []);
      }
    };
  })();
  phoneme.catch(() => { phoneme = null; });
  return phoneme;
}

// eSpeak may find more than one sentence in a piece of text. Its ids mark each sentence with ^ (1) … $ (2); the phonemes
// come as one list, so they are cut by the same counts. Each sentence is then spoken separately, as Piper itself does.
function bySentence(ph, ids) {
  const counts = []; let n = 0, open = false;
  for (const x of ids) {
    if (x === 1 && !open) { open = true; n = 0; }
    else if (x === 2 && open) { counts.push(n); open = false; }
    else if (open && x !== 0) n++;
  }
  if (counts.length < 2 || counts.reduce((a, b) => a + b, 0) !== ph.length) return [ph];
  const out = []; let o = 0;
  for (const c of counts) { out.push(ph.slice(o, o + c)); o += c; }
  return out.filter(x => x.length);
}

/* ---------- Russian stress ---------- */
// eSpeak NG puts Russian stress by its own rules and dictionary; it reads ё-less text («еще», «пошел») with the wrong
// vowel and gets some word forms wrong. tts/ru-stress.txt lists, from the OpenRussian.org dictionary (CC BY-SA 4.0):
//   word + "y" + n — the word is written without ё; the n-th vowel is ё (the text is fixed before eSpeak reads it);
//   word + n        — eSpeak stresses this form wrongly; the n-th vowel carries the stress (fixed in eSpeak's phonemes).
// Vowels are counted from 0. Words whose stress depends on meaning (за́мок / замо́к) are not listed.
const RU_VOWELS = 'аеёиоуыэюя';
const IPA_VOWELS = new Set('ʌiuaɑyɪoeɛɵɔəɐæɨʊ');
let ruDict = null, ruTable = null;

function loadRu() {
  if (ruDict) return ruDict;
  ruDict = (async () => {
    const [txt, table] = await Promise.all([
      getFile(new URL('./ru-stress.txt', import.meta.url).href, () => {}).then(b => new TextDecoder().decode(b)),
      getFile(new URL('./ru-vowels.json', import.meta.url).href, () => {}).then(b => JSON.parse(new TextDecoder().decode(b)))
    ]);
    const map = new Map();
    for (const line of txt.split('\n')) {
      const m = /^([а-я]+)(y?)(\d)$/.exec(line.trim());
      if (m) map.set(m[1], { yo: !!m[2], idx: +m[3] });
    }
    ruTable = table;
    return map;
  })();
  ruDict.catch(() => { ruDict = null; });
  return ruDict;
}

// Returns the text with ё restored and the list of word forms, in text order, whose stress has to be moved: [{word, idx}].
function ruPrepare(text, map) {
  const fixes = [];
  const out = text.replace(/[\p{L}]+/gu, word => {
    const lower = word.toLowerCase();
    if (!/^[а-яё]+$/.test(lower)) return word;
    const e = map.get(lower.replace(/ё/g, 'е'));
    if (!e) return word;
    if (e.yo) {
      if (lower.includes('ё')) return word;
      let v = -1;
      return [...word].map(ch => {
        if (RU_VOWELS.includes(ch.toLowerCase())) { v++; if (v === e.idx && ch.toLowerCase() === 'е') return ch === 'Е' ? 'Ё' : 'ё'; }
        return ch;
      }).join('');
    }
    fixes.push({ word: lower, idx: e.idx });
    return word;
  });
  return { text: out, fixes };
}

// Same vowel classes as the script that built ru-vowels.json from eSpeak's own output.
function ruFeatures(w, stress) {
  const out = []; let vi = -1; const nv = [...w].filter(c => RU_VOWELS.includes(c)).length;
  [...w].forEach((ch, i) => {
    if (!RU_VOWELS.includes(ch)) return;
    vi++;
    const pr = i > 0 ? w[i - 1] : '';
    const pc = !pr ? 'start' : RU_VOWELS.includes(pr) ? 'vowel' : 'ьъ'.includes(pr) ? 'sign' : 'жшц'.includes(pr) ? 'hard' : 'чщй'.includes(pr) ? 'soft' : 'cons';
    const d = vi - stress, pos = d === 0 ? 'S' : d === -1 ? 'P1' : d < 0 ? 'P' : 'T';
    out.push(`${ch}|${pos}|${pc}|${vi === nv - 1 && i === w.length - 1 ? 1 : 0}`);
  });
  return out;
}

// Moves the stress inside one word's phonemes and gives every vowel the form eSpeak itself uses for that position.
function ruRestress(ph, word, idx) {
  const at = []; ph.forEach((p, i) => { if (IPA_VOWELS.has(p)) at.push(i); });
  const keys = ruFeatures(word, idx);
  if (at.length !== keys.length) return ph;
  const out = ph.slice();
  keys.forEach((k, j) => { const v = ruTable[k]; if (v) out[at[j]] = v; });
  let s = at[idx];
  // eSpeak puts the mark before the j of a word-initial е, ё, ю, я («ˈjaɕik»), otherwise right before the vowel
  if (idx === 0 && /^[еёюя]/.test(word) && s > 0 && out[s - 1] === 'j') s--;
  out.splice(s, 0, 'ˈ');
  return out.filter((p, i) => !((p === 'ˈ' || p === 'ˌ') && i !== s));
}

// Applies the fixes to eSpeak's phonemes (an array of sentences, each an array of symbols). eSpeak sometimes joins short
// words («не было» becomes one word), so words are not matched by count: each listed word is read alone, and its
// phonemes are looked for in the sentence, in text order. A word that eSpeak read differently in the sentence is left as it is.
const BREAK = new Set([' ', ',', '.', '!', '?', ';', ':', '…', '—', '–', '(', ')']);
const edge = (arr, i) => i < 0 || i >= arr.length || BREAK.has(arr[i]);
async function ruApply(parts, fixes, phon) {
  const out = parts.map(p => p.slice());
  let pi = 0, pos = 0;
  for (const f of fixes) {
    const w = (await phon(f.word, 'ru')).flat().filter(p => !BREAK.has(p));
    if (!w.length) continue;
    const fixed = ruRestress(w, f.word, f.idx);
    search: for (let p = pi; p < out.length; p++) {
      const arr = out[p];
      for (let i = p === pi ? pos : 0; i + w.length <= arr.length; i++) {
        if (!edge(arr, i - 1) || !edge(arr, i + w.length)) continue;
        let k = 0; while (k < w.length && arr[i + k] === w[k]) k++;
        if (k < w.length) continue;
        arr.splice(i, w.length, ...fixed); pi = p; pos = i + fixed.length;
        break search;
      }
    }
  }
  return out;
}

/* ---------- voices (one in memory at a time) ---------- */
let current = null; // { key, session, config }
let loading = null;
function loadVoice(v) {
  if (current && current.key === v.url) return Promise.resolve(current);
  if (loading && loading.key === v.url) return loading.p;
  const p = (async () => {
    const total = v.size + (phoneme ? 0 : PH_DATA_SIZE);
    let got = 0, last = 0;
    const tell = n => { got += n; const now = Date.now(); if (now - last > 150 || got >= total) { last = now; postMessage({ type: 'progress', voice: v.id, got: Math.min(got, total), total }); } };
    const [model, config] = await Promise.all([
      getVoiceFile(v.url + '.onnx', tell),
      getVoiceFile(v.url + '.onnx.json', () => {}).then(b => JSON.parse(new TextDecoder().decode(b))),
      loadPhonemizer(tell)
    ]);
    postMessage({ type: 'preparing', voice: v.id });
    if (current) { try { await current.session.release(); } catch (e) {} current = null; }
    const session = await ort.InferenceSession.create(model, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
    current = { key: v.url, session, config };
    postMessage({ type: 'ready', voice: v.id, threads: ort.env.wasm.numThreads });
    return current;
  })();
  loading = { key: v.url, p };
  p.then(() => { if (loading && loading.p === p) loading = null; }, () => { if (loading && loading.p === p) loading = null; });
  return p;
}

/* ---------- one sentence ---------- */
// Equations are read as words: "24 x ___ = 1,291" → "24 times blank equals 1,291". A slash is read as "divided by" only
// with spaces around it, as in an equation; "3/4" stays a fraction.
const MATH = { en: ['times', 'divided by', 'equals', 'blank', 'what'], ru: ['умножить на', 'разделить на', 'равно', 'пропуск', 'сколько'], es: ['por', 'dividido entre', 'igual a', 'espacio', 'cuánto'] };
// Fractions written 3/10 are read as fractions: "three tenths", «три десятых», «tres décimos»; "2 3/4" in English is
// "two and three fourths". Other denominators: "3 over 25", «3 из 25» is avoided in favour of «3 дробь 25», "3 sobre 25".
const ORD = {
  en: { 2: ['half', 'halves'], 3: ['third'], 4: ['fourth'], 5: ['fifth'], 6: ['sixth'], 7: ['seventh'], 8: ['eighth'], 9: ['ninth'], 10: ['tenth'],
    11: ['eleventh'], 12: ['twelfth'], 13: ['thirteenth'], 14: ['fourteenth'], 15: ['fifteenth'], 16: ['sixteenth'], 17: ['seventeenth'], 18: ['eighteenth'],
    19: ['nineteenth'], 20: ['twentieth'], 100: ['hundredth'], 1000: ['thousandth'] },
  ru: { 2: 'втор', 3: 'треть', 4: 'четвёрт', 5: 'пят', 6: 'шест', 7: 'седьм', 8: 'восьм', 9: 'девят', 10: 'десят', 11: 'одиннадцат', 12: 'двенадцат',
    13: 'тринадцат', 14: 'четырнадцат', 15: 'пятнадцат', 16: 'шестнадцат', 17: 'семнадцат', 18: 'восемнадцат', 19: 'девятнадцат', 20: 'двадцат', 100: 'сот', 1000: 'тысячн' },
  es: { 2: 'medio', 3: 'tercio', 4: 'cuarto', 5: 'quinto', 6: 'sexto', 7: 'séptimo', 8: 'octavo', 9: 'noveno', 10: 'décimo', 100: 'centésimo', 1000: 'milésimo' }
};
function fractionWords(a, b, k) {
  const n = +a, d = +b, o = ORD[k][d];
  if (k === 'en') return o ? `${a} ${n === 1 ? o[0] : (o[1] || o[0] + 's')}` : `${a} over ${b}`;
  if (k === 'ru') {
    if (!o) return `${a} дробь ${b}`;
    const one = n % 10 === 1 && n % 100 !== 11, two = n % 10 === 2 && n % 100 !== 12;
    const num = n === 1 ? 'одна' : n === 2 ? 'две' : a;
    const end = d === 3 ? (one ? 'я' : 'их') : (one ? 'ая' : 'ых');
    return `${one && n !== 1 ? a.slice(0, -1) + (a.length > 1 ? '0 одна' : 'одна') : two && n !== 2 ? a.slice(0, -1) + '0 две' : num} ${o}${end}`.replace(/^0 /, '');
  }
  return o ? `${n === 1 ? 'un' : a} ${o}${n === 1 ? '' : 's'}` : `${a} sobre ${b}`;
}
function mathWords(t, lang) {
  if (!/[=×÷_]|\d\s*[x×]\s*[\d_]|\d\s+\/\s+\d|\d\/\d/.test(t)) return t;
  const k = /^ru/.test(lang) ? 'ru' : /^es/.test(lang) ? 'es' : 'en';
  const [mul, div, eq, blank, what] = MATH[k];
  const frac = /(^|[^\d\/,.])(?:(\d{1,3})\s+)?(\d{1,3})\/(\d{1,4})(?![\d\/])(?=(\s*=)?)/g;
  t = t.replace(frac, (m, pre, whole, a, b, eqAfter) => {
    // "10/2 = 5" is a division, not "ten halves"
    if (eqAfter && !whole && +b > 0 && +a >= +b && +a % +b === 0) return `${pre}${a} ${div} ${b}`;
    return pre + (whole ? whole + (k === 'en' ? ' and ' : k === 'es' ? ' y ' : ' и ') : '') + fractionWords(a, b, k);
  });
  return t.replace(/([\d_])\s*[x×]\s*(?=[\d_])/g, `$1 ${mul} `).replace(/([\d_])\s*÷\s*/g, `$1 ${div} `)
    .replace(/([\d_])\s+\/\s+(?=[\d_])/g, `$1 ${div} `).replace(/_{2,}/g, ` ${blank} `)
    .replace(/=\s*\?/g, ` ${eq} ${what}?`).replace(/=/g, ` ${eq} `);
}
function clean(t, lang) {
  t = mathWords(t, lang);
  if (/^en/.test(lang)) t = t.replace(/\bMrs\.(?=\s+[A-Z])/g, 'Missus').replace(/\bMr\.(?=\s+[A-Z])/g, 'Mister').replace(/\bMs\.(?=\s+[A-Z])/g, 'Miz')
    .replace(/\bDr\.(?=\s+[A-Z])/g, 'Doctor').replace(/\bSt\.(?=\s+[A-Z])/g, 'Saint');
  return t.replace(/[‘’ʼ]/g, "'").replace(/[“”«»„]/g, '"').replace(/[‐‑‒–]/g, '-').replace(/\s+/g, ' ').trim();
}
function toIds(phonemes, map) {
  const id = p => map[p] ? map[p][0] : undefined;
  const PAD = id('_') ?? 0, ids = [id('^') ?? 1, PAD];
  for (const p of phonemes) { const x = id(p); if (x !== undefined) ids.push(x, PAD); }
  ids.push(id('$') ?? 2);
  return ids;
}
async function synth({ text, voice, speed, lead }) {
  const [v, phon] = await Promise.all([loadVoice(voice), loadPhonemizer(() => {})]);
  const c = v.config, inf = c.inference || {}, rate = (c.audio && c.audio.sample_rate) || 22050;
  const lang = (c.espeak && c.espeak.voice) || 'en-us';
  let input = clean(text, lang), fixes = [];
  if (lang === 'ru') { try { const r = ruPrepare(input, await loadRu()); input = r.text; fixes = r.fixes; } catch (e) { /* no stress list: eSpeak alone */ } }
  let parts = await phon(input, lang);
  if (fixes.length) { try { parts = await ruApply(parts, fixes, phon); } catch (e) { /* keep eSpeak's reading */ } }
  const t0 = performance.now(), waves = [];
  for (const ph of parts) {
    const ids = toIds(ph, c.phoneme_id_map || {});
    if (ids.length <= 3) continue;
    const feeds = {
      input: new ort.Tensor('int64', BigInt64Array.from(ids, BigInt), [1, ids.length]),
      input_lengths: new ort.Tensor('int64', BigInt64Array.from([BigInt(ids.length)]), [1]),
      scales: new ort.Tensor('float32', new Float32Array([inf.noise_scale ?? 0.667, (inf.length_scale ?? 1) / (speed || 1), inf.noise_w ?? 0.8]), [3])
    };
    if ((c.num_speakers || 1) > 1) feeds.sid = new ort.Tensor('int64', BigInt64Array.from([0n]), [1]);
    const out = await v.session.run(feeds);
    waves.push(out.output.data);
  }
  if (!waves.length) waves.push(new Float32Array(Math.round(rate * 0.2)));
  // lead: a moment of silence first, so a short word isn't clipped while the phone's speaker wakes up
  const pre = Math.round(rate * (lead || 0)), gap = Math.round(rate * 0.2 / (speed || 1)), len = pre + waves.reduce((a, w) => a + w.length, 0) + gap * (waves.length - 1);
  const pcm = new Float32Array(len); let o = pre;
  waves.forEach((w, i) => { pcm.set(w, o); o += w.length + (i < waves.length - 1 ? gap : 0); });
  return { pcm, rate, ms: Math.round(performance.now() - t0), phonemes: parts.map(x => x.join('')).join(' ') };
}

/* ---------- one job at a time; the page can drop jobs it no longer needs ---------- */
const queue = [];
let busy = false;
async function pump() {
  if (busy) return;
  busy = true;
  while (queue.length) {
    const job = queue.shift();
    try {
      const r = await synth(job);
      postMessage({ type: 'audio', id: job.id, pcm: r.pcm, rate: r.rate, ms: r.ms, phonemes: r.phonemes }, [r.pcm.buffer]);
    } catch (e) {
      postMessage({ type: 'error', id: job.id, message: String(e && e.message || e) });
    }
  }
  busy = false;
}
onmessage = e => {
  const m = e.data || {};
  if (m.type === 'load') loadVoice(m.voice).catch(err => postMessage({ type: 'error', id: null, fatal: true, voice: m.voice.id, message: String(err && err.message || err) }));
  else if (m.type === 'speak') { queue.push(m); pump(); }
  else if (m.type === 'cancel') {
    const keep = new Set(m.keep || []), dropped = [];
    for (let i = queue.length - 1; i >= 0; i--) if (!keep.has(queue[i].id)) dropped.push(queue.splice(i, 1)[0].id);
    if (dropped.length) postMessage({ type: 'dropped', ids: dropped });
  }
};

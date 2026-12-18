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
function clean(t, lang) {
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
async function synth({ text, voice, speed }) {
  const [v, phon] = await Promise.all([loadVoice(voice), loadPhonemizer(() => {})]);
  const c = v.config, inf = c.inference || {}, rate = (c.audio && c.audio.sample_rate) || 22050;
  const lang = (c.espeak && c.espeak.voice) || 'en-us';
  const parts = await phon(clean(text, lang), lang);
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
  const gap = Math.round(rate * 0.2 / (speed || 1)), len = waves.reduce((a, w) => a + w.length, 0) + gap * (waves.length - 1);
  const pcm = new Float32Array(len); let o = 0;
  waves.forEach((w, i) => { pcm.set(w, o); o += w.length + (i < waves.length - 1 ? gap : 0); });
  return { pcm, rate, ms: Math.round(performance.now() - t0) };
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
      postMessage({ type: 'audio', id: job.id, pcm: r.pcm, rate: r.rate, ms: r.ms }, [r.pcm.buffer]);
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

// Kokoro-82M speech synthesis inside a Web Worker, so the page stays responsive while a sentence is prepared.
// Pipeline (same as kokoro-js 1.2.1, Apache-2.0): normalize text → eSpeak NG phonemes → Kokoro vocabulary ids
// → ONNX model with the voice's style vector → 24 kHz audio.
import * as ort from './ort/ort.wasm.min.mjs';
import { phonemize } from './phonemizer.js';

ort.env.wasm.wasmPaths = new URL('./ort/', import.meta.url).href;
// Several threads need a cross-origin-isolated page; on GitHub Pages the app's service worker adds those headers.
// The page opens the worker with ?single=1 if a threaded start ever failed on this device.
const SINGLE = new URL(import.meta.url).searchParams.get('single') === '1';
ort.env.wasm.numThreads = (!SINGLE && self.crossOriginIsolated) ? Math.max(1, Math.min(4, navigator.hardwareConcurrency || 2)) : 1;

const PARTS = 6;
const SAMPLE_RATE = 24000;
const VOCAB = {";":1,":":2,",":3,".":4,"!":5,"?":6,"—":9,"…":10,"\"":11,"(":12,")":13,"“":14,"”":15," ":16,"\u0303":17,"ʣ":18,"ʥ":19,"ʦ":20,"ʨ":21,"ᵝ":22,"\uAB67":23,"A":24,"I":25,"O":31,"Q":33,"S":35,"T":36,"W":39,"Y":41,"ᵊ":42,"a":43,"b":44,"c":45,"d":46,"e":47,"f":48,"h":50,"i":51,"j":52,"k":53,"l":54,"m":55,"n":56,"o":57,"p":58,"q":59,"r":60,"s":61,"t":62,"u":63,"v":64,"w":65,"x":66,"y":67,"z":68,"ɑ":69,"ɐ":70,"ɒ":71,"æ":72,"β":75,"ɔ":76,"ɕ":77,"ç":78,"ɖ":80,"ð":81,"ʤ":82,"ə":83,"ɚ":85,"ɛ":86,"ɜ":87,"ɟ":90,"ɡ":92,"ɥ":99,"ɨ":101,"ɪ":102,"ʝ":103,"ɯ":110,"ɰ":111,"ŋ":112,"ɳ":113,"ɲ":114,"ɴ":115,"ø":116,"ɸ":118,"θ":119,"œ":120,"ɹ":123,"ɾ":125,"ɻ":126,"ʁ":128,"ɽ":129,"ʂ":130,"ʃ":131,"ʈ":132,"ʧ":133,"ʊ":135,"ʋ":136,"ʌ":138,"ɣ":139,"ɤ":140,"χ":142,"ʎ":143,"ʒ":147,"ʔ":148,"ˈ":156,"ˌ":157,"ː":158,"ʰ":162,"ʲ":164,"↓":169,"→":171,"↗":172,"↘":173,"ᵻ":177};

let session = null, loading = null;
const voices = new Map();
const queue = [];
let busy = false;

/* ---------- text → phonemes (English rules from kokoro-js) ---------- */
function splitNum(m) {
  if (m.includes('.')) return m;
  if (m.includes(':')) { const [h, mi] = m.split(':').map(Number); return mi === 0 ? `${h} o'clock` : mi < 10 ? `${h} oh ${mi}` : `${h} ${mi}`; }
  const y = parseInt(m.slice(0, 4), 10);
  if (y < 1100 || y % 1000 < 10) return m;
  const l = m.slice(0, 2), r = parseInt(m.slice(2, 4), 10), s = m.endsWith('s') ? 's' : '';
  if (y % 1000 >= 100 && y % 1000 <= 999) { if (r === 0) return `${l} hundred${s}`; if (r < 10) return `${l} oh ${r}${s}`; }
  return `${l} ${r}${s}`;
}
function money(m) {
  const unit = m[0] === '$' ? 'dollar' : 'pound';
  if (isNaN(Number(m.slice(1)))) return `${m.slice(1)} ${unit}s`;
  if (!m.includes('.')) return `${m.slice(1)} ${unit}${m.slice(1) === '1' ? '' : 's'}`;
  const [a, b] = m.slice(1).split('.'), c = parseInt(b.padEnd(2, '0'), 10);
  return `${a} ${unit}${a === '1' ? '' : 's'} and ${c} ${m[0] === '$' ? (c === 1 ? 'cent' : 'cents') : (c === 1 ? 'penny' : 'pence')}`;
}
function decimal(m) { const [a, b] = m.split('.'); return `${a} point ${b.split('').join(' ')}`; }
function normalizeEn(t) {
  return t.replace(/[‘’]/g, "'").replace(/«/g, '“').replace(/»/g, '”').replace(/[“”]/g, '"').replace(/\(/g, '«').replace(/\)/g, '»')
    .replace(/[^\S \n]/g, ' ').replace(/  +/, ' ').replace(/(?<=\n) +(?=\n)/g, '')
    .replace(/\bD[Rr]\.(?= [A-Z])/g, 'Doctor').replace(/\b(?:Mr\.|MR\.(?= [A-Z]))/g, 'Mister').replace(/\b(?:Ms\.|MS\.(?= [A-Z]))/g, 'Miss')
    .replace(/\b(?:Mrs\.|MRS\.(?= [A-Z]))/g, 'Mrs').replace(/\betc\.(?! [A-Z])/gi, 'etc').replace(/\b(y)eah?\b/gi, "$1e'a")
    .replace(/\d*\.\d+|\b\d{4}s?\b|(?<!:)\b(?:[1-9]|1[0-2]):[0-5]\d\b(?!:)/g, splitNum).replace(/(?<=\d),(?=\d)/g, '')
    .replace(/[$£]\d+(?:\.\d+)?(?: hundred| thousand| (?:[bm]|tr)illion)*\b|[$£]\d+\.\d\d?\b/gi, money).replace(/\d*\.\d+/g, decimal)
    .replace(/(?<=\d)-(?=\d)/g, ' to ').replace(/(?<=\d)S/g, ' S').replace(/(?<=[BCDFGHJ-NP-TV-Z])'?s\b/g, "'S").replace(/(?<=X')S\b/g, 's')
    .replace(/(?:[A-Za-z]\.){2,} [a-z]/g, m => m.replace(/\./g, '-')).replace(/(?<=[A-Z])\.(?=[A-Z])/gi, '-').trim();
}
const PUNCT = ';:,.!?¡¿—…"«»“”(){}[]';
const PUNCT_RE = new RegExp(`(\\s*[${PUNCT.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')}]+\\s*)+`, 'g');
async function toPhonemes(text, lang) {
  // lang: 'a' American English, 'b' British English (this eSpeak build has English only)
  text = normalizeEn(text);
  const espeak = lang === 'a' ? 'en-us' : 'en';
  const chunks = []; let last = 0;
  for (const m of text.matchAll(PUNCT_RE)) {
    if (last < m.index) chunks.push({ p: false, t: text.slice(last, m.index) });
    if (m[0].length) chunks.push({ p: true, t: m[0] });
    last = m.index + m[0].length;
  }
  if (last < text.length) chunks.push({ p: false, t: text.slice(last) });
  const parts = await Promise.all(chunks.map(async c => c.p ? c.t : (await phonemize(c.t, espeak)).join(' ')));
  let ph = parts.join('')
    .replace(/kəkˈoːɹoʊ/g, 'kˈoʊkəɹoʊ').replace(/kəkˈɔːɹəʊ/g, 'kˈəʊkəɹəʊ').replace(/ʲ/g, 'j').replace(/r/g, 'ɹ').replace(/x/g, 'k')
    .replace(/ɬ/g, 'l').replace(/(?<=[a-zɹː])(?=hˈʌndɹɪd)/g, ' ').replace(/ z(?=[;:,.!?¡¿—…"«»“” ]|$)/g, 'z');
  if (lang === 'a') ph = ph.replace(/(?<=nˈaɪn)ti(?!ː)/g, 'di');
  return ph.trim();
}
function toIds(ph) {
  const ids = [0];
  for (const ch of ph) { const id = VOCAB[ch]; if (id !== undefined) ids.push(id); }
  if (ids.length > 511) ids.length = 511;
  ids.push(0);
  return ids;
}

/* ---------- model and voices ---------- */
async function fetchWithProgress(url, onBytes) {
  const r = await fetch(url);
  if (!r.ok) throw new Error(url + ' ' + r.status);
  if (!r.body || !r.body.getReader) { const b = new Uint8Array(await r.arrayBuffer()); onBytes(b.length); return b; }
  const rd = r.body.getReader(), chunks = []; let n = 0;
  for (;;) { const { done, value } = await rd.read(); if (done) break; chunks.push(value); n += value.length; onBytes(value.length); }
  const out = new Uint8Array(n); let o = 0; for (const c of chunks) { out.set(c, o); o += c.length; }
  return out;
}
function loadModel() {
  if (session) return Promise.resolve(session);
  if (loading) return loading;
  loading = (async () => {
    const TOTAL = 92361116; let got = 0;
    const tell = n => { got += n; postMessage({ type: 'progress', got: Math.min(got, TOTAL), total: TOTAL }); };
    const parts = [];
    for (let i = 0; i < PARTS; i++) parts.push(await fetchWithProgress(new URL(`./kokoro/model.part${i}.bin`, import.meta.url).href, tell));
    const size = parts.reduce((a, p) => a + p.length, 0), model = new Uint8Array(size);
    let o = 0; for (const p of parts) { model.set(p, o); o += p.length; }
    postMessage({ type: 'preparing' });
    session = await ort.InferenceSession.create(model, { executionProviders: ['wasm'], graphOptimizationLevel: 'all' });
    postMessage({ type: 'ready', threads: ort.env.wasm.numThreads });
    return session;
  })();
  loading.catch(() => { loading = null; });
  return loading;
}
async function voiceData(name) {
  if (voices.has(name)) return voices.get(name);
  const r = await fetch(new URL(`./kokoro/voices/${name}.bin`, import.meta.url).href);
  if (!r.ok) throw new Error('voice ' + name + ' ' + r.status);
  const v = new Float32Array(await r.arrayBuffer());
  voices.set(name, v);
  return v;
}
async function synth({ text, voice, speed }) {
  const lang = voice[0] === 'b' ? 'b' : 'a';
  const [sess, vd, ph] = await Promise.all([loadModel(), voiceData(voice), toPhonemes(text, lang)]);
  const ids = toIds(ph);
  const n = Math.min(Math.max(ids.length - 2, 0), 509), style = vd.slice(256 * n, 256 * n + 256);
  const t0 = performance.now();
  const out = await sess.run({
    input_ids: new ort.Tensor('int64', BigInt64Array.from(ids, BigInt), [1, ids.length]),
    style: new ort.Tensor('float32', style, [1, 256]),
    speed: new ort.Tensor('float32', new Float32Array([speed]), [1])
  });
  const wave = out.waveform.data;
  return { pcm: new Float32Array(wave), ms: Math.round(performance.now() - t0), phonemes: ph };
}

/* ---------- one job at a time; the page can drop jobs it no longer needs ---------- */
async function pump() {
  if (busy) return;
  busy = true;
  while (queue.length) {
    const job = queue.shift();
    try {
      const r = await synth(job);
      postMessage({ type: 'audio', id: job.id, pcm: r.pcm, rate: SAMPLE_RATE, ms: r.ms, phonemes: r.phonemes }, [r.pcm.buffer]);
    } catch (e) {
      postMessage({ type: 'error', id: job.id, message: String(e && e.message || e) });
    }
  }
  busy = false;
}
onmessage = e => {
  const m = e.data || {};
  if (m.type === 'load') loadModel().catch(err => postMessage({ type: 'error', id: null, fatal: true, message: String(err && err.message || err) }));
  else if (m.type === 'speak') { queue.push(m); pump(); }
  else if (m.type === 'cancel') {
    const keep = new Set(m.keep || []), dropped = [];
    for (let i = queue.length - 1; i >= 0; i--) if (!keep.has(queue[i].id)) dropped.push(queue.splice(i, 1)[0].id);
    if (dropped.length) postMessage({ type: 'dropped', ids: dropped });
  }
};

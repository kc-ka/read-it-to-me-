// Offline support for «Прочитай мне».
// The page itself is fetched from the network first (so updates arrive), everything else comes from the cache first.
// When you change any file, bump VERSION so devices pick up the new copy.
const VERSION = 'prochitai-v14';
const SHELL = [
  './', 'index.html', 'manifest.webmanifest',
  'tess/tesseract.min.js', 'tess/worker.min.js',
  'icons/icon-192.png', 'icons/icon-512.png', 'icons/apple-touch-icon.png', 'icons/favicon.png', 'icons/icon-512-maskable.png',
  'fonts/andika-latin-400-normal.woff2', 'fonts/andika-latin-700-normal.woff2',
  'fonts/andika-cyrillic-400-normal.woff2', 'fonts/andika-cyrillic-700-normal.woff2',
  'fonts/golos-text-latin-400-normal.woff2', 'fonts/golos-text-latin-600-normal.woff2', 'fonts/golos-text-latin-700-normal.woff2',
  'fonts/golos-text-cyrillic-400-normal.woff2', 'fonts/golos-text-cyrillic-600-normal.woff2', 'fonts/golos-text-cyrillic-700-normal.woff2',
  'fonts/opendyslexic-latin-400-normal.woff2', 'fonts/opendyslexic-latin-700-normal.woff2'
];
// Saved at install too, so text can be recognized without internet in any of the three languages even if that
// language was never used online. If one of them fails to download, the app still installs; it is fetched on first use.
const EXTRA = [
  'lang/eng.traineddata.gz', 'lang/rus.traineddata.gz', 'lang/spa.traineddata.gz', 'lang/en-words.txt',
  'tts/ru-stress.txt', 'tts/ru-vowels.json'
];

self.addEventListener('install', e => {
  e.waitUntil(caches.open(VERSION).then(c => c.addAll(SHELL).then(() => Promise.allSettled(EXTRA.map(u => c.add(u))))).then(() => self.skipWaiting()));
});

self.addEventListener('activate', e => {
  e.waitUntil(
    caches.keys()
      // Only the app's own old copies are removed; downloaded voices ('piper-voices-…') stay on the device.
      .then(keys => Promise.all(keys.filter(k => k.startsWith('prochitai-') && k !== VERSION).map(k => caches.delete(k))))
      .then(() => self.clients.claim())
  );
});

function save(req, res) {
  if (res && res.ok) { const copy = res.clone(); caches.open(VERSION).then(c => c.put(req, copy)); }
  return res;
}

// Network first with a 4-second limit, then the saved copy.
function networkFirst(req) {
  return new Promise(resolve => {
    let done = false;
    const fromCache = () => caches.match(req, { ignoreSearch: true });
    const timer = setTimeout(() => fromCache().then(hit => { if (hit && !done) { done = true; resolve(hit); } }), 4000);
    fetch(req).then(res => {
      save(req, res);
      if (!done) { done = true; clearTimeout(timer); resolve(res); }
    }).catch(() => fromCache().then(hit => {
      if (!done) { done = true; clearTimeout(timer); resolve(hit || Response.error()); }
    }));
  });
}

function cacheFirst(req) {
  return caches.match(req, { ignoreSearch: true }).then(hit => hit || fetch(req).then(res => save(req, res)));
}

// GitHub Pages cannot send the headers that make a page "cross-origin isolated", and without them the voice model
// runs on one processor core only. The service worker adds them to every file it hands to the page.
function isolate(res) {
  if (!res || res.status === 0 || res.type === 'opaque' || res.type === 'error') return res;
  const h = new Headers(res.headers);
  h.set('Cross-Origin-Opener-Policy', 'same-origin');
  h.set('Cross-Origin-Embedder-Policy', 'require-corp');
  h.set('Cross-Origin-Resource-Policy', 'same-origin');
  return new Response(res.body, { status: res.status, statusText: res.statusText, headers: h });
}

self.addEventListener('fetch', e => {
  const req = e.request;
  if (req.method !== 'GET' || new URL(req.url).origin !== self.location.origin) return;
  const isPage = req.mode === 'navigate' || /\/(index\.html)?$/.test(new URL(req.url).pathname);
  e.respondWith((isPage ? networkFirst(req) : cacheFirst(req)).then(isolate));
});

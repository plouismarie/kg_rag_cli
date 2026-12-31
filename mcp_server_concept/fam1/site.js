// Language bubbles, words of the page, captions. D = data written in the page by build.js
const $ = i => document.getElementById(i), CODES = Object.keys(D.t), keep = (k, v) => { try { if (v === undefined) return localStorage.getItem(k); localStorage.setItem(k, v); } catch (e) { return null; } };
// language: the link's, else the one chosen here before, else the browser's, else English
let lang = [new URLSearchParams(location.search).get('l'), keep('fam-lang'), ...(navigator.languages || [navigator.language || '']).map(l => l.toLowerCase().split('-')[0]), 'en'].find(l => CODES.includes(l)), subs = keep('fam-subs') !== '0';
// take the language out of the address, so a copied link opens in the language of whoever receives it
try { if (/[?&]l=/.test(location.search)) history.replaceState(null, '', location.pathname + location.hash); } catch (e) {}
const v = $('v'), B = [...document.querySelectorAll('#g button')];
$('hey').innerHTML = CODES.map(c => `<button type="button" data-l="${c}" lang="${c}"><span class="hi">${D.t[c].hi}</span><small>${D.name[c]}</small></button>`).join('');
function words() {
  const t = D.t[lang]; document.documentElement.lang = lang; document.title = t.title;
  document.querySelectorAll('[data-t]').forEach(e => { e.textContent = t[e.dataset.t]; });
  document.querySelectorAll('#hey button').forEach(b => b.setAttribute('aria-pressed', b.dataset.l === lang));
  document.querySelectorAll('a[data-go]').forEach(a => { a.href = a.dataset.go + '?l=' + lang; });
  if (v) { $('go').setAttribute('aria-label', t.play); B.forEach((b, i) => { b.lastChild.textContent = t.moments[i]; }); $('cc').textContent = subs ? t.on : t.off; }
}
// captions: on by default. The words come with the page, so they also work without a connection to a second file
function captions() {
  [...v.querySelectorAll('track')].forEach(t => t.remove()); const p = n => String(Math.floor(n)).padStart(2, '0'), ts = s => `00:${p(s / 60)}:${(s % 60).toFixed(3).padStart(6, '0')}`, t = document.createElement('track');
  t.kind = 'captions'; t.srclang = lang; t.label = D.name[lang]; t.default = true; t.src = URL.createObjectURL(new Blob(['WEBVTT\n\n' + D.t[lang].lines.map(([a, b, w]) => `${ts(a)} --> ${ts(b)}\n${w}\n`).join('\n')], { type: 'text/vtt' }));
  v.append(t); t.track.mode = subs ? 'showing' : 'hidden';
}
const film = () => D.film[lang], where = s => { const S = film().shots; let k = 0; S.forEach((a, i) => { if (i && a <= s && (S[i + 1] ?? film().total) > a) k = i; }); return k; };
// change language in the middle of the film: go on from the same place in the same scene
function load(first) {
  let k = 0, part = 0, on = false;
  if (!first) { const S = load.last, t = v.currentTime; on = !v.paused; S.shots.forEach((a, i) => { if (i && a <= t && (S.shots[i + 1] ?? S.total) > a) k = i; }); part = k ? (t - S.shots[k]) / ((S.shots[k + 1] ?? S.total) - S.shots[k]) : 0; }
  const F = load.last = film(); if (v.getAttribute('src') !== F.src) { v.src = F.src; if (!first) { const to = k ? F.shots[k] + part * ((F.shots[k + 1] ?? F.total) - F.shots[k]) : 0; v.addEventListener('loadedmetadata', () => { v.currentTime = to; if (on) v.play().catch(() => {}); }, { once: true }); } }
  captions();
}
$('hey').onclick = e => { const b = e.target.closest('button'); if (!b || b.dataset.l === lang) return; lang = b.dataset.l; keep('fam-lang', lang); words(); if (v) load(); };
words();
if (v) {
  const go = $('go'), play = () => { v.controls = true; go.hidden = true; v.play().catch(() => {}); }; load(true); go.onclick = play; v.onplay = () => { go.hidden = true; v.controls = true; };
  B.forEach(b => { b.onclick = () => { v.currentTime = film().shots[+b.dataset.s] + .05; v.scrollIntoView({ block: 'center', behavior: 'smooth' }); play(); }; });
  v.ontimeupdate = v.onseeked = () => { let k = -1; if (v.currentTime > 0) B.forEach((b, i) => { if (film().shots[+b.dataset.s] <= v.currentTime) k = i; }); B.forEach((b, i) => b.setAttribute('aria-current', i === k)); };
  $('cc').onclick = () => { subs = !subs; keep('fam-subs', subs ? '1' : '0'); [...v.textTracks].forEach(t => { t.mode = subs ? 'showing' : 'hidden'; }); words(); };
  // someone used the player's own captions menu: remember it too
  v.textTracks.addEventListener('change', () => { const t = v.textTracks[v.textTracks.length - 1]; if (!t) return; const s = t.mode === 'showing'; if (s !== subs) { subs = s; keep('fam-subs', s ? '1' : '0'); words(); } });
}
const sh = $('share'); if (sh) sh.onclick = async () => { const d = { title: document.title, url: location.href.split(/[?#]/)[0] }; try { if (navigator.share) await navigator.share(d); else { await navigator.clipboard.writeText(d.url); sh.textContent = D.t[lang].copied; setTimeout(words, 2500); } } catch (e) {} };

"""Find where each pankti is read in Bhagat Jaswant Singh's Sehaj Paath on SikhNet.

python align.py SHARD NSHARDS  ->  writes out/shard-SHARD.json
Text: Sri Guru Granth Sahib Ji from BaniDB (data/angs.json, word for word).
Audio: fetched with HTTP Range requests, only a window around the estimated spot.
Aligner: torchaudio MMS_FA (forced alignment on romanised text).
"""
import json, sys, re, bisect, subprocess, io, os, time
import torch, torchaudio, numpy as np, soundfile as sf

HERE = os.path.dirname(os.path.abspath(__file__))
TRACKS = json.load(open(f'{HERE}/data/tracks.json'))          # [startAng, no, sikhnetId, name]
ANGS = {int(k): v for k, v in json.load(open(f'{HERE}/data/angs.json')).items()}  # ang -> [[verseId, gurmukhi, roman]]
PANKTIS = json.load(open(f'{HERE}/data/panktis.json'))         # [[verseId, ang]]
STARTS = [t[0] for t in TRACKS]
SR = 16000
torch.set_num_threads(os.cpu_count() or 4)

_bundle = torchaudio.pipelines.MMS_FA
DICT = _bundle.get_dict(star='*')
MODEL = None
_media = {}


def model():
    global MODEL
    if MODEL is None:
        MODEL = _bundle.get_model(with_star=True).eval()
    return MODEL


def roman(r):
    t = r.lower().replace('|', ' ')
    return [w for w in (re.sub(r'[^a-z]', '', x) for x in t.split()) if w]


def media(tid):
    if tid in _media:
        return _media[tid]
    url = subprocess.run(['curl', '-sIL', '-A', 'Mozilla/5.0', '-o', '/dev/null', '-w', '%{url_effective}',
                          f'https://www.sikhnet.com/gurbani/audio/play/{tid}'], capture_output=True, text=True).stdout.strip()
    head = subprocess.run(['curl', '-sI', url], capture_output=True, text=True).stdout
    size = int(re.search(r'content-length: (\d+)', head, re.I).group(1))
    raw = subprocess.run(['curl', '-s', '-r', '0-3000000', url], capture_output=True).stdout
    id3 = 0
    if raw[:3] == b'ID3':
        z = raw[6:10]; id3 = 10 + ((z[0] << 21) | (z[1] << 14) | (z[2] << 7) | z[3])
    err = subprocess.run(['ffmpeg', '-hide_banner', '-i', 'pipe:0', '-f', 'null', '-'], input=raw[id3:], capture_output=True).stderr.decode()
    h, m, s = re.findall(r'time=(\d+):(\d+):([\d.]+)', err)[-1]
    bps = (len(raw) - id3) / (int(h) * 3600 + int(m) * 60 + float(s))
    _media[tid] = (url, size, id3, bps, (size - id3) / bps)
    return _media[tid]


def fetch(tid, t0, t1):
    url, size, id3, bps, dur = media(tid)
    b0, b1 = id3 + int(max(0, t0) * bps), id3 + int(t1 * bps)
    mp3 = subprocess.run(['curl', '-s', '--retry', '3', '-r', f'{b0}-{b1}', url], capture_output=True).stdout
    wav = subprocess.run(['ffmpeg', '-v', 'quiet', '-i', 'pipe:0', '-ac', '1', '-ar', str(SR), '-f', 'wav', 'pipe:1'],
                         input=mp3, capture_output=True).stdout
    a, _ = sf.read(io.BytesIO(wav), dtype='float32')
    return torch.from_numpy(a)


def emissions(wave):
    out = []
    with torch.inference_mode():
        for i in range(0, len(wave), SR * 30):
            e, _ = model()(wave[i:i + SR * 30].unsqueeze(0))
            out.append(e[0])
    return torch.cat(out)


def attempt(vid, ti, W, centre=None):
    first = TRACKS[ti][0]
    nxt = TRACKS[ti + 1][0] if ti + 1 < len(TRACKS) else 1430
    tid = TRACKS[ti][2]
    url, size, id3, bps, dur = media(tid)
    verses = [v for n in range(first, nxt + 1) for v in ANGS[n]]
    last = [i for i, v in enumerate(verses) if v in ANGS[nxt]] if nxt != first else []
    end_i = last[len(last) // 2] if last and ti + 1 < len(TRACKS) else len(verses)
    chars = [len(''.join(roman(v[2]))) for v in verses]
    k = next(i for i, v in enumerate(verses) if v[0] == vid)
    rate = dur / max(1, sum(chars[:end_i]))
    est = centre if centre is not None else rate * sum(chars[:k])
    lo = k; s = 0
    while lo > 0 and s < 25 / rate: lo -= 1; s += chars[lo]
    hi = k; s = 0
    while hi < len(verses) - 1 and s < 25 / rate: hi += 1; s += chars[hi]
    t0 = max(0.0, est - W); t1 = min(dur, est + W + chars[k] * rate)
    wave = fetch(tid, t0, t1)
    em = emissions(wave)
    fps = em.shape[0] / (len(wave) / SR)
    words, owner = [], []
    for j, v in enumerate(verses[lo:hi + 1]):
        for w in roman(v[2]):
            words.append(w); owner.extend([j] * len(w))
    toks = [DICT['*']] + [DICT[c] for w in words for c in w] + [DICT['*']]
    if em.shape[0] < len(toks) + 10:
        return None
    lab, sc = torchaudio.functional.forced_align(em.unsqueeze(0), torch.tensor([toks], dtype=torch.int32), blank=0)
    spans = torchaudio.functional.merge_tokens(lab[0], sc[0].exp())[1:-1]
    mine = [sp for sp, o in zip(spans, owner) if o == k - lo]
    start, end = t0 + mine[0].start / fps, t0 + mine[-1].end / fps
    edge = start - t0 < 8 or t1 - end < 8
    return {'verseId': vid, 'trackId': tid, 'track': TRACKS[ti][3], 'url': url,
            'start': round(start, 2), 'end': round(end, 2),
            'score': round(float(np.mean([sp.score for sp in mine])), 3),
            'windowScore': round(float(np.mean([sp.score for sp in spans])), 3),
            'nearEdge': edge, 'window': [round(t0), round(t1)], 'text': verses[k][1]}


def run(vid, a):
    # every track whose span can hold ang a (two tracks can share a boundary ang)
    cands = [i for i in range(len(TRACKS)) if TRACKS[i][0] <= a <= (TRACKS[i + 1][0] if i + 1 < len(TRACKS) else 1430)]
    best = None
    for ti in cands:
        if not any(v[0] == vid for n in range(TRACKS[ti][0], (TRACKS[ti + 1][0] if ti + 1 < len(TRACKS) else 1430) + 1) for v in ANGS[n]):
            continue
        r = attempt(vid, ti, 180)
        if r and (r['nearEdge'] or r['score'] < 0.5):
            r2 = attempt(vid, ti, 200, centre=(r['start'] + r['end']) / 2) if r['nearEdge'] else attempt(vid, ti, 420)
            if r2 and r2['score'] > r['score']:
                r = r2
        if r and (best is None or r['score'] > best['score']):
            best = r
        if best and best['score'] > 0.6 and not best['nearEdge']:
            break
    return best or {'verseId': vid, 'ang': a, 'error': 'not found'}


if __name__ == '__main__':
    shard, n = int(sys.argv[1]), int(sys.argv[2])
    os.makedirs(f'{HERE}/out', exist_ok=True)
    only = os.environ.get('ONLY', '').strip()
    pool = [p for p in PANKTIS if str(p[0]) in only.split(',')] if only else PANKTIS
    mine = pool[shard::n]
    res = []
    for vid, a in mine:
        t = time.time()
        try:
            r = run(vid, a)
        except Exception as e:
            r = {'verseId': vid, 'ang': a, 'error': repr(e)}
        r['ang'] = a; r['secs'] = round(time.time() - t)
        print(json.dumps(r, ensure_ascii=False), flush=True)
        res.append(r)
        json.dump(res, open(f'{HERE}/out/shard-{shard}.json', 'w'), ensure_ascii=False, indent=1)

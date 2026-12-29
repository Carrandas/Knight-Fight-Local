// Reads the approved previz (read only) and writes, per frame: the exact camera, where everything is, and the grey picture.
//   node tools/staging.mjs <first frame> <last frame, not included> <staging part .json>
// Coordinates stay those of the previz: metres, y up, White rides along +x, the fence is z = 0, camera side is +z.
import fs from 'node:fs'; import path from 'node:path'; import { pathToFileURL } from 'node:url'; import { createRequire } from 'node:module';
const PV = 'C:/git/previz', [a, z, out] = process.argv.slice(2);
const puppeteer = (await import(pathToFileURL(createRequire(PV + '/package.json').resolve('puppeteer-core')).href)).default, { start } = await import(pathToFileURL(PV + '/server.mjs').href);
const srv = await start(0), b = await puppeteer.launch({ executablePath: 'C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe', headless: true, args: ['--use-angle=d3d11', '--enable-gpu', '--ignore-gpu-blocklist', '--mute-audio'], defaultViewport: { width: 1500, height: 950 } });
try {
  const p = await b.newPage(); p.on('pageerror', e => { console.log('[error]', e.stack || e); process.exitCode = 1; });
  await p.goto(`http://127.0.0.1:${srv.address().port}/#scene=knight-fight&ver=v2`); await p.waitForFunction('window.READY', { timeout: 30000 });
  await p.evaluate(async () => {
    const film = (await import('/scenes/knight-fight/v2/scene.js')).default, { THREE, rnd } = await import('/kit.js'), o = film.build(), world = new THREE.Scene(); world.add(...o.objects);
    const V = v => new THREE.Vector3(...v), cam = new THREE.PerspectiveCamera(40, 21 / 9, .05, 700), r = x => Math.round(x * 1e5) / 1e5, M = m => m.toArray().map(r);
    const seen = m => { for (let q = m; q; q = q.parent) if (!q.visible) return false; return true; };
    const kn = (n, k) => ({ [n + '.hips']: k.g, [n + '.torso']: k.torso, [n + '.head']: k.head, [n + '.helmet']: k.helmet, [n + '.visor']: k.visor, [n + '.armR']: k.armR.upper, [n + '.foreR']: k.armR.lower, [n + '.armL']: k.armL.upper, [n + '.foreL']: k.armL.lower, [n + '.legR']: k.legR.upper, [n + '.shinR']: k.legR.lower, [n + '.legL']: k.legL.upper, [n + '.shinL']: k.legL.lower, [n + '.lance']: k.lance, [n + '.stub']: k.stub, [n + '.sword']: k.sword, [n + '.shield']: k.shield });
    const hr = (n, h) => ({ [n]: h.g, [n + '.body']: h.body, [n + '.neck']: h.neck, [n + '.head']: h.head, [n + '.seat']: h.seat });
    const what = { ...kn('white', o.white), ...kn('dark', o.dark), ...kn('guard', o.guardman), ...hr('whiteHorse', o.whiteHorse), ...hr('darkHorse', o.darkHorse), 'white.bow': o.armBow, 'white.knot': o.armKnot, hiltW: o.hiltW, hiltD: o.hiltD, lady: o.lady.g, 'lady.body': o.lady.body, 'lady.head': o.lady.head, 'lady.armR': o.lady.armR.upper, 'lady.foreR': o.lady.armR.lower, 'lady.handR': o.lady.armR.hand, 'lady.armL': o.lady.armL.upper, 'lady.foreL': o.lady.armL.lower, 'lady.handL': o.lady.armL.hand, ribbon: o.bow.g, flying: o.flying.g, stubW: o.stubW.g, stubD: o.stubD.g, lanceW: o.lanceW.g, king: o.king.g, queen: o.queen.g };
    let t = 0; const shots = film.shots.map((s, i) => { const f = Math.round(s.dur * 24), q = { n: i + 1, name: s.name, start: t, frames: f, dur: s.dur, lens: s.cam.lens, follow: s.follow }; t += f; return q; });
    window.META = { fps: 24, total: t, shots, names: Object.keys(what) };
    window.STAGE = f => {
      const i = shots.findLastIndex(s => f >= s.start), s = film.shots[i], n = f - shots[i].start, k = n / (shots[i].frames - 1); film.reset(o); s.play(o, n / shots[i].frames * s.dur, k); world.updateMatrixWorld(true);
      const org = s.follow ? o.points[s.follow].getWorldPosition(new THREE.Vector3()) : new THREE.Vector3(), c = s.cam; cam.position.lerpVectors(V(c.from), V(c.to || c.from), k).add(org); cam.up.set(0, 1, 0); cam.lookAt(V(c.look).lerp(V(c.lookTo || c.look), k).add(org));
      if (c.shake) { const w = q => { const u = n * .55, a = Math.floor(u); return THREE.MathUtils.lerp(rnd(a + q), rnd(a + 1 + q), u - a) - .5; }; cam.rotateX(w(1) * c.shake); cam.rotateY(w(200) * c.shake); cam.rotateZ(w(400) * c.shake * .5); }
      cam.updateMatrixWorld(true); const m = {}; for (const [q, x] of Object.entries(what)) if (seen(x)) m[q] = M(x.matrixWorld);
      const bits = g => g.g.visible ? g.g.children.map(x => M(x.matrixWorld)) : null;
      return { f, shot: i + 1, s: r(n / shots[i].frames * s.dur), cam: M(cam.matrixWorld), lens: c.lens, m, racks: [o.rackW, o.rackD].map(x => x.g.children.filter(l => l.geometry?.type === 'CylinderGeometry' && l.visible).length), splinters: n === 0 || i === 12 || i === 22 || i === 23 ? bits(o.splinters) : undefined, litter: n === 0 ? bits(o.litter) : undefined };
    };
  });
  const meta = await p.evaluate(() => META), N = Math.min(+z, meta.total), rows = [];
  for (let f = +a; f < N; f += 24) {
    const part = await p.evaluate((f, e) => { const c = document.createElement('canvas'), o = []; c.width = 960; c.height = 412; const g = c.getContext('2d'); g.imageSmoothingQuality = 'high'; for (; f < e; f++) { PREVIZ.draw(f); g.drawImage(PREVIZ.renderer.domElement, 0, 0, 960, 412); o.push([STAGE(f), c.toDataURL('image/jpeg', .93).split(',')[1]]); } return o; }, f, Math.min(N, f + 24));
    for (const [row, jpg] of part) { rows.push(row); fs.writeFileSync(`out/grey/${String(row.f).padStart(4, '0')}.jpg`, Buffer.from(jpg, 'base64')); }
  }
  fs.writeFileSync(out, JSON.stringify({ meta, rows })); console.log('ok', a, N, 'of', meta.total);
} catch (e) { console.log('FAILED', e.stack || e); process.exitCode = 1; } finally { await b.close(); srv.close(); }

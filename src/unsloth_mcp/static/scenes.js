// The 3D scenes behind the presets. fx.js loads this file only when a style asks for a scene.
// Each scene reads the same live state: every GPU's memory share (0-1), its light colour, and
// whether a model is loading. See docs/design-systems.md.
import * as T from "./vendor/three.js";

const { lerp, damp, clamp } = T.MathUtils;
const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const TAU = Math.PI * 2;

// repeatable "random" numbers, so a scene looks the same each time
function seeded(seed) {
  return () => {
    seed = (seed + 0x6d2b79f5) | 0;
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function glowPoints(count, size, opts = {}) {
  const geo = new T.BufferGeometry();
  geo.setAttribute("position", new T.BufferAttribute(new Float32Array(count * 3), 3));
  geo.setAttribute("color", new T.BufferAttribute(new Float32Array(count * 3), 3));
  geo.setAttribute("glow", new T.BufferAttribute(new Float32Array(count).fill(1), 1));
  const mat = new T.ShaderMaterial({
    transparent: true, depthWrite: false, blending: opts.add === false ? 1 : 2,
    uniforms: { size: { value: size }, scale: { value: 1 } },
    vertexShader: `attribute vec3 color; attribute float glow; varying vec3 c; varying float g; uniform float size, scale;
      void main(){ c = color; g = glow; vec4 p = modelViewMatrix * vec4(position, 1.); gl_Position = projectionMatrix * p;
      gl_PointSize = min(size * scale * (.4 + .6 * glow) / -p.z, 700.); }`,
    fragmentShader: `varying vec3 c; varying float g; void main(){ float d = length(gl_PointCoord - .5) * 2.;
      float a = smoothstep(1., 0., d); gl_FragColor = vec4(c, (a * a * .75 + smoothstep(.32, .2, d)) * g); }`,
  });
  const points = new T.Points(geo, mat);
  points.frustumCulled = false;
  return points;
}

// ---- Faceplate: a spectrum analyser under the glass, one band of bars per GPU ----------
function spectrum() {
  const COLS = 72, ROWS = 26;
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(32, 1, 0.1, 100);
  const bars = new T.InstancedMesh(new T.BoxGeometry(0.17, 1, 0.12), new T.MeshBasicMaterial({ toneMapped: false }), COLS * ROWS);
  bars.frustumCulled = false;
  scene.add(bars);
  const height = new Float32Array(COLS * ROWS), o = new T.Object3D(), c = new T.Color(), base = new T.Color();
  let clock = 0, kick = 0, yaw = 0;
  const views = [0, 0.16, -0.16, 0.3, -0.3];
  let view = 0;
  return {
    scene, camera,
    event(type, n) { if (type === "tab") view = views[n % views.length]; else kick = type === "unload" ? 0.4 : 1.5; },
    update(t, dt, s) {
      clock += dt;
      kick = damp(kick, 0, 1.6, dt);
      while (clock > 0.075) {  // each step pushes the rows back and draws a new front row
        clock -= 0.075;
        height.copyWithin(COLS, 0, COLS * (ROWS - 1));
        for (let x = 0; x < COLS; x++) {
          const g = s.gpus[Math.min(s.gpus.length - 1, Math.floor((x / COLS) * s.gpus.length))];
          const u = ((x / COLS) * s.gpus.length) % 1;
          const wave = Math.abs(Math.sin(x * 0.55 + t * 2.1) * Math.sin(x * 0.23 - t * 1.3) + 0.5 * Math.sin(x * 1.7 + t * 5));
          const level = (g ? 0.05 + g.level * 1.25 : 0.1) + kick + (g && g.busy ? 0.7 * Math.abs(Math.sin(t * 5 - u * 4)) : 0);
          height[x] = 0.03 + level * wave * Math.sin(Math.PI * clamp(u, 0.04, 0.96));
        }
      }
      for (let r = 0; r < ROWS; r++) for (let x = 0; x < COLS; x++) {
        const i = r * COLS + x, h = height[i];
        o.position.set((x - COLS / 2 + 0.5) * 0.235, h / 2, -(r + clock / 0.075) * 0.34);
        o.scale.y = Math.max(h, 0.02);
        o.updateMatrix();
        bars.setMatrixAt(i, o.matrix);
        const g = s.gpus[Math.min(s.gpus.length - 1, Math.floor((x / COLS) * s.gpus.length))];
        base.set(g ? g.colour : "#6cc4ee");
        c.copy(base).multiplyScalar((0.16 + Math.min(h, 1.4) * 0.75) * (1 - r / ROWS) ** 1.3);
        bars.setColorAt(i, c);
      }
      bars.instanceMatrix.needsUpdate = bars.instanceColor.needsUpdate = true;
      yaw = damp(yaw, view + s.pointer.x * 0.12, 3, dt);
      camera.position.set(Math.sin(yaw) * 9, 2.5 - s.pointer.y * 0.5, Math.cos(yaw) * 9 - 0.6);
      camera.lookAt(0, 0.55, -1.6);
    },
    resize(w, h) { camera.fov = clamp((360 / Math.PI) * Math.atan((0.84 * h) / w), 19, 60); }  // the bars fill the width,
  };
}

// ---- Observatory: an armillary sphere; each GPU is a planet that grows as it fills -----
function armillary() {
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(34, 1, 0.1, 100);
  const brass = new T.MeshPhongMaterial({ color: "#b98d43", specular: "#ffe9b8", shininess: 70, emissive: "#2a1a04" });
  const dark = new T.MeshPhongMaterial({ color: "#6d5226", specular: "#ffdf9e", shininess: 40 });
  const key = new T.DirectionalLight("#fff0cf", 2.6), rim = new T.DirectionalLight("#6f8cff", 1.6);
  key.position.set(3, 4, 5); rim.position.set(-5, -1, -3);
  scene.add(key, rim, new T.AmbientLight("#8291c9", 0.7));
  const globe = new T.Group();
  scene.add(globe);
  const ring = (r, tube, mat, rx, ry) => {
    const m = new T.Mesh(new T.TorusGeometry(r, tube, 10, 150), mat);
    m.rotation.set(rx, ry, 0);
    return m;
  };
  const frame = new T.Group(), inner = new T.Group();
  frame.add(ring(2.12, 0.045, brass, 0, 0), ring(2.04, 0.022, brass, Math.PI / 2, 0));
  inner.add(ring(1.92, 0.03, brass, 0, Math.PI / 2), ring(1.92, 0.02, dark, 0, Math.PI / 4), ring(1.92, 0.02, dark, 0, -Math.PI / 4),
            ring(1.76, 0.012, dark, Math.PI / 2, 0));
  for (const y of [-1.15, 1.15]) { const m = ring(Math.sqrt(1.92 ** 2 - y * y), 0.016, dark, Math.PI / 2, 0); m.position.y = y; inner.add(m); }
  // graduations round the horizon ring
  const ticks = new T.InstancedMesh(new T.BoxGeometry(0.012, 0.1, 0.012), brass, 120), o = new T.Object3D();
  for (let i = 0; i < 120; i++) {
    const a = (i / 120) * TAU, big = i % 10 === 0;
    o.position.set(Math.cos(a) * 2.2, 0, Math.sin(a) * 2.2);
    o.rotation.set(Math.PI / 2, 0, a);
    o.scale.set(big ? 2 : 1, big ? 2 : 1, 1);
    o.updateMatrix();
    ticks.setMatrixAt(i, o.matrix);
  }
  frame.add(ticks);
  const axis = new T.Mesh(new T.CylinderGeometry(0.018, 0.018, 4.9, 8), brass);
  inner.add(axis);
  const sun = new T.Mesh(new T.IcosahedronGeometry(0.2, 3), new T.MeshBasicMaterial({ color: "#ffe2a0" }));
  const lamp = new T.PointLight("#ffcf7a", 12, 8);
  const glow = glowPoints(1, 760);
  glow.geometry.attributes.color.setXYZ(0, 1, 0.72, 0.32);
  glow.geometry.attributes.glow.setX(0, 0.55);
  globe.add(frame, inner, sun, lamp, glow);

  const STARS = 420, stars = glowPoints(STARS, 26), rnd = seeded(7);
  const sp = stars.geometry.attributes.position, sc = stars.geometry.attributes.color, sg = stars.geometry.attributes.glow;
  const home = [];
  for (let i = 0; i < STARS; i++) {
    const a = rnd() * TAU, z = rnd() * 2 - 1, r = 5 + rnd() * 7, q = Math.sqrt(1 - z * z);
    home.push(new T.Vector3(Math.cos(a) * q * r, z * r * 0.7, Math.sin(a) * q * r));
    sp.setXYZ(i, home[i].x, home[i].y, home[i].z);
    const warm = rnd();
    sc.setXYZ(i, 0.85 + 0.15 * warm, 0.9, 1 - 0.25 * warm);
    sg.setX(i, 0.2 + rnd() ** 3 * 0.8);
  }
  scene.add(stars);

  const planets = new T.Group(), trail = glowPoints(6 * 90, 30);
  globe.add(planets, trail);
  const tp = trail.geometry.attributes.position, tc = trail.geometry.attributes.color, tg = trail.geometry.attributes.glow;
  const made = [], v = new T.Vector3(), col = new T.Color();
  const orbit = (i, a, out) => {
    const r = 0.62 + i * 0.36, tilt = 0.35 + i * 0.55;
    return out.set(Math.cos(a) * r, Math.sin(a) * r * Math.sin(tilt), Math.sin(a) * r * Math.cos(tilt));
  };
  let spin = 0, speed = 0.12, flash = 0, view = 0, yaw = 0, turn = 0;
  return {
    scene, camera,
    event(type, n) { if (type === "tab") { view = n; speed = 1.4; } else { flash = 1; speed = 3.2; } },
    update(t, dt, s) {
      const loading = s.gpus.some((g) => g.busy);
      speed = damp(speed, loading ? 1.6 : 0.12, 1.4, dt);
      flash = damp(flash, 0, 1.5, dt);
      spin += dt * speed;
      inner.rotation.y = spin;
      frame.rotation.y = -spin * 0.35;
      turn = damp(turn, view * 0.62, 2.2, dt);
      yaw = damp(yaw, s.pointer.x * 0.4, 3, dt);
      globe.rotation.set(0.32 - s.pointer.y * 0.15, yaw + turn, -0.4);
      stars.rotation.y = -t * 0.008 + turn * 0.25;
      sun.scale.setScalar(1 + 0.05 * Math.sin(t * 2) + flash * 1.6);
      lamp.intensity = 12 + flash * 60;
      s.gpus.slice(0, 6).forEach((g, i) => {
        if (!made[i]) {
          made[i] = new T.Mesh(new T.SphereGeometry(1, 28, 20), new T.MeshPhongMaterial({ shininess: 30 }));
          made[i].userData.a = i * 2.1;
          planets.add(made[i]);
        }
        const m = made[i];
        m.userData.a += dt * (0.5 / (1 + i * 0.4)) * (1 + speed * 1.2);
        m.material.color.set(g.colour);
        m.material.emissive.set(g.colour).multiplyScalar(0.25 + g.level * 0.5);
        orbit(i, m.userData.a, m.position);
        m.scale.setScalar(0.06 + 0.13 * g.level);
        // the tail behind a planet is as long as its share of memory in use
        for (let k = 0; k < 90; k++) {
          const at = i * 90 + k;
          orbit(i, m.userData.a - (k / 90) * TAU * g.level, v);
          tp.setXYZ(at, v.x, v.y, v.z);
          col.set(g.colour);
          tc.setXYZ(at, col.r, col.g, col.b);
          tg.setX(at, (1 - k / 90) * 0.55);
        }
      });
      for (let k = Math.min(s.gpus.length, 6) * 90; k < 540; k++) tg.setX(k, 0);
      tp.needsUpdate = tc.needsUpdate = tg.needsUpdate = true;
      camera.position.set(0, 0, 8.9);
      camera.lookAt(0, 0, 0);
    },
    resize(w, h, px) { stars.material.uniforms.scale.value = glow.material.uniforms.scale.value = trail.material.uniforms.scale.value = (h * px) / 300; },
  };
}

// ---- Thermal: every gauge is a ball of fire in free fall ------------------------------
// With no gravity nothing rises: the flames push outward from the middle on every side. A gauge at
// 0% is a small violet ember; as it fills, the ball grows, heats up through the thermal colours and
// its surface churns harder. The style leaves room for it with padding on the meter (--ball).
function heat(canvas) {
  const MAX = 8, scene = new T.Scene(), camera = new T.OrthographicCamera(-1, 1, 1, -1, 0, 1);
  const mat = new T.ShaderMaterial({
    depthTest: false,
    uniforms: { t: { value: 0 }, view: { value: new T.Vector2(1, 1) }, count: { value: 0 }, sweep: { value: -1 }, mouse: { value: new T.Vector3() },
                ball: { value: new Float32Array(MAX * 4) },    // middle x and y, room (the radius at 100%), radius now; CSS pixels
                fire: { value: new Float32Array(MAX * 4) } },  // level 0..1, how far the churning has got, flare, breathing
    vertexShader: "varying vec2 uvv; void main(){ uvv = uv; gl_Position = vec4(position.xy, 0., 1.); }",
    fragmentShader: `precision highp float; varying vec2 uvv; uniform float t, sweep; uniform int count;
      const float REACH = 1.55; uniform vec2 view; uniform vec3 mouse;
      uniform vec4 ball[${MAX}], fire[${MAX}];
      float hash(vec3 p){ p = fract(p * .1031); p += dot(p, p.zyx + 31.32); return fract((p.x + p.y) * p.z); }
      float noise(vec3 p){ vec3 i = floor(p), f = fract(p); f = f*f*(3.-2.*f);
        return mix(mix(mix(hash(i), hash(i+vec3(1,0,0)), f.x), mix(hash(i+vec3(0,1,0)), hash(i+vec3(1,1,0)), f.x), f.y),
                   mix(mix(hash(i+vec3(0,0,1)), hash(i+vec3(1,0,1)), f.x), mix(hash(i+vec3(0,1,1)), hash(i+vec3(1,1,1)), f.x), f.y), f.z); }
      float fbm(vec3 p){ return .55 * noise(p) + .29 * noise(p * 2.03 + 7.) + .16 * noise(p * 4.1 + 19.); }
      vec3 ramp(float x){ x = clamp(x, 0., 1.);
        vec3 c = mix(vec3(.03,.01,.08), vec3(.2,.07,.5), smoothstep(0., .2, x));
        c = mix(c, vec3(.5,.08,.62), smoothstep(.16, .36, x)); c = mix(c, vec3(.86,.13,.46), smoothstep(.34, .52, x));
        c = mix(c, vec3(1.,.36,.17), smoothstep(.5, .68, x)); c = mix(c, vec3(1.,.7,.15), smoothstep(.66, .84, x));
        return mix(c, vec3(1.,.97,.8), smoothstep(.84, 1., x)); }
      // Flames that leave the middle in every direction. The pattern slides outward and is swapped for a
      // fresh one before it stretches: two copies half a turn apart fade in and out of each other.
      float flames(vec3 p, vec3 n, float go, float seed){
        float a = fract(go), b = fract(go + .5), mixing = abs(2. * a - 1.);
        n *= mat3(.36,.48,-.8, -.8,.6,0., .48,.64,.6);
        vec3 bend = (vec3(noise(p * 1.7 + seed + go * .5), noise(p * 1.7 + seed + 31. - go * .4), noise(p * 1.7 + seed + 57.)) - .5) * 1.5;
        p = p * mat3(.36,.48,-.8, -.8,.6,0., .48,.64,.6) * 2.7;  // turned, so that the noise's own grid does not show
        float x = fbm(p + bend - n * a * 1.5 + seed + floor(go) * 5.3), y = fbm(p + bend - n * b * 1.5 + seed + 77. + floor(go + .5) * 5.3);
        return mix(x, y, mixing); }
      // light and cover of one ball along the line of sight; the middle is 0 and its radius is 1
      vec4 plasma(vec2 q, vec4 f, float seed){
        const int STEPS = 22;
        float far = REACH * REACH - dot(q, q);
        if (far <= 0.) return vec4(0.);
        float level = f.x, peak = mix(.42, 1.14, level) + f.z * .2, rough = mix(.8, 1.12, level) + f.z * .4;
        float side = sqrt(far), stride = 2. * side / float(STEPS);
        // spreads the steps so that they do not show as rings; a fine even pattern, not speckle
        float z = side - stride * fract(52.9829189 * fract(dot(gl_FragCoord.xy, vec2(.06711056, .00583715))));
        vec3 sum = vec3(0.); float cover = 0.;
        for (int i = 0; i < STEPS; i++) {
          vec3 p = vec3(q, z); float r = length(p); vec3 n = p / max(r, .05);
          float swell = noise(n * 1.2 + seed + f.y * .4) - .5;  // whole sides of the ball push out and sink back
          if (r < 1. + swell * .3 + rough * .38) {
            float tongue = flames(p, n, f.y, seed);
            float body = 1. + swell * .22 + (tongue - .5) * rough * smoothstep(.1, .75, r) - r;  // the middle stays whole
            if (body > 0.) {
              body = min(body / .8, 1.);
              float hot = peak * mix(.26, 1., pow(body, .7)) * (.42 + 1.12 * tongue);
              float a = (1. - exp(-body * stride * 5.5)) * (1. - cover);
              sum += ramp(hot) * (.85 + .5 * hot) * a; cover += a;
              if (cover > .97) break;
            }
          }
          z -= stride;
        }
        return vec4(sum, cover); }
      void main(){
        vec2 px = vec2(uvv.x, 1. - uvv.y) * view;
        vec3 mistAt = vec3(px / 230., t * .06);
        float mist = fbm(mistAt + fbm(mistAt * 1.2 + 4.) * 1.3), warmth = 0.;
        vec3 fires = vec3(0.); float cover = 0.;
        for (int i = 0; i < ${MAX}; i++) {
          if (i >= count) break;
          vec4 b = ball[i], f = fire[i]; if (b.w < 1.) continue;
          vec2 q = (px - b.xy) / b.w; float d = length(q);
          // the fog around a ball is lit by it, further the hotter it is
          warmth += (.3 + .75 * f.x + f.z * .4) * exp(-max(d - .7, 0.) * mix(1.5, 1.05, f.x));
          if (d < REACH) { vec4 c = plasma(q, f, float(i) * 11.7); fires += c.rgb * (1. - cover); cover += c.a * (1. - cover); }
        }
        vec2 m = (px - mouse.xy) / 230.; warmth += mouse.z * .16 * exp(-dot(m, m) * 6.);
        warmth += .35 * exp(-pow((uvv.x - sweep) * 9., 2.));
        float h = warmth * (.15 + 1.8 * mist) + .16 * mist;
        float line = abs(fract(h * 13.) - .5) / max(fwidth(h * 13.), .001);  // contour lines, as a thermal survey has
        vec3 fog = ramp(.66 * (1. - exp(-h * 1.1))) + (1. - smoothstep(0., 1.3, line)) * .06 * smoothstep(.08, .3, h);
        gl_FragColor = vec4(fog * (1. - cover) + fires, 1.); }`,
  });
  scene.add(new T.Mesh(new T.PlaneGeometry(2, 2), mat));
  const u = mat.uniforms, churn = Array.from({ length: MAX }, (_, i) => i * 3.1), flare = new Array(MAX).fill(0);
  let warm = 0, looked = -1, slots = [], left = 0, top = 0, scale = 1;
  // where the page has left room for each ball: above the number, or beside it on a narrow screen
  function look() {
    const c = canvas.getBoundingClientRect();
    scale = c.width / canvas.clientWidth || 1;  // the monitor shrinks its page to fit a small window
    left = c.left;
    top = c.top;
    slots = [...(canvas.parentElement?.querySelectorAll(".meter") ?? [])].slice(0, MAX).map((m) => {
      const r = m.getBoundingClientRect(), css = getComputedStyle(m), over = parseFloat(css.paddingTop), beside = parseFloat(css.paddingLeft);
      const w = r.width / scale, h = r.height / scale, x = (r.left - left) / scale, y = (r.top - top) / scale;
      const up = over >= beside, room = up ? Math.min(w, over) : Math.min(beside, h);
      return { x: up ? x + w / 2 : x + beside / 2, y: up ? y + over / 2 : y + h / 2, room: m.classList.contains("unknown") ? 0 : room * 0.4 };
    });
  }
  return {
    scene, camera, dpr: 0.62,  // soft shapes: a small picture scaled up looks the same
    event(type) { if (type === "tab") u.sweep.value = -0.15; else flare.fill(type === "unload" ? 0.4 : 1); },
    update(t, dt, s) {
      if (Math.abs(t - looked) > 0.2) { looked = t; look(); }
      u.t.value = t;
      if (u.sweep.value > -1) { u.sweep.value += dt * 1.5; if (u.sweep.value > 1.3) u.sweep.value = -1; }
      warm = damp(warm, s.pointer.active ? 1 : 0, 2, dt);
      u.mouse.value.set(((s.pointer.x + 1) / 2 * innerWidth - left) / scale, ((s.pointer.y + 1) / 2 * innerHeight - top) / scale, warm);
      u.count.value = Math.min(s.gpus.length, slots.length);
      for (let i = 0; i < u.count.value; i++) {
        const g = s.gpus[i], at = slots[i], level = Math.min(1, Math.max(0, g.level));
        flare[i] = damp(flare[i], g.busy ? 0.35 + 0.3 * Math.sin(t * 5 + i) : 0, 1.6, dt);
        churn[i] += dt * (0.16 + level * 0.34 + flare[i] * 0.5);
        // the size is the reading; breathing stays within 4% of it so that it can still be compared
        const breath = 1 + (0.012 + level * 0.028) * Math.sin(t * (0.9 + level) + i * 2.1);
        u.ball.value.set([at.x, at.y, at.room, at.room * (0.2 + 0.8 * level) * breath * (1 + flare[i] * 0.08)], i * 4);
        u.fire.value.set([level, churn[i], flare[i], breath], i * 4);
      }
    },
    resize(w, h) { u.view.value.set(w, h); looked = -1; },
  };
}

// ---- Cloud forest: treetops in the mist, with one swarm of fireflies per GPU ----------
function canopy() {
  const night = getComputedStyle(document.documentElement).colorScheme === "dark";
  const mist = night ? "#12403f" : "#d5e8df";
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(24, 1, 0.1, 140), rnd = seeded(21);
  scene.fog = new T.Fog(mist, 9, 58);
  const sky = new T.Mesh(new T.PlaneGeometry(400, 130), new T.ShaderMaterial({
    depthWrite: false, uniforms: { a: { value: new T.Color(night ? "#04161c" : "#a9d3d3") }, b: { value: new T.Color(night ? "#1c5a55" : "#fdf3dd") } },
    vertexShader: "varying float y; void main(){ y = uv.y; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.); }",
    fragmentShader: "varying float y; uniform vec3 a, b; void main(){ gl_FragColor = vec4(mix(b, a, smoothstep(.47, .72, y)), 1.);\n#include <colorspace_fragment>\n}" }));
  sky.position.set(0, 4, -78);
  const disc = new T.Mesh(new T.CircleGeometry(night ? 2.5 : 3, 60), new T.MeshBasicMaterial({ color: night ? "#f1f6df" : "#fffaf0", fog: false }));
  disc.position.set(17, 9.4, -76);
  const halo = glowPoints(1, 38000, { add: night });
  halo.geometry.attributes.position.setXYZ(0, 17, 9.4, -76.5);
  halo.geometry.attributes.color.setXYZ(0, night ? 0.5 : 1, night ? 0.8 : 0.95, night ? 0.7 : 0.82);
  halo.geometry.attributes.glow.setX(0, 0.3);
  scene.add(sky, halo, disc);
  const light = new T.DirectionalLight(night ? "#bfe8ff" : "#fff1d0", night ? 2 : 2.6);
  light.position.set(6, 9, -5);
  scene.add(light, new T.AmbientLight(night ? "#2f6b72" : "#a9cfc4", night ? 1.5 : 1.9));

  const land = (x, z) => 1.5 * Math.sin(x * 0.11 + z * 0.07) + 1.1 * Math.sin(x * 0.047 - z * 0.13 + 2) + -z * 0.045;
  const N = 1500, trees = new T.InstancedMesh(new T.IcosahedronGeometry(1, 1), new T.MeshLambertMaterial({ flatShading: true }), N);
  trees.frustumCulled = false;
  const o = new T.Object3D(), c = new T.Color();
  const greens = night ? ["#0e4a3c", "#15614c", "#0b3a37", "#1d6f58"] : ["#3f8f6d", "#5aa67d", "#2f7a62", "#86b871"];
  for (let i = 0; i < N; i++) {
    const z = 1 - 60 * rnd() ** 1.2, x = (rnd() - 0.5) * (24 + -z * 1.5), big = rnd() > 0.93 ? 1.5 : 1, r = (0.75 + rnd() * 0.85) * big;
    o.position.set(x, land(x, z) + (big > 1 ? 0.7 : 0), z);
    o.rotation.set(rnd(), rnd() * TAU, rnd());
    o.scale.set(r, r * (0.6 + rnd() * 0.3), r);
    o.updateMatrix();
    trees.setMatrixAt(i, o.matrix);
    // a rare pink crown in bloom
    c.set(rnd() > 0.985 ? (night ? "#a9406d" : "#e0669a") : greens[Math.floor(rnd() * greens.length)]).offsetHSL(0, 0, (rnd() - 0.5) * 0.05);
    trees.setColorAt(i, c);
  }
  scene.add(trees);
  const EACH = 46, flies = glowPoints(6 * EACH, night ? 110 : 80, { add: night }), seeds = [];
  for (let i = 0; i < 6 * EACH; i++) seeds.push([rnd(), rnd(), rnd(), rnd() * TAU]);
  scene.add(flies);
  const fp = flies.geometry.attributes.position, fc = flies.geometry.attributes.color, fg = flies.geometry.attributes.glow;
  let rise = 0, view = 0, pan = 0, tilt = 0;
  return {
    scene, camera,
    event(type, n) { if (type === "tab") view = n; else rise = 1; },
    update(t, dt, s) {
      rise = damp(rise, 0, 0.9, dt);
      pan = damp(pan, view * 3.2 + s.pointer.x * 1.2, 1.8, dt);
      tilt = damp(tilt, s.pointer.y * 0.25, 2.5, dt);
      for (let g = 0; g < 6; g++) {
        const gpu = s.gpus[g];
        c.set(gpu ? gpu.colour : "#000");
        if (night) c.lerp(new T.Color("#fff6b8"), 0.35); else c.multiplyScalar(0.8);
        for (let k = 0; k < EACH; k++) {
          const i = g * EACH + k, [a, b, d, e] = seeds[i], on = gpu && k < 3 + gpu.level * (EACH - 3);
          const fast = gpu && gpu.busy ? 3 : 1, mid = ((g + 0.5) / Math.max(s.gpus.length, 1) - 0.5) * 13;
          fp.setXYZ(i, mid + pan * 0.6 + (a - 0.5) * 6 + Math.sin(t * 0.5 * fast + e) * 0.7,
                    3.1 + b * 2.6 + Math.sin(t * 0.8 * fast + e * 3) * 0.35 + rise * (1 + d * 3), -3 - d * 7);
          fc.setXYZ(i, c.r, c.g, c.b);
          fg.setX(i, on ? 0.35 + 0.65 * Math.max(0, Math.sin(t * (0.9 + d) * fast + e)) : 0);
        }
      }
      fp.needsUpdate = fc.needsUpdate = fg.needsUpdate = true;
      camera.position.set(Math.sin(t * 0.05) * 1.6 + pan, 5.2 + Math.sin(t * 0.11) * 0.18, 10);
      camera.lookAt(camera.position.x * 0.75, 4.1 - tilt + (this.drop || 0), -20);
    },
    resize(w, h, px) {
      flies.material.uniforms.scale.value = halo.material.uniforms.scale.value = (h * px) / 425;
      // keep the horizon in the open space above the gauges, whatever the window's height
      const horizon = 0.297, half = Math.tan((camera.fov * Math.PI) / 360) * 30;
      this.drop = -(1 - 2 * horizon) * half * 0.92;
    },
  };
}

// ---- Blueprint: a graphics card, drawn in line and pulled apart ------------------------
function graphicsCard() {
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(30, 1, 0.1, 100);
  const ink = new T.LineBasicMaterial({ color: css("--ink") }), faint = new T.LineBasicMaterial({ color: css("--ink"), transparent: true, opacity: 0.34 });
  const pencil = new T.LineBasicMaterial({ color: css("--acc") });
  // solid faces in the paper's colour hide the lines behind them, as a drafter would
  const paper = new T.MeshBasicMaterial({ color: css("--panel"), polygonOffset: true, polygonOffsetFactor: 1.5, polygonOffsetUnits: 2 });
  const card = new T.Group(), layers = [];
  scene.add(card);
  const layer = (z, spread) => { const g = new T.Group(); g.userData = { z, spread }; layers.push(g); card.add(g); return g; };
  const box = (g, w, h, d, x = 0, y = 0, z = 0, line = ink) => {
    const geo = new T.BoxGeometry(w, h, d), m = new T.Mesh(geo, paper), e = new T.LineSegments(new T.EdgesGeometry(geo), line);
    m.position.set(x, y, z); e.position.copy(m.position);
    g.add(m, e);
  };
  const segs = (g, pts, line = faint) => {
    const geo = new T.BufferGeometry();
    geo.setAttribute("position", new T.BufferAttribute(new Float32Array(pts), 3));
    g.add(new T.LineSegments(geo, line));
  };
  const circle = (g, r, x, y, z, line = ink, n = 56) => {
    const p = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) p.set([x + Math.cos((i / n) * TAU) * r, y + Math.sin((i / n) * TAU) * r, z], i * 3);
    const geo = new T.BufferGeometry();
    geo.setAttribute("position", new T.BufferAttribute(p, 3));
    g.add(new T.LineLoop(geo, line));
  };
  const back = layer(-0.42, -0.85);
  box(back, 6, 2.5, 0.06);
  segs(back, [-2.6, 0.9, -0.04, -0.4, 0.9, -0.04, -2.6, 0.7, -0.04, -1.2, 0.7, -0.04]);
  const pcb = layer(-0.24, -0.3);
  box(pcb, 5.7, 2.3, 0.07);
  box(pcb, 1.05, 1.05, 0.12, -0.35, 0, 0.09, pencil);
  box(pcb, 0.62, 0.62, 0.05, -0.35, 0, 0.17, pencil);
  for (const [x, y] of [[-1.35, 0.55], [-1.35, 0], [-1.35, -0.55], [0.65, 0.55], [0.65, 0], [0.65, -0.55], [-0.7, 0.88], [0, 0.88]]) box(pcb, 0.4, 0.32, 0.07, x, y, 0.07);
  for (let i = 0; i < 9; i++) box(pcb, 0.14, 0.14, 0.12, 1.45 + (i % 3) * 0.27, 0.45 - Math.floor(i / 3) * 0.4, 0.09, faint);
  box(pcb, 1.9, 0.22, 0.05, -1.2, -1.25, 0);  // PCI Express edge
  const pins = [];
  for (let i = 0; i < 24; i++) { const x = -2.1 + i * 0.078; pins.push(x, -1.34, 0.03, x, -1.17, 0.03); }
  segs(pcb, pins, ink);
  const sink = layer(0.1, 0.35);
  box(sink, 5.5, 2.1, 0.36);
  const fins = [];
  for (let i = 1; i < 56; i++) { const x = -2.75 + i * 0.0982; fins.push(x, 1.05, 0.18, x, -1.05, 0.18, x, 1.05, 0.18, x, 1.05, -0.18); }
  segs(sink, fins);
  const shroud = layer(0.42, 1.15);
  box(shroud, 6, 2.5, 0.22);
  const fans = [];
  for (const x of [-1.95, 0, 1.95]) {
    circle(shroud, 0.9, x, 0, 0.115); circle(shroud, 0.86, x, 0, 0.115, faint);
    const fan = new T.Group();
    fan.position.set(x, 0, 0.12);
    circle(fan, 0.24, 0, 0, 0.02, pencil, 28);
    const blades = [];
    for (let b = 0; b < 9; b++) for (const side of [0, 0.3]) for (let k = 0; k < 6; k++) {
      const at = (q) => { const r = 0.24 + q * 0.6, a = (b / 9) * TAU + side + q * 0.75; return [Math.cos(a) * r, Math.sin(a) * r, 0.01]; };
      blades.push(...at(k / 6), ...at((k + 1) / 6));
    }
    segs(fan, blades, ink);
    shroud.add(fan);
    fans.push(fan);
  }
  const bracket = layer(0, 0);
  box(bracket, 0.05, 2.9, 1.0, -3.12, -0.05, 0);
  // dimension line under the card
  segs(shroud, [-3, -1.85, 0, 3, -1.85, 0, -3, -1.98, 0, -3, -1.6, 0, 3, -1.98, 0, 3, -1.6, 0], pencil);
  let apart = 1.5, want = 0.8, spin = 0, speed = 1, view = 0, yaw = -0.6, pitch = 0.3;
  const views = [[-0.62, 0.32], [0.55, 0.36], [-0.2, 1.0], [-1.15, 0.2], [0.95, 0.15]];
  return {
    scene, camera,
    event(type, n) { if (type === "tab") { view = n; apart = Math.min(1.7, apart + 0.7); } else { speed = 16; apart = type === "unload" ? 1.6 : 0; } },
    update(t, dt, s) {
      const loading = s.gpus.some((g) => g.busy), level = Math.max(0, ...s.gpus.map((g) => g.level));
      want = loading ? 0.75 + 0.45 * Math.sin(t * 2.4) : 0.8;
      apart = damp(apart, want, 2.2, dt);
      speed = damp(speed, loading ? 14 : 0.6 + level * 5, 1.2, dt);
      spin -= dt * speed;
      for (const f of fans) f.rotation.z = spin;
      for (const g of layers) g.position.z = g.userData.z + g.userData.spread * apart;
      const [vy, vp] = views[view % views.length];
      yaw = damp(yaw, vy + Math.sin(t * 0.22) * 0.16 + s.pointer.x * 0.35, 2.4, dt);
      pitch = damp(pitch, vp + s.pointer.y * 0.2, 2.4, dt);
      card.rotation.set(pitch, yaw, 0);
      camera.position.set(0, 0, this.far || 12);
      camera.lookAt(0, -0.35, 0);
    },
    resize(w, h) { this.far = clamp(12.4 / (w / h) + 4.2, 10.6, 26); },
  };
}

const SCENES = { spectrum, armillary, heat, canopy, "graphics-card": graphicsCard };

function free(scene) {
  scene.traverse((o) => {
    o.geometry?.dispose();
    for (const m of [o.material].flat()) m?.dispose();
    if (o.isInstancedMesh) o.dispose();
  });
}

// One renderer for the page. It stops when nobody can see it, and rests when nothing happens.
export function createStage(canvas) {
  const gl = new T.WebGLRenderer({ canvas, alpha: true, antialias: true, powerPreference: "low-power" });
  gl.setClearColor(0, 0);
  const state = { gpus: [], pointer: { x: 0, y: 0, active: false } };
  let now = null, raf = 0, last = 0, t = 0, lively = 0, awake = performance.now(), seen = true, calm = false, steady = false, parked = false;
  let detail = 1, slow = 0;  // detail drops on a machine that cannot keep up
  const REST_MS = 90_000, MAX_PIXELS = 1_800_000;  // enough for a sharp picture without filling video memory
  const quit = new AbortController(), on = { passive: true, signal: quit.signal };

  function size() {
    const { clientWidth: w, clientHeight: h } = canvas;
    if (!now || !w || !h) return;
    const px = Math.min(devicePixelRatio || 1, 1.5, Math.sqrt(MAX_PIXELS / (w * h))) * (now.dpr || 1) * detail;
    gl.setPixelRatio(px);
    gl.setSize(w, h, false);
    now.camera.aspect = w / h;
    now.resize?.(w, h, px);
    now.camera.updateProjectionMatrix();
  }
  function picture() {  // calm: run the scene to a rest, then draw it once
    if (!now) return;
    for (const g of state.gpus) g.level = g.pct;
    state.pointer.x = state.pointer.y = 0;
    state.pointer.active = false;
    for (let i = 0; i < 30; i++) now.update(4 + i * 0.1, 0.1, state);
    gl.render(now.scene, now.camera);
  }
  function frame(ms) {
    raf = 0;
    if (calm) return picture();
    const busy = state.gpus.some((g) => g.busy);
    if (!now || !seen || parked || document.hidden || (!steady && !busy && ms - awake > REST_MS)) { last = 0; return; }
    raf = requestAnimationFrame(frame);
    // 60 frames a second while something moves on the page, 30 otherwise; the monitor stays on
    // screen for hours, so it makes do with 30 and 20
    if (last && ms - last < (ms < lively ? (steady ? 31 : 14) : steady ? 48 : 31)) return;
    if (last) {
      slow = ms - last > 70 ? slow + 1 : Math.max(0, slow - 1);
      if (slow > 25 && detail > 0.45) { detail *= 0.7; slow = 0; size(); }
    }
    const dt = last ? Math.min((ms - last) / 1000, 0.1) : 0.016;
    last = ms;
    t += dt;
    for (const g of state.gpus) g.level = damp(g.level, g.pct, 2.5, dt);
    now.update(t, dt, state);
    gl.render(now.scene, now.camera);
  }
  const wake = (ms = 0) => {
    awake = performance.now();
    lively = Math.max(lively, awake + ms);
    if (!raf && now) raf = requestAnimationFrame(frame);
  };
  addEventListener("pointermove", (e) => {
    state.pointer.x = (e.clientX / innerWidth) * 2 - 1;
    state.pointer.y = (e.clientY / innerHeight) * 2 - 1;
    state.pointer.active = true;
    if (!calm) wake(600);
  }, on);
  document.documentElement.addEventListener("pointerleave", () => { state.pointer.active = false; }, on);
  document.addEventListener("visibilitychange", () => wake(), on);
  addEventListener("keydown", () => { if (!calm) wake(); }, on);
  const sizes = new ResizeObserver(() => { size(); wake(); });
  const sight = new IntersectionObserver(([e]) => { seen = e.isIntersecting; if (seen) wake(); });
  sizes.observe(canvas);
  sight.observe(canvas);

  return {
    show(name) {
      if (now) free(now.scene);
      now = SCENES[name] ? SCENES[name](canvas) : null;
      gl.clear();
      size();
      wake(1500);
    },
    gpus(list) {
      const changed = list.length !== state.gpus.length || list.some((g, i) => Math.abs(g.pct - state.gpus[i].pct) > 0.004
        || g.colour !== state.gpus[i].colour || g.busy !== state.gpus[i].busy);
      state.gpus = list.map((g, i) => ({ ...g, level: state.gpus[i]?.level ?? 0 }));
      if (changed) wake();
    },
    event(type, n) { if (!calm) { now?.event?.(type, n); wake(2500); } },
    still(on) { calm = on; wake(); },
    steady(on) { steady = on; wake(); },  // the monitor: never rests, at a lower frame rate
    park(on) { parked = on; if (!on) wake(); },
    end() {
      quit.abort();
      sizes.disconnect();
      sight.disconnect();
      cancelAnimationFrame(raf);
      if (now) free(now.scene);
      now = null;
      gl.dispose();
      gl.forceContextLoss();  // hands the video memory back at once
    },
  };
}

// Small three.js room renderer for the Lab (display only; all logic lives in the Python core).
// Ported from the design prototype's room3d.js. Metres, floor plane (x, z), yaw in degrees.
// Same convention as the Python core (docs/conventions.md): rotation.y = yaw in radians and every
// model is built with its front at local +z, so yaw 0 faces south (+z) and 90 faces east (+x).
import * as THREE from "three";

export type ObjectType = "chair" | "desk" | "shelf" | "lamp";
export type ObjectStatus = "target" | "unintended" | "violation";

export interface RoomObject {
  id: string;
  type: ObjectType;
  x: number;
  z: number;
  r: number;
  status: ObjectStatus | null;
  prev: [number, number, number] | null;
}
export interface RoomState {
  objects: RoomObject[];
  /** z at which the door path is blocked; 0 or undefined means clear. */
  blocked?: number;
  near?: [number, number] | null;
  selected: string | null;
  plan: boolean;
  path?: boolean;
}
export interface RoomViewOptions {
  small?: boolean;
  onPick?: (id: string | null) => void;
  onCam?: (az: number, el: number) => void;
}

const COL: Record<ObjectStatus, number> = { target: 0x2f6fed, unintended: 0xe8a33d, violation: 0xd64545 };
const SIZE: Record<ObjectType, [number, number, number]> = { chair: [0.5, 0.5, 0.95], desk: [1.4, 0.7, 1.25], shelf: [1.0, 0.32, 1.85], lamp: [0.4, 0.4, 1.75] };
const PATH: [number, number][] = [[4.15, 0.06], [4.15, 1.55], [3.0, 2.25], [2.0, 1.9]];

interface Tex { floor: THREE.CanvasTexture; blob: THREE.CanvasTexture; ao: THREE.CanvasTexture; hatch: THREE.CanvasTexture }
let TEX: Tex | null = null;

function textures(): Tex {
  if (TEX) return TEX;
  const mk = (w: number, h: number) => { const c = document.createElement("canvas"); c.width = w; c.height = h; return c; };
  const ctx = (c: HTMLCanvasElement) => c.getContext("2d")!;
  let c = mk(1024, 1024), g = ctx(c);
  g.fillStyle = "#E2CDAA"; g.fillRect(0, 0, 1024, 1024);
  for (let r = 0; r < 16; r++) {
    let x = -((r * 173) % 300), i = 0;
    while (x < 1024) {
      const w = 250 + ((r * 97 + i * 131) % 150), l = ((r * 31 + i * 17) % 9) - 4;
      g.fillStyle = `hsl(35,${40 + l}%,${79 + l * 0.7}%)`; g.fillRect(x, r * 64, w, 64);
      g.fillStyle = "rgba(120,90,50,.20)"; g.fillRect(x, r * 64, 1.5, 64); x += w; i++;
    }
    g.fillStyle = "rgba(120,90,50,.18)"; g.fillRect(0, r * 64, 1024, 1.5);
  }
  const floor = new THREE.CanvasTexture(c); floor.colorSpace = THREE.SRGBColorSpace; floor.anisotropy = 8;
  c = mk(128, 128); g = ctx(c);
  let gr: CanvasGradient = g.createRadialGradient(64, 64, 6, 64, 64, 64);
  gr.addColorStop(0, "rgba(40,30,15,.55)"); gr.addColorStop(0.55, "rgba(40,30,15,.28)"); gr.addColorStop(1, "rgba(40,30,15,0)");
  g.fillStyle = gr; g.fillRect(0, 0, 128, 128);
  const blob = new THREE.CanvasTexture(c);
  c = mk(8, 64); g = ctx(c);
  gr = g.createLinearGradient(0, 0, 0, 64); gr.addColorStop(0, "rgba(40,30,15,.34)"); gr.addColorStop(1, "rgba(40,30,15,0)");
  g.fillStyle = gr; g.fillRect(0, 0, 8, 64);
  const ao = new THREE.CanvasTexture(c);
  c = mk(64, 64); g = ctx(c);
  g.fillStyle = "rgba(214,69,69,.14)"; g.fillRect(0, 0, 64, 64);
  g.strokeStyle = "rgba(214,69,69,.95)"; g.lineWidth = 5;
  for (let k = -64; k < 128; k += 16) { g.beginPath(); g.moveTo(k, 64); g.lineTo(k + 64, 0); g.stroke(); }
  const hatch = new THREE.CanvasTexture(c); hatch.wrapS = hatch.wrapT = THREE.RepeatWrapping; hatch.colorSpace = THREE.SRGBColorSpace;
  return (TEX = { floor, blob, ao, hatch });
}

const std = (color: number, rough = 0.85) => new THREE.MeshStandardMaterial({ color, roughness: rough, metalness: 0 });

function parts(g: THREE.Group) {
  const add = (geo: THREE.BufferGeometry, mat: THREE.Material, x: number, y: number, z: number) => {
    const m = new THREE.Mesh(geo, mat); m.position.set(x, y, z); m.castShadow = m.receiveShadow = true; g.add(m); return m;
  };
  return {
    box: (w: number, h: number, d: number, mat: THREE.Material, x: number, y: number, z: number) => add(new THREE.BoxGeometry(w, h, d), mat, x, y, z),
    cyl: (rt: number, rb: number, h: number, mat: THREE.Material, x: number, y: number, z: number) => add(new THREE.CylinderGeometry(rt, rb, h, 28), mat, x, y, z),
  };
}

const BUILD: Record<ObjectType, (g: THREE.Group) => void> = {
  chair(g) {
    const p = parts(g), wood = std(0xbfa47c), fab = std(0xb5b2aa, 0.95);
    [[-1, -1], [1, -1], [-1, 1], [1, 1]].forEach((s) => p.box(0.04, 0.43, 0.04, wood, s[0] * 0.2, 0.215, s[1] * 0.2));
    p.box(0.48, 0.07, 0.48, fab, 0, 0.465, 0);
    p.box(0.04, 0.42, 0.04, wood, -0.2, 0.69, -0.22); p.box(0.04, 0.42, 0.04, wood, 0.2, 0.69, -0.22);
    p.box(0.46, 0.34, 0.045, fab, 0, 0.74, -0.215); // backrest at -z: the front is local +z
  },
  desk(g) {
    const p = parts(g), top = std(0xd8c29d, 0.7), leg = std(0x8c8c88, 0.6), white = std(0xece9e2), dark = std(0x3c3f45, 0.5);
    p.box(1.4, 0.04, 0.7, top, 0, 0.74, 0);
    [[-1, -1], [-1, 1], [1, -1], [1, 1]].forEach((s) => p.box(0.05, 0.72, 0.05, leg, s[0] * 0.65, 0.36, s[1] * 0.3));
    p.box(0.4, 0.5, 0.58, white, 0.44, 0.47, 0);
    p.box(1.26, 0.28, 0.02, top, 0, 0.56, -0.33);
    p.box(0.2, 0.015, 0.14, dark, -0.2, 0.768, -0.16); p.box(0.03, 0.14, 0.02, dark, -0.2, 0.84, -0.18);
    p.box(0.56, 0.33, 0.022, dark, -0.2, 1.05, -0.17);
  },
  shelf(g) {
    const p = parts(g), oak = std(0xcdb48c, 0.8), cols = [0xc8bfae, 0x9fa8a6, 0xb7a99a, 0xdad4c8, 0x8e97a0];
    p.box(0.03, 1.8, 0.32, oak, -0.485, 0.9, 0); p.box(0.03, 1.8, 0.32, oak, 0.485, 0.9, 0);
    p.box(1.0, 1.8, 0.015, oak, 0, 0.9, -0.152);
    for (let i = 0; i < 6; i++) p.box(0.94, 0.025, 0.31, oak, 0, 0.04 + i * 0.35, 0);
    for (let i = 1; i < 5; i++) {
      let x = -0.44 + (i % 2) * 0.3;
      for (let k = 0; k < 4 + (i % 3); k++) {
        const w = 0.04 + ((i * 7 + k * 5) % 4) * 0.01, h = 0.2 + ((i * 3 + k * 7) % 4) * 0.02;
        p.box(w, h, 0.2, std(cols[(i * 2 + k) % 5], 0.9), x + w / 2, 0.0525 + i * 0.35 + h / 2, 0.02); x += w + 0.004;
      }
    }
  },
  lamp(g) {
    const p = parts(g), metal = std(0x5f6165, 0.5);
    p.cyl(0.15, 0.16, 0.03, metal, 0, 0.015, 0); p.cyl(0.014, 0.014, 1.45, metal, 0, 0.755, 0);
    const shade = new THREE.MeshStandardMaterial({ color: 0xf4eedf, roughness: 0.9, emissive: 0x4a3f28 });
    p.cyl(0.13, 0.2, 0.26, shade, 0, 1.56, 0);
  },
};

/** Back-face shell around every mesh, used as a coloured outline. */
function outline(g: THREE.Group, color: number, t: number) {
  const mat = new THREE.MeshBasicMaterial({ color, side: THREE.BackSide }), todo: THREE.Mesh[] = [];
  g.traverse((o) => {
    if (!(o instanceof THREE.Mesh)) return;
    const p = o.geometry.parameters as Record<string, number>;
    let sx: number, sy: number, sz: number;
    if (p.width !== undefined) { sx = (p.width + 2 * t) / p.width; sy = (p.height + 2 * t) / p.height; sz = (p.depth + 2 * t) / p.depth; }
    else { const r = Math.max(p.radiusTop, p.radiusBottom); sx = sz = (r + t) / r; sy = (p.height + 2 * t) / p.height; }
    const m = new THREE.Mesh(o.geometry, mat); m.position.copy(o.position); m.scale.set(sx, sy, sz); todo.push(m);
  });
  todo.forEach((m) => g.add(m));
}

function flat(geo: THREE.BufferGeometry, mat: THREE.Material, x: number, y: number, z: number, order = 5) {
  const m = new THREE.Mesh(geo, mat); m.rotation.x = -Math.PI / 2; m.position.set(x, y, z); m.renderOrder = order; return m;
}
const decalMat = (o: THREE.MeshBasicMaterialParameters) => new THREE.MeshBasicMaterial({ transparent: true, depthWrite: false, ...o });

export class RoomView {
  private renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private persp = new THREE.PerspectiveCamera(30, 1, 0.1, 100);
  private ortho = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 100);
  private dyn = new THREE.Group();
  private label = document.createElement("div");
  private ray = new THREE.Raycaster();
  private ro: ResizeObserver;
  private small: boolean;
  private az: number;
  private elv: number;
  private plan = false;
  private key = "";
  private w = 0;
  private h = 0;
  private aspect = 1;
  private raf = 0;
  private dead = false;
  private selObj: { o: RoomObject; h: number } | null = null;
  private readonly az0 = 0.62;
  private readonly el0 = 0.61;

  constructor(private el: HTMLElement, private opts: RoomViewOptions = {}) {
    this.small = !!opts.small;
    this.az = this.az0; this.elv = this.el0;
    const r = (this.renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true }));
    r.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2)); r.shadowMap.enabled = true; r.shadowMap.type = THREE.PCFSoftShadowMap; r.setClearColor(0xfbfbf9);
    r.domElement.style.cssText = "display:block;width:100%;height:100%;cursor:grab;touch-action:none";
    el.appendChild(r.domElement);
    this.label.style.cssText = `position:absolute;left:0;top:0;display:none;transform:translate(-50%,-100%);pointer-events:none;white-space:nowrap;font:500 ${this.small ? 10 : 11.5}px 'JetBrains Mono',monospace;color:#1C1C1A;background:#fff;border:1px solid #1C1C1A;border-radius:4px;padding:${this.small ? "1px 5px" : "3px 7px"};box-shadow:0 2px 6px rgba(0,0,0,.12)`;
    el.appendChild(this.label);

    this.scene.add(new THREE.HemisphereLight(0xffffff, 0xe6dfd0, 2.0));
    const d = new THREE.DirectionalLight(0xfff6e8, 2.0); d.position.set(0.2, 8, 6.2); d.target.position.set(2.6, 0, 1.6);
    d.castShadow = true; d.shadow.mapSize.set(2048, 2048); d.shadow.radius = 5; d.shadow.bias = -0.0006; d.shadow.normalBias = 0.02;
    const sc = d.shadow.camera; sc.left = -5; sc.right = 5; sc.top = 5; sc.bottom = -5; sc.near = 1; sc.far = 20;
    this.scene.add(d, d.target);
    this.shell(); this.scene.add(this.dyn);

    let down: { x: number; y: number; az: number; el: number; moved: boolean } | null = null;
    const c = r.domElement;
    c.addEventListener("pointerdown", (e) => { down = { x: e.clientX, y: e.clientY, az: this.az, el: this.elv, moved: false }; c.setPointerCapture(e.pointerId); });
    c.addEventListener("pointermove", (e) => {
      if (!down) return;
      const dx = e.clientX - down.x, dy = e.clientY - down.y;
      if (Math.abs(dx) + Math.abs(dy) > 4) down.moved = true;
      if (down.moved && !this.plan) {
        this.setCam(Math.max(-0.2, Math.min(1.45, down.az - dx * 0.006)), Math.max(0.25, Math.min(1.3, down.el + dy * 0.005)));
        this.opts.onCam?.(this.az, this.elv);
      }
    });
    c.addEventListener("pointerup", (e) => {
      if (down && !down.moved && this.opts.onPick) {
        const b = c.getBoundingClientRect(), v = new THREE.Vector2(((e.clientX - b.left) / b.width) * 2 - 1, -((e.clientY - b.top) / b.height) * 2 + 1);
        this.ray.setFromCamera(v, this.cam());
        let id: string | null = null;
        for (const hit of this.ray.intersectObjects(this.dyn.children, true)) {
          let o: THREE.Object3D | null = hit.object;
          while (o && !o.userData.id) o = o.parent;
          if (o) { id = o.userData.id as string; break; }
        }
        this.opts.onPick(id);
      }
      down = null;
    });
    this.ro = new ResizeObserver(() => this.resize()); this.ro.observe(el); this.resize();
  }

  private cam() { return this.plan ? this.ortho : this.persp; }

  private shell() {
    const tx = textures(), g = new THREE.Group(); this.scene.add(g);
    const side = std(0xcbb892), top = new THREE.MeshStandardMaterial({ map: tx.floor, roughness: 0.75 });
    const fl = new THREE.Mesh(new THREE.BoxGeometry(5, 0.14, 4), [side, side, top, side, side, side]); fl.position.set(2.5, -0.07, 2); fl.receiveShadow = true; g.add(fl);
    const wall = std(0xf4f2ed, 0.95), cut = std(0xb9b6ae, 0.9), wm = [wall, wall, cut, wall, wall, wall];
    const wb = (x0: number, x1: number, y0: number, y1: number, z0: number, z1: number, mat?: THREE.Material | THREE.Material[]) => {
      const m = new THREE.Mesh(new THREE.BoxGeometry(x1 - x0, y1 - y0, z1 - z0), mat ?? wm); m.position.set((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2); m.castShadow = m.receiveShadow = true; g.add(m); return m;
    };
    wb(-0.12, 3.7, -0.14, 2.6, -0.12, 0); wb(4.6, 5, -0.14, 2.6, -0.12, 0); wb(3.7, 4.6, 2.05, 2.6, -0.12, 0); wb(-0.12, 0, -0.14, 2.6, 0, 4);
    const sk = std(0xddd8ce, 0.8);
    wb(0, 3.7, 0, 0.09, 0, 0.018, sk); wb(4.6, 5, 0, 0.09, 0, 0.018, sk); wb(0, 0.018, 0, 0.09, 0.018, 4, sk);
    const door = std(0xe9e2d3, 0.7); wb(4.56, 4.6, 0, 2.03, 0, 0.88, door); wb(4.52, 4.56, 0.98, 1.04, 0.74, 0.8, std(0x6a6c70, 0.4));
    const line = decalMat({ color: 0x6b6b66, opacity: 0.75 });
    for (let i = 0; i < 12; i++) { const a = Math.PI + (i / 12) * (Math.PI / 2); g.add(flat(new THREE.RingGeometry(0.885, 0.9, 8, 1, a, Math.PI / 36), line, 4.6, 0.0035, 0, 3)); }
    g.add(flat(new THREE.PlaneGeometry(0.9, 0.012), line, 4.15, 0.0035, 0.006, 3));
    const aoM = decalMat({ map: tx.ao });
    g.add(flat(new THREE.PlaneGeometry(3.7, 0.45), aoM, 1.85, 0.0015, 0.225, 1));
    g.add(flat(new THREE.PlaneGeometry(0.4, 0.45), aoM, 4.8, 0.0015, 0.225, 1));
    const l = flat(new THREE.PlaneGeometry(4, 0.45), aoM, 0.225, 0.0016, 2, 1); l.rotation.z = Math.PI / 2; g.add(l);
    const v = new THREE.Mesh(new THREE.PlaneGeometry(2.6, 0.4), aoM); v.rotation.z = -Math.PI / 2; v.position.set(0.2, 1.3, 0.002); v.renderOrder = 1; g.add(v);
    const v2 = new THREE.Mesh(new THREE.PlaneGeometry(2.6, 0.4), aoM); v2.rotation.set(0, Math.PI / 2, -Math.PI / 2, "YXZ"); v2.position.set(0.002, 1.3, 0.2); v2.renderOrder = 1; g.add(v2);
  }

  set(s: RoomState) {
    const key = JSON.stringify(s); if (key === this.key) return; this.key = key;
    if (s.plan !== this.plan) { this.plan = !!s.plan; this.resize(); }
    const tx = textures(), D = this.dyn, sm = this.small;
    while (D.children.length) D.remove(D.children[0]);
    // Door path strip (descending y + depth write prevents double blending at joints).
    const w = 0.5; let n = 0;
    const seg = (a: [number, number], b: [number, number], col: number, op: number) => {
      const mat = new THREE.MeshBasicMaterial({ color: col, transparent: true, opacity: op }), dx = b[0] - a[0], dz = b[1] - a[1], len = Math.hypot(dx, dz);
      const h = new THREE.Group(); h.position.set((a[0] + b[0]) / 2, 0.0048 - n * 0.0002, (a[1] + b[1]) / 2); h.rotation.y = -Math.atan2(dz, dx);
      const m = new THREE.Mesh(new THREE.PlaneGeometry(len, w), mat); m.rotation.x = -Math.PI / 2; m.renderOrder = 10 + n; h.add(m); D.add(h); n++;
      D.add(flat(new THREE.CircleGeometry(w / 2, 24), mat, b[0], 0.0048 - n * 0.0002, b[1], 10 + n)); n++;
    };
    if (s.path !== false) {
      const pts = PATH, G: [number, number] = [0x3bb273, 0.36], R: [number, number] = [0xd64545, 0.5];
      if (s.blocked) { seg(pts[0], [pts[0][0], s.blocked], R[0], R[1]); seg([pts[0][0], s.blocked], pts[1], G[0], G[1]); }
      else seg(pts[0], pts[1], G[0], G[1]);
      for (let i = 1; i < pts.length - 1; i++) seg(pts[i], pts[i + 1], G[0], G[1]);
    }
    if (s.near) {
      const m = decalMat({ color: 0x2f6fed, opacity: 0.55 }), near = s.near;
      for (let i = 0; i < 60; i++) {
        const a = (i / 60) * Math.PI * 2; if (-Math.sin(a) * 1.25 + near[1] < 0.03) continue;
        D.add(flat(new THREE.RingGeometry(1.24, 1.255, 6, 1, a, Math.PI / 60), m, near[0], 0.0062, near[1], 30));
      }
    }
    this.selObj = null;
    s.objects.forEach((o) => {
      const dim = SIZE[o.type], rot = (o.r * Math.PI) / 180, col = o.status ? COL[o.status] : null, sel = o.id === s.selected;
      const g = new THREE.Group(); BUILD[o.type](g); g.position.set(o.x, 0, o.z); g.rotation.y = rot; g.userData.id = o.id;
      if (col !== null || sel) outline(g, col ?? 0x1c1c1a, (sel ? 0.034 : 0.02) * (sm ? 1.5 : 1));
      g.add(flat(new THREE.PlaneGeometry(dim[0] * 1.5, dim[1] * 1.6), decalMat({ map: tx.blob, opacity: 0.8 }), 0, 0.0022, 0, 2));
      if ((col !== null || sel) && o.type === "chair") g.add(flat(new THREE.CircleGeometry(0.95, 20, -Math.PI / 2 - 0.44, 0.88), decalMat({ color: col ?? 0x1c1c1a, opacity: 0.16 }), 0, 0.0066, 0, 31));
      D.add(g);
      const rad = Math.hypot(dim[0], dim[1]) / 2 + 0.1;
      if (col !== null) {
        const rw = sm ? 0.075 : 0.05;
        D.add(flat(new THREE.RingGeometry(rad, rad + rw, 48), decalMat({ color: col }), o.x, 0.0072, o.z, 33));
        let fill: THREE.Material;
        if (o.status === "violation") { const t = tx.hatch.clone(); t.needsUpdate = true; t.repeat.set(rad * 5, rad * 5); fill = decalMat({ map: t }); }
        else fill = decalMat({ color: col, opacity: 0.13 });
        D.add(flat(new THREE.CircleGeometry(rad, 48), fill, o.x, 0.007, o.z, 32));
      }
      if (o.prev) {
        const gh = new THREE.Group(); BUILD[o.type](gh); gh.position.set(o.prev[0], 0, o.prev[1]); gh.rotation.y = (o.prev[2] * Math.PI) / 180;
        const gm = new THREE.MeshBasicMaterial({ color: col ?? 0x8a8a84, transparent: true, opacity: 0.17, depthWrite: false });
        gh.traverse((m) => { if (m instanceof THREE.Mesh) { m.material = gm; m.castShadow = m.receiveShadow = false; m.renderOrder = 40; } });
        D.add(gh);
        const cc = col ?? 0x6b6b66, gr = decalMat({ color: cc, opacity: 0.8 });
        for (let i = 0; i < 40; i++) { const a = (i / 40) * Math.PI * 2; if (i % 2) D.add(flat(new THREE.RingGeometry(rad - 0.012, rad + 0.012, 5, 1, a, Math.PI / 40), gr, o.prev[0], 0.0068, o.prev[1], 33)); }
        const dx = o.x - o.prev[0], dz = o.z - o.prev[1], len = Math.hypot(dx, dz), dm = new THREE.MeshBasicMaterial({ color: cc }), k = Math.floor((len - 2 * rad) / 0.14);
        for (let i = 0; i <= k; i++) { const t = (rad + i * 0.14) / len; D.add(flat(new THREE.CircleGeometry(sm ? 0.036 : 0.026, 10), dm, o.prev[0] + dx * t, 0.0075, o.prev[1] + dz * t, 34)); }
      }
      if (sel) this.selObj = { o, h: dim[2] };
    });
    this.render();
  }

  setCam(az: number, elv: number) { this.az = az; this.elv = elv; this.place(); this.render(); }
  resetCamera() { this.setCam(this.az0, this.el0); this.opts.onCam?.(this.az, this.elv); }
  /** PNG data URL of the current frame (the renderer keeps its drawing buffer). */
  screenshot() { this.renderer.render(this.scene, this.cam()); return this.renderer.domElement.toDataURL("image/png"); }

  private place() {
    const a = this.aspect || 1, k = 2 * Math.tan((15 * Math.PI) / 180), dist = Math.max(7.4 / (k * a), 6.4 / k), t = new THREE.Vector3(2.45, 0.55, 1.75), p = this.persp;
    p.aspect = a;
    p.position.set(t.x + dist * Math.cos(this.elv) * Math.sin(this.az), t.y + dist * Math.sin(this.elv), t.z + dist * Math.cos(this.elv) * Math.cos(this.az));
    p.lookAt(t); p.updateProjectionMatrix();
    const o = this.ortho, hh = Math.max(2.5, 3.1 / a) * 1.08;
    o.left = -hh * a; o.right = hh * a; o.top = hh; o.bottom = -hh; o.up.set(0, 0, -1); o.position.set(2.45, 20, 1.95); o.lookAt(2.45, 0, 1.95); o.updateProjectionMatrix();
  }

  private resize() {
    const w = this.el.clientWidth, h = this.el.clientHeight; if (!w || !h) return;
    this.w = w; this.h = h; this.aspect = w / h; this.renderer.setSize(w, h, false); this.place(); this.render();
  }

  private render() {
    if (this.raf || this.dead) return;
    this.raf = requestAnimationFrame(() => {
      this.raf = 0; if (this.dead) return;
      this.renderer.render(this.scene, this.cam());
      const L = this.label, so = this.selObj;
      if (so && this.w) {
        const v = new THREE.Vector3(so.o.x, so.h + (this.plan ? 0 : 0.18), so.o.z - (this.plan ? 0.55 : 0)).project(this.cam());
        L.style.display = "block"; L.style.left = ((v.x + 1) / 2) * this.w + "px"; L.style.top = ((1 - v.y) / 2) * this.h + "px";
        L.textContent = this.small ? so.o.id : `${so.o.id}  x ${so.o.x.toFixed(2)}  z ${so.o.z.toFixed(2)}`;
      } else L.style.display = "none";
    });
  }

  dispose() {
    this.dead = true; cancelAnimationFrame(this.raf); this.ro.disconnect(); this.renderer.dispose();
    try { this.renderer.forceContextLoss(); } catch { /* context already gone */ }
    this.renderer.domElement.remove(); this.label.remove();
  }
}

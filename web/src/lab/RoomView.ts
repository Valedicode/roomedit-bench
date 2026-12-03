// three.js room renderer for the Lab (display only; all logic lives in the Python core).
// Metres, floor plane (x, z), yaw in degrees. Same convention as the Python core
// (docs/conventions.md): the room spans x in [0, width] and z in [0, depth] with north at z = 0,
// rotation.y = yaw in radians, and every model is built with its front at local +z, so yaw 0
// faces south (+z) and 90 faces east (+x).
import * as THREE from "three";

export type ObjectStatus = "target" | "unintended" | "violation";
export type Wall = "north" | "south" | "east" | "west";

export interface RoomGeom {
  width: number;
  depth: number;
  doors: { id: string; wall: Wall; offset: number; width: number }[];
}
export interface RoomObject {
  id: string;
  category: string;
  x: number;
  z: number;
  /** yaw in degrees */
  r: number;
  w: number;
  d: number;
  status: ObjectStatus | null;
  /** pose before this turn (x, z, yaw), drawn as a ghost */
  prev: [number, number, number] | null;
}
export interface RoomState {
  room: RoomGeom;
  objects: RoomObject[];
  selected: string | null;
  plan: boolean;
  /** doors the checker reports as blocked */
  blockedDoors?: string[];
}
export interface RoomViewOptions {
  small?: boolean;
  onPick?: (id: string | null) => void;
  onCam?: (az: number, el: number) => void;
}

const COL: Record<ObjectStatus, number> = { target: 0x2f6fed, unintended: 0xe8a33d, violation: 0xd64545 };
/** Footprint (w, d) the detailed models were drawn at; each is scaled to its box. */
const MODEL_SIZE: Record<string, [number, number]> = { chair: [0.48, 0.48], desk: [1.4, 0.7], shelf: [1.0, 0.32], lamp: [0.32, 0.32] };
/** Display heights in metres (the experiment itself is 2D). */
const HEIGHT: Record<string, number> = {
  chair: 0.95, desk: 1.25, shelf: 1.85, lamp: 1.75, armchair: 0.85, sofa: 0.85, bed: 0.95, wardrobe: 2.0,
  cabinet: 0.9, dresser: 0.9, sideboard: 0.85, nightstand: 0.55, side_table: 0.55, coffee_table: 0.42,
  dining_table: 0.75, round_table: 0.75, meeting_table: 0.75, console_table: 0.8, tv_stand: 0.5, bench: 0.45,
  stool: 0.6, beanbag: 0.5, plant: 1.1, toy_box: 0.5, shoe_rack: 0.5, coat_stand: 1.75, counter: 0.9, fridge: 1.8,
};
const heightOf = (c: string) => HEIGHT[c] ?? 0.8;
const WALL_H = 2.6, LOW_WALL = 0.12, WALL_T = 0.12, DOOR_H = 2.05;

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

const DETAIL: Record<string, (g: THREE.Group) => void> = {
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

const TABLES = new Set(["dining_table", "meeting_table", "coffee_table", "console_table", "side_table", "bench", "stool"]);
const WOOD = 0xcdb48c, FABRIC = 0xb5b2aa, WHITE = 0xece9e2, METAL = 0x8c8c88;

/** Simple stand-ins for the categories without a detailed model, built at their real size. */
function generic(g: THREE.Group, cat: string, w: number, d: number) {
  const p = parts(g), h = heightOf(cat), r = Math.min(w, d) / 2;
  if (TABLES.has(cat)) {
    const top = std(cat === "bench" || cat === "stool" ? FABRIC : 0xd8c29d, 0.7), leg = std(METAL, 0.6), lh = h - 0.04;
    p.box(w, 0.04, d, top, 0, h - 0.02, 0);
    [[-1, -1], [-1, 1], [1, -1], [1, 1]].forEach((s) => p.box(0.045, lh, 0.045, leg, s[0] * (w / 2 - 0.06), lh / 2, s[1] * (d / 2 - 0.06)));
  } else if (cat === "round_table") {
    p.cyl(r, r, 0.04, std(0xd8c29d, 0.7), 0, h - 0.02, 0); p.cyl(0.04, 0.04, h - 0.04, std(METAL, 0.6), 0, (h - 0.04) / 2, 0);
    p.cyl(r * 0.45, r * 0.5, 0.03, std(METAL, 0.6), 0, 0.015, 0);
  } else if (cat === "plant") {
    p.cyl(r * 0.6, r * 0.45, 0.35, std(0xb98a6a), 0, 0.175, 0); p.cyl(r * 0.5, r, h - 0.35, std(0x7a9e6e, 0.95), 0, 0.35 + (h - 0.35) / 2, 0);
  } else if (cat === "coat_stand") {
    p.cyl(r * 0.8, r * 0.9, 0.03, std(0x5f6165, 0.5), 0, 0.015, 0); p.cyl(0.02, 0.02, h, std(WOOD), 0, h / 2, 0);
  } else if (cat === "beanbag") {
    p.cyl(r * 0.7, r, h, std(0xa8b3a0, 0.95), 0, h / 2, 0);
  } else if (cat === "bed") {
    p.box(w, 0.3, d, std(WOOD), 0, 0.15, 0); p.box(w - 0.06, 0.2, d - 0.1, std(WHITE, 0.95), 0, 0.4, 0.03);
    p.box(w, h, 0.06, std(WOOD), 0, h / 2, -d / 2 + 0.03); p.box(w * 0.7, 0.1, 0.3, std(0xf4f2ed, 0.95), 0, 0.55, -d / 2 + 0.25);
  } else if (cat === "sofa" || cat === "armchair") {
    const fab = std(FABRIC, 0.95), arm = Math.min(0.18, w * 0.15);
    p.box(w, 0.42, d, fab, 0, 0.21, 0); p.box(w, h - 0.42, 0.2, fab, 0, 0.42 + (h - 0.42) / 2, -d / 2 + 0.1);
    [-1, 1].forEach((s) => p.box(arm, 0.22, d, fab, s * (w / 2 - arm / 2), 0.53, 0));
  } else {
    // cabinets, counters and the rest: a body with a door panel on the front (+z) face
    const fridge = cat === "fridge";
    p.box(w, h, d, std(fridge ? WHITE : WOOD, 0.8), 0, h / 2, 0);
    p.box(w * 0.9, h * 0.84, 0.012, std(fridge ? 0xdedbd3 : 0xbfa47c, 0.8), 0, h / 2, d / 2 + 0.006);
  }
}

/** The model for one object, at its real footprint. */
function model(o: RoomObject): THREE.Group {
  const m = new THREE.Group(), base = MODEL_SIZE[o.category];
  if (base) { DETAIL[o.category](m); m.scale.set(o.w / base[0], 1, o.d / base[1]); }
  else generic(m, o.category, o.w, o.d);
  return m;
}

/** Points along a wall at distance s from its start, and the unit vectors along it and into the room. */
function wallFrame(wall: Wall, W: number, D: number) {
  return {
    north: { at: (s: number) => [s, 0], u: [1, 0], n: [0, 1] },
    south: { at: (s: number) => [s, D], u: [1, 0], n: [0, -1] },
    west: { at: (s: number) => [0, s], u: [0, 1], n: [1, 0] },
    east: { at: (s: number) => [W, s], u: [0, 1], n: [-1, 0] },
  }[wall];
}

export class RoomView {
  private renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private persp = new THREE.PerspectiveCamera(30, 1, 0.1, 100);
  private ortho = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 100);
  private sun = new THREE.DirectionalLight(0xfff6e8, 2.0);
  private shellG: THREE.Group | null = null;
  private dyn = new THREE.Group();
  private label = document.createElement("div");
  private ray = new THREE.Raycaster();
  private ro: ResizeObserver;
  private small: boolean;
  private az: number;
  private elv: number;
  private plan = false;
  private key = "";
  private roomKey = "";
  private W = 5;
  private D = 4;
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
    const d = this.sun;
    d.castShadow = true; d.shadow.mapSize.set(2048, 2048); d.shadow.radius = 5; d.shadow.bias = -0.0006; d.shadow.normalBias = 0.02;
    this.scene.add(d, d.target, this.dyn);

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

  /** Floor and walls. North and west walls are full height, south and east are kept low so the camera sees in. */
  private shell(room: RoomGeom) {
    if (this.shellG) { this.scene.remove(this.shellG); this.shellG.traverse((m) => { if (m instanceof THREE.Mesh) m.geometry.dispose(); }); }
    const W = (this.W = room.width), D = (this.D = room.depth), tx = textures(), g = (this.shellG = new THREE.Group()); this.scene.add(g);
    const ft = tx.floor.clone(); ft.wrapS = ft.wrapT = THREE.RepeatWrapping; ft.repeat.set(W / 4.5, D / 4.5); ft.needsUpdate = true;
    const side = std(0xcbb892), top = new THREE.MeshStandardMaterial({ map: ft, roughness: 0.75 });
    const fl = new THREE.Mesh(new THREE.BoxGeometry(W, 0.14, D), [side, side, top, side, side, side]); fl.position.set(W / 2, -0.07, D / 2); fl.receiveShadow = true; g.add(fl);
    const wall = std(0xf4f2ed, 0.95), cut = std(0xb9b6ae, 0.9), wm = [wall, wall, cut, wall, wall, wall];
    const wb = (x0: number, x1: number, y0: number, y1: number, z0: number, z1: number) => {
      if (x1 - x0 < 1e-3 || z1 - z0 < 1e-3) return;
      const m = new THREE.Mesh(new THREE.BoxGeometry(x1 - x0, y1 - y0, z1 - z0), wm); m.position.set((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2); m.castShadow = m.receiveShadow = true; g.add(m);
    };
    const T = WALL_T;
    const walls: [Wall, number, number, boolean][] = [["north", -T, W + T, true], ["west", 0, D, true], ["south", -T, W + T, false], ["east", 0, D, false]];
    for (const [name, a0, a1, tall] of walls) {
      const gaps = room.doors.filter((d) => d.wall === name).map((d) => [d.offset - d.width / 2, d.offset + d.width / 2]).sort((p, q) => p[0] - q[0]);
      const H = tall ? WALL_H : LOW_WALL;
      const seg = (s0: number, s1: number, y0: number, y1: number) => {
        if (name === "north") wb(s0, s1, y0, y1, -T, 0);
        else if (name === "south") wb(s0, s1, y0, y1, D, D + T);
        else if (name === "west") wb(-T, 0, y0, y1, s0, s1);
        else wb(W, W + T, y0, y1, s0, s1);
      };
      let s = a0;
      for (const [g0, g1] of gaps) { seg(s, Math.max(s, g0), -0.14, H); if (tall) seg(g0, g1, DOOR_H, H); s = Math.max(s, g1); }
      seg(s, a1, -0.14, H);
    }
    const aoM = decalMat({ map: tx.ao });
    g.add(flat(new THREE.PlaneGeometry(W, 0.45), aoM, W / 2, 0.0015, 0.225, 1));
    const l = flat(new THREE.PlaneGeometry(D, 0.45), aoM, 0.225, 0.0016, D / 2, 1); l.rotation.z = Math.PI / 2; g.add(l);
    const sc = this.sun.shadow.camera, ext = Math.max(W, D) * 0.8 + 1;
    this.sun.position.set(W / 2 - 2.4, 8, D / 2 + 4.6); this.sun.target.position.set(W / 2, 0, D / 2);
    sc.left = -ext; sc.right = ext; sc.top = ext; sc.bottom = -ext; sc.near = 1; sc.far = 24; sc.updateProjectionMatrix();
  }

  set(s: RoomState) {
    const key = JSON.stringify(s); if (key === this.key) return; this.key = key;
    const rk = JSON.stringify(s.room);
    if (rk !== this.roomKey) { this.roomKey = rk; this.shell(s.room); this.place(); }
    if (s.plan !== this.plan) { this.plan = !!s.plan; this.resize(); }
    const tx = textures(), D = this.dyn, sm = this.small;
    while (D.children.length) D.remove(D.children[0]);
    // doors: swing arc and open leaf, red when the checker reports the door blocked
    for (const door of s.room.doors) {
      const f = wallFrame(door.wall, this.W, this.D), [hx, hz] = f.at(door.offset - door.width / 2), w = door.width;
      const blocked = s.blockedDoors?.includes(door.id), mat = new THREE.LineBasicMaterial({ color: blocked ? 0xd64545 : 0x6b6b66 });
      const pt = (a: number, k = 1) => new THREE.Vector3(hx + k * w * (Math.cos(a) * f.u[0] + Math.sin(a) * f.n[0]), 0.004, hz + k * w * (Math.cos(a) * f.u[1] + Math.sin(a) * f.n[1]));
      const arc = Array.from({ length: 25 }, (_, i) => pt((i / 24) * (Math.PI / 2)));
      D.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints(arc), mat));
      D.add(new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(hx, 0.004, hz), pt(Math.PI / 2)]), mat));
      if (blocked) { // shade the swing area: a fan from the hinge over the arc
        const pos: number[] = [];
        for (let i = 0; i < arc.length - 1; i++) pos.push(hx, 0.0045, hz, arc[i].x, 0.0045, arc[i].z, arc[i + 1].x, 0.0045, arc[i + 1].z);
        const geo = new THREE.BufferGeometry(); geo.setAttribute("position", new THREE.Float32BufferAttribute(pos, 3));
        const zone = new THREE.Mesh(geo, decalMat({ color: 0xd64545, opacity: 0.14, side: THREE.DoubleSide })); zone.renderOrder = 4;
        D.add(zone);
      }
    }
    this.selObj = null;
    s.objects.forEach((o) => {
      const rot = (o.r * Math.PI) / 180, col = o.status ? COL[o.status] : null, sel = o.id === s.selected;
      const g = new THREE.Group(); g.position.set(o.x, 0, o.z); g.rotation.y = rot; g.userData.id = o.id;
      const m = model(o); g.add(m);
      if (col !== null || sel) outline(m, col ?? 0x1c1c1a, (sel ? 0.034 : 0.02) * (sm ? 1.5 : 1));
      g.add(flat(new THREE.PlaneGeometry(o.w * 1.35, o.d * 1.45), decalMat({ map: tx.blob, opacity: 0.8 }), 0, 0.0022, 0, 2));
      // front marker: a small triangle on the floor in front of the object (local +z)
      g.add(flat(new THREE.CircleGeometry(sm ? 0.12 : 0.09, 3, -Math.PI / 2), decalMat({ color: col ?? 0x6b6b66, opacity: 0.75 }), 0, 0.0065, o.d / 2 + 0.12, 31));
      D.add(g);
      const rad = Math.hypot(o.w, o.d) / 2 + 0.1;
      if (col !== null) {
        const rw = sm ? 0.075 : 0.05;
        D.add(flat(new THREE.RingGeometry(rad, rad + rw, 48), decalMat({ color: col }), o.x, 0.0072, o.z, 33));
        let fill: THREE.Material;
        if (o.status === "violation") { const t = tx.hatch.clone(); t.needsUpdate = true; t.repeat.set(rad * 5, rad * 5); fill = decalMat({ map: t }); }
        else fill = decalMat({ color: col, opacity: 0.13 });
        D.add(flat(new THREE.CircleGeometry(rad, 48), fill, o.x, 0.007, o.z, 32));
      }
      if (o.prev) {
        const gh = model(o); gh.position.set(o.prev[0], 0, o.prev[1]); gh.rotation.y = (o.prev[2] * Math.PI) / 180;
        const gm = new THREE.MeshBasicMaterial({ color: col ?? 0x8a8a84, transparent: true, opacity: 0.17, depthWrite: false });
        gh.traverse((x) => { if (x instanceof THREE.Mesh) { x.material = gm; x.castShadow = x.receiveShadow = false; x.renderOrder = 40; } });
        D.add(gh);
        const cc = col ?? 0x6b6b66, gr = decalMat({ color: cc, opacity: 0.8 });
        for (let i = 0; i < 40; i++) { const a = (i / 40) * Math.PI * 2; if (i % 2) D.add(flat(new THREE.RingGeometry(rad - 0.012, rad + 0.012, 5, 1, a, Math.PI / 40), gr, o.prev[0], 0.0068, o.prev[1], 33)); }
        const dx = o.x - o.prev[0], dz = o.z - o.prev[1], len = Math.hypot(dx, dz), dm = new THREE.MeshBasicMaterial({ color: cc }), k = Math.floor((len - 2 * rad) / 0.14);
        for (let i = 0; i <= k; i++) { const t = (rad + i * 0.14) / len; D.add(flat(new THREE.CircleGeometry(sm ? 0.036 : 0.026, 10), dm, o.prev[0] + dx * t, 0.0075, o.prev[1] + dz * t, 34)); }
      }
      if (sel) this.selObj = { o, h: heightOf(o.category) };
    });
    this.render();
  }

  setCam(az: number, elv: number) { this.az = az; this.elv = elv; this.place(); this.render(); }
  resetCamera() { this.setCam(this.az0, this.el0); this.opts.onCam?.(this.az, this.elv); }
  /** PNG data URL of the current frame (the renderer keeps its drawing buffer). */
  screenshot() { this.renderer.render(this.scene, this.cam()); return this.renderer.domElement.toDataURL("image/png"); }

  private place() {
    const W = this.W, D = this.D, diag = Math.hypot(W, D), a = this.aspect || 1, k = 2 * Math.tan((15 * Math.PI) / 180);
    const dist = Math.max((diag * 1.16) / (k * a), diag / k), t = new THREE.Vector3(W / 2 - 0.05, 0.55, D / 2 - 0.25), p = this.persp;
    p.aspect = a;
    p.position.set(t.x + dist * Math.cos(this.elv) * Math.sin(this.az), t.y + dist * Math.sin(this.elv), t.z + dist * Math.cos(this.elv) * Math.cos(this.az));
    p.lookAt(t); p.updateProjectionMatrix();
    const o = this.ortho, hh = Math.max(D / 2 + 0.45, (W / 2 + 0.45) / a);
    o.left = -hh * a; o.right = hh * a; o.top = hh; o.bottom = -hh; o.up.set(0, 0, -1); o.position.set(W / 2, 20, D / 2); o.lookAt(W / 2, 0, D / 2); o.updateProjectionMatrix();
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
        const v = new THREE.Vector3(so.o.x, so.h + (this.plan ? 0 : 0.18), so.o.z - (this.plan ? so.o.d / 2 + 0.3 : 0)).project(this.cam());
        L.style.display = "block"; L.style.left = ((v.x + 1) / 2) * this.w + "px"; L.style.top = ((1 - v.y) / 2) * this.h + "px";
        L.textContent = this.small ? so.o.id : `${so.o.id}  x ${so.o.x.toFixed(2)}  z ${so.o.z.toFixed(2)}  ${Math.round(so.o.r)}°`;
      } else L.style.display = "none";
    });
  }

  dispose() {
    this.dead = true; cancelAnimationFrame(this.raf); this.ro.disconnect(); this.renderer.dispose();
    try { this.renderer.forceContextLoss(); } catch { /* context already gone */ }
    this.renderer.domElement.remove(); this.label.remove();
  }
}

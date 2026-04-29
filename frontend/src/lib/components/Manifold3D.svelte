<script>
  import * as THREE from "three";
  import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
  import { theme } from "../theme.js";

  let { points } = $props();

  let canvas;
  let hover = $state(null);                 // { tokens: string[], center: number }
  let tooltipPos = $state({ x: 0, y: 0 });

  // Custom shader avoids `gl_PointSize` (Apple/ANGLE clamps it hard) — render
  // camera-facing quads instead and size them in screen space ourselves.
  const VERT = `
    attribute vec3 aPosition;
    attribute float aSigned;
    varying float vSigned;
    varying vec2 vUv;
    uniform float uPixelSize;
    uniform vec2 uResolution;
    void main() {
      vSigned = aSigned;
      vUv = position.xy;
      vec4 mv = modelViewMatrix * vec4(aPosition, 1.0);
      vec4 clip = projectionMatrix * mv;
      clip.xy += position.xy * (uPixelSize / uResolution) * 2.0 * clip.w;
      gl_Position = clip;
    }
  `;
  // Hard-discard outside the disc → opaque interior writes depth correctly.
  // Diverging ramp: positive h ramps neutral → primary, negative ramps neutral
  // → error. Magnitude maps to saturation; sign to hue. Cancellation tokens
  // sit at the neutral midpoint, honestly reading as "no firing".
  const FRAG = `
    varying float vSigned;
    varying vec2 vUv;
    uniform vec3 uNeutral;
    uniform vec3 uPos;
    uniform vec3 uNeg;
    void main() {
      if (length(vUv) > 0.48) discard;
      float t = abs(vSigned);
      vec3 c = vSigned > 0.0 ? mix(uNeutral, uPos, t) : mix(uNeutral, uNeg, t);
      gl_FragColor = vec4(c, 1.0);
    }
  `;

  let scene, camera, renderer, controls, mesh, posAttr, sigAttr, originMesh;
  let trans = null;
  let rafId = 0;
  let resizeObs;
  const DURATION = 500;

  function init() {
    scene = new THREE.Scene();
    camera = new THREE.PerspectiveCamera(45, 1, 0.01, 100);
    camera.position.set(2.5, 2.0, 2.5);

    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    renderer.setPixelRatio(devicePixelRatio);
    renderer.setClearColor(0x000000, 0);

    const base = new THREE.PlaneGeometry(1, 1);
    const geom = new THREE.InstancedBufferGeometry();
    geom.index = base.index;
    geom.setAttribute("position", base.attributes.position);
    geom.setAttribute("uv", base.attributes.uv);

    const t = theme();
    const material = new THREE.ShaderMaterial({
      vertexShader: VERT,
      fragmentShader: FRAG,
      uniforms: {
        uPixelSize: { value: 5 },
        uResolution: { value: new THREE.Vector2(1, 1) },
        uNeutral: { value: new THREE.Color(t.base300) },
        uPos:     { value: new THREE.Color(t.primary) },
        uNeg:     { value: new THREE.Color(t.error) },
      },
      transparent: false,
      depthWrite: true,
    });

    mesh = new THREE.Mesh(geom, material);
    mesh.frustumCulled = false;
    scene.add(mesh);

    originMesh = new THREE.Mesh(
      new THREE.SphereGeometry(0.018, 16, 16),
      new THREE.MeshBasicMaterial({ color: new THREE.Color(t.baseContent) }),
    );
    scene.add(originMesh);

    controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.08;
    controls.rotateSpeed = 0.6;

    canvas.addEventListener("pointermove", onPointerMove);
    canvas.addEventListener("pointerleave", onPointerLeave);

    resizeObs = new ResizeObserver(resize);
    resizeObs.observe(canvas);
    resize();
    rafId = requestAnimationFrame(tick);
  }

  const onPointerLeave = () => (hover = null);

  function dispose() {
    cancelAnimationFrame(rafId);
    resizeObs?.disconnect();
    canvas?.removeEventListener("pointermove", onPointerMove);
    canvas?.removeEventListener("pointerleave", onPointerLeave);
    controls?.dispose();
    mesh?.geometry.dispose();
    mesh?.material.dispose();
    originMesh?.geometry.dispose();
    originMesh?.material.dispose();
    renderer?.dispose();
  }

  function resize() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    mesh.material.uniforms.uResolution.value.set(w, h);
  }

  const ease = (t) => (t < 0.5 ? 2 * t * t : 1 - Math.pow(-2 * t + 2, 2) / 2);

  function tick() {
    if (trans) {
      const t = Math.min(1, (performance.now() - trans.t0) / DURATION);
      const e = ease(t);
      const pos = posAttr.array, sig = sigAttr.array;
      const sp = trans.srcPos, tp = trans.tgtPos, ss = trans.srcSig, ts = trans.tgtSig;
      for (let i = 0, m = tp.length; i < m; i++) pos[i] = sp[i] + (tp[i] - sp[i]) * e;
      for (let i = 0, m = ts.length; i < m; i++) sig[i] = ss[i] + (ts[i] - ss[i]) * e;
      posAttr.needsUpdate = true;
      sigAttr.needsUpdate = true;
      if (t >= 1) trans = null;
    }
    pickFromPending();
    controls.update();
    renderer.render(scene, camera);
    rafId = requestAnimationFrame(tick);
  }

  function applyPoints(p) {
    // Coords arrive already centred + unit-ball scaled. `signed` is in [-1, 1]
    // — sign decides ramp (positive → primary, negative → error), magnitude
    // saturation. Cancellation tokens sit at the neutral midpoint.
    if (!posAttr) {
      posAttr = new THREE.InstancedBufferAttribute(new Float32Array(p.xyz), 3);
      sigAttr = new THREE.InstancedBufferAttribute(new Float32Array(p.signed), 1);
      mesh.geometry.setAttribute("aPosition", posAttr);
      mesh.geometry.setAttribute("aSigned", sigAttr);
    } else {
      trans = {
        srcPos: posAttr.array.slice(),
        srcSig: sigAttr.array.slice(),
        tgtPos: new Float32Array(p.xyz),
        tgtSig: new Float32Array(p.signed),
        t0: performance.now(),
      };
    }
    mesh.geometry.instanceCount = p.n;
    originMesh.position.set(p.origin[0], p.origin[1], p.origin[2]);
  }

  const _vp = new THREE.Matrix4();
  const _v = new THREE.Vector3();
  let pending = null;                       // pointer event awaiting next rAF tick

  function onPointerMove(e) {
    pending = e;
  }

  // Hit radius is decoupled from visual dot size: a fixed ~14 px makes hover
  // feel forgiving even when dots are small, with a 1.4× hysteresis once
  // already locked on so the tooltip doesn't flicker at the boundary.
  const HIT_PX = 14;

  function pickFromPending() {
    if (!pending || !posAttr) return;
    const e = pending;
    pending = null;
    const rect = canvas.getBoundingClientRect();
    const ndcX = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    const ndcY = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    _vp.multiplyMatrices(camera.projectionMatrix, camera.matrixWorldInverse);

    const baseTol = (HIT_PX / Math.min(rect.width, rect.height)) * 2;
    const tol = hover ? baseTol * 1.4 : baseTol;
    const tol2 = tol * tol;
    const pos = posAttr.array;
    const n = mesh.geometry.instanceCount;

    let bestI = -1, bestDist2 = Infinity;
    for (let i = 0; i < n; i++) {
      _v.set(pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]).applyMatrix4(_vp);
      if (_v.z < -1 || _v.z > 1) continue;
      const dx = _v.x - ndcX, dy = _v.y - ndcY;
      const d2 = dx * dx + dy * dy;
      if (d2 < bestDist2) { bestDist2 = d2; bestI = i; }
    }
    if (bestDist2 < tol2) {
      const stride = points.contextStride;
      const start = bestI * stride;
      const tokens = new Array(stride);
      for (let i = 0; i < stride; i++) tokens[i] = points.vocab[points.contextCodes[start + i]];
      hover = { tokens, center: stride >> 1, sign: Math.sign(points.signed[bestI]) };
      // Anchor tooltip to the pointer with a small offset, clamped to viewport.
      const W = window.innerWidth, H = window.innerHeight;
      tooltipPos = {
        x: Math.min(e.clientX + 14, W - 460),
        y: Math.min(e.clientY + 14, H - 56),
      };
    } else {
      hover = null;
    }
  }

  $effect(() => {
    if (!canvas) return;
    init();
    return dispose;
  });

  $effect(() => {
    if (scene && points) applyPoints(points);
  });
</script>

<div class="relative w-full h-full">
  <canvas bind:this={canvas} class="block w-full h-full"></canvas>
  {#if hover}
    <div
      class="fixed z-50 pointer-events-none bg-base-100/95 backdrop-blur-sm border border-base-300 text-sm font-mono px-3 py-2 rounded-lg shadow-lg max-w-xl truncate"
      style="left: {tooltipPos.x}px; top: {tooltipPos.y}px;">
      {#each hover.tokens as t, i}<span
          class={i === hover.center
            ? hover.sign >= 0
              ? "bg-primary/15 text-primary font-semibold rounded-sm px-0.5"
              : "bg-error/15 text-error font-semibold rounded-sm px-0.5"
            : "text-base-content/40"}>{t}</span>{/each}
    </div>
  {/if}
</div>

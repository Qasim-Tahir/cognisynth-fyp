// The three.js objects of the graph: a sphere + halo + label sprite per entity, and a label
// sprite per relation. They are created once and restyled in place (opacity, scale,
// visibility); every creator has a matching dispose, because geometries, materials and
// canvas textures live on the GPU and are not freed by garbage collection.
//
// No window access at import time: canvases come from `makeCanvas`, which tests replace.

import * as THREE from "three";

import { SCENE_COLORS, typeColor, type GraphNode } from "./graph-model";
import { nodeRadius } from "./graph-view";

export interface NodeHandles {
  group: THREE.Group;
  sphere: THREE.Mesh;
  material: THREE.MeshLambertMaterial;
  halo: THREE.Mesh;
  label: THREE.Sprite;
  labelMaterial: THREE.SpriteMaterial;
}

export interface NodeStyle {
  focusIds: Set<string>;
  selectedId: string | null;
  hoverId: string | null;
  important: Set<string>;
}

type CanvasFactory = () => HTMLCanvasElement;
let makeCanvas: CanvasFactory = () => document.createElement("canvas");

/** Tests have no DOM: they hand in a stub canvas. */
export function setCanvasFactory(factory: CanvasFactory): void {
  makeCanvas = factory;
}

const LABEL_FONT = "600 28px sans-serif";
const LABEL_HEIGHT_PX = 44;

/** A rounded label drawn on a canvas and shown as a camera-facing sprite `height` units tall. */
export function textSprite(text: string, color: string, background: string, height: number) {
  const canvas = makeCanvas();
  const ctx = canvas.getContext("2d")!;
  ctx.font = LABEL_FONT;
  const width = Math.ceil(ctx.measureText(text).width) + 24;
  canvas.width = width; // resizing the canvas resets its context state
  canvas.height = LABEL_HEIGHT_PX;
  ctx.font = LABEL_FONT;
  ctx.fillStyle = background;
  ctx.beginPath();
  ctx.roundRect(0, 0, width, LABEL_HEIGHT_PX, 10);
  ctx.fill();
  ctx.fillStyle = color;
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(text, width / 2, 23);

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  const material = new THREE.SpriteMaterial({ map: texture, transparent: true, depthWrite: false });
  const sprite = new THREE.Sprite(material);
  sprite.scale.set((height * width) / LABEL_HEIGHT_PX, height, 1);
  return { sprite, material };
}

export function styleNode(id: string, h: NodeHandles, s: NodeStyle): void {
  const focused = s.focusIds.size > 0;
  const inFocus = !focused || s.focusIds.has(id);
  const isSelected = id === s.selectedId;
  const isHovered = id === s.hoverId;
  // Dimmed, not hidden: the rest of the graph stays readable as context.
  h.material.opacity = inFocus ? 1 : 0.35;
  h.labelMaterial.opacity = inFocus ? 1 : 0.45;
  h.sphere.scale.setScalar(isSelected ? 1.35 : isHovered ? 1.2 : 1);
  h.halo.visible = isSelected;
  h.label.visible = isSelected || isHovered || (focused ? s.focusIds.has(id) : s.important.has(id));
}

/** The objects for one entity. `neighbourCount` comes from the full graph, so the size never depends on what is shown. */
export function createNodeObject(node: GraphNode, neighbourCount: number, style: NodeStyle): NodeHandles {
  const radius = nodeRadius(neighbourCount);
  const color = typeColor(node.type);
  const group = new THREE.Group();

  const material = new THREE.MeshLambertMaterial({ color, transparent: true, emissive: color, emissiveIntensity: 0.35 });
  const sphere = new THREE.Mesh(new THREE.SphereGeometry(radius, 20, 14), material);
  group.add(sphere);

  const halo = new THREE.Mesh(
    new THREE.SphereGeometry(radius * 1.7, 20, 14),
    new THREE.MeshBasicMaterial({ color: SCENE_COLORS.halo, transparent: true, opacity: 0.18, depthWrite: false }),
  );
  halo.visible = false;
  halo.raycast = () => {}; // the raycaster ignores `visible`; keep clicks on the node itself
  group.add(halo);

  const text = node.id.length > 32 ? node.id.slice(0, 30) + "…" : node.id;
  const { sprite: label, material: labelMaterial } = textSprite(text, color, SCENE_COLORS.nodeLabelBackground, 10);
  label.position.y = radius + 8;
  label.visible = false;
  // A visible label selects its node; a hidden one must not catch clicks (the raycaster
  // ignores `visible`, and labels are much wider than nodes).
  label.raycast = function (raycaster, hits) {
    if (this.visible) THREE.Sprite.prototype.raycast.call(this, raycaster, hits);
  };
  group.add(label);

  const handles = { group, sphere, material, halo, label, labelMaterial };
  styleNode(node.id, handles, style);
  return handles;
}

/** A relation's label, shown on the middle of the link while it touches the active entity. */
export function createLinkLabel(text: string, visible: boolean): THREE.Sprite {
  const { sprite } = textSprite(text, SCENE_COLORS.linkLabelText, SCENE_COLORS.linkLabelBackground, 7);
  sprite.visible = visible;
  sprite.raycast = () => {}; // labels sit over nodes; clicks must reach the node below
  return sprite;
}

function disposeMaterial(material: THREE.Material & { map?: THREE.Texture | null }): void {
  material.map?.dispose();
  material.dispose();
}

/** Frees a sprite's canvas texture and material. Safe to call twice (three.js allows re-disposal). */
export function disposeSprite(sprite: THREE.Sprite): void {
  disposeMaterial(sprite.material);
}

/**
 * Releases the WebGL context of the force-graph renderer. three-render-objects (the version
 * pinned here) has no destructor, and browsers warn "Too many active WebGL contexts" after
 * a few visits to the page. Guarded: a renderer that is already gone is not an error.
 */
export function disposeRenderer(ref: { current: Pick<THREE.WebGLRenderer, "dispose" | "forceContextLoss"> | null }): void {
  const renderer = ref.current;
  ref.current = null;
  if (!renderer) return;
  try {
    renderer.dispose();
    renderer.forceContextLoss();
  } catch {
    // already lost
  }
}

/** Frees the GPU resources of one entity. three-forcegraph disposes removed objects too; doing it again is harmless. */
export function disposeNode(h: NodeHandles): void {
  h.sphere.geometry.dispose();
  disposeMaterial(h.material);
  h.halo.geometry.dispose();
  disposeMaterial(h.halo.material as THREE.Material);
  disposeSprite(h.label);
}

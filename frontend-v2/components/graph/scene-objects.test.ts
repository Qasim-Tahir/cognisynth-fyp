// The disposal that fixes the "Unlinked" leak, checked against real three.js objects: every
// geometry, material and canvas texture an entity or relation label creates must be freed.

import * as THREE from "three";
import { beforeAll, describe, expect, it } from "vitest";

import { createLinkLabel, createNodeObject, disposeNode, disposeRenderer, disposeSprite, setCanvasFactory, styleNode, type NodeStyle } from "./scene-objects";

function stubCanvas(): HTMLCanvasElement {
  const ctx = new Proxy(
    { measureText: (t: string) => ({ width: t.length * 10 }) } as Record<string, unknown>,
    { get: (target, key: string) => target[key] ?? (() => {}), set: () => true },
  );
  return { width: 0, height: 0, getContext: () => ctx } as unknown as HTMLCanvasElement;
}

/** Counts 'dispose' events on everything an object tree owns. */
function trackDisposal(root: THREE.Object3D) {
  const disposed = new Set<object>();
  const owned = new Set<THREE.EventDispatcher<{ dispose: object }>>();
  root.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    // All sprites share one geometry, which is three.js's to keep.
    if (mesh.geometry && !(obj as THREE.Sprite).isSprite) owned.add(mesh.geometry);
    const materials = (Array.isArray(mesh.material) ? mesh.material : [mesh.material]).filter(Boolean) as (THREE.Material & { map?: THREE.Texture })[];
    for (const m of materials) {
      owned.add(m);
      if (m.map) owned.add(m.map);
    }
  });
  for (const o of owned) o.addEventListener("dispose", () => disposed.add(o));
  return { owned: owned.size, disposed };
}

const style = (over: Partial<NodeStyle> = {}): NodeStyle => ({
  focusIds: new Set(),
  selectedId: null,
  hoverId: null,
  important: new Set(),
  ...over,
});

beforeAll(() => setCanvasFactory(stubCanvas));

describe("entity objects", () => {
  it("dispose frees both spheres, their materials and the label texture", () => {
    const h = createNodeObject({ id: "Transformer", type: "MODEL" }, 4, style());
    const { owned, disposed } = trackDisposal(h.group);
    expect(owned).toBe(6); // 2 geometries, 2 materials, label material, label texture
    disposeNode(h);
    expect(disposed.size).toBe(owned);
  });

  it("can be disposed twice, as when three-forcegraph has already removed it", () => {
    const h = createNodeObject({ id: "a", type: "TASK" }, 0, style());
    disposeNode(h);
    expect(() => disposeNode(h)).not.toThrow();
  });

  it("is restyled in place: no new objects for hover, selection or focus", () => {
    const h = createNodeObject({ id: "a", type: "MODEL" }, 1, style());
    const children = [...h.group.children];
    styleNode("a", h, style({ selectedId: "a" }));
    expect(h.halo.visible).toBe(true);
    expect(h.sphere.scale.x).toBeCloseTo(1.35);
    styleNode("a", h, style({ focusIds: new Set(["b"]) }));
    expect(h.material.opacity).toBe(0.35);
    expect(h.label.visible).toBe(false);
    styleNode("a", h, style({ hoverId: "a" }));
    expect(h.label.visible).toBe(true);
    expect(h.group.children).toEqual(children);
  });

  it("shows labels for the best-connected entities until something is focused", () => {
    const h = createNodeObject({ id: "hub", type: "MODEL" }, 9, style({ important: new Set(["hub"]) }));
    expect(h.label.visible).toBe(true);
    styleNode("hub", h, style({ important: new Set(["hub"]), focusIds: new Set(["other"]) }));
    expect(h.label.visible).toBe(false);
  });

  it("sizes the sphere from the neighbour count it is given", () => {
    const small = createNodeObject({ id: "a", type: "MODEL" }, 0, style());
    const big = createNodeObject({ id: "b", type: "MODEL" }, 9, style());
    const radius = (h: typeof small) => (h.sphere.geometry as THREE.SphereGeometry).parameters.radius;
    expect(radius(big)).toBeGreaterThan(radius(small));
  });
});

describe("relation labels", () => {
  it("dispose frees the canvas texture and the material", () => {
    const sprite = createLinkLabel("scored on ×22", false);
    const { owned, disposed } = trackDisposal(sprite);
    disposeSprite(sprite);
    expect(owned).toBe(2);
    expect(disposed.size).toBe(owned);
  });

  it("ignore clicks, so the node below is hit", () => {
    const sprite = createLinkLabel("uses", true);
    const hits: unknown[] = [];
    sprite.raycast({} as THREE.Raycaster, hits as THREE.Intersection[]);
    expect(hits).toHaveLength(0);
  });
});

describe("disposeRenderer", () => {
  it("disposes the renderer, forces the context loss and forgets it", () => {
    const calls: string[] = [];
    const ref = { current: { dispose: () => calls.push("dispose"), forceContextLoss: () => calls.push("loss") } };
    disposeRenderer(ref);
    expect(calls).toEqual(["dispose", "loss"]);
    expect(ref.current).toBeNull();
    disposeRenderer(ref); // nothing left to do
    expect(calls).toHaveLength(2);
  });

  it("survives a renderer that throws", () => {
    const ref = {
      current: {
        dispose: () => {
          throw new Error("gone");
        },
        forceContextLoss: () => {},
      },
    };
    expect(() => disposeRenderer(ref)).not.toThrow();
    expect(ref.current).toBeNull();
  });
});

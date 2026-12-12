import { createRequire } from "node:module";

import type { ForceGraphMethods } from "react-force-graph-3d";
import { afterAll, beforeAll, describe, expect, it, vi } from "vitest";

import { configureForces, gravity } from "./graph-forces";
import type { GraphLink, GraphNode } from "./graph-model";

type Graph = ForceGraphMethods<GraphNode, GraphLink> & {
  graphData: (data: { nodes: GraphNode[]; links: GraphLink[] }) => Graph;
  warmupTicks: (ticks: number) => Graph;
  tickFrame: () => void;
};

// The real engine under react-force-graph-3d (it runs without a DOM or WebGL). It is a
// dependency of a dependency, so resolve it from the package that uses it.
async function createGraph(): Promise<Graph> {
  const here = createRequire(import.meta.url);
  const path = createRequire(here.resolve("3d-force-graph")).resolve("three-forcegraph");
  const { default: ThreeForceGraph } = (await import(/* @vite-ignore */ path)) as { default: new () => Graph };
  return new ThreeForceGraph();
}

const libraryTimer = () => new Promise((resolve) => setTimeout(resolve, 20));

const sample = () => ({
  nodes: [{ id: "a" }, { id: "b" }, { id: "c" }] as GraphNode[],
  links: [{ source: "a", target: "b" }] as GraphLink[],
});

describe("configureForces", () => {
  // The library looks for a global THREE on `window` when it loads.
  beforeAll(() => vi.stubGlobal("window", {}));
  afterAll(() => vi.unstubAllGlobals());

  it("survives an animation frame that arrives before the library has built its layout", async () => {
    const graph = await createGraph();
    const data = sample();
    // The order in the browser: the data prop, then the ref callback, in the same task.
    graph.warmupTicks(5).graphData(data);
    configureForces(graph);

    expect(() => graph.tickFrame()).not.toThrow();
    await libraryTimer();
    expect(() => graph.tickFrame()).not.toThrow();
    for (const node of data.nodes) expect(Number.isFinite(node.x)).toBe(true);
  });

  it("leaves the graph's forces set once the layout is built", async () => {
    const graph = await createGraph();
    graph.graphData(sample());
    configureForces(graph);
    await libraryTimer();

    const charge = graph.d3Force("charge") as unknown as { distanceMax: () => number };
    expect(charge.distanceMax()).toBe(250);
    expect(graph.d3Force("gravity")).toBeTypeOf("function");
  });
});

describe("gravity", () => {
  it("pushes every node towards the origin", () => {
    const node = { id: "a", x: 10, y: -20, z: 0 } as GraphNode & { vx?: number; vy?: number; vz?: number };
    const force = gravity(0.1);
    force.initialize([node]);
    force(0.5);
    expect(node.vx).toBeCloseTo(-0.5);
    expect(node.vy).toBeCloseTo(1);
    expect(node.vz).toBeCloseTo(0);
  });
});

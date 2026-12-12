// The forces of the 3-D graph, applied from the force graph's ref callback.

import type { ForceGraphMethods } from "react-force-graph-3d";

import type { GraphLink, GraphNode } from "./graph-model";

type Moving = GraphNode & { vx?: number; vy?: number; vz?: number };

// Pulls every node towards the origin, so the separate components of the graph stay close
// together instead of drifting apart (which makes "fit all" zoom far out).
export function gravity(strength: number) {
  let nodes: Moving[] = [];
  const force = (alpha: number) => {
    for (const n of nodes) {
      n.vx = (n.vx ?? 0) - (n.x ?? 0) * strength * alpha;
      n.vy = (n.vy ?? 0) - (n.y ?? 0) * strength * alpha;
      n.vz = (n.vz ?? 0) - (n.z ?? 0) * strength * alpha;
    }
  };
  force.initialize = (all: Moving[]) => {
    nodes = all;
  };
  return force;
}

/**
 * Only sets the forces; never call `d3ReheatSimulation()` here. The ref callback runs before the
 * library has built its layout (that happens in a 1 ms timer), and reheating switches the engine
 * on at once. If an animation frame beats the timer (likely under `next dev`), the tick reads the
 * missing layout, throws, and the library's animation loop stops: the graph stays blank. Reheating
 * is not needed either: building the layout starts the simulation hot, with these forces.
 */
export function configureForces(fg: Pick<ForceGraphMethods<GraphNode, GraphLink>, "d3Force">): void {
  fg.d3Force("charge")?.strength(-150).distanceMax(250);
  fg.d3Force("link")?.distance(50);
  fg.d3Force("gravity", gravity(0.06));
}

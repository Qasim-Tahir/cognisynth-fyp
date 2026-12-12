"use client";

// The 3-D force graph. Ported from frontend/components/cognisynth/cognisynth-graph.tsx with
// these differences:
//  - node meshes are built from the FULL graph's neighbour map, so showing or hiding the
//    unlinked entities does not rebuild them (the old view rebuilt every mesh and label
//    texture on each toggle);
//  - every mesh, material and canvas texture is disposed: for entities that leave the view,
//    for relation labels whose link is gone, and for everything on unmount.
// react-force-graph-3d touches `window`, so it is loaded with ssr: false.

import {
  useCallback,
  useEffect,
  useImperativeHandle,
  useMemo,
  useRef,
  useState,
  type ComponentType,
  type Ref,
} from "react";
import dynamic from "next/dynamic";
import * as THREE from "three";
import type { ForceGraphMethods, ForceGraphProps } from "react-force-graph-3d";

import { LoadingState } from "@/components/ui/states";

import { configureForces } from "./graph-forces";
import { SCENE_COLORS, linkEnds, relLabel, type GraphData, type GraphLink, type GraphNode } from "./graph-model";
import {
  createLinkLabel,
  createNodeObject,
  disposeNode,
  disposeRenderer,
  disposeSprite,
  styleNode,
  type NodeHandles,
  type NodeStyle,
} from "./scene-objects";
import { curvatureMap, importantIds, linkedCount, nodeRadius, pruneMissing } from "./graph-view";

type FG = ForceGraphMethods<GraphNode, GraphLink>;

const ForceGraph3D = dynamic(() => import("react-force-graph-3d"), {
  ssr: false,
  loading: () => <LoadingState label="Loading the 3-D graph engine…" />,
  // dynamic() drops the component's generics; restore them for this graph's node and link types.
}) as unknown as ComponentType<ForceGraphProps<GraphNode, GraphLink> & { ref?: Ref<FG> }>;

export interface GraphControls {
  zoomIn: () => void;
  zoomOut: () => void;
  fitAll: () => void;
  focusSelection: () => void;
}

interface KnowledgeGraphProps {
  /** The entities and relations to draw (the visible subset). */
  graphData: GraphData;
  /** Neighbours in the FULL graph: node sizes and labels come from it, whatever is shown. */
  neighbours: Map<string, Set<string>>;
  /** The selected entity: its relations are highlighted and the camera frames its neighbourhood. */
  selectedId?: string | null;
  /** Entities to keep bright (selection neighbourhood or search matches); empty dims nothing. */
  focusIds?: Set<string>;
  onSelect?: (nodeId: string) => void;
  /** A click on empty space (not a drag). */
  onBackgroundClick?: () => void;
  apiRef?: Ref<GraphControls>;
}

const EMPTY = new Set<string>();

export function KnowledgeGraph({
  graphData,
  neighbours,
  selectedId = null,
  focusIds = EMPTY,
  onSelect,
  onBackgroundClick,
  apiRef,
}: KnowledgeGraphProps) {
  const fgRef = useRef<FG | undefined>(undefined);
  const containerRef = useRef<HTMLDivElement>(null);
  const [dimensions, setDimensions] = useState({ width: 0, height: 0 });
  const [hoverId, setHoverId] = useState<string | null>(null);
  const nodeHandles = useRef(new Map<string, NodeHandles>());
  const linkLabels = useRef(new Map<GraphLink, THREE.Sprite>());
  const pendingFit = useRef(true);
  // The library never releases its WebGL context; browsers allow only a handful per page.
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null);

  const important = useMemo(() => importantIds(neighbours), [neighbours]);

  // Links that touch the selected (or, failing that, hovered) entity.
  const activeId = selectedId ?? hoverId;
  const isActiveLink = useCallback(
    (link: GraphLink) => {
      if (!activeId) return false;
      const [src, tgt] = linkEnds(link);
      return src === activeId || tgt === activeId;
    },
    [activeId],
  );

  // `links` is the same array whatever entities are shown, so this is computed once per graph.
  const curvature = useMemo(() => curvatureMap(graphData.links), [graphData.links]);

  // Size the canvas to its container (not the window): the page has a sidebar and a panel.
  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const observer = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect;
      setDimensions({ width: Math.floor(width), height: Math.floor(height) });
    });
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  // Point the camera at the centre of these nodes, far enough back to see them all, keeping the
  // current viewing angle. (The library's zoomToFit always aims at the world origin, so it cannot
  // frame a cluster that sits off-centre.)
  const frame = useCallback(
    (ids: Set<string> | null, ms = 800) => {
      const fg = fgRef.current;
      if (!fg) return;
      const nodes = graphData.nodes.filter((n) => (!ids || ids.has(n.id)) && n.x !== undefined);
      if (!nodes.length) return;
      const box = new THREE.Box3();
      for (const n of nodes) box.expandByPoint(new THREE.Vector3(n.x, n.y, n.z));
      const center = box.getCenter(new THREE.Vector3());
      let radius = 90; // never closer than this, so a small neighbourhood keeps some context
      for (const n of nodes) {
        const d = center.distanceTo(new THREE.Vector3(n.x, n.y, n.z));
        radius = Math.max(radius, d + nodeRadius(linkedCount(neighbours, n.id)) + 10);
      }
      const camera = fg.camera() as THREE.PerspectiveCamera;
      const vFov = (camera.fov * Math.PI) / 180;
      const fov = Math.min(vFov, 2 * Math.atan(Math.tan(vFov / 2) * camera.aspect));
      const distance = (radius / Math.sin(fov / 2)) * 1.05;
      const target = (fg.controls() as { target?: THREE.Vector3 }).target ?? new THREE.Vector3();
      const direction = camera.position.clone().sub(target).normalize();
      if (direction.lengthSq() === 0) direction.set(0, 0, 1);
      const pos = center.clone().add(direction.multiplyScalar(distance));
      fg.cameraPosition({ x: pos.x, y: pos.y, z: pos.z }, { x: center.x, y: center.y, z: center.z }, ms);
    },
    [graphData.nodes, neighbours],
  );

  const fitAll = useCallback(() => frame(null, 600), [frame]);

  // Frame the selected entity together with its neighbours.
  const focusSelection = useCallback(() => {
    if (!selectedId) return;
    frame(new Set([selectedId, ...(neighbours.get(selectedId) || [])]));
  }, [selectedId, neighbours, frame]);

  // Zoom towards the point the camera orbits, not the world origin.
  const zoomBy = useCallback((factor: number) => {
    const fg = fgRef.current;
    if (!fg) return;
    const camera = fg.camera();
    const target = (fg.controls() as { target?: THREE.Vector3 }).target ?? new THREE.Vector3();
    const offset = camera.position.clone().sub(target).multiplyScalar(factor);
    const pos = target.clone().add(offset);
    fg.cameraPosition({ x: pos.x, y: pos.y, z: pos.z }, { x: target.x, y: target.y, z: target.z }, 300);
  }, []);

  useImperativeHandle(apiRef, () => ({
    zoomIn: () => zoomBy(0.7),
    zoomOut: () => zoomBy(1.4),
    fitAll,
    focusSelection,
  }));

  useEffect(() => {
    focusSelection();
    // Only when the selection changes, not when the neighbourhood callback is rebuilt.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedId]);

  // A new node set (e.g. unlinked entities shown) re-runs the layout; frame it once it settles.
  useEffect(() => {
    pendingFit.current = true;
  }, [graphData]);

  // Objects are styled in place (here and when created): rebuilding meshes and label textures on
  // every hover was slow and leaked GPU memory. The ref lets the stable creators read the state.
  const style: NodeStyle & { isActiveLink: (link: GraphLink) => boolean } = {
    focusIds,
    selectedId,
    hoverId,
    important,
    isActiveLink,
  };
  const styleRef = useRef(style);
  useEffect(() => {
    styleRef.current = style;
  });

  // Entities that left the view (or the graph) lose their handles and GPU resources; the rest are restyled.
  const visibleIds = useMemo(() => new Set(graphData.nodes.map((n) => n.id)), [graphData.nodes]);
  useEffect(() => {
    pruneMissing(nodeHandles.current, visibleIds, disposeNode);
    nodeHandles.current.forEach((h, id) => styleNode(id, h, styleRef.current));
  }, [visibleIds, focusIds, selectedId, hoverId, important]);

  // Relation labels whose link is gone (another paper's graph) are disposed; the rest follow the active entity.
  useEffect(() => {
    pruneMissing(linkLabels.current, new Set(graphData.links), disposeSprite);
  }, [graphData.links]);
  useEffect(() => {
    linkLabels.current.forEach((sprite, link) => {
      sprite.visible = isActiveLink(link);
    });
  }, [isActiveLink, graphData.links]);

  // Leaving the page frees everything this view still holds on the GPU.
  useEffect(() => {
    const handles = nodeHandles.current;
    const labels = linkLabels.current;
    return () => {
      handles.forEach(disposeNode);
      handles.clear();
      labels.forEach(disposeSprite);
      labels.clear();
    };
  }, []);

  // Built from the full graph's neighbours, so it changes only when the paper does.
  const nodeThreeObject = useCallback(
    (node: GraphNode) => {
      const handles = createNodeObject(node, linkedCount(neighbours, node.id), styleRef.current);
      nodeHandles.current.set(node.id, handles);
      return handles.group;
    },
    [neighbours],
  );

  const linkThreeObject = useCallback((link: GraphLink) => {
    const count = link.count ?? 1;
    const sprite = createLinkLabel(relLabel(link.relType) + (count > 1 ? ` ×${count}` : ""), styleRef.current.isActiveLink(link));
    linkLabels.current.set(link, sprite);
    return sprite;
  }, []);

  // Put the relation label on the middle of the (possibly curved) link.
  const linkPositionUpdate = useCallback(
    (
      sprite: THREE.Object3D,
      { start, end }: { start: { x: number; y: number; z: number }; end: { x: number; y: number; z: number } },
      link: object,
    ) => {
      // three-forcegraph keeps a curved link's bezier on `__curve`.
      const curve = (link as { __curve?: { getPoint: (t: number) => THREE.Vector3 } }).__curve;
      const mid = curve?.getPoint(0.5);
      if (mid) sprite.position.copy(mid);
      else sprite.position.set((start.x + end.x) / 2, (start.y + end.y) / 2, (start.z + end.z) / 2);
    },
    [],
  );

  const linkColor = useCallback(
    (link: GraphLink) => {
      if (isActiveLink(link)) return SCENE_COLORS.accent;
      if (focusIds.size > 0) {
        const [src, tgt] = linkEnds(link);
        if (!focusIds.has(src) || !focusIds.has(tgt)) return SCENE_COLORS.linkDimmed;
      }
      return SCENE_COLORS.link;
    },
    [isActiveLink, focusIds],
  );

  // Stable on purpose: three-forcegraph rebuilds every link object (and its label texture) when
  // linkWidth changes identity, so hover and selection must not feed into it. The active link
  // stands out through its colour, its particles and its label instead.
  const linkWidth = useCallback((link: GraphLink) => 0.4 + 0.25 * Math.min(Math.log2(link.count ?? 1), 3), []);

  const setForces = useCallback((fg: FG | null) => {
    fgRef.current = fg ?? undefined;
    if (!fg) {
      // StrictMode detaches and re-attaches the same instance; only a ref that stays empty is a real unmount.
      window.setTimeout(() => {
        if (!fgRef.current) disposeRenderer(rendererRef);
      }, 0);
      return;
    }
    rendererRef.current = fg.renderer() as THREE.WebGLRenderer;
    configureForces(fg);
  }, []);

  const nodeVal = useCallback((node: GraphNode) => nodeRadius(linkedCount(neighbours, node.id)) ** 3, [neighbours]);
  const linkCurvature = useCallback((link: GraphLink) => curvature.get(link) ?? 0, [curvature]);
  const linkParticles = useCallback((link: GraphLink) => (isActiveLink(link) ? 2 : 0), [isActiveLink]);

  return (
    <div ref={containerRef} className="h-full w-full" style={{ cursor: hoverId ? "pointer" : "grab" }}>
      {graphData.nodes.length === 0 && (
        <p className="p-8 text-muted" role="status">
          No linked entities to display. Enable Unlinked to browse isolated entities.
        </p>
      )}
      {dimensions.width > 0 && graphData.nodes.length > 0 && (
        <ForceGraph3D
          ref={setForces}
          graphData={graphData}
          width={dimensions.width}
          height={dimensions.height}
          backgroundColor={SCENE_COLORS.background}
          showNavInfo={false}
          nodeRelSize={1}
          nodeVal={nodeVal}
          nodeLabel={() => ""}
          nodeThreeObject={nodeThreeObject}
          nodeThreeObjectExtend={false}
          linkColor={linkColor}
          linkWidth={linkWidth}
          linkOpacity={0.8}
          linkCurvature={linkCurvature}
          linkDirectionalArrowLength={3.5}
          linkDirectionalArrowRelPos={1}
          linkDirectionalArrowColor={linkColor}
          linkDirectionalParticles={linkParticles}
          linkDirectionalParticleWidth={1.5}
          linkDirectionalParticleSpeed={0.006}
          linkDirectionalParticleColor={() => SCENE_COLORS.accent}
          linkThreeObject={linkThreeObject}
          linkThreeObjectExtend={true}
          linkPositionUpdate={linkPositionUpdate}
          onNodeHover={(node: GraphNode | null) => setHoverId(node?.id ?? null)}
          onNodeClick={(node: GraphNode) => onSelect?.(node.id)}
          onBackgroundClick={() => onBackgroundClick?.()}
          onEngineStop={() => {
            if (pendingFit.current) {
              pendingFit.current = false;
              if (selectedId) focusSelection();
              else fitAll();
            }
          }}
          warmupTicks={80}
          cooldownTicks={300}
          d3AlphaDecay={0.03}
          d3VelocityDecay={0.35}
        />
      )}
    </div>
  );
}

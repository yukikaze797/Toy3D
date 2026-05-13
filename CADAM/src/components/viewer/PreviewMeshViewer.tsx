import * as THREE from 'three';
import { useMemo } from 'react';
import { Canvas } from '@react-three/fiber';
import {
  OrbitControls,
  Environment,
  Stage,
  PerspectiveCamera,
  GizmoHelper,
  GizmoViewcube,
} from '@react-three/drei';
import { Parameter } from '@shared/types';

interface PreviewMeshViewerProps {
  parameters: Parameter[];
  color: string;
}

/**
 * PreviewMeshViewer - Renders a parametric 3D model using pure Three.js geometry.
 *
 * This component completely bypasses OpenSCAD WASM compilation to avoid
 * WebGL Context Lost errors on Windows. Instead, it generates geometry
 * directly from parameter values using Three.js BufferGeometry.
 *
 * For demo/preview purposes, it creates a simplified version of the
 * parametric enclosure that visually responds to parameter changes.
 */
export function PreviewMeshViewer({ parameters, color }: PreviewMeshViewerProps) {
  const params = useMemo(() => {
    const map: Record<string, number> = {};
    parameters.forEach((p) => {
      map[p.name] = Number(p.value) || 0;
    });
    return map;
  }, [parameters]);

  const geometry = useMemo(() => {
    const w = params.width || 100;
    const d = params.depth || 80;
    const h = params.height || 60;
    const wt = params.wall_thickness || 5;

    // Outer box dimensions
    const outerW = w;
    const outerD = d;
    const outerH = h;

    // Inner box dimensions (hollow)
    const innerW = Math.max(0.1, outerW - 2 * wt);
    const innerD = Math.max(0.1, outerD - 2 * wt);
    const innerH = Math.max(0.1, outerH - 2 * wt);

    // Create group with combined geometry
    const group = new THREE.Group();

    // Outer shell
    const outerGeo = new THREE.BoxGeometry(outerW, outerH, outerD);
    const outerMat = new THREE.MeshStandardMaterial({
      color: color,
      metalness: 0.6,
      roughness: 0.3,
      transparent: true,
      opacity: 0.25,
    });
    const outerMesh = new THREE.Mesh(outerGeo, outerMat);
    outerMesh.position.y = outerH / 2;
    group.add(outerMesh);

    // Outer edges (wireframe outline)
    const edgesGeo = new THREE.EdgesGeometry(outerGeo);
    const edgesMat = new THREE.LineBasicMaterial({ color: color });
    const edgesLine = new THREE.LineSegments(edgesGeo, edgesMat);
    edgesLine.position.y = outerH / 2;
    group.add(edgesLine);

    // Inner hollow (subtracted shape shown as solid)
    if (innerW > 0.1 && innerD > 0.1 && innerH > 0.1) {
      const innerGeo = new THREE.BoxGeometry(innerW, innerH, innerD);
      const innerMat = new THREE.MeshStandardMaterial({
        color: color,
        metalness: 0.5,
        roughness: 0.4,
      });
      const innerMesh = new THREE.Mesh(innerGeo, innerMat);
      innerMesh.position.set(0, outerH / 2, 0);
      group.add(innerMesh);
    }

    // Bottom plate
    const bottomGeo = new THREE.BoxGeometry(outerW, 0.5, outerD);
    const bottomMat = new THREE.MeshStandardMaterial({
      color: color,
      metalness: 0.3,
      roughness: 0.6,
      transparent: true,
      opacity: 0.8,
    });
    const bottomMesh = new THREE.Mesh(bottomGeo, bottomMat);
    bottomMesh.position.y = 0.25;
    group.add(bottomMesh);

    // Hole indicators (shown as cylinders on the sides)
    const holeR = params.hole_radius || 12;
    if (holeR > 1) {
      const holeGeo = new THREE.CylinderGeometry(holeR, holeR, 1, 16);
      const holeMat = new THREE.MeshStandardMaterial({
        color: '#ff4444',
        metalness: 0.2,
        roughness: 0.8,
        transparent: true,
        opacity: 0.6,
      });

      // Side holes (left/right faces)
      const holeSpacing = 0.3;
      for (let side of [-1, 1]) {
        for (let zOff of [-1, 1]) {
          const hole = new THREE.Mesh(holeGeo, holeMat);
          hole.rotation.x = Math.PI / 2;
          hole.position.set(
            side * outerW / 2,
            outerH * 0.5,
            zOff * outerD * holeSpacing,
          );
          group.add(hole);
        }
      }
    }

    // Dimension labels as small markers
    const markerMat = new THREE.MeshStandardMaterial({
      color: '#88ccff',
      emissive: '#88ccff',
      emissiveIntensity: 0.3,
    });

    // Width marker (X axis)
    for (let i = -1; i <= 1; i += 2) {
      const marker = new THREE.Mesh(
        new THREE.SphereGeometry(1.5, 8, 8),
        markerMat,
      );
      marker.position.set(i * outerW / 2, -1, 0);
      group.add(marker);
    }

    return group;
  }, [params, color]);

  return (
    <div className="h-full w-full">
      <Canvas
        gl={{
          toneMapping: THREE.NoToneMapping,
          alpha: false,
          antialias: true,
        }}
        style={{ width: '100%', height: '100%' }}
      >
        <color attach="background" args={['#3B3B3B']} />
        <PerspectiveCamera
          makeDefault
          position={[-1.5, 1.2, 1.5]}
          fov={45}
          near={0.1}
          far={1000}
        />
        <Environment preset="city" />
        <Stage environment={null} intensity={0.6} adjustCamera={false}>
          <ambientLight intensity={0.8} />
          <directionalLight position={[5, 5, 5]} intensity={1.2} />
          <directionalLight position={[-5, 5, 5]} intensity={0.3} />
          <directionalLight position={[-5, 5, -5]} intensity={0.3} />
          <directionalLight position={[0, -5, 0]} intensity={0.2} />
          <primitive object={geometry} />
        </Stage>
        <OrbitControls makeDefault enableDamping dampingFactor={0.05} />
        <GizmoHelper alignment="bottom-right" margin={[80, 80]}>
          <GizmoViewcube />
        </GizmoHelper>
      </Canvas>
    </div>
  );
}

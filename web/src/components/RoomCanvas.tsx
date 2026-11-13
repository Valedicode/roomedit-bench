"use client";

import { Canvas } from "@react-three/fiber";
import { OrbitControls } from "@react-three/drei";
import type { Box, Room } from "@/types/generated";

// Display only: all geometry and checking lives in the Python core.
// Floor plane is (x, z); yaw is degrees about +y, equal to three.js rotation.y; front = local +z.
const DEG = Math.PI / 180;
const BOX_HEIGHT = 0.5;

export default function RoomCanvas({ room, objects }: { room: Room; objects: Box[] }) {
  return (
    <Canvas orthographic camera={{ position: [room.width / 2, 20, room.depth / 2], zoom: 80 }}>
      <ambientLight intensity={1.2} />
      <mesh rotation={[-Math.PI / 2, 0, 0]} position={[room.width / 2, 0, room.depth / 2]}>
        <planeGeometry args={[room.width, room.depth]} />
        <meshStandardMaterial color="#ffffff" />
      </mesh>
      {objects.map((o) => (
        <mesh key={o.id} position={[o.x, BOX_HEIGHT / 2, o.z]} rotation={[0, o.yaw_deg * DEG, 0]}>
          <boxGeometry args={[o.width, BOX_HEIGHT, o.depth]} />
          <meshStandardMaterial color="#C9CCD1" />
        </mesh>
      ))}
      <OrbitControls makeDefault target={[room.width / 2, 0, room.depth / 2]} />
    </Canvas>
  );
}

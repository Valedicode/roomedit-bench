"use client";

import dynamic from "next/dynamic";
import type { Box, Room } from "@/types/generated";

const RoomCanvas = dynamic(() => import("@/components/RoomCanvas"), { ssr: false });

const ROOM: Room = {
  id: "placeholder",
  width: 4,
  depth: 5,
  doors: [{ id: "door_1", wall: "south", offset: 1, width: 0.9 }],
};
const OBJECTS: Box[] = [
  { id: "bed_1", category: "bed", x: 2, z: 3.5, yaw_deg: 0, width: 1.6, depth: 2 },
  { id: "desk_1", category: "desk", x: 0.8, z: 0.6, yaw_deg: 90, width: 1.2, depth: 0.6 },
];

export default function ViewerShell() {
  return (
    <div style={{ height: "100vh" }}>
      <RoomCanvas room={ROOM} objects={OBJECTS} />
    </div>
  );
}

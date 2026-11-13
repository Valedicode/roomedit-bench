import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "RoomEdit Lab",
  description: "Replay viewer for the C5 multi-turn room-editing experiment",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body style={{ margin: 0, background: "#F7F7F5", fontFamily: "system-ui, sans-serif" }}>
        {children}
      </body>
    </html>
  );
}

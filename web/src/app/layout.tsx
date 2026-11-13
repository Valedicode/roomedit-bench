import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "RoomEdit Lab",
  description: "Step through multi-turn room edits across the four conditions and inspect checker results.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      {/* App-router root layout: the pages-router "custom font" rule does not apply here. */}
      {/* display=block on the icon font avoids flashing raw ligature names while it loads. */}
      {/* eslint-disable @next/next/no-page-custom-font, @next/next/google-font-display */}
      <head>
        <link rel="preconnect" href="https://fonts.googleapis.com" />
        <link
          rel="stylesheet"
          href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;600&display=swap"
        />
        <link
          rel="stylesheet"
          href="https://fonts.googleapis.com/css2?family=Material+Symbols+Outlined:opsz,wght,FILL,GRAD@20,400,0,0&display=block"
        />
      </head>
      {/* eslint-enable @next/next/no-page-custom-font, @next/next/google-font-display */}
      <body>{children}</body>
    </html>
  );
}

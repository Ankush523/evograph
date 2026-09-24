import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "EvoGraph — Procedural Memory Harness",
  description: "Live procedural graph + agent metrics",
};

export default function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}

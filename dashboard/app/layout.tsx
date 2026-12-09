import type { Metadata, Viewport } from "next";
import Script from "next/script";
import { Inter, JetBrains_Mono } from "next/font/google";
import "./globals.css";
import { DashboardErrorBoundary } from "@/components/DashboardErrorBoundary";

const inter = Inter({
  subsets: ["latin"],
  variable: "--font-inter",
  display: "swap",
});

const jetbrains = JetBrains_Mono({
  subsets: ["latin"],
  variable: "--font-jetbrains",
  display: "swap",
});

export const metadata: Metadata = {
  title: "EvoGraph — Procedural Memory Harness",
  description:
    "Live procedural graph dashboard: run tasks, evolve guardrails, inspect traces and SQLite analytics.",
  applicationName: "EvoGraph",
};

export const viewport: Viewport = {
  themeColor: "#1b3348",
  width: "device-width",
  initialScale: 1,
};

export default function RootLayout({
  children,
}: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en" suppressHydrationWarning className={`${inter.variable} ${jetbrains.variable}`}>
      <Script id="evograph-theme-init" strategy="beforeInteractive">
        {`(function(){try{var k='evograph-theme';var s=localStorage.getItem(k);var t=s==='dark'?'dark':'light';document.documentElement.setAttribute('data-theme',t);document.documentElement.style.colorScheme=t;}catch(e){document.documentElement.setAttribute('data-theme','light');}})();`}
      </Script>
      <body>
        <div className="app-shell">
          <DashboardErrorBoundary>{children}</DashboardErrorBoundary>
        </div>
      </body>
    </html>
  );
}
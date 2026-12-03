import type { Metadata } from "next";
import "./globals.css";
import { AppShell } from "@/components/AppShell";
import { Providers } from "./providers";

export const metadata: Metadata = {
  title: "Semantrix — Incremental Semantic Clustering",
  description: "Detect semantic duplicates and organize evolving, explainable clusters.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-[#f4f6f9] text-[#0f1d2c] antialiased selection:bg-[#1e40af]/15 selection:text-[#0f1d2c]">
        <Providers>
          <AppShell>{children}</AppShell>
        </Providers>
      </body>
    </html>
  );
}

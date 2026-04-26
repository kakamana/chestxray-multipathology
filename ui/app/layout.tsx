import "./globals.css";
import type { Metadata } from "next";

export const metadata: Metadata = {
  title: "Chest X-Ray Multi-Pathology (synthetic, research demo)",
  description:
    "Research demonstration on synthetic images. NOT for diagnostic use.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}

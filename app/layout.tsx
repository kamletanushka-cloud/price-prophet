import type { Metadata } from "next";
import { JetBrains_Mono } from "next/font/google";
import Nav from "../components/Nav";
import "./globals.css";

const mono = JetBrains_Mono({ subsets: ["latin"], weight: ["400", "500", "700", "800"], variable: "--font-mono" });

export const metadata: Metadata = {
  title: "Price Prophet — ML rent terminal",
  description: "Linear regression from scratch predicting Indian apartment rents: live prediction, price breakdown waterfall, comparable listings, honest metrics on synthetic-but-realistic data.",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="en">
      <body className={mono.variable}>
        <Nav />
        {children}
        <footer className="mx-auto flex max-w-6xl flex-wrap justify-between gap-3 border-t border-[#1d3323] px-4 py-6 text-[12px] text-[#7fa68a] sm:px-6">
          <p>Synthetic-but-realistic data from a documented formula — not real listings. Model trained in your browser, from scratch.</p>
          <p className="uppercase tracking-widest">Built by Tanushka Kamle</p>
        </footer>
      </body>
    </html>
  );
}

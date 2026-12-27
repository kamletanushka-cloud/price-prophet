"use client";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { trainModel, inr } from "../lib/ml";

const LINKS = [
  ["/", "Predictor"], ["/model", "Model"], ["/data", "Data"], ["/saved", "Saved"],
] as const;

export default function Nav() {
  const path = usePathname();
  const m = trainModel();
  const avg = m.all.reduce((s, r) => s + r.rent, 0) / m.all.length;
  const ticker = [
    `RENT.IDX ${inr(avg)} AVG`, `TEST R² ${m.testMetrics.r2.toFixed(3)}`,
    `MAE ${inr(m.testMetrics.mae)}`, `RMSE ${inr(m.testMetrics.rmse)}`,
    `N=${m.all.length} LISTINGS`, `TRAIN ${m.train.length} / TEST ${m.test.length}`,
    "MUMBAI ▲ PREMIUM", "METRO DIST ▼ RENT", "AREA ▲▲ TOP DRIVER",
    "SYNTHETIC DATA — DOCUMENTED FORMULA", "RIDGE λ=1.0 · FROM SCRATCH",
  ].join("   ◆   ") + "   ◆   ";
  return (
    <header className="border-b border-[#1d3323] bg-[#050a07]">
      <div className="overflow-hidden border-b border-[#1d3323] py-1 text-[11px] tracking-widest text-[#7ee2a0]">
        <div className="ticker-track">
          <span>{ticker}</span><span>{ticker}</span>
        </div>
      </div>
      <div className="mx-auto flex max-w-6xl flex-wrap items-center gap-x-6 gap-y-2 px-4 py-3 sm:px-6">
        <Link href="/" className="text-lg font-bold tracking-widest">
          <span className="glow">PRICE</span><span className="amber">_PROPHET</span>
          <span className="blink glow">▮</span>
        </Link>
        <nav className="flex gap-1 overflow-x-auto text-[12px] uppercase tracking-widest">
          {LINKS.map(([href, label]) => (
            <Link key={href} href={href}
              className={"px-3 py-1.5 " + (path === href
                ? "bg-[#3dff7a] font-bold text-[#04140a]"
                : "text-[#7fa68a] hover:text-[#3dff7a]")}>
              {label}
            </Link>
          ))}
        </nav>
        <p className="ml-auto hidden text-[11px] uppercase tracking-widest text-[#7fa68a] sm:block">
          rent terminal · v1.0
        </p>
      </div>
    </header>
  );
}

import type { Metadata } from "next";
import Link from "next/link";
import "./globals.css";

export const metadata: Metadata = {
  title: "BIST ML Trading Bot",
  description: "Borsa İstanbul LSTM-XGBoost ML sinyal sistemi — paper trading dashboard",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="tr">
      <body>
        <nav style={{
          background: "linear-gradient(135deg, #0f0c29, #302b63, #24243e)",
          padding: "0 24px",
          display: "flex",
          alignItems: "center",
          gap: 0,
          height: 56,
          boxShadow: "0 2px 12px rgba(0,0,0,0.3)",
        }}>
          <span style={{ color: "#fff", fontWeight: 800, fontSize: 18, letterSpacing: "-0.5px", marginRight: 32 }}>
            📈 BIST Bot
          </span>
          {[
            { href: "/",    label: "📰 Haberler" },
            { href: "/ml",  label: "🤖 ML Sinyaller" },
          ].map(({ href, label }) => (
            <Link key={href} href={href} style={{
              color: "rgba(255,255,255,0.75)",
              fontSize: 14,
              fontWeight: 500,
              padding: "0 18px",
              height: 56,
              display: "flex",
              alignItems: "center",
              borderBottom: "2px solid transparent",
              transition: "all 0.15s",
              textDecoration: "none",
            }}>
              {label}
            </Link>
          ))}
          <div style={{ marginLeft: "auto", display: "flex", alignItems: "center", gap: 8 }}>
            <span style={{
              background: "rgba(0,255,136,0.15)",
              border: "1px solid rgba(0,255,136,0.3)",
              color: "#00ff88",
              fontSize: 11,
              fontWeight: 600,
              padding: "3px 10px",
              borderRadius: 20,
              letterSpacing: "0.05em",
            }}>
              ● PAPER TRADING
            </span>
          </div>
        </nav>
        {children}
      </body>
    </html>
  );
}

import { Suspense } from "react";
import NewsClient from "./NewsClient";

// API_URL is a server-only env var (no NEXT_PUBLIC_ prefix) used for SSR fetching.
// In Docker Compose this resolves to the internal backend service.
// For local dev it falls back to http://localhost:8000.
const API_URL = process.env.API_URL ?? process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000";

interface NewsItem {
  id: string;
  source: string;
  title: string;
  url: string;
  published_at: string;
  summary: string | null;
  sentiment_label: string;
  sentiment_score: number;
}

interface NewsListResponse {
  total: number;
  offset: number;
  limit: number;
  items: NewsItem[];
}

export interface NewsImpact {
  id: string;
  news_id: string;
  symbol: string;
  theme: string;
  direction: string;
  current_price: number | null;
  expected_move_pct: number;
  error_margin_pct: number;
  safety_buffer_pct: number;
  take_profit_pct: number;
  take_profit_price: number | null;
  stop_price: number | null;
  latest_volume?: number | null;
  avg_volume_30d?: number | null;
  volume_ratio?: number | null;
  atr14_pct?: number | null;
  backtest_win_rate?: number | null;
  backtest_sample_size?: number | null;
  backtest_avg_error_pct?: number | null;
  created_at: string;
}

async function fetchNews(params: Record<string, string>): Promise<NewsListResponse> {
  const searchParams = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v) searchParams.set(k, v);
  }
  const url = `${API_URL}/api/news?${searchParams.toString()}`;
  try {
    const res = await fetch(url, { cache: "no-store" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    return res.json();
  } catch (err) {
    console.error("Failed to fetch news:", err);
    return { total: 0, offset: 0, limit: 50, items: [] };
  }
}

async function fetchImpactsForNews(newsIds: string[]): Promise<Record<string, NewsImpact[]>> {
  if (newsIds.length === 0) return {};
  const results = await Promise.allSettled(
    newsIds.map(async (id) => {
      const url = `${API_URL}/api/news/${id}/impacts`;
      const res = await fetch(url, { cache: "no-store" });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const impacts: NewsImpact[] = await res.json();
      return { id, impacts };
    })
  );
  const map: Record<string, NewsImpact[]> = {};
  for (const r of results) {
    if (r.status === "fulfilled") {
      map[r.value.id] = r.value.impacts;
    }
  }
  return map;
}

export default async function Home({
  searchParams,
}: {
  searchParams: Promise<Record<string, string | string[] | undefined>>;
}) {
  const resolved = await searchParams;
  const sp = resolved as Record<string, string>;
  const data = await fetchNews({
    source: sp.source ?? "",
    sentiment: sp.sentiment ?? "",
    from: sp.from ?? "",
    to: sp.to ?? "",
    limit: sp.limit ?? "50",
    offset: sp.offset ?? "0",
  });

  const newsIds = data.items.map((i) => i.id);
  const impactsMap = await fetchImpactsForNews(newsIds);

  // Collect unique sources from current data
  const sources = Array.from(new Set(data.items.map((i) => i.source)));

  return (
    <Suspense>
      <NewsClient data={data} sources={sources} searchParams={sp} impactsMap={impactsMap} />
    </Suspense>
  );
}


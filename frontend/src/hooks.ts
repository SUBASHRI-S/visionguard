import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError } from "./api";

export type Route =
  | { page: "home" }
  | { page: "incident"; id: number }
  | { page: "stats" }
  | { page: "analyze"; jobId: string | null }
  | { page: "cameras" };

export function parseHash(hash: string): Route {
  const m = /^#\/incidents\/(\d+)$/.exec(hash);
  if (m) return { page: "incident", id: Number(m[1]) };
  if (hash === "#/stats") return { page: "stats" };
  if (hash === "#/cameras") return { page: "cameras" };
  const a = /^#\/analyze(?:\/([0-9a-f]{12}))?$/.exec(hash);
  if (a) return { page: "analyze", jobId: a[1] ?? null };
  return { page: "home" };
}

export function useRoute(): Route {
  const [route, setRoute] = useState<Route>(() => parseHash(window.location.hash));
  useEffect(() => {
    const onChange = () => setRoute(parseHash(window.location.hash));
    window.addEventListener("hashchange", onChange);
    return () => window.removeEventListener("hashchange", onChange);
  }, []);
  return route;
}

export interface Loaded<T> {
  data: T | null;
  error: ApiError | null;
  loading: boolean;
  reload: () => void;
}

/** Runs `load` whenever `deps` change; ignores answers that arrive after a newer request started. */
export function useLoad<T>(load: () => Promise<T>, deps: unknown[]): Loaded<T> {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  const [loading, setLoading] = useState(true);
  const [tick, setTick] = useState(0);
  const latest = useRef(0);
  const loadRef = useRef(load);
  loadRef.current = load;

  useEffect(() => {
    const mine = ++latest.current;
    setLoading(true);
    loadRef
      .current()
      .then((value) => {
        if (mine !== latest.current) return;
        setData(value);
        setError(null);
      })
      .catch((e: unknown) => {
        if (mine !== latest.current) return;
        setError(e instanceof ApiError ? e : new ApiError("server", "Something went wrong."));
      })
      .finally(() => {
        if (mine === latest.current) setLoading(false);
      });
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, tick]);

  const reload = useCallback(() => setTick((t) => t + 1), []);
  return { data, error, loading, reload };
}

/** Calls `tick` every `ms` while `ms` is a number; pass null to stop. The latest `tick` is always used. */
export function useInterval(tick: () => void, ms: number | null): void {
  const saved = useRef(tick);
  saved.current = tick;
  useEffect(() => {
    if (ms === null) return;
    const id = window.setInterval(() => saved.current(), ms);
    return () => window.clearInterval(id);
  }, [ms]);
}
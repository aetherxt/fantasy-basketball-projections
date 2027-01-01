const shared = new Map();
const lifetimeMs = 30_000;
const maxEntries = 48;

// The two dashboard routes can reuse recent public Sleeper responses and in-flight requests.
export function shareDashboardData(key, load, fresh) {
  const previous = shared.get(key);
  if (!fresh && previous && previous.expiresAt > Date.now()) return previous.result;

  const entry = { expiresAt: Infinity };
  entry.result = load().then((value) => {
    entry.expiresAt = Date.now() + lifetimeMs;
    if (value == null && shared.get(key) === entry) shared.delete(key);
    return value;
  }, (error) => {
    if (shared.get(key) === entry) shared.delete(key);
    throw error;
  });
  shared.delete(key);
  shared.set(key, entry);
  if (shared.size > maxEntries) shared.delete(shared.keys().next().value);
  return entry.result;
}

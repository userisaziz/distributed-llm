const adapters = new Map();
export function registerArchitecture(name, adapter) {
  if (!name || !adapter || typeof adapter.validate !== "function" || typeof adapter.planLayer !== "function") throw new TypeError("architecture adapter requires validate() and planLayer()");
  if (adapters.has(name)) throw new Error("architecture already registered: " + name);
  adapters.set(name, adapter);
}
export function getArchitecture(name) {
  const adapter = adapters.get(name);
  if (!adapter) throw new Error("unsupported architecture: " + name);
  return adapter;
}
export function listArchitectures() { return [...adapters.keys()].sort(); }

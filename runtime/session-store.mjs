export class SessionStore {
  constructor({ storage, ttlSeconds = 3600 } = {}) {
    if (!storage || typeof storage.get !== "function" || typeof storage.put !== "function" || typeof storage.delete !== "function") throw new TypeError("storage must implement get/put/delete");
    this.storage = storage; this.ttlSeconds = ttlSeconds;
  }
  key(sessionId) {
    if (typeof sessionId !== "string" || !/^[a-zA-Z0-9_-]{16,128}$/.test(sessionId)) throw new TypeError("invalid session id");
    return "session:" + sessionId;
  }
  async create(sessionId, value) {
    const key = this.key(sessionId);
    if (await this.storage.get(key)) throw new Error("session already exists");
    await this.storage.put(key, { ...value, createdAt: Date.now(), expiresAt: Date.now() + this.ttlSeconds * 1000 });
    return key;
  }
  async get(sessionId) {
    const key = this.key(sessionId), value = await this.storage.get(key);
    if (!value) return null;
    if (value.expiresAt <= Date.now()) { await this.storage.delete(key); return null; }
    return value;
  }
  async delete(sessionId) { return this.storage.delete(this.key(sessionId)); }
}

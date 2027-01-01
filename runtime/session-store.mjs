export class SessionStore {
  constructor({ storage, ttlSeconds = 3600 } = {}) {
    if (!storage || typeof storage.get !== "function" || typeof storage.put !== "function" || typeof storage.delete !== "function" || typeof storage.createIfAbsent !== "function") throw new TypeError("storage must implement get/put/delete/createIfAbsent; createIfAbsent must be atomic");
    this.storage = storage; this.ttlSeconds = ttlSeconds;
  }
  key(sessionId) {
    if (typeof sessionId !== "string" || !/^[a-zA-Z0-9_-]{16,128}$/.test(sessionId)) throw new TypeError("invalid session id");
    return "session:" + sessionId;
  }
  async create(sessionId, value) {
    const key = this.key(sessionId), now = Date.now();
    const record = { ...value, createdAt: now, expiresAt: now + this.ttlSeconds * 1000 };
    if (!await this.storage.createIfAbsent(key, record)) throw new Error("session already exists");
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

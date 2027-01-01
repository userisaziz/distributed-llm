export class ModelScheduler {
  constructor({ maxActive = 1, maxQueued = 32 } = {}) {
    if (!Number.isSafeInteger(maxActive) || maxActive < 1 || !Number.isSafeInteger(maxQueued) || maxQueued < 0) throw new RangeError("invalid scheduler limits");
    this.maxActive = maxActive; this.maxQueued = maxQueued; this.active = 0; this.queue = [];
  }
  get stats() { return { active: this.active, queued: this.queue.length, maxActive: this.maxActive, maxQueued: this.maxQueued }; }
  acquire({ signal } = {}) {
    if (signal?.aborted) return Promise.reject(new DOMException("Request aborted", "AbortError"));
    if (this.active < this.maxActive && this.queue.length === 0) { this.active++; return Promise.resolve(this.#lease()); }
    if (this.queue.length >= this.maxQueued) return Promise.reject(Object.assign(new Error("model queue is full"), { status: 429, code: "QUEUE_FULL" }));
    return new Promise((resolve, reject) => {
      const item = { resolve, reject, signal, onAbort: null };
      item.onAbort = () => { const i = this.queue.indexOf(item); if (i >= 0) this.queue.splice(i, 1); reject(new DOMException("Request aborted", "AbortError")); };
      signal?.addEventListener("abort", item.onAbort, { once: true }); this.queue.push(item);
    });
  }
  #lease() {
    let released = false;
    return () => {
      if (released) return;
      released = true; this.active--;
      while (this.queue.length) {
        const next = this.queue.shift(); next.signal?.removeEventListener("abort", next.onAbort);
        if (next.signal?.aborted) { next.reject(new DOMException("Request aborted", "AbortError")); continue; }
        this.active++; next.resolve(this.#lease()); break;
      }
    };
  }
}

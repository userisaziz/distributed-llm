export function durableObjectSessionStorage(storage) {
  if (!storage || typeof storage.transaction !== "function" || typeof storage.get !== "function" || typeof storage.put !== "function" || typeof storage.delete !== "function") throw new TypeError("Cloudflare Durable Object storage is required");
  return {
    get: key => storage.get(key),
    put: (key, value) => storage.put(key, value),
    delete: key => storage.delete(key),
    createIfAbsent: (key, value) => storage.transaction(async tx => {
      if (await tx.get(key)) return false;
      await tx.put(key, value);
      return true;
    })
  };
}
